"""
Production camera topology and handoff policy for Store Intelligence.

This module models how cameras relate to each other inside a store. It is a
critical part of production cross-camera identity reconciliation because a
person should only be linked across cameras when the transition is physically
plausible.

Examples of production-safe use:
    - ENTRY camera can hand off to FLOOR/ZONE camera.
    - FLOOR/ZONE camera can hand off to BILLING camera.
    - BILLING camera can hand off to EXIT camera.
    - BACK_OFFICE / staff-only cameras should not create customer entry anchors.
    - Camera transitions outside configured time windows are rejected or marked
      ambiguous instead of silently merged.

This module does not perform re-identification by itself. It provides topology
constraints and transition scoring used by session_registry.py and reid.py.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from pipeline.identity.types import CameraRole


@dataclass(frozen=True, slots=True)
class HandoffWindow:
    """Expected transition time between two cameras."""

    min_seconds: float = 0.0
    max_seconds: float = 300.0

    def contains(self, seconds: float) -> bool:
        return self.min_seconds <= seconds <= self.max_seconds

    def score(self, seconds: float) -> float:
        """
        Score transition timing from 0..1.

        Full score near the center of the handoff window, decays toward edges.
        Returns 0 outside the window.
        """
        if not self.contains(seconds):
            return 0.0
        width = max(1e-9, self.max_seconds - self.min_seconds)
        center = self.min_seconds + width / 2.0
        distance_from_center = abs(seconds - center)
        return max(0.0, 1.0 - (distance_from_center / (width / 2.0)))


@dataclass(frozen=True, slots=True)
class CameraNode:
    """Camera node in store topology graph."""

    camera_id: str
    store_id: str
    role: CameraRole = CameraRole.UNKNOWN
    zone_ids: tuple[str, ...] = ()
    can_create_entry_anchor: bool = False
    can_emit_exit: bool = False
    can_emit_zone_events: bool = False
    can_emit_billing_events: bool = False
    staff_only: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def from_role(
        *,
        store_id: str,
        camera_id: str,
        role: CameraRole,
        zone_ids: Iterable[str] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> "CameraNode":
        if role == CameraRole.ENTRY:
            return CameraNode(
                store_id=store_id,
                camera_id=camera_id,
                role=role,
                zone_ids=tuple(zone_ids),
                can_create_entry_anchor=True,
                can_emit_exit=True,
                can_emit_zone_events=False,
                can_emit_billing_events=False,
                metadata=dict(metadata or {}),
            )
        if role == CameraRole.EXIT:
            return CameraNode(
                store_id=store_id,
                camera_id=camera_id,
                role=role,
                zone_ids=tuple(zone_ids),
                can_create_entry_anchor=False,
                can_emit_exit=True,
                metadata=dict(metadata or {}),
            )
        if role in {CameraRole.FLOOR, CameraRole.ZONE}:
            return CameraNode(
                store_id=store_id,
                camera_id=camera_id,
                role=role,
                zone_ids=tuple(zone_ids),
                can_emit_zone_events=True,
                metadata=dict(metadata or {}),
            )
        if role == CameraRole.BILLING:
            return CameraNode(
                store_id=store_id,
                camera_id=camera_id,
                role=role,
                zone_ids=tuple(zone_ids),
                can_emit_zone_events=True,
                can_emit_billing_events=True,
                metadata=dict(metadata or {}),
            )
        if role == CameraRole.BACK_OFFICE:
            return CameraNode(
                store_id=store_id,
                camera_id=camera_id,
                role=role,
                zone_ids=tuple(zone_ids),
                staff_only=True,
                metadata=dict(metadata or {}),
            )
        return CameraNode(store_id=store_id, camera_id=camera_id, role=role, zone_ids=tuple(zone_ids), metadata=dict(metadata or {}))


@dataclass(frozen=True, slots=True)
class CameraEdge:
    """Directed plausible handoff edge between two cameras."""

    from_camera_id: str
    to_camera_id: str
    window: HandoffWindow = field(default_factory=HandoffWindow)
    confidence: float = 1.0
    reason: str = "configured_topology"
    bidirectional: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def transition_score(self, seconds: float) -> float:
        return max(0.0, min(1.0, self.window.score(seconds) * self.confidence))


@dataclass(frozen=True, slots=True)
class HandoffDecision:
    """Topology handoff evaluation result."""

    allowed: bool
    score: float
    from_camera_id: str
    to_camera_id: str
    transition_seconds: float | None
    reasons: tuple[str, ...] = ()
    edge: CameraEdge | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class CameraTopology:
    """Store-level camera topology graph."""

    store_id: str
    nodes: dict[str, CameraNode] = field(default_factory=dict)
    edges: dict[tuple[str, str], CameraEdge] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_node(self, node: CameraNode) -> None:
        if node.store_id != self.store_id:
            raise ValueError(f"node store_id {node.store_id} does not match topology store_id {self.store_id}")
        self.nodes[node.camera_id] = node

    def add_edge(self, edge: CameraEdge) -> None:
        if edge.from_camera_id not in self.nodes:
            raise ValueError(f"from_camera_id not registered: {edge.from_camera_id}")
        if edge.to_camera_id not in self.nodes:
            raise ValueError(f"to_camera_id not registered: {edge.to_camera_id}")
        self.edges[(edge.from_camera_id, edge.to_camera_id)] = edge
        if edge.bidirectional:
            reverse = CameraEdge(
                from_camera_id=edge.to_camera_id,
                to_camera_id=edge.from_camera_id,
                window=edge.window,
                confidence=edge.confidence,
                reason=edge.reason + ":reverse",
                bidirectional=False,
                metadata=dict(edge.metadata),
            )
            self.edges[(reverse.from_camera_id, reverse.to_camera_id)] = reverse

    def get_node(self, camera_id: str) -> CameraNode | None:
        return self.nodes.get(camera_id)

    def get_edge(self, from_camera_id: str, to_camera_id: str) -> CameraEdge | None:
        return self.edges.get((from_camera_id, to_camera_id))

    def outgoing(self, camera_id: str) -> tuple[CameraEdge, ...]:
        return tuple(edge for (source, _), edge in self.edges.items() if source == camera_id)

    def incoming(self, camera_id: str) -> tuple[CameraEdge, ...]:
        return tuple(edge for (_, target), edge in self.edges.items() if target == camera_id)

    def can_handoff(
        self,
        *,
        from_camera_id: str,
        to_camera_id: str,
        last_seen: datetime | None = None,
        current_seen: datetime | None = None,
        require_configured_edge: bool = True,
    ) -> HandoffDecision:
        """Evaluate whether a camera-to-camera transition is plausible."""
        if from_camera_id == to_camera_id:
            return HandoffDecision(
                allowed=True,
                score=1.0,
                from_camera_id=from_camera_id,
                to_camera_id=to_camera_id,
                transition_seconds=0.0,
                reasons=("same_camera",),
            )

        from_node = self.get_node(from_camera_id)
        to_node = self.get_node(to_camera_id)
        if from_node is None or to_node is None:
            return HandoffDecision(
                allowed=False,
                score=0.0,
                from_camera_id=from_camera_id,
                to_camera_id=to_camera_id,
                transition_seconds=None,
                reasons=("unknown_camera_node",),
            )

        if from_node.staff_only or to_node.staff_only:
            return HandoffDecision(
                allowed=False,
                score=0.0,
                from_camera_id=from_camera_id,
                to_camera_id=to_camera_id,
                transition_seconds=None,
                reasons=("staff_only_camera_not_customer_handoff",),
            )

        transition_seconds = None
        if last_seen is not None and current_seen is not None:
            transition_seconds = max(0.0, (_to_utc(current_seen) - _to_utc(last_seen)).total_seconds())

        edge = self.get_edge(from_camera_id, to_camera_id)
        if edge is None:
            if require_configured_edge:
                return HandoffDecision(
                    allowed=False,
                    score=0.0,
                    from_camera_id=from_camera_id,
                    to_camera_id=to_camera_id,
                    transition_seconds=transition_seconds,
                    reasons=("no_configured_handoff_edge",),
                )
            heuristic_score, reason = self._role_based_fallback_score(from_node.role, to_node.role)
            return HandoffDecision(
                allowed=heuristic_score > 0,
                score=heuristic_score,
                from_camera_id=from_camera_id,
                to_camera_id=to_camera_id,
                transition_seconds=transition_seconds,
                reasons=(reason,),
            )

        if transition_seconds is None:
            return HandoffDecision(
                allowed=True,
                score=edge.confidence,
                from_camera_id=from_camera_id,
                to_camera_id=to_camera_id,
                transition_seconds=None,
                reasons=("configured_edge_no_time_check", edge.reason),
                edge=edge,
            )

        score = edge.transition_score(transition_seconds)
        allowed = score > 0
        reasons = [edge.reason]
        if allowed:
            reasons.append(f"transition_within_window:{transition_seconds:.2f}s")
        else:
            reasons.append(f"transition_outside_window:{transition_seconds:.2f}s")

        return HandoffDecision(
            allowed=allowed,
            score=score,
            from_camera_id=from_camera_id,
            to_camera_id=to_camera_id,
            transition_seconds=transition_seconds,
            reasons=tuple(reasons),
            edge=edge,
        )

    @staticmethod
    def _role_based_fallback_score(from_role: CameraRole, to_role: CameraRole) -> tuple[float, str]:
        if from_role == CameraRole.ENTRY and to_role in {CameraRole.FLOOR, CameraRole.ZONE}:
            return 0.55, "role_fallback_entry_to_zone"
        if from_role in {CameraRole.FLOOR, CameraRole.ZONE} and to_role == CameraRole.BILLING:
            return 0.55, "role_fallback_zone_to_billing"
        if from_role == CameraRole.BILLING and to_role in {CameraRole.EXIT, CameraRole.ENTRY}:
            return 0.45, "role_fallback_billing_to_exit"
        if from_role in {CameraRole.FLOOR, CameraRole.ZONE} and to_role in {CameraRole.EXIT, CameraRole.ENTRY}:
            return 0.40, "role_fallback_zone_to_exit"
        return 0.0, "role_fallback_not_plausible"

    def to_dict(self) -> dict[str, Any]:
        return {
            "store_id": self.store_id,
            "nodes": [
                {
                    "camera_id": node.camera_id,
                    "store_id": node.store_id,
                    "role": node.role.value,
                    "zone_ids": list(node.zone_ids),
                    "can_create_entry_anchor": node.can_create_entry_anchor,
                    "can_emit_exit": node.can_emit_exit,
                    "can_emit_zone_events": node.can_emit_zone_events,
                    "can_emit_billing_events": node.can_emit_billing_events,
                    "staff_only": node.staff_only,
                    "metadata": node.metadata,
                }
                for node in self.nodes.values()
            ],
            "edges": [
                {
                    "from_camera_id": edge.from_camera_id,
                    "to_camera_id": edge.to_camera_id,
                    "min_seconds": edge.window.min_seconds,
                    "max_seconds": edge.window.max_seconds,
                    "confidence": edge.confidence,
                    "reason": edge.reason,
                    "bidirectional": edge.bidirectional,
                    "metadata": edge.metadata,
                }
                for edge in self.edges.values()
            ],
            "metadata": self.metadata,
        }

    @staticmethod
    def from_dict(payload: Mapping[str, Any]) -> "CameraTopology":
        store_id = str(payload["store_id"])
        topology = CameraTopology(store_id=store_id, metadata=dict(payload.get("metadata") or {}))

        for node_payload in payload.get("nodes", []):
            role = CameraRole(str(node_payload.get("role", CameraRole.UNKNOWN.value)))
            node = CameraNode(
                store_id=str(node_payload.get("store_id", store_id)),
                camera_id=str(node_payload["camera_id"]),
                role=role,
                zone_ids=tuple(str(z) for z in node_payload.get("zone_ids", [])),
                can_create_entry_anchor=bool(node_payload.get("can_create_entry_anchor", False)),
                can_emit_exit=bool(node_payload.get("can_emit_exit", False)),
                can_emit_zone_events=bool(node_payload.get("can_emit_zone_events", False)),
                can_emit_billing_events=bool(node_payload.get("can_emit_billing_events", False)),
                staff_only=bool(node_payload.get("staff_only", False)),
                metadata=dict(node_payload.get("metadata") or {}),
            )
            topology.add_node(node)

        for edge_payload in payload.get("edges", []):
            edge = CameraEdge(
                from_camera_id=str(edge_payload["from_camera_id"]),
                to_camera_id=str(edge_payload["to_camera_id"]),
                window=HandoffWindow(
                    min_seconds=float(edge_payload.get("min_seconds", 0.0)),
                    max_seconds=float(edge_payload.get("max_seconds", 300.0)),
                ),
                confidence=float(edge_payload.get("confidence", 1.0)),
                reason=str(edge_payload.get("reason", "configured_topology")),
                bidirectional=bool(edge_payload.get("bidirectional", False)),
                metadata=dict(edge_payload.get("metadata") or {}),
            )
            topology.add_edge(edge)

        return topology


@dataclass(slots=True)
class TopologyRegistry:
    """Registry of store camera topologies."""

    topologies: dict[str, CameraTopology] = field(default_factory=dict)

    def add(self, topology: CameraTopology) -> None:
        self.topologies[topology.store_id] = topology

    def get(self, store_id: str) -> CameraTopology | None:
        return self.topologies.get(store_id)

    def require(self, store_id: str) -> CameraTopology:
        topology = self.get(store_id)
        if topology is None:
            raise KeyError(f"No camera topology registered for store_id={store_id}")
        return topology

    def can_handoff(self, *, store_id: str, from_camera_id: str, to_camera_id: str, last_seen: datetime | None = None, current_seen: datetime | None = None, require_configured_edge: bool = True) -> HandoffDecision:
        topology = self.get(store_id)
        if topology is None:
            return HandoffDecision(
                allowed=False,
                score=0.0,
                from_camera_id=from_camera_id,
                to_camera_id=to_camera_id,
                transition_seconds=None,
                reasons=("missing_store_topology",),
            )
        return topology.can_handoff(
            from_camera_id=from_camera_id,
            to_camera_id=to_camera_id,
            last_seen=last_seen,
            current_seen=current_seen,
            require_configured_edge=require_configured_edge,
        )

    def load_json(self, path: str | Path) -> None:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, dict) and "topologies" in data:
            for item in data["topologies"]:
                self.add(CameraTopology.from_dict(item))
        elif isinstance(data, dict):
            self.add(CameraTopology.from_dict(data))
        else:
            raise ValueError("Topology JSON must be an object or object with topologies list")

    def save_json(self, path: str | Path) -> None:
        payload = {"topologies": [topology.to_dict() for topology in self.topologies.values()]}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def infer_camera_role_from_text(text: str) -> CameraRole:
    """Infer camera role from filename/camera_id text."""
    value = text.lower()
    if "billing" in value or "checkout" in value or "counter" in value or "pos" in value:
        return CameraRole.BILLING
    if "entry" in value or "entrance" in value:
        return CameraRole.ENTRY
    if "exit" in value:
        return CameraRole.EXIT
    if "zone" in value or "floor" in value or "grocery" in value or "skincare" in value:
        return CameraRole.ZONE
    if "staff" in value or "back" in value or "office" in value:
        return CameraRole.BACK_OFFICE
    return CameraRole.UNKNOWN


def build_default_topology_from_cameras(
    *,
    store_id: str,
    camera_ids: Iterable[str],
    metadata: Mapping[str, Any] | None = None,
) -> CameraTopology:
    """
    Build a conservative default topology from camera IDs.

    This is a fallback only. Production deployment should provide explicit
    topology JSON calibrated to the store layout.
    """
    topology = CameraTopology(store_id=store_id, metadata=dict(metadata or {}) | {"source": "inferred_default_topology"})

    camera_ids_list = list(camera_ids)
    for camera_id in camera_ids_list:
        role = infer_camera_role_from_text(camera_id)
        topology.add_node(CameraNode.from_role(store_id=store_id, camera_id=camera_id, role=role))

    entry_cameras = [node.camera_id for node in topology.nodes.values() if node.role == CameraRole.ENTRY]
    zone_cameras = [node.camera_id for node in topology.nodes.values() if node.role in {CameraRole.FLOOR, CameraRole.ZONE}]
    billing_cameras = [node.camera_id for node in topology.nodes.values() if node.role == CameraRole.BILLING]
    exit_cameras = [node.camera_id for node in topology.nodes.values() if node.role == CameraRole.EXIT]

    # Entry -> zone/floor handoff.
    for entry in entry_cameras:
        for zone in zone_cameras:
            topology.add_edge(CameraEdge(entry, zone, HandoffWindow(0.0, 180.0), confidence=0.75, reason="default_entry_to_zone"))

    # Zone/floor -> billing handoff.
    for zone in zone_cameras:
        for billing in billing_cameras:
            topology.add_edge(CameraEdge(zone, billing, HandoffWindow(5.0, 900.0), confidence=0.75, reason="default_zone_to_billing"))

    # Billing -> exit or entry-as-exit handoff.
    exit_targets = exit_cameras or entry_cameras
    for billing in billing_cameras:
        for exit_camera in exit_targets:
            topology.add_edge(CameraEdge(billing, exit_camera, HandoffWindow(0.0, 600.0), confidence=0.65, reason="default_billing_to_exit"))

    # Zone/floor -> exit fallback.
    for zone in zone_cameras:
        for exit_camera in exit_targets:
            topology.add_edge(CameraEdge(zone, exit_camera, HandoffWindow(0.0, 900.0), confidence=0.50, reason="default_zone_to_exit"))

    return topology


def _to_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)
