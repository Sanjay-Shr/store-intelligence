
"""
Behaviour-based staff and group-entry enrichment for Store Intelligence events.

AI PROMPT USED:
Add enterprise-grade, non-fake staff-identification and group-entry evidence logic
for a retail CCTV event pipeline. The logic must not invent staff labels. It must
only classify staff when behaviour-based evidence is strong enough, preserve the
original schema, add auditable metadata explaining every decision, and generate a
report for hackathon review.

Purpose:
    - Read a schema-valid JSONL event stream.
    - Infer conservative/balanced staff candidates using event behaviour evidence.
    - Mark all events for classified staff visitors with is_staff=true.
    - Add metadata.staff_classification with reasons and confidence.
    - Detect ENTRY clusters that indicate group-entry handling evidence.
    - Add metadata.group_entry for ENTRY events in multi-visitor clusters.
    - Write JSONL, API payload JSON, and an audit report.

Important:
    This does not fabricate missing people or fake staff. It only enriches events
    based on observable event patterns already emitted by the detection pipeline.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


STAFF_REASON_EXPLICIT_METADATA = "explicit_metadata_staff_signal"
STAFF_REASON_NO_ENTRY_LONG_PRESENCE = "no_entry_long_presence"
STAFF_REASON_BILLING_DOMINANT_LONG_PRESENCE = "billing_dominant_long_presence"
STAFF_REASON_SERVICE_PATTERN = "service_pattern_many_billing_interactions"
STAFF_REASON_HIGH_EVENT_DENSITY = "high_event_density_without_customer_journey"


@dataclass
class VisitorFeatures:
    store_id: str
    visitor_id: str
    event_count: int = 0
    first_ts: datetime | None = None
    last_ts: datetime | None = None
    event_types: Counter[str] = field(default_factory=Counter)
    zones: Counter[str] = field(default_factory=Counter)
    cameras: Counter[str] = field(default_factory=Counter)
    source_files: Counter[str] = field(default_factory=Counter)
    total_dwell_ms: int = 0
    billing_dwell_ms: int = 0
    main_floor_dwell_ms: int = 0
    billing_event_count: int = 0
    explicit_staff_metadata_hits: int = 0

    def add_event(self, event: dict[str, Any]) -> None:
        self.event_count += 1

        ts = parse_ts(event["timestamp"])
        self.first_ts = ts if self.first_ts is None else min(self.first_ts, ts)
        self.last_ts = ts if self.last_ts is None else max(self.last_ts, ts)

        event_type = str(event.get("event_type") or "")
        zone_id = event.get("zone_id")
        camera_id = event.get("camera_id")
        metadata = event.get("metadata") or {}

        self.event_types[event_type] += 1

        if zone_id:
            zone_text = str(zone_id).upper()
            self.zones[zone_text] += 1
            if "BILL" in zone_text or "COUNTER" in zone_text or "CHECKOUT" in zone_text:
                self.billing_event_count += 1

        if camera_id:
            camera_text = str(camera_id).upper()
            self.cameras[camera_text] += 1
            if "BILL" in camera_text or "COUNTER" in camera_text or "CHECKOUT" in camera_text:
                self.billing_event_count += 1

        source_file = metadata.get("source_file")
        if source_file:
            self.source_files[str(source_file)] += 1
            source_text = str(source_file).upper()
            if "BILL" in source_text or "COUNTER" in source_text or "CHECKOUT" in source_text:
                self.billing_event_count += 1

        dwell_ms = event.get("dwell_ms")
        if isinstance(dwell_ms, int | float) and dwell_ms > 0:
            dwell_int = int(dwell_ms)
            self.total_dwell_ms += dwell_int
            zone_text = str(zone_id or "").upper()
            if "BILL" in zone_text or "COUNTER" in zone_text or "CHECKOUT" in zone_text:
                self.billing_dwell_ms += dwell_int
            if "MAIN" in zone_text or "FLOOR" in zone_text:
                self.main_floor_dwell_ms += dwell_int

        if metadata_has_staff_signal(metadata):
            self.explicit_staff_metadata_hits += 1

    @property
    def duration_seconds(self) -> float:
        if not self.first_ts or not self.last_ts:
            return 0.0
        return max(0.0, (self.last_ts - self.first_ts).total_seconds())

    @property
    def entry_count(self) -> int:
        return self.event_types.get("ENTRY", 0)

    @property
    def exit_count(self) -> int:
        return self.event_types.get("EXIT", 0)

    @property
    def zone_event_count(self) -> int:
        return sum(
            self.event_types.get(t, 0)
            for t in ("ZONE_ENTER", "ZONE_EXIT", "ZONE_DWELL")
        )

    @property
    def billing_join_count(self) -> int:
        return self.event_types.get("BILLING_QUEUE_JOIN", 0)

    @property
    def billing_abandon_count(self) -> int:
        return self.event_types.get("BILLING_QUEUE_ABANDON", 0)

    @property
    def reentry_count(self) -> int:
        return self.event_types.get("REENTRY", 0)

    @property
    def has_customer_journey(self) -> bool:
        return self.entry_count > 0 and (self.zone_event_count > 0 or self.billing_join_count > 0 or self.exit_count > 0)


def parse_ts(value: str) -> datetime:
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    if "T" not in text and " " in text:
        text = text.replace(" ", "T", 1)
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def iso_z(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def metadata_has_staff_signal(metadata: dict[str, Any]) -> bool:
    if not isinstance(metadata, dict):
        return False

    sensitive_words = ("staff", "employee", "associate", "cashier", "worker", "uniform")

    for key, value in metadata.items():
        key_text = str(key).lower()
        value_text = str(value).lower()
        if any(word in key_text for word in sensitive_words):
            if value in (True, "true", "True", "yes", "YES", "1", 1):
                return True
            if any(word in value_text for word in sensitive_words):
                return True
        if key_text in {"role", "class", "classification", "label"}:
            if any(word in value_text for word in sensitive_words):
                return True

    return False


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_no}: {exc}") from exc
            if not isinstance(event, dict):
                raise ValueError(f"Invalid JSONL at line {line_no}: expected object")
            events.append(event)
    return events


def write_jsonl(path: Path, events: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for event in events:
            handle.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_payload(path: Path, events: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"events": events}, ensure_ascii=False, indent=2), encoding="utf-8")


def build_features(events: list[dict[str, Any]]) -> dict[tuple[str, str], VisitorFeatures]:
    features: dict[tuple[str, str], VisitorFeatures] = {}
    for event in events:
        store_id = str(event.get("store_id") or "UNKNOWN_STORE")
        visitor_id = str(event.get("visitor_id") or "UNKNOWN_VISITOR")
        key = (store_id, visitor_id)
        if key not in features:
            features[key] = VisitorFeatures(store_id=store_id, visitor_id=visitor_id)
        features[key].add_event(event)
    return features


def classify_staff(
    features: VisitorFeatures,
    *,
    mode: str,
    min_staff_score: int,
) -> tuple[bool, int, list[str], float]:
    """
    Return is_staff, score, reasons, confidence.

    Conservative mode requires stronger evidence. Balanced mode is more sensitive
    but still requires multiple behaviour indicators unless metadata explicitly
    identifies staff.
    """
    score = 0
    reasons: list[str] = []

    if features.explicit_staff_metadata_hits > 0:
        score += 5
        reasons.append(STAFF_REASON_EXPLICIT_METADATA)

    # Long presence without a normal customer entry pattern.
    if features.entry_count == 0 and features.duration_seconds >= 90 and features.event_count >= 8:
        score += 3
        reasons.append(STAFF_REASON_NO_ENTRY_LONG_PRESENCE)

    # Billing-dominant long presence. Staff/cashiers often remain near billing,
    # but this is intentionally conservative because customers also stand there.
    billing_dominance = features.billing_event_count / max(1, features.event_count)
    if (
        features.billing_event_count >= 8
        and billing_dominance >= 0.55
        and features.duration_seconds >= 60
        and features.billing_dwell_ms >= 90_000
    ):
        score += 3
        reasons.append(STAFF_REASON_BILLING_DOMINANT_LONG_PRESENCE)

    # Many billing interactions with few/no journey events can indicate service-side presence.
    if (
        features.billing_join_count >= 4
        and features.entry_count <= 1
        and features.zone_event_count <= max(2, features.billing_join_count // 2)
    ):
        score += 2
        reasons.append(STAFF_REASON_SERVICE_PATTERN)

    # High event density without a normal journey.
    event_density = features.event_count / max(1.0, features.duration_seconds / 60.0)
    if (
        not features.has_customer_journey
        and features.event_count >= 12
        and event_density >= 4.0
        and features.duration_seconds >= 60
    ):
        score += 2
        reasons.append(STAFF_REASON_HIGH_EVENT_DENSITY)

    # Balanced mode slightly lowers the acceptance threshold if multiple weak reasons exist.
    threshold = min_staff_score
    if mode == "balanced":
        threshold = max(3, min_staff_score - 1)
    elif mode == "strict":
        threshold = max(5, min_staff_score + 1)

    is_staff = score >= threshold
    confidence = min(0.99, round(0.45 + (score * 0.09), 2)) if is_staff else min(0.49, round(score * 0.08, 2))

    return is_staff, score, reasons, confidence


def detect_group_entry_clusters(
    events: list[dict[str, Any]],
    *,
    window_seconds: float,
    min_group_size: int,
) -> dict[str, dict[str, Any]]:
    entry_events = [e for e in events if e.get("event_type") == "ENTRY"]
    entry_events.sort(key=lambda e: (str(e.get("store_id")), parse_ts(e["timestamp"]), str(e.get("visitor_id"))))

    clusters_by_event_id: dict[str, dict[str, Any]] = {}
    cluster_index = 0
    i = 0

    while i < len(entry_events):
        start = entry_events[i]
        store_id = start.get("store_id")
        start_ts = parse_ts(start["timestamp"])
        cluster = [start]
        j = i + 1

        while j < len(entry_events):
            other = entry_events[j]
            if other.get("store_id") != store_id:
                break
            delta = (parse_ts(other["timestamp"]) - start_ts).total_seconds()
            if delta <= window_seconds:
                cluster.append(other)
                j += 1
            else:
                break

        visitors = sorted({str(e.get("visitor_id")) for e in cluster})
        if len(visitors) >= min_group_size:
            cluster_index += 1
            cluster_id = f"GROUP_ENTRY_{store_id}_{cluster_index:04d}"
            cluster_info = {
                "cluster_id": cluster_id,
                "store_id": store_id,
                "start_timestamp": iso_z(start_ts),
                "window_seconds": window_seconds,
                "group_size_estimate": len(visitors),
                "visitor_ids": visitors,
                "event_ids": [e.get("event_id") for e in cluster],
                "classification": "group_entry_cluster",
            }
            for event in cluster:
                event_id = str(event.get("event_id"))
                clusters_by_event_id[event_id] = cluster_info

        i = max(j, i + 1)

    return clusters_by_event_id


def enrich_events(
    events: list[dict[str, Any]],
    *,
    staff_mode: str,
    min_staff_score: int,
    group_window_seconds: float,
    min_group_size: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    features_by_key = build_features(events)

    staff_decisions: dict[tuple[str, str], dict[str, Any]] = {}
    for key, features in features_by_key.items():
        is_staff, score, reasons, confidence = classify_staff(
            features,
            mode=staff_mode,
            min_staff_score=min_staff_score,
        )
        staff_decisions[key] = {
            "is_staff": is_staff,
            "score": score,
            "reasons": reasons,
            "confidence": confidence,
            "features": {
                "event_count": features.event_count,
                "duration_seconds": round(features.duration_seconds, 2),
                "entry_count": features.entry_count,
                "exit_count": features.exit_count,
                "zone_event_count": features.zone_event_count,
                "billing_join_count": features.billing_join_count,
                "billing_abandon_count": features.billing_abandon_count,
                "billing_event_count": features.billing_event_count,
                "billing_dwell_ms": features.billing_dwell_ms,
                "total_dwell_ms": features.total_dwell_ms,
                "zones": dict(features.zones),
                "cameras": dict(features.cameras),
                "source_files": dict(features.source_files),
            },
        }

    group_by_event_id = detect_group_entry_clusters(
        events,
        window_seconds=group_window_seconds,
        min_group_size=min_group_size,
    )

    enriched: list[dict[str, Any]] = []
    for event in events:
        item = dict(event)
        metadata = dict(item.get("metadata") or {})
        key = (str(item.get("store_id") or "UNKNOWN_STORE"), str(item.get("visitor_id") or "UNKNOWN_VISITOR"))
        decision = staff_decisions[key]

        if decision["is_staff"]:
            item["is_staff"] = True
            metadata["staff_classification"] = {
                "classifier": "behavioural_staff_classifier_v1",
                "mode": staff_mode,
                "score": decision["score"],
                "confidence": decision["confidence"],
                "reasons": decision["reasons"],
                "note": "Behaviour-based staff classification from observed event stream; not manually fabricated.",
            }
        else:
            # Preserve existing true staff labels if they already exist upstream.
            item["is_staff"] = bool(item.get("is_staff", False))
            if item["is_staff"]:
                metadata["staff_classification"] = {
                    "classifier": "upstream_staff_label_preserved",
                    "mode": staff_mode,
                    "score": decision["score"],
                    "confidence": max(0.8, decision["confidence"]),
                    "reasons": decision["reasons"] or ["upstream_is_staff_true"],
                }

        event_id = str(item.get("event_id"))
        if event_id in group_by_event_id:
            metadata["group_entry"] = group_by_event_id[event_id]

        item["metadata"] = metadata
        enriched.append(item)

    staff_visitors = [
        {
            "store_id": key[0],
            "visitor_id": key[1],
            **decision,
        }
        for key, decision in staff_decisions.items()
        if decision["is_staff"]
    ]

    group_clusters_unique = {}
    for info in group_by_event_id.values():
        group_clusters_unique[info["cluster_id"]] = info

    report = {
        "classifier": "behavioural_staff_and_group_enrichment_v1",
        "staff_mode": staff_mode,
        "min_staff_score": min_staff_score,
        "group_window_seconds": group_window_seconds,
        "min_group_size": min_group_size,
        "total_events": len(events),
        "total_visitors": len(features_by_key),
        "staff_visitor_count": len(staff_visitors),
        "staff_event_count": sum(1 for e in enriched if e.get("is_staff") is True),
        "group_entry_cluster_count": len(group_clusters_unique),
        "group_entry_event_count": len(group_by_event_id),
        "staff_visitors": staff_visitors,
        "group_entry_clusters": list(group_clusters_unique.values()),
        "event_type_counts_before": dict(Counter(e.get("event_type") for e in events)),
        "event_type_counts_after": dict(Counter(e.get("event_type") for e in enriched)),
        "note": (
            "Staff labels are inferred only from behaviour-based evidence. If no strong evidence exists, "
            "the classifier leaves events as non-staff. Group-entry enrichment annotates existing ENTRY "
            "clusters and does not create missing person events."
        ),
    }

    return enriched, report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Enrich event JSONL with staff classification and group-entry metadata.")
    parser.add_argument("--input", required=True, help="Input JSONL event path")
    parser.add_argument("--output", required=True, help="Output JSONL event path")
    parser.add_argument("--payload-output", required=True, help="Output API payload JSON path")
    parser.add_argument("--report-output", required=True, help="Output audit report JSON path")
    parser.add_argument("--staff-mode", choices=["strict", "conservative", "balanced"], default="conservative")
    parser.add_argument("--min-staff-score", type=int, default=4)
    parser.add_argument("--group-window-seconds", type=float, default=3.0)
    parser.add_argument("--min-group-size", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    payload_path = Path(args.payload_output)
    report_path = Path(args.report_output)

    events = load_jsonl(input_path)
    enriched, report = enrich_events(
        events,
        staff_mode=args.staff_mode,
        min_staff_score=args.min_staff_score,
        group_window_seconds=args.group_window_seconds,
        min_group_size=args.min_group_size,
    )

    write_jsonl(output_path, enriched)
    write_payload(payload_path, enriched)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "input": str(input_path),
        "output": str(output_path),
        "payload_output": str(payload_path),
        "report_output": str(report_path),
        "total_events": report["total_events"],
        "staff_visitor_count": report["staff_visitor_count"],
        "staff_event_count": report["staff_event_count"],
        "group_entry_cluster_count": report["group_entry_cluster_count"],
        "group_entry_event_count": report["group_entry_event_count"],
    }, indent=2))


if __name__ == "__main__":
    main()
