
"""
Cross-camera visitor reconciliation for Store Intelligence events.

AI PROMPT USED:
Create enterprise-grade cross-camera visitor/session linking for a retail CCTV event
pipeline. The logic must reduce double counting across entry, zone, and billing cameras
without fabricating people or collapsing real group entries. It must use entry events as
visitor anchors, never rewrite visitors that already have their own ENTRY/REENTRY anchor,
link only orphan camera-local journey visitors to plausible entry anchors, preserve
original IDs in metadata, and generate an audit report.

Why this exists:
    A person can appear in multiple cameras. Unique visitor count must not inflate just
    because the same physical visitor appears later in a zone or billing camera. This
    script performs auditable heuristic reconciliation when the event stream has separate
    camera-local visitor IDs.

Important:
    This is not biometric/person-reidentification. It is a deterministic, explainable
    session reconciliation layer. It only rewrites visitor_id/session_id when there is a
    plausible entry anchor inside the configured handoff window AND the original visitor
    does not already have its own ENTRY/REENTRY anchor. Every rewrite is stored in
    metadata.cross_camera_link.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ENTRY_TYPES = {"ENTRY", "REENTRY"}
JOURNEY_TYPES = {"ZONE_ENTER", "ZONE_EXIT", "ZONE_DWELL", "BILLING_QUEUE_JOIN", "BILLING_QUEUE_ABANDON", "EXIT"}
ZONE_BILLING_TYPES = {"ZONE_ENTER", "ZONE_EXIT", "ZONE_DWELL", "BILLING_QUEUE_JOIN", "BILLING_QUEUE_ABANDON"}


@dataclass
class AnchorSession:
    store_id: str
    anchor_visitor_id: str
    anchor_event_id: str
    first_seen: datetime
    last_seen: datetime
    cameras: set[str] = field(default_factory=set)
    event_types: Counter[str] = field(default_factory=Counter)
    linked_original_visitor_ids: set[str] = field(default_factory=set)

    def update(self, event: dict[str, Any]) -> None:
        ts = parse_ts(event["timestamp"])
        self.last_seen = max(self.last_seen, ts)
        camera_id = event.get("camera_id")
        if camera_id:
            self.cameras.add(str(camera_id))
        self.event_types[str(event.get("event_type"))] += 1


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


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            event = json.loads(line)
            if not isinstance(event, dict):
                raise ValueError(f"Line {line_no} is not a JSON object")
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


def is_non_entry_journey_camera(event: dict[str, Any]) -> bool:
    text = " ".join(str(event.get(k) or "") for k in ("camera_id", "zone_id"))
    metadata = event.get("metadata") or {}
    text += " " + " ".join(str(metadata.get(k) or "") for k in ("source_file", "camera_role", "camera_type"))
    text = text.lower()
    return any(token in text for token in ("zone", "floor", "billing", "bill", "checkout", "counter", "grocery", "skincare", "main_floor"))


def collect_entry_anchor_visitors(events: list[dict[str, Any]]) -> set[tuple[str, str]]:
    return {
        (str(e.get("store_id") or "UNKNOWN_STORE"), str(e.get("visitor_id") or "UNKNOWN_VISITOR"))
        for e in events
        if str(e.get("event_type") or "") in ENTRY_TYPES
    }


def score_anchor(
    *,
    event: dict[str, Any],
    event_ts: datetime,
    anchor: AnchorSession,
    max_handoff_seconds: int,
) -> tuple[float, list[str]]:
    reasons: list[str] = []
    delta = (event_ts - anchor.last_seen).total_seconds()

    if delta < 0:
        return -999.0, ["event_before_anchor"]
    if delta > max_handoff_seconds:
        return -999.0, ["outside_handoff_window"]

    score = 1.0
    score += max(0.0, 1.0 - (delta / max(1, max_handoff_seconds))) * 2.0
    reasons.append(f"within_handoff_window:{round(delta, 2)}s")

    event_type = str(event.get("event_type"))
    if event_type in ZONE_BILLING_TYPES:
        score += 1.0
        reasons.append("journey_event_after_entry")

    if is_non_entry_journey_camera(event):
        score += 0.75
        reasons.append("non_entry_camera_journey_signal")

    if anchor.event_types.get("ENTRY", 0) > 0:
        score += 0.75
        reasons.append("has_entry_anchor")

    camera_id = str(event.get("camera_id") or "")
    if camera_id and camera_id not in anchor.cameras:
        score += 0.25
        reasons.append("camera_handoff")

    return score, reasons


def reconcile_events(
    events: list[dict[str, Any]], *, max_handoff_seconds: int, min_link_score: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    entry_anchor_visitors = collect_entry_anchor_visitors(events)

    indexed = list(enumerate(events))
    indexed.sort(key=lambda pair: (str(pair[1].get("store_id")), parse_ts(pair[1]["timestamp"]), str(pair[1].get("event_id"))))

    anchors_by_store: dict[str, list[AnchorSession]] = defaultdict(list)
    visitor_to_anchor: dict[tuple[str, str], AnchorSession] = {}
    rewritten_by_index: dict[int, dict[str, Any]] = {}
    links: list[dict[str, Any]] = []
    skipped_because_has_own_entry_anchor = 0

    # First pass: create anchors for every visitor that has ENTRY/REENTRY anywhere in the file.
    for original_index, event in indexed:
        event_type = str(event.get("event_type") or "")
        if event_type not in ENTRY_TYPES:
            continue
        store_id = str(event.get("store_id") or "UNKNOWN_STORE")
        visitor_id = str(event.get("visitor_id") or "UNKNOWN_VISITOR")
        event_id = str(event.get("event_id") or f"index:{original_index}")
        event_ts = parse_ts(event["timestamp"])
        key = (store_id, visitor_id)
        if key not in visitor_to_anchor:
            visitor_to_anchor[key] = AnchorSession(
                store_id=store_id,
                anchor_visitor_id=visitor_id,
                anchor_event_id=event_id,
                first_seen=event_ts,
                last_seen=event_ts,
            )
            anchors_by_store[store_id].append(visitor_to_anchor[key])
        visitor_to_anchor[key].update(event)

    # Second pass: process all events and only link orphan journey IDs.
    for original_index, event in indexed:
        item = dict(event)
        metadata = dict(item.get("metadata") or {})
        store_id = str(item.get("store_id") or "UNKNOWN_STORE")
        visitor_id = str(item.get("visitor_id") or "UNKNOWN_VISITOR")
        event_id = str(item.get("event_id") or f"index:{original_index}")
        event_type = str(item.get("event_type") or "")
        event_ts = parse_ts(item["timestamp"])
        key = (store_id, visitor_id)

        if key in visitor_to_anchor:
            # Critical safety: if visitor has its own ENTRY/REENTRY anchor, never merge it into another visitor.
            if event_type in JOURNEY_TYPES and event_type not in ENTRY_TYPES:
                skipped_because_has_own_entry_anchor += 1
            visitor_to_anchor[key].update(item)
            rewritten_by_index[original_index] = item
            continue

        if event_type in JOURNEY_TYPES and is_non_entry_journey_camera(item):
            candidates = []
            for anchor in anchors_by_store.get(store_id, []):
                score, reasons = score_anchor(event=item, event_ts=event_ts, anchor=anchor, max_handoff_seconds=max_handoff_seconds)
                if score >= min_link_score:
                    candidates.append((score, anchor, reasons))

            if candidates:
                candidates.sort(key=lambda row: (row[0], row[1].last_seen), reverse=True)
                score, anchor, reasons = candidates[0]
                original_visitor_id = visitor_id

                item["visitor_id"] = anchor.anchor_visitor_id
                metadata["cross_camera_link"] = {
                    "linker": "cross_camera_session_linker_v2_safe_anchor_only",
                    "original_visitor_id": original_visitor_id,
                    "linked_visitor_id": anchor.anchor_visitor_id,
                    "anchor_event_id": anchor.anchor_event_id,
                    "anchor_first_seen": iso_z(anchor.first_seen),
                    "anchor_last_seen_before_link": iso_z(anchor.last_seen),
                    "event_timestamp": iso_z(event_ts),
                    "score": round(score, 3),
                    "reasons": reasons,
                    "safety_rule": "Only orphan journey visitors without their own ENTRY/REENTRY anchor are linkable.",
                    "note": "Heuristic cross-camera session reconciliation; not biometric re-identification.",
                }
                old_session_id = metadata.get("session_id")
                if old_session_id:
                    metadata["original_session_id"] = old_session_id
                metadata["session_id"] = f"{store_id}:SESSION:{anchor.anchor_visitor_id}"
                item["metadata"] = metadata

                anchor.linked_original_visitor_ids.add(original_visitor_id)
                anchor.update(item)
                links.append(metadata["cross_camera_link"] | {"event_id": event_id, "event_type": event_type, "store_id": store_id})
                rewritten_by_index[original_index] = item
                continue

        item["metadata"] = metadata
        rewritten_by_index[original_index] = item

    reconciled = [rewritten_by_index[i] for i in range(len(events))]

    stores = sorted({str(e.get("store_id")) for e in events})
    before_unique = {s: len({str(e.get("visitor_id")) for e in events if str(e.get("store_id")) == s}) for s in stores}
    after_unique = {s: len({str(e.get("visitor_id")) for e in reconciled if str(e.get("store_id")) == s}) for s in stores}
    before_entry = {s: len({str(e.get("visitor_id")) for e in events if str(e.get("store_id")) == s and str(e.get("event_type")) in ENTRY_TYPES}) for s in stores}
    after_entry = {s: len({str(e.get("visitor_id")) for e in reconciled if str(e.get("store_id")) == s and str(e.get("event_type")) in ENTRY_TYPES}) for s in stores}

    report = {
        "linker": "cross_camera_session_linker_v2_safe_anchor_only",
        "max_handoff_seconds": max_handoff_seconds,
        "min_link_score": min_link_score,
        "total_events": len(events),
        "events_rewritten": len(links),
        "skipped_because_original_visitor_has_own_entry_anchor": skipped_because_has_own_entry_anchor,
        "before_unique_visitors_by_store": before_unique,
        "after_unique_visitors_by_store": after_unique,
        "before_entry_anchor_visitors_by_store": before_entry,
        "after_entry_anchor_visitors_by_store": after_entry,
        "links_sample": links[:100],
        "links_total": links,
        "event_type_counts": dict(Counter(str(e.get("event_type")) for e in reconciled)),
        "safety_note": (
            "v2 never rewrites any visitor_id that has its own ENTRY/REENTRY anchor anywhere in the event file. "
            "This prevents accidental collapse of true group entries or simultaneous entrants. Only orphan journey IDs are linkable."
        ),
        "note": (
            "This reconciliation links orphan non-entry journey events to plausible entry-anchor visitors. "
            "It reduces camera-local visitor duplication without creating events or inventing people. "
            "It is not biometric/person re-identification."
        ),
    }
    return reconciled, report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Safe cross-camera visitor/session reconciliation for Store Intelligence JSONL events.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--payload-output", required=True)
    parser.add_argument("--report-output", required=True)
    parser.add_argument("--max-handoff-seconds", type=int, default=300)
    parser.add_argument("--min-link-score", type=float, default=3.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    events = load_jsonl(Path(args.input))
    reconciled, report = reconcile_events(events, max_handoff_seconds=args.max_handoff_seconds, min_link_score=args.min_link_score)
    write_jsonl(Path(args.output), reconciled)
    write_payload(Path(args.payload_output), reconciled)
    Path(args.report_output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "input": args.input,
        "output": args.output,
        "payload_output": args.payload_output,
        "report_output": args.report_output,
        "total_events": report["total_events"],
        "events_rewritten": report["events_rewritten"],
        "skipped_because_original_visitor_has_own_entry_anchor": report["skipped_because_original_visitor_has_own_entry_anchor"],
        "before_unique_visitors_by_store": report["before_unique_visitors_by_store"],
        "after_unique_visitors_by_store": report["after_unique_visitors_by_store"],
        "before_entry_anchor_visitors_by_store": report["before_entry_anchor_visitors_by_store"],
        "after_entry_anchor_visitors_by_store": report["after_entry_anchor_visitors_by_store"],
    }, indent=2))


if __name__ == "__main__":
    main()
