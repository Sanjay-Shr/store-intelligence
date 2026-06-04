"""
Terminal dashboard for the Store Intelligence Hackathon solution.

Hackathon bonus alignment:
    - Provides a live/simulated-live dashboard connected to the actual API.
    - Shows store metrics, funnel, heatmap, anomalies, and health.
    - Does not fake values; all data comes from API endpoints.
    - Useful when a full web UI is not necessary for submission.

Default endpoints consumed:
    - GET /health
    - GET /stores/{store_id}/metrics
    - GET /stores/{store_id}/funnel
    - GET /stores/{store_id}/heatmap
    - GET /stores/{store_id}/anomalies

Usage:
    python -m dashboard.terminal_dashboard
    python -m dashboard.terminal_dashboard --store-id STORE_BLR_002
    python -m dashboard.terminal_dashboard --api-base-url http://localhost:8000 --refresh-seconds 5
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import requests
from rich.align import Align
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.layout import Layout

from app.config import settings


console = Console()


@dataclass(slots=True)
class ApiResult:
    """Result wrapper for API calls."""

    ok: bool
    endpoint: str
    status_code: int | None = None
    data: dict[str, Any] | None = None
    error: str | None = None
    latency_ms: float | None = None


@dataclass(slots=True)
class DashboardSnapshot:
    """All API data needed to render one dashboard frame."""

    store_id: str
    api_base_url: str
    generated_at: str
    health: ApiResult
    metrics: ApiResult
    funnel: ApiResult
    heatmap: ApiResult
    anomalies: ApiResult
    errors: list[str] = field(default_factory=list)


class StoreDashboardClient:
    """Small resilient HTTP client for the terminal dashboard."""

    def __init__(self, *, api_base_url: str, timeout_seconds: float = 5.0) -> None:
        self.api_base_url = api_base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.session = requests.Session()

    def get_json(self, endpoint: str) -> ApiResult:
        url = f"{self.api_base_url}{endpoint}"
        started = time.perf_counter()
        try:
            response = self.session.get(url, timeout=self.timeout_seconds)
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            try:
                payload = response.json()
            except ValueError:
                payload = {"raw_text": response.text[:1000]}

            if response.ok:
                return ApiResult(
                    ok=True,
                    endpoint=endpoint,
                    status_code=response.status_code,
                    data=payload,
                    latency_ms=latency_ms,
                )
            return ApiResult(
                ok=False,
                endpoint=endpoint,
                status_code=response.status_code,
                data=payload if isinstance(payload, dict) else None,
                error=f"HTTP {response.status_code}: {response.text[:300]}",
                latency_ms=latency_ms,
            )
        except requests.RequestException as exc:
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            return ApiResult(
                ok=False,
                endpoint=endpoint,
                error=str(exc),
                latency_ms=latency_ms,
            )

    def snapshot(self, store_id: str) -> DashboardSnapshot:
        health = self.get_json("/health")
        metrics = self.get_json(f"/stores/{store_id}/metrics")
        funnel = self.get_json(f"/stores/{store_id}/funnel")
        heatmap = self.get_json(f"/stores/{store_id}/heatmap")
        anomalies = self.get_json(f"/stores/{store_id}/anomalies")

        errors = [
            f"{result.endpoint}: {result.error}"
            for result in (health, metrics, funnel, heatmap, anomalies)
            if not result.ok and result.error
        ]

        return DashboardSnapshot(
            store_id=store_id,
            api_base_url=self.api_base_url,
            generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            health=health,
            metrics=metrics,
            funnel=funnel,
            heatmap=heatmap,
            anomalies=anomalies,
            errors=errors,
        )


def _status_style(status_value: str | None) -> str:
    status = (status_value or "unknown").lower()
    if status in {"ok", "healthy"}:
        return "green"
    if status in {"degraded", "stale_feed", "no_events", "warn", "warning"}:
        return "yellow"
    if status in {"unavailable", "critical", "error", "failed"}:
        return "red"
    return "white"


def render_header(snapshot: DashboardSnapshot) -> Panel:
    text = Text()
    text.append("Store Intelligence Live Dashboard\n", style="bold cyan")
    text.append(f"Store: {snapshot.store_id} | API: {snapshot.api_base_url} | Generated: {snapshot.generated_at}", style="white")
    return Panel(Align.center(text), border_style="cyan")


def render_metrics(snapshot: DashboardSnapshot) -> Panel:
    table = Table(show_header=True, header_style="bold magenta", expand=True)
    table.add_column("Metric")
    table.add_column("Value", justify="right")

    data = snapshot.metrics.data or {}
    if not snapshot.metrics.ok:
        table.add_row("Status", f"ERROR: {snapshot.metrics.error or 'metrics unavailable'}")
    else:
        table.add_row("Unique Visitors", str(data.get("unique_visitors", 0)))
        table.add_row("Converted Visitors", str(data.get("converted_visitors", 0)))
        table.add_row("Conversion Rate", f"{float(data.get('conversion_rate', 0.0)):.2%}")
        table.add_row("Queue Depth", str(data.get("queue_depth", 0)))
        table.add_row("Abandonment Rate", f"{float(data.get('abandonment_rate', 0.0)):.2%}")
        table.add_row("Total Events", str(data.get("total_events", 0)))
        table.add_row("Staff Events Excluded", str(data.get("staff_events_excluded", 0)))
        table.add_row("Last Event", str(data.get("last_event_timestamp") or "None"))

    latency = f"{snapshot.metrics.latency_ms} ms" if snapshot.metrics.latency_ms is not None else "n/a"
    return Panel(table, title=f"Metrics ({latency})", border_style="magenta")


def render_funnel(snapshot: DashboardSnapshot) -> Panel:
    table = Table(show_header=True, header_style="bold blue", expand=True)
    table.add_column("Stage")
    table.add_column("Count", justify="right")
    table.add_column("Drop-off", justify="right")
    table.add_column("Drop-off %", justify="right")

    data = snapshot.funnel.data or {}
    if not snapshot.funnel.ok:
        table.add_row("ERROR", snapshot.funnel.error or "funnel unavailable", "", "")
    else:
        for stage in data.get("stages", []):
            table.add_row(
                str(stage.get("stage")),
                str(stage.get("count", 0)),
                str(stage.get("drop_off_from_previous", 0)),
                f"{float(stage.get('drop_off_percent_from_previous', 0.0)):.2f}%",
            )
        table.add_section()
        table.add_row("Sessions", str(data.get("session_count", 0)), "", "")
        table.add_row("Re-entry Events", str(data.get("reentry_count", 0)), "", "")

    latency = f"{snapshot.funnel.latency_ms} ms" if snapshot.funnel.latency_ms is not None else "n/a"
    return Panel(table, title=f"Funnel ({latency})", border_style="blue")


def render_heatmap(snapshot: DashboardSnapshot) -> Panel:
    table = Table(show_header=True, header_style="bold green", expand=True)
    table.add_column("Zone")
    table.add_column("Visits", justify="right")
    table.add_column("Avg Dwell ms", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Confidence")

    data = snapshot.heatmap.data or {}
    if not snapshot.heatmap.ok:
        table.add_row("ERROR", snapshot.heatmap.error or "heatmap unavailable", "", "", "")
    else:
        zones = data.get("zones", [])[:8]
        if not zones:
            table.add_row("No zones", "0", "0", "0", "LOW" if data.get("low_confidence") else "HIGH")
        for zone in zones:
            confidence = str(zone.get("confidence", "LOW"))
            style = "yellow" if confidence == "LOW" else "green"
            table.add_row(
                str(zone.get("zone_id")),
                str(zone.get("visit_count", 0)),
                f"{float(zone.get('avg_dwell_ms', 0.0)):.2f}",
                f"{float(zone.get('normalized_score', 0.0)):.2f}",
                f"[{style}]{confidence}[/{style}]",
            )

    latency = f"{snapshot.heatmap.latency_ms} ms" if snapshot.heatmap.latency_ms is not None else "n/a"
    return Panel(table, title=f"Heatmap ({latency})", border_style="green")


def render_anomalies(snapshot: DashboardSnapshot) -> Panel:
    table = Table(show_header=True, header_style="bold red", expand=True)
    table.add_column("Type")
    table.add_column("Severity")
    table.add_column("Message")
    table.add_column("Events", justify="right")

    data = snapshot.anomalies.data or {}
    if not snapshot.anomalies.ok:
        table.add_row("ERROR", "ERROR", snapshot.anomalies.error or "anomalies unavailable", "")
    else:
        anomalies = data.get("anomalies", [])
        if not anomalies:
            table.add_row("None", "INFO", "No active anomalies returned by API.", "0")
        for anomaly in anomalies[:8]:
            severity = str(anomaly.get("severity", "INFO"))
            style = _status_style(severity)
            event_count = len(anomaly.get("triggering_event_ids", []) or [])
            table.add_row(
                str(anomaly.get("type")),
                f"[{style}]{severity}[/{style}]",
                str(anomaly.get("message", ""))[:100],
                str(event_count),
            )

    latency = f"{snapshot.anomalies.latency_ms} ms" if snapshot.anomalies.latency_ms is not None else "n/a"
    return Panel(table, title=f"Anomalies ({latency})", border_style="red")


def render_health(snapshot: DashboardSnapshot) -> Panel:
    table = Table(show_header=True, header_style="bold cyan", expand=True)
    table.add_column("Component")
    table.add_column("Status")
    table.add_column("Details")

    data = snapshot.health.data or {}
    if not snapshot.health.ok:
        table.add_row("API", "ERROR", snapshot.health.error or "health unavailable")
    else:
        overall = str(data.get("status", "unknown"))
        table.add_row("Service", f"[{_status_style(overall)}]{overall}[/{_status_style(overall)}]", data.get("app_version", ""))
        db = data.get("database", {}) or {}
        db_status = str(db.get("status", "unknown"))
        table.add_row("Database", f"[{_status_style(db_status)}]{db_status}[/{_status_style(db_status)}]", str(db.get("message", "")))
        for store in data.get("stores", []):
            status_value = str(store.get("status", "unknown"))
            detail = store.get("warning") or f"last_event={store.get('last_event_timestamp')}"
            table.add_row(
                str(store.get("store_id")),
                f"[{_status_style(status_value)}]{status_value}[/{_status_style(status_value)}]",
                str(detail),
            )

    latency = f"{snapshot.health.latency_ms} ms" if snapshot.health.latency_ms is not None else "n/a"
    return Panel(table, title=f"Health ({latency})", border_style="cyan")


def render_errors(snapshot: DashboardSnapshot) -> Panel:
    if not snapshot.errors:
        return Panel("No API errors in latest refresh.", title="Errors", border_style="green")
    text = "\n".join(f"- {error}" for error in snapshot.errors[:10])
    return Panel(text, title="Errors", border_style="red")


def build_layout(snapshot: DashboardSnapshot) -> Layout:
    layout = Layout(name="root")
    layout.split_column(
        Layout(render_header(snapshot), size=4),
        Layout(name="main"),
        Layout(render_errors(snapshot), size=6),
    )
    layout["main"].split_row(Layout(name="left"), Layout(name="right"))
    layout["left"].split_column(Layout(render_metrics(snapshot)), Layout(render_funnel(snapshot)))
    layout["right"].split_column(Layout(render_heatmap(snapshot)), Layout(render_anomalies(snapshot)), Layout(render_health(snapshot)))
    return layout


def run_dashboard(*, api_base_url: str, store_id: str, refresh_seconds: float, once: bool = False) -> int:
    client = StoreDashboardClient(api_base_url=api_base_url)

    if once:
        snapshot = client.snapshot(store_id)
        console.print(build_layout(snapshot))
        return 0 if not snapshot.errors else 1

    with Live(console=console, refresh_per_second=4, screen=True) as live:
        while True:
            snapshot = client.snapshot(store_id)
            live.update(build_layout(snapshot))
            time.sleep(max(1.0, refresh_seconds))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Store Intelligence terminal dashboard")
    parser.add_argument("--api-base-url", default=settings.api_base_url, help="API base URL, default from settings")
    parser.add_argument("--store-id", default=settings.default_store_id, help="Store ID to display")
    parser.add_argument("--refresh-seconds", type=float, default=5.0, help="Refresh interval in seconds")
    parser.add_argument("--once", action="store_true", help="Render once and exit")
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    try:
        return run_dashboard(
            api_base_url=args.api_base_url,
            store_id=args.store_id,
            refresh_seconds=args.refresh_seconds,
            once=args.once,
        )
    except KeyboardInterrupt:
        console.print("\nDashboard stopped.", style="yellow")
        return 0
    except Exception as exc:
        console.print(f"Dashboard failed: {exc}", style="bold red")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
