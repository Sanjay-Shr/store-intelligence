"""
Store Intelligence dashboard package.

AI PROMPT USED:
Generate an enterprise-grade dashboard/__init__.py for a retail Store Intelligence
hackathon solution. The initializer must expose lightweight dashboard metadata,
avoid starting any live UI loop during import, avoid API calls during import, and
remain safe for tests, packaging, and Docker execution.
"""

from __future__ import annotations

__dashboard_name__ = "Store Intelligence Terminal Dashboard"
__version__ = "1.0.0"
__description__ = "Terminal dashboard for Store Intelligence API metrics, funnel, heatmap, anomalies, and health."

__all__ = [
    "__dashboard_name__",
    "__version__",
    "__description__",
]
