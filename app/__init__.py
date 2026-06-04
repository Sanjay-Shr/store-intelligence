"""
Store Intelligence API package.

AI PROMPT USED:
Generate an enterprise-grade app/__init__.py for a FastAPI + SQLite + OpenCV
retail store intelligence hackathon solution. The package initializer must expose
clear package metadata, avoid side effects, keep imports lightweight, and provide
version constants used by tooling/tests without initializing the database or API.
"""

from __future__ import annotations

__app_name__ = "Store Intelligence API"
__version__ = "1.0.0"
__description__ = "Retail CCTV event intelligence API and detection pipeline."

__all__ = [
    "__app_name__",
    "__version__",
    "__description__",
]
