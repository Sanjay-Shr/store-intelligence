"""
Store Intelligence detection pipeline package.

AI PROMPT USED:
Generate an enterprise-grade pipeline/__init__.py for a retail Store Intelligence
hackathon solution. The initializer must expose lightweight package metadata and
selected stable public symbols without triggering expensive OpenCV imports, video
processing, database initialization, or filesystem side effects.
"""

from __future__ import annotations

__pipeline_name__ = "Store Intelligence Detection Pipeline"
__version__ = "1.0.0"
__description__ = "CCTV/layout/POS-aware event generation pipeline for Store Intelligence."

__all__ = [
    "__pipeline_name__",
    "__version__",
    "__description__",
]
