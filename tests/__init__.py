"""
Store Intelligence test package.

AI PROMPT USED:
Generate an enterprise-grade tests/__init__.py for a retail Store Intelligence
hackathon solution. The initializer must keep pytest discovery safe, expose only
lightweight metadata, avoid importing the application or creating database engines,
and avoid any filesystem/network side effects during test collection.
"""

from __future__ import annotations

__tests_name__ = "Store Intelligence Test Suite"
__version__ = "1.0.0"
__description__ = "Pytest suite covering API, services, security, and detection pipeline behavior."

__all__ = [
    "__tests_name__",
    "__version__",
    "__description__",
]
