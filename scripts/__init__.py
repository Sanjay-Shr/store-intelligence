"""
Store Intelligence scripts package.

AI PROMPT USED:
Generate an enterprise-grade scripts/__init__.py for a retail Store Intelligence
hackathon solution. The initializer must expose lightweight script package metadata,
avoid running smoke tests or making API calls during import, and remain safe for
pytest, packaging, Docker, and CLI module execution.
"""

from __future__ import annotations

__scripts_name__ = "Store Intelligence Utility Scripts"
__version__ = "1.0.0"
__description__ = "CLI utilities and smoke-test helpers for Store Intelligence."

__all__ = [
    "__scripts_name__",
    "__version__",
    "__description__",
]
