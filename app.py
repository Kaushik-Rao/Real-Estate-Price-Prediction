"""Entrypoint for Vercel and for `uvicorn app:app`.

Vercel's FastAPI runtime looks for a top-level ``app`` object in a file at
the project root; this module simply re-exports it.
"""

from realestate.api import app

__all__ = ["app"]
