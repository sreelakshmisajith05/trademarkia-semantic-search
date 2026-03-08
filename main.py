"""
Entry point for the FastAPI service.
Run with: uvicorn main:app --reload --port 8000
"""
from api.main import app  # re-export so uvicorn finds it

__all__ = ["app"]
