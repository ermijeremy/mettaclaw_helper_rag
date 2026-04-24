"""
Entry-point for `python -m rag` — starts the FastAPI server via uvicorn.
"""
import uvicorn
from rag.core.config import API_HOST, API_PORT

if __name__ == "__main__":
    uvicorn.run("rag.api.api:app", host=API_HOST, port=API_PORT, reload=False)
