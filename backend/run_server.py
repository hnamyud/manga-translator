from __future__ import annotations

import os

import uvicorn

if __name__ == "__main__":
    port = int(os.getenv("MANGA_BACKEND_PORT", "8000"))
    uvicorn.run("backend.main:app", host="127.0.0.1", port=port, log_level="info")
