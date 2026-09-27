# MangaTranslator frontend

The local web UI is served at `http://localhost:3000` and talks to the
FastAPI backend at `http://127.0.0.1:8000`. Start both from the project root
with `./run-dev.ps1` (PowerShell). See the root `README.md` for setup.
The first screen is the Project Library; choose a saved project or open a manga
folder before using the pipeline tabs.

For a static frontend build, run `npm run build` and `npm run start` here while
the backend runs separately. The installed `serve` package serves `out/` on
localhost; no desktop executable is needed.
