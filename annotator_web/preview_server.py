#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Launch the full annotator web app with the real FastAPI backend."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the annotator web app locally.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind. Default: 127.0.0.1")
    parser.add_argument("--port", type=int, default=8123, help="Port to bind. Default: 8123")
    parser.add_argument("--reload", action="store_true", help="Enable auto reload for development.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("Missing dependency: uvicorn. Install it before starting the annotator web app.") from exc

    try:
        __import__("fastapi")
        __import__("PIL")
    except ImportError as exc:  # pragma: no cover
        package_hint = {
            "fastapi": "fastapi",
            "PIL": "pillow",
        }.get(exc.name or "", exc.name or "required package")
        raise SystemExit(
            "Missing dependency: "
            f"{package_hint}. Install annotator_web/requirements.txt before starting the annotator web app."
        ) from exc

    print(f"Starting annotator web app on http://{args.host}:{args.port}")
    uvicorn.run(
        "annotator_web.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        app_dir=str(project_root),
    )


if __name__ == "__main__":
    main()
