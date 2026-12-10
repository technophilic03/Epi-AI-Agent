"""Deliver cached frontend entry points across retained application releases."""
from __future__ import annotations

import os
from pathlib import Path
import re

from starlette.exceptions import HTTPException
from starlette.responses import Response
from starlette.staticfiles import StaticFiles
from starlette.types import Scope


_RELEASE_ID = re.compile(r"[0-9a-f]{40}")
_HASHED_ASSET = re.compile(r".+-[A-Za-z0-9_-]{8}(?:\.[A-Za-z0-9]+)+")


class FrontendAssets(StaticFiles):
    """Prefer current files, with confined fallback for versioned old assets."""

    def __init__(self, directory: Path, releases_dir: Path | None = None) -> None:
        super().__init__(directory=directory)
        self._retained: list[StaticFiles] = []
        if releases_dir is None or not releases_dir.is_dir():
            return
        for release in sorted(releases_dir.iterdir()):
            if not _RELEASE_ID.fullmatch(release.name) or release.is_symlink() or not release.is_dir():
                continue
            assets = release / "frontend" / "dist" / "assets"
            if (assets.is_dir() and assets.resolve().is_relative_to(release.resolve())
                    and assets.resolve() != directory.resolve()):
                self._retained.append(StaticFiles(directory=assets))

    def lookup_path(self, path: str) -> tuple[str, os.stat_result | None]:
        result = super().lookup_path(path)
        if result[1] is not None or not _HASHED_ASSET.fullmatch(Path(path).name):
            return result
        for retained in self._retained:
            result = retained.lookup_path(path)
            if result[1] is not None:
                return result
        return "", None

    async def get_response(self, path: str, scope: Scope) -> Response:
        try:
            response = await super().get_response(path, scope)
        except HTTPException as exc:
            exc.headers = {**(exc.headers or {}), "Cache-Control": "no-store"}
            raise
        response.headers["Cache-Control"] = (
            "public, max-age=31536000, immutable"
            if _HASHED_ASSET.fullmatch(Path(path).name)
            else "no-cache"
        )
        return response
