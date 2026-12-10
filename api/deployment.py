from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


DEFAULT_CORS_ALLOW_ORIGIN_REGEX = r"^http://(127\.0\.0\.1|localhost):\d+$"
_RELEASE_ID_PATTERN = re.compile(r"^[0-9a-f]{40}$")
_DEFAULT_RELEASE_MANIFEST = Path(__file__).resolve().parents[1] / "release.json"


def release_id_from_manifest(path: Path) -> str:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "development"
    if not isinstance(payload, dict):
        return "development"
    release_id = payload.get("commit_sha")
    if not isinstance(release_id, str) or not _RELEASE_ID_PATTERN.fullmatch(
        release_id
    ):
        return "development"
    return release_id


@dataclass(frozen=True)
class DeploymentState:
    maintenance_file: Path | None
    release_id: str

    @classmethod
    def from_environ(
        cls,
        environ: Mapping[str, str],
        *,
        release_manifest_path: Path | None = None,
    ) -> "DeploymentState":
        configured = str(environ.get("REPORT_AGENT_MAINTENANCE_FILE", "")).strip()
        release_id = str(environ.get("REPORT_AGENT_RELEASE_ID", "")).strip()
        if not release_id:
            release_id = release_id_from_manifest(
                release_manifest_path or _DEFAULT_RELEASE_MANIFEST
            )
        return cls(
            maintenance_file=Path(configured) if configured else None,
            release_id=release_id,
        )

    def maintenance_enabled(self) -> bool:
        return self.maintenance_file is not None and self.maintenance_file.is_file()


def native_static_dir(project_root: str | Path) -> Path:
    return Path(project_root).resolve() / "frontend" / "dist"


def native_runtime_root(project_root: str | Path) -> Path:
    return Path(project_root).resolve() / "runtime"


def native_study_root(project_root: str | Path) -> Path:
    return Path(project_root).resolve() / "study_data"


def native_checkpoint_db_path(project_root: str | Path) -> Path:
    return native_runtime_root(project_root) / "agent_memory_fastapi.db"


def runtime_root() -> Path:
    configured = os.getenv("REPORT_AGENT_RUNTIME_ROOT", "").strip()
    if configured:
        return Path(configured)
    return Path(tempfile.gettempdir()) / "report-agent"


def study_root() -> Path:
    configured = os.getenv("REPORT_AGENT_STUDY_ROOT", "").strip()
    if configured:
        return Path(configured)
    return Path(tempfile.gettempdir()) / "report-agent-study-data"


def checkpoint_db_path(root: str | Path) -> Path:
    configured = os.getenv("REPORT_AGENT_CHECKPOINT_DB_PATH", "").strip()
    if configured:
        return Path(configured)
    return Path(root) / "agent_memory_fastapi.db"


def static_dir() -> Path | None:
    configured = os.getenv("REPORT_AGENT_STATIC_DIR", "").strip()
    if not configured:
        return None
    return Path(configured)


def cors_allow_origin_regex() -> str:
    return (
        os.getenv(
            "REPORT_AGENT_CORS_ALLOW_ORIGIN_REGEX",
            DEFAULT_CORS_ALLOW_ORIGIN_REGEX,
        ).strip()
        or DEFAULT_CORS_ALLOW_ORIGIN_REGEX
    )
