from __future__ import annotations

import json
import logging
from typing import Any

from epi_agent.nhanes_mcp.provider import BlackSwanSource, source_for
from epi_agent.runtime import ContextPromptError
from epi_agent.studies import StudyBundle, StudyDataSource, StudyRegistry


_MAX_ERROR_CHARS = 300
_DEFAULT_MAX_CONTEXT_CHARS = 262_144
_LOGGER = logging.getLogger(__name__)


class StudyRoutingContextError(ContextPromptError):
    """Installed study evidence cannot be represented safely."""


def _unavailable(error: str) -> dict[str, Any]:
    return {
        "overview_available": False,
        "error": str(error).strip()[:_MAX_ERROR_CHARS],
    }


def _overview_evidence(study: StudyBundle) -> dict[str, Any]:
    provider = study.study_overview
    render_context = getattr(provider, "render_context", None)
    if not callable(render_context):
        return _unavailable(
            "This installed study does not provide overview.md routing evidence.",
        )
    try:
        overview = str(render_context() or "").strip()
    except Exception:
        _LOGGER.warning(
            "Unable to render installed study overview for routing",
            extra={"study_id": study.study_id},
            exc_info=True,
        )
        return _unavailable("overview_unreadable")
    if not overview:
        return _unavailable("The installed study overview is empty.")
    return {
        "overview_available": True,
        "overview": overview,
    }


def _source_provider_kind(source: StudyDataSource) -> str | None:
    if isinstance(source, BlackSwanSource):
        return "nhanes_mcp"
    # SQL execution resolves its approved source by the path attribute.
    if getattr(source, "path", None) is not None:
        return "sql"
    return None


def _entry(study: StudyBundle) -> dict[str, Any]:
    sources = {
        source_id: _source_provider_kind(source)
        for source_id, source in study.data_sources.items()
    }
    # Catalog search dispatch checks for an MCP binding before the SQL catalog.
    discovery_provider_kind = None
    if source_for(study) is not None:
        discovery_provider_kind = "nhanes_mcp"
    elif callable(getattr(study.catalog, "search_many", None)):
        discovery_provider_kind = "sql"
    return {
        "study_id": study.study_id,
        "label": study.label,
        "primary_source_id": study.source_id if study.source_id in sources else None,
        "discovery_provider_kind": discovery_provider_kind,
        "sources": sources,
        **_overview_evidence(study),
    }


def render_installed_study_context(
    studies: StudyRegistry,
    *,
    max_chars: int = _DEFAULT_MAX_CONTEXT_CHARS,
) -> str:
    payload = {
        "context_kind": "installed_study_routing_evidence",
        "study_count": len(studies.values),
        "studies": [
            _entry(study)
            for study in sorted(
                studies.values,
                key=lambda item: item.study_id,
            )
        ],
    }
    rendered = json.dumps(
        payload,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )
    if len(rendered) > max_chars:
        raise StudyRoutingContextError(
            "Complete installed-study routing context exceeds the configured "
            f"{max_chars}-character input ceiling; no overview was omitted."
        )
    return rendered


__all__ = [
    "StudyRoutingContextError",
    "render_installed_study_context",
]
