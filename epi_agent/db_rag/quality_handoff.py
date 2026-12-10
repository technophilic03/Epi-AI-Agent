"""Bind dataset review to an exact quality report in the authorized store."""
from __future__ import annotations

from typing import Any

from epi_agent.db_rag.quality import DatasetQualityReport
from epi_agent.protocol import ToolContext, ToolExecutionError


def resolve_quality_report(
    context: ToolContext, dataset: Any, *,
    report_id: str | None = None, report_version: int | None = None,
) -> Any:
    from epi_agent.db_rag.tools import _require_artifact

    if report_id is not None:
        try:
            report = _require_artifact(
                context, artifact_id=report_id, version=report_version,
                kind="dataset_quality_report",
            )
        except ToolExecutionError as error:
            # A stale or incompatible existing reference is not a copying typo.
            if error.code != "ARTIFACT_NOT_FOUND":
                raise
        else:
            if report.status != "active":
                raise ToolExecutionError("QUALITY_REPORT_INVALID", "The quality report is not active.", recoverable=True)
            return report

    provenance = dict(dataset.content.get("provenance") or {})
    matches = []
    for report in context.artifact_store.list_artifacts(kind="dataset_quality_report"):
        if report.status != "active" or (report_version is not None and report.version != report_version):
            continue
        try:
            content = DatasetQualityReport.model_validate(report.content)
        except ValueError:
            continue
        if (
            content.dataset_id == dataset.id
            and content.dataset_version == dataset.version
            and content.plan_id == provenance.get("plan_id")
            and content.plan_version == provenance.get("plan_version")
            and content.extraction_code_id == provenance.get("extraction_code_id")
            and content.extraction_code_version == provenance.get("extraction_code_version")
            and content.sql_id == provenance.get("sql_id")
            and content.sql_version == provenance.get("sql_version")
            and report.provenance.get("study_id") == provenance.get("study_id")
        ):
            matches.append(report)
    if len(matches) != 1:
        ambiguous = len(matches) > 1
        raise ToolExecutionError(
            "QUALITY_REPORT_AMBIGUOUS" if ambiguous else "QUALITY_REPORT_REQUIRED",
            "Multiple matching quality reports require an explicit report reference."
            if ambiguous else "Inspect the exact pending dataset before requesting review.",
            recoverable=True,
            details={
                "dataset_id": dataset.id, "dataset_version": dataset.version,
                "matching_reports": [{"id": report.id, "version": report.version} for report in matches],
            },
        )
    return matches[0]
