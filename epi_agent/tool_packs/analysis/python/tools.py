from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Literal, Mapping, Protocol

import pandas as pd
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
)

from epi_agent.analysis_artifacts import (
    AnalysisRun,
    ArtifactIdentity,
    analysis_revision,
    save_analysis_figure,
    save_analysis_run,
)
from epi_agent.datasets import resolve_dataset
from epi_agent.protocol import (
    ToolContext,
    ToolExecutionError,
    ToolResult,
    ToolSpec,
)
from epi_agent.registry import ToolRegistry
from epi_agent.runtimes.python import (
    PythonExecutionRequest,
    PythonExecutionResult,
    PythonRuntimeFailure,
)


Identifier = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=512),
]
Description = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=8_000),
]
SourceCode = Annotated[
    str,
    StringConstraints(min_length=1, max_length=100_000),
]
_MAX_CUSTOM_MESSAGE_CHARS = 12_000
_DATASET_METADATA_FIELDS = (
    "dataset_id",
    "dataset_kind",
    "dataset_version",
    "dataset_source",
    "dataset_source_reason",
)


class PythonRuntime(Protocol):
    def execute(
        self,
        request: PythonExecutionRequest,
        datasets: Mapping[str, pd.DataFrame],
    ) -> PythonExecutionResult: ...


class CustomPythonArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    dataset_id: Identifier | None = None
    dataset_kind: Identifier | None = None
    dataset_version: int | None = Field(default=None, ge=1)
    analysis_goal: Description
    code: SourceCode = Field(
        description=(
            "Python analysis code. When dataset metadata is supplied, the "
            "exact selected input is available as the already-loaded "
            "pandas.DataFrame `dataset`; analyze it directly. Standalone code "
            "may create data in memory but must not load attachment files or "
            "discover paths. "
            "Import every library you use explicitly. Do not use files, "
            "network, host environment, or subprocesses."
        )
    )
    code_summary: Description
    code_assumptions: Description
    dataset_source: Literal["current_upload", "prior_artifact"] | None = None
    dataset_source_reason: Description | None = None

def _runtime_failure(error: PythonRuntimeFailure) -> ToolExecutionError:
    details = {
        **dict(error.details or {}),
        "category": error.category,
        "execution_started": error.execution_started,
    }
    return ToolExecutionError(
        error.code,
        str(error),
        recoverable=error.recoverable,
        details=details,
    )


def _retain_failed_analysis(error: PythonRuntimeFailure, arguments: dict, context: ToolContext, stored: Any) -> None:
    if not error.execution_started:
        return
    input_ref = ArtifactIdentity(id=stored.id, kind=stored.kind, version=stored.version) if stored else None
    failed_run = AnalysisRun(
        method="custom_python", dataset=input_ref,
        specification={key: arguments[key] for key in ("analysis_goal", "code", "code_summary", "code_assumptions")},
        output_text=str((error.details or {}).get("partial_output_text", ""))[:100_000],
        runtime={"execution_mode": "guarded_local", "security_boundary": "none", "status": "failed"},
        diagnostics={"execution_status": "failed", "error_code": error.code},
    )
    reference = save_analysis_run(context.artifact_store, failed_run, thread_id=context.thread_id, status="rejected")
    error.details = {**(error.details or {}), "failed_analysis_run": {
        "id": reference.id, "kind": reference.kind, "version": reference.version,
    }}


def _result_message(run: AnalysisRun) -> str:
    payload = {
        "method": run.method,
        "analysis_run_status": "pending_review",
        "output_chars": len(run.output_text),
        "figure_count": len(run.figures),
        "warning_count": len(run.warnings),
    }
    return json.dumps(
        payload,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )[:_MAX_CUSTOM_MESSAGE_CHARS]


class RunCustomPythonTool:
    spec = ToolSpec(
        name="analysis-run_custom_python",
        description=(
            "Run bounded custom Python with an optional selected dataset. When "
            "supplied, that exact dataset is exposed to generated code as the "
            "already-loaded pandas.DataFrame `dataset`. With no dataset, code "
            "may perform in-memory calculations, demonstrations, simulations, "
            "or dependency probes. Dataset-based computation requires all five "
            "dataset metadata fields together. Omit them only for standalone "
            "computation that does not depend on stored records. For an "
            "incomplete reference, repair the missing arguments; do not remove "
            "the input or change Python code to bypass the error. "
            "Execution does not pause for code "
            "review; its exact result is staged for human review before "
            "publication. "
            "Generated code must import every library it uses explicitly. "
            "Package installation is unavailable during generated-code execution. "
            "After a missing import, retry only once and only with a "
            "scientifically equivalent installed alternative; otherwise report "
            "that no result was produced."
        ),
        args_model=CustomPythonArguments,
        read_only=False,
        interrupting=False,
    )

    def __init__(
        self,
        runtime: PythonRuntime,
        *,
        runtime_root: str | Path | None,
    ) -> None:
        self._runtime = runtime
        self._runtime_root = runtime_root

    def invoke(
        self,
        arguments: dict[str, Any],
        context: ToolContext,
    ) -> ToolResult:
        missing_fields = [
            field for field in _DATASET_METADATA_FIELDS if arguments[field] is None
        ]
        if 0 < len(missing_fields) < len(_DATASET_METADATA_FIELDS):
            raise ToolExecutionError(
                "DATASET_METADATA_INCOMPLETE",
                (
                    "Dataset-based execution requires a complete input reference. "
                    "Missing arguments: " + ", ".join(missing_fields) + "."
                ),
                recoverable=True,
                details={
                    "required_together": list(_DATASET_METADATA_FIELDS),
                    "missing_fields": missing_fields,
                    "repair_fields": missing_fields,
                    "dataset_input_required": True,
                    "execution_started": False,
                    "instruction": (
                        "Fill the missing dataset arguments using the exact "
                        "selected artifact reference from the authoritative "
                        "inventory; inspect or select the input if needed. "
                        "Keep the Python code unchanged while repairing these "
                        "arguments. Do not invent reference values or remove "
                        "the dataset fields to switch to standalone execution."
                    ),
                },
            )
        stored = None
        datasets: dict[str, pd.DataFrame] = {}
        if arguments["dataset_id"] is not None:
            stored, dataframe = resolve_dataset(
                arguments,
                context,
                runtime_root=context.thread_storage or self._runtime_root,
            )
            source_attachment_ids = {
                str(attachment_id)
                for attachment_id in list(
                    dict(stored.content.get("provenance") or {}).get(
                        "source_attachment_ids"
                    )
                    or []
                )
                if str(attachment_id)
            }
            if arguments["dataset_source"] == "current_upload" and (
                not source_attachment_ids
                or source_attachment_ids.isdisjoint(context.current_attachment_ids)
            ):
                raise ToolExecutionError(
                    "DATASET_SOURCE_MISMATCH",
                    (
                        "The selected dataset was not derived from the "
                        "current uploaded table."
                    ),
                    recoverable=True,
                )
            datasets[stored.id] = dataframe
        request = PythonExecutionRequest(
            code=arguments["code"],
            selected_dataset_id=stored.id if stored is not None else None,
        )
        try:
            execution = self._runtime.execute(request, datasets)
        except PythonRuntimeFailure as error:
            _retain_failed_analysis(error, arguments, context, stored)
            raise _runtime_failure(error) from error

        if not execution.output_text.strip() and not execution.figure_png:
            error = PythonRuntimeFailure(
                "PYTHON_EMPTY_OUTPUT",
                (
                    "Custom Python must print reviewable output or create "
                    "a Matplotlib figure."
                ),
                category="invalid_output", recoverable=True, execution_started=True,
            )
            _retain_failed_analysis(error, arguments, context, stored)
            raise _runtime_failure(error)
        figure_references = ()
        if execution.figure_png:
            figure_references = (
                save_analysis_figure(
                    context.artifact_store,
                    execution.figure_png,
                    thread_id=context.thread_id,
                ),
            )
        specification = {
            "analysis_goal": arguments["analysis_goal"],
            "code": arguments["code"],
            "code_summary": arguments["code_summary"],
            "code_assumptions": arguments["code_assumptions"],
        }
        if stored is not None:
            specification.update(
                {
                    "dataset_source": arguments["dataset_source"],
                    "dataset_source_reason": arguments[
                        "dataset_source_reason"
                    ],
                }
            )
        run = AnalysisRun(
            method="custom_python",
            dataset=(
                ArtifactIdentity(
                    id=stored.id,
                    kind=stored.kind,
                    version=stored.version,
                )
                if stored is not None
                else None
            ),
            specification=specification,
            output_text=execution.output_text,
            runtime=execution.runtime.model_dump(mode="json"),
            estimates=[],
            diagnostics={},
            warnings=execution.warnings,
            figures=[
                ArtifactIdentity(
                    id=reference.id,
                    kind=reference.kind,
                    version=reference.version,
                )
                for reference in figure_references
            ],
        )
        prior_analysis_run, reviewer_feedback = analysis_revision(context)
        run_reference = save_analysis_run(
            context.artifact_store,
            run,
            thread_id=context.thread_id,
            status="pending_review",
            prior_analysis_run=prior_analysis_run,
            reviewer_feedback=reviewer_feedback,
        )
        return ToolResult(
            message=_result_message(run),
            artifacts=(*figure_references, run_reference),
        )


def build_custom_python_tool_registry(
    runtime: PythonRuntime,
    *,
    runtime_root: str | Path | None,
) -> ToolRegistry:
    return ToolRegistry(
        [
            RunCustomPythonTool(
                runtime,
                runtime_root=runtime_root,
            )
        ]
    )


__all__ = [
    "CustomPythonArguments",
    "RunCustomPythonTool",
    "build_custom_python_tool_registry",
]
