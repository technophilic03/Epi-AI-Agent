from __future__ import annotations

from datetime import datetime
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from epi_agent.analysis_artifacts import RuntimePackage


class PythonExecutionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    code: str = Field(min_length=1, max_length=100_000)
    selected_dataset_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=512,
    )


class PythonRuntimeManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    language: Literal["Python"] = "Python"
    version: str = Field(min_length=1)
    packages: list[RuntimePackage] = Field(default_factory=list)
    execution_mode: Literal["guarded_local", "docker_broker"] = "guarded_local"
    security_boundary: Literal["none", "docker"] = "none"


class PythonExecutionProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    owner_storage_key: str = Field(pattern=r"^[0-9a-f]{64}$")
    thread_id: str = Field(min_length=1, max_length=128)
    job_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    selected_dataset_id: str | None = Field(default=None, min_length=1, max_length=512)
    code_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    worker_image_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    base_image_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    queued_at: datetime
    started_at: datetime
    finished_at: datetime
    terminal_status: Literal["succeeded", "failed"] = "succeeded"


class PythonExecutionResult(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )

    output_text: str = ""
    warnings: list[str] = Field(default_factory=list)
    figure_png: bytes = b""
    runtime: PythonRuntimeManifest
    duration_seconds: float = Field(ge=0)


class PythonRuntimeFailure(RuntimeError):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        category: str,
        recoverable: bool,
        execution_started: bool = False,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.code = code
        self.category = category
        self.recoverable = recoverable
        self.execution_started = bool(execution_started)
        self.details = (
            json.loads(json.dumps(details, allow_nan=False))
            if details is not None
            else None
        )
        super().__init__(message)
