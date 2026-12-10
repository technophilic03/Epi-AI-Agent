from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import re
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationInfo, field_validator, model_validator

from utils.dataset_artifacts import execution_lineage_key, persistence_lineage_keys
from epi_agent.dataset_reuse import dataset_storage_content
from epi_agent.protocol import ArtifactRef, ToolContext, ToolExecutionError
from epi_agent.tool_tracking import observe_artifact_read
from graph.conversation_events import store_thread_artifact


ArtifactStatus = Literal[
    "draft",
    "pending_review",
    "approved",
    "active",
    "superseded",
    "cancelled",
    "rejected",
]

FieldRole = Literal[
    "requested",
    "identifier",
    "grain",
    "filter_support",
    "linkage",
]


class StoredArtifact(BaseModel):
    id: str
    kind: str
    version: int
    status: ArtifactStatus
    content: dict[str, Any]
    provenance: dict[str, Any]


class PlanField(BaseModel):
    source: str
    table: str
    column: str
    output_column: str | None = Field(
        default=None,
        description=(
            "Unique extracted-dataset column name. Set an explicit "
            "provenance-preserving alias whenever source columns share a name."
        ),
    )
    purpose: str = ""
    roles: set[FieldRole] = Field(
        default_factory=set,
        description=(
            "Explicit semantic roles assigned by the EpiAgent from the query "
            "and schema evidence. A field can be requested, identifier, grain, "
            "filter_support, linkage, or a combination of those roles."
        ),
    )
    aggregation: Literal["avg", "min", "max", "sum", "count"] | None = Field(
        default=None,
        description=(
            "Reviewed SQL aggregate for a requested field. Required identity "
            "and grain fields cannot be aggregated."
        ),
    )

    @field_validator("output_column", mode="before")
    @classmethod
    def normalize_output_column(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip() or None
        return value


class DatasetPlanConcept(BaseModel):
    """A requested analysis concept and its runtime field assignments."""

    model_config = ConfigDict(extra="allow")

    concept_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    retrieval_probe: str | None = None
    fields: list[PlanField] = Field(
        description=(
            "Runtime fields that implement this requested scientific concept."
        ),
        json_schema_extra={"minItems": 1},
    )


class PlanFieldReference(BaseModel):
    source: str = Field(min_length=1)
    table: str = Field(min_length=1)
    column: str = Field(min_length=1)


class PlanFilterReference(TypedDict, total=False):
    __pydantic_config__ = ConfigDict(extra="allow")

    source: str
    table: str
    column: str


class PlanFilterValueConstraint(PlanFilterReference, total=False):
    operator: str
    value: Any
    values: list[Any]


class PlanFilter(TypedDict, total=False):
    __pydantic_config__ = ConfigDict(extra="allow")

    description: str
    predicate: str
    referenced_columns: list[PlanFilterReference]
    value_constraints: list[PlanFilterValueConstraint]


class PlanAggregate(BaseModel):
    field: PlanFieldReference
    function: Literal["avg", "min", "max", "sum", "count"]


class PlanReduction(BaseModel):
    """An optional SQL-generation hint for repeated records.

    Reduction hints provide typed context for SQL generation; their
    cross-field completeness is not a dataset-plan gate.
    """

    source: str = ""
    table: str = ""
    group_by: list[PlanFieldReference] = Field(default_factory=list)
    strategy: str | None = None
    order_by: PlanFieldReference | None = None
    tie_breakers: list[PlanFieldReference] = Field(default_factory=list)
    aggregates: list[PlanAggregate] = Field(default_factory=list)
    filters: list[dict[str, Any]] = Field(default_factory=list)


class PlanRelationshipKeyPair(BaseModel):
    left_column: str = Field(min_length=1)
    right_column: str = Field(min_length=1)


def _reject_unexpected_join_fields(paths: list[str]) -> None:
    raise ToolExecutionError(
        "NHANES_PLAN_UNSUPPORTED", "NHANES joins support only documented SEQN endpoints.",
        recoverable=True,
        details={
            "issues": [{"path": path, "repair": "Unsupported field in a documented SEQN endpoint."} for path in paths],
            "instruction": "Preserve the requested join conditions. Use dbrag-save_dataset_plan only if a supported "
                           "construct expresses them exactly. Otherwise clarify the semantics or explain the limitation.",
        },
    )


class PlanOperation(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str = Field(
        min_length=1,
        description='Operation type, such as select, filter, or join. Use the literal "join" for an executable join.',
    )
    description: str = Field(default="", description="Optional human-readable explanation of the operation.")
    join_type: str | None = Field(default=None, description="For joins, specify left or inner participant/row retention.")
    source: str | None = Field(default=None, description="Exact plan source ID for the operation and its join keys.")
    left_table: str | None = Field(default=None, description="Joined table on the left. Pooled NHANES uses a logical table name.")
    right_table: str | None = Field(default=None, description="Table to join on the right. Pooled NHANES uses a logical table name.")
    key_pairs: list[PlanRelationshipKeyPair] = Field(
        default_factory=list, description="Exact left_column/right_column pairs. NHANES uses one SEQN-to-SEQN pair."
    )
    field_refs: list[PlanFieldReference] = Field(
        default_factory=list, description="Supporting field references. Optional NHANES join references identify SEQN on either endpoint."
    )
    relationship_artifact_id: str | None = None
    relationship_artifact_version: int | None = Field(default=None, ge=1)

    # Retain paths, never values, until the enclosing plan identifies the provider.
    # Private attributes do not change the historical SQL artifact representation.
    _unknown_join_fields: tuple[str, ...] = PrivateAttr(default=())

    @model_validator(mode="wrap")
    @classmethod
    def capture_join_fields(cls, value: Any, handler, info: ValidationInfo):
        op = handler(value)
        if isinstance(value, dict):
            paths = []
            for name, model in (("key_pairs", PlanRelationshipKeyPair), ("field_refs", PlanFieldReference)):
                for position, ref in enumerate(value.get(name) or []):
                    if isinstance(ref, dict):
                        paths.extend(f"{name}[{position}].{key}" for key in ref if key not in model.model_fields)
            op._unknown_join_fields = tuple(paths)
        if info.field_name is None and (op.source or "").startswith("blackswan-") and op._unknown_join_fields:
            _reject_unexpected_join_fields(list(op._unknown_join_fields))
        return op

    @field_validator("join_type", mode="before")
    @classmethod
    def normalize_join_type(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        normalized = " ".join(value.strip().casefold().split())
        return {
            "inner join": "inner",
            "left join": "left",
            "left outer": "left",
            "left outer join": "left",
        }.get(normalized, normalized or None)


class NhanesTableMapping(BaseModel):
    model_config = ConfigDict(extra="forbid")
    table: str = Field(pattern=r"^[A-Z][A-Z0-9_]{0,39}$")
    columns: dict[str, str]
    compatibility: str = Field(min_length=1, max_length=1200, description="Reviewed compatibility of definitions, units and coded values.")


class NhanesCycleMapping(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cycle: str
    tables: dict[str, NhanesTableMapping]


class NhanesPoolDerivation(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    kind: Literal["scaled_weight", "cycle_stratum"]
    input_column: str = Field(description="Reviewed original output retained in the dataset.")
    output_column: str
    factors: dict[str, float] = Field(default_factory=dict, description="Positive, explicit multiplier per release for a scaled weight.")


class DatasetPlan(BaseModel):
    cycle_mappings: list[NhanesCycleMapping] = Field(default_factory=list, exclude_if=lambda v: not v,
        description=(
            "Ordered releases of nhanes-multi-cycle. Each maps logical tables/fields to inspected physical inputs. "
            "CYCLE is generated from the approved release and always returned in pooled output. Exclude it from mappings."
        ))
    pool_derivations: list[NhanesPoolDerivation] = Field(default_factory=list, exclude_if=lambda v: not v)
    source_codebooks: dict[str, str] = Field(default_factory=dict, exclude_if=lambda value: not value,
        description="Server-generated immutable CDC codebook references for Black Swan plans. Omit when proposing a plan.")
    study_id: str = Field(min_length=1)
    goal: str
    row_definition: str = ""
    concepts: list[DatasetPlanConcept] = Field(
        description=(
            "Requested analysis variables grouped by scientific concept; "
            "outcomes, exposures, and covariates belong here."
        )
    )
    required_fields: list[PlanField] = Field(
        default_factory=list,
        description=(
            "Canonical output identifiers for the requested observational unit. "
            "For NHANES MCP use only the anchor SEQN. Omit generated CYCLE from pooled plan inputs."
        ),
    )
    operations: list[PlanOperation] = Field(
        default_factory=list,
        description=(
            "Structured runtime operations. Plans selecting multiple tables "
            "must provide a connected set of explicit, evidence-backed join "
            "operations and declare endpoint keys in key_pairs. In SQL study plans "
            "include both endpoint keys in plan fields. For NHANES include only the "
            "anchor SEQN in required_fields and keep join keys out of concept outputs."
        ),
    )
    filters: list[PlanFilter] = Field(
        default_factory=list,
        description=(
            "Reviewed row filters. Every filter requires a description and "
            "either a canonical predicate with referenced_columns or "
            "value_constraints. Each value constraint identifies table, column, "
            "operator, and exactly one of value or values."
        ),
    )
    reductions: list[PlanReduction] = Field(default_factory=list)
    unresolved: list[dict[str, str]] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_join_references(self, info: ValidationInfo):
        paths = [f"operations[{i}].{path}" for i, op in enumerate(self.operations) for path in op._unknown_join_fields]
        if not paths:
            return self
        from epi_agent.nhanes_mcp.provider import source_for_plan

        if isinstance(info.context, ToolContext):
            study = info.context.studies.get(self.study_id)
            nhanes = study and source_for_plan(study, self)
        else:
            # Direct construction/replay has the declared provider identities only.
            from epi_agent.db_rag.tools import _plan_reference_keys
            nhanes = (self.cycle_mappings or self.source_codebooks
                      or any(s.startswith("blackswan-") for s, _, _ in _plan_reference_keys(self))
                      or any((op.source or "").startswith("blackswan-") for op in self.operations))
        if nhanes:
            _reject_unexpected_join_fields(paths)
        return self

    @field_validator("study_id")
    @classmethod
    def normalize_study_id(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("study_id must not be blank")
        return normalized


def is_plan_review_revision_reference(stored: StoredArtifact) -> bool:
    """Identify the reference draft left by semantic plan-review feedback."""
    return (
        stored.provenance.get("producer") == "dbrag-request_dataset_plan_review"
        and stored.provenance.get("review_action") == "revise"
    )


def dataset_plan_from_artifact(stored: StoredArtifact) -> DatasetPlan:
    if stored.kind != "dataset_plan":
        raise ValueError("ARTIFACT_KIND_MISMATCH: artifact is not a dataset plan")
    content = deepcopy(dict(stored.content))
    content_study_id = str(content.get("study_id") or "").strip()
    provenance_study_id = str(
        stored.provenance.get("study_id") or ""
    ).strip()
    if not provenance_study_id:
        raise ValueError(
            "ARTIFACT_STUDY_PROVENANCE_MISSING: dataset plan provenance "
            "does not identify one study"
        )
    if content_study_id and content_study_id != provenance_study_id:
        raise ValueError(
            "STUDY_REFERENCE_MISMATCH: dataset plan content and provenance "
            "identify different studies"
        )
    if not content_study_id:
        content["study_id"] = provenance_study_id
    return DatasetPlan.model_validate(content)


def _valid_artifact_identity(artifact_id: Any, version: Any) -> bool:
    return isinstance(artifact_id, str) and bool(artifact_id.strip()) and type(version) is int and version >= 1


def _matches_reference(content: dict[str, Any], ref: ArtifactRef, *, allow_missing: bool = False) -> bool:
    expected = {"id": ref.id, "kind": ref.kind, "version": ref.version}
    return all((allow_missing and key not in content) or
               (type(content.get(key)) is type(value) and content[key] == value)
               for key, value in expected.items())


def _matches_file_reference(envelope: Any, ref: ArtifactRef, status: str, *, allow_missing: bool = False) -> bool:
    if not isinstance(envelope, dict) or not isinstance(envelope.get("content"), dict):
        return False
    header = {"artifact_id": ref.id, "kind": ref.kind, "status": status}
    if "version" in envelope:
        header["version"] = ref.version
    return (_matches_reference(envelope["content"], ref)
            and all((allow_missing and key not in envelope) or
                    (type(envelope.get(key)) is type(value) and envelope[key] == value)
                    for key, value in header.items()))


def _same_fields(first: dict[str, Any], second: dict[str, Any], keys: tuple[str, ...]) -> bool:
    return all((key in first) == (key in second) and type(first.get(key)) is type(second.get(key))
               and first.get(key) == second.get(key) for key in keys)


def matches_artifact_identity(record: Any, artifact_id: str, version: int) -> bool:
    return (isinstance(record, dict) and set(record) == {"id", "version"}
            and _valid_artifact_identity(artifact_id, version)
            and _same_fields(record, {"id": artifact_id, "version": version}, ("id", "version")))


def has_python_execution_reference(lineage: Any) -> bool:
    return isinstance(lineage, dict) and (
        lineage.get("extraction_code_id") is not None or lineage.get("extraction_code_version") is not None
    )


def _requires_nhanes_execution(dataset: StoredArtifact) -> bool:
    return any(
        isinstance(lineage, dict) and (
            lineage.get("source") == "nhanes_mcp" or bool(lineage.get("nhanes_mcp"))
            or has_python_execution_reference(lineage)
        )
        for lineage in (dataset.provenance, dataset.content.get("provenance"))
    )


def _require_python_subset_identity(dataset: StoredArtifact, ref: ArtifactRef) -> None:
    if (ref.kind != "subset" or not _valid_artifact_identity(ref.id, ref.version)
            or (dataset.id, dataset.kind, dataset.version) != (ref.id, ref.kind, ref.version)
            or not _matches_reference(dataset.content, ref)
            or (dataset.status == "pending_review" and dataset.content.get("status") != dataset.status)):
        raise ValueError("Replacement subset has inconsistent stored identity.")


def _nhanes_dataset_execution(dataset: StoredArtifact) -> Literal["extraction_code", "sql"]:
    """Classify one complete execution after comparing the stored lineage representations."""
    inner = dataset.content.get("provenance")
    outer = dataset.provenance
    if not isinstance(inner, dict):
        raise ValueError("NHANES dataset lacks stored execution provenance.")
    keys = ("study_id", "thread_id", "owner_key", "plan_id", "plan_version", "predecessor_dataset_id",
            "predecessor_dataset_version", "extraction_code_id", "extraction_code_version", "sql_id", "sql_version",
            "language", "code_sha256", "sql_candidate_artifact_id", "selection_artifact_id")
    if not _same_fields(inner, outer, keys):
        raise ValueError("Replacement subset has inconsistent stored scope or lineage.")
    if not _valid_artifact_identity(inner.get("plan_id"), inner.get("plan_version")):
        raise ValueError("Replacement subset lacks an exact plan reference.")
    has_python = has_python_execution_reference(inner)
    has_sql = inner.get("sql_id") is not None or inner.get("sql_version") is not None
    if has_python == has_sql:
        raise ValueError("Replacement subset must identify exactly one Python or SQL execution.")
    execution = "extraction_code" if has_python else "sql"
    if not _valid_artifact_identity(inner.get(execution + "_id"), inner.get(execution + "_version")):
        raise ValueError("Replacement subset has an incomplete execution reference.")
    if ((has_sql and ("code_sha256" in inner or inner.get("language", "sql") != "sql"))
            or (has_python and ("sql_candidate_artifact_id" in inner or inner.get("language", "python") != "python"))):
        raise ValueError("Replacement subset metadata conflicts with its execution language.")
    return execution


def nhanes_subset_execution(dataset: StoredArtifact, ref: ArtifactRef) -> Literal["extraction_code", "sql"]:
    _require_python_subset_identity(dataset, ref)
    return _nhanes_dataset_execution(dataset)


NHANES_REVIEW_EXECUTION_FIELDS = (
    "plan_id", "plan_version", "extraction_code_id", "extraction_code_version", "sql_id", "sql_version",
)


def python_review_evidence_matches(
    predecessor: StoredArtifact, feedback: StoredArtifact, *, dataset_id: str, dataset_version: int,
    plan_id: str, plan_version: int, study_id: str, thread_id: str,
) -> bool:
    """Check the same subset, scope and execution edge followed by Python approval."""
    try:
        nhanes_subset_execution(predecessor, ArtifactRef(id=dataset_id, kind="subset", version=dataset_version))
    except ValueError:
        return False
    scope = {"study_id": study_id, "thread_id": thread_id}
    expected = {**scope, "plan_id": plan_id, "plan_version": plan_version}
    text = feedback.content.get("feedback")
    return (
        isinstance(text, str) and bool(text.strip())
        and _same_fields(predecessor.provenance, expected, tuple(expected))
        and _same_fields(predecessor.provenance, feedback.content, NHANES_REVIEW_EXECUTION_FIELDS)
        and _same_fields(feedback.provenance, scope, tuple(scope))
        and _same_fields(feedback.content, {"dataset_id": dataset_id, "dataset_version": dataset_version},
                         ("dataset_id", "dataset_version"))
        and matches_artifact_identity(feedback.provenance.get("dataset"), dataset_id, dataset_version)
    )


class StateArtifactStore:
    """Versioned artifact adapter backed by the parent state's artifact envelope."""

    def __init__(self, artifacts: dict[str, Any] | None = None) -> None:
        self._artifacts = deepcopy(dict(artifacts or {}))

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "StateArtifactStore":
        return cls(dict(state.get("artifacts") or {}))

    def snapshot(self) -> dict[str, Any]:
        return deepcopy(self._artifacts)

    def tracking_manifest(self) -> dict[str, dict[str, Any]]:
        """Cheap identity/version/status inventory; never copies artifact contents."""
        records = [
            item.get("content", {})
            for item in self._artifacts.get("files", {}).values()
            if isinstance(item, dict)
        ] + list(self._artifacts.get("datasets", {}).values())
        return {
            str(item["id"]): {
                "id": str(item["id"]),
                "kind": str(item.get("kind") or "dataset"),
                "version": int(item.get("version") or 1),
                "status": str(item.get("status") or "active"),
            }
            for item in records
            if isinstance(item, dict) and item.get("id")
        }

    def _file_registration(self, artifact_id: str) -> dict[str, Any] | None:
        record = (self._artifacts.get("files") or {}).get(artifact_id)
        return record if isinstance(record, dict) and isinstance(record.get("content"), dict) else None

    def require(self, reference: ArtifactRef | str) -> StoredArtifact:
        artifact_id = reference.id if isinstance(reference, ArtifactRef) else reference
        record = self._file_registration(artifact_id)
        if record is not None:
            artifact = StoredArtifact.model_validate(record["content"])
        else:
            dataset = dict(self._artifacts.get("datasets") or {}).get(artifact_id)
            if not isinstance(dataset, dict):
                raise KeyError(f"Unknown artifact: {artifact_id}")
            artifact = StoredArtifact(
                id=artifact_id,
                kind=str(dataset.get("kind") or "dataset"),
                version=int(dataset.get("version") or 1),
                status=str(dataset.get("status") or "active"),
                content=deepcopy(dataset),
                provenance=dict(dataset.get("provenance") or {}),
            )

        if isinstance(reference, ArtifactRef) and (
            artifact.kind != reference.kind or artifact.version != reference.version
        ):
            raise KeyError(f"Artifact reference is no longer current: {artifact_id}")
        observe_artifact_read(artifact)
        return artifact

    def list_artifacts(self, *, kind: str | None = None) -> list[StoredArtifact]:
        artifact_ids = [
            *dict(self._artifacts.get("files") or {}).keys(),
            *dict(self._artifacts.get("datasets") or {}).keys(),
        ]
        artifacts = [self.require(artifact_id) for artifact_id in artifact_ids]
        if kind is None:
            return artifacts
        return [artifact for artifact in artifacts if artifact.kind == kind]

    def save_dataset_plan(
        self,
        plan: DatasetPlan,
        *,
        status: ArtifactStatus = "draft",
        prior_id: str | None = None,
        prior_version: int | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> ArtifactRef:
        plan = DatasetPlan.model_validate(plan.model_dump(mode="json"))
        if (prior_id is None) != (prior_version is None):
            raise ValueError("prior_id and prior_version must be provided together")

        version = 1
        supplied_provenance = dict(provenance or {})
        supplied_study_id = str(
            supplied_provenance.get("study_id") or plan.study_id
        ).strip()
        if supplied_study_id != plan.study_id:
            raise ValueError(
                "STUDY_REFERENCE_MISMATCH: dataset plan content and provenance "
                "identify different studies"
            )
        artifact_provenance = {
            "producer": "db_rag",
            **supplied_provenance,
            "study_id": plan.study_id,
        }
        if prior_id is not None and prior_version is not None:
            prior = self.require(
                ArtifactRef(id=prior_id, kind="dataset_plan", version=prior_version)
            )
            prior_plan = dataset_plan_from_artifact(prior)
            if prior_plan.study_id != plan.study_id:
                raise ValueError(
                    "STUDY_REFERENCE_MISMATCH: a dataset plan revision cannot "
                    "switch studies"
                )
            version = prior.version + 1
            artifact_provenance["supersedes"] = prior.id
            if prior.provenance.get("nhanes_revision_feedback"):
                artifact_provenance["nhanes_revision_feedback"] = deepcopy(prior.provenance["nhanes_revision_feedback"])
            self._replace_stored_artifact(prior.model_copy(update={"status": "superseded"}))

        stored = StoredArtifact(
            id="",
            kind="dataset_plan",
            version=version,
            status=status,
            content=plan.model_dump(mode="json"),
            provenance=artifact_provenance,
        )
        return self.save_artifact(
            kind=stored.kind,
            content=stored.content,
            status=stored.status,
            version=stored.version,
            provenance=stored.provenance,
            summary=f"Dataset plan version {stored.version}",
        )

    def save_artifact(
        self,
        *,
        kind: str,
        content: dict[str, Any],
        mime: str = "application/json",
        status: ArtifactStatus = "active",
        version: int = 1,
        provenance: dict[str, Any] | None = None,
        summary: str | None = None,
    ) -> ArtifactRef:
        if not kind.strip():
            raise ValueError("Artifact kind is required")
        if version < 1:
            raise ValueError("Artifact version must be positive")

        stored = StoredArtifact(
            id="",
            kind=kind,
            version=version,
            status=status,
            content=deepcopy(content),
            provenance=deepcopy(dict(provenance or {})),
        )
        updated = store_thread_artifact(
            {"artifacts": self._artifacts, "meta": {}},
            {
                "kind": stored.kind,
                "producer": str(stored.provenance.get("producer") or "db_rag"),
                "mime": mime,
                "summary": summary or f"{stored.kind} version {stored.version}",
                "status": stored.status,
                "content": stored.model_dump(mode="json"),
            },
        )
        self._artifacts = deepcopy(updated["artifacts"])
        artifact_id = next(reversed(self._artifacts["files"]))
        stored = stored.model_copy(update={"id": artifact_id})
        self._artifacts["files"][artifact_id]["content"] = stored.model_dump(mode="json")
        return ArtifactRef(id=artifact_id, kind=stored.kind, version=stored.version)

    def restore_nhanes_sql(self, envelope: dict[str, Any], *, plan: StoredArtifact, thread_id: str, sql: str) -> StoredArtifact:
        """Rehydrate the exact server-issued SQL reference after an interrupted checkpoint."""
        return self.restore_nhanes_execution(envelope, plan=plan, thread_id=thread_id, code=sql, kind="validated_sql")

    def restore_nhanes_execution(self, envelope, *, plan, thread_id, code, kind):
        """Restore only the exact private execution record for this approved plan."""
        entry = StoredArtifact.model_validate(envelope.get("content"))
        is_python = kind == "extraction_code"
        key = "code" if is_python else "sql"
        if not (
            kind in {"extraction_code", "validated_sql"} and entry.id and envelope.get("artifact_id") == entry.id
            and entry.kind == envelope.get("kind") == kind
            and entry.status == envelope.get("status") == "approved" and entry.version == 1
            and entry.provenance.get("thread_id") == thread_id and entry.provenance.get("study_id") == plan.provenance.get("study_id")
            and entry.content.get("origin") == "nhanes_mcp_reviewed_plan" and entry.content.get(key) == code
            and entry.content.get(key + "_sha256") == hashlib.sha256(code.encode()).hexdigest()
            and (not is_python or entry.content.get("language") == "python")
            and entry.content.get("plan_id") == plan.id and entry.content.get("plan_version") == plan.version
            and plan.status == "approved" and entry.content.get("nhanes_mcp", {}).get("codebooks") == plan.content.get("source_codebooks")
        ):
            raise ValueError("Stored NHANES transformation receipt does not match the approved plan")
        files = self._artifacts.setdefault("files", {})
        if entry.id in self._artifacts.get("datasets", {}) or (entry.id in files and files[entry.id] != envelope):
            raise ValueError("Stored transformation reference collides with existing thread state")
        files[entry.id] = deepcopy(envelope)
        return entry

    def save_dataset(self, artifact: dict[str, Any], *, make_active: bool = False) -> ArtifactRef:
        """Keep dataset records in the existing datasets collection."""

        record = deepcopy(dict(artifact))
        artifact_id = str(record.get("id") or "").strip()
        if not artifact_id:
            raise ValueError("Dataset artifacts require an id")
        datasets = dict(self._artifacts.get("datasets") or {})
        datasets[artifact_id] = record
        self._artifacts["datasets"] = datasets
        if make_active:
            self._artifacts["active_dataset_id"] = artifact_id
        return ArtifactRef(
            id=artifact_id,
            kind=str(record.get("kind") or "dataset"),
            version=int(record.get("version") or 1),
        )

    def save_replacement_dataset(
        self,
        artifact: dict[str, Any],
        *,
        predecessor_ref: ArtifactRef,
        plan_ref: ArtifactRef,
        feedback_ref: ArtifactRef,
        provenance: dict[str, Any] | None = None,
    ) -> ArtifactRef:
        plan = self.require(plan_ref)
        if plan.kind != "dataset_plan" or plan.status != "approved":
            raise ValueError("Replacement requires the exact approved dataset plan")
        plan_model = dataset_plan_from_artifact(plan)

        predecessor = self.require(predecessor_ref)
        if predecessor.status != "pending_review":
            raise ValueError(
                "Replacement predecessor must have status=pending_review"
            )
        predecessor_provenance = dict(
            predecessor.content.get("provenance") or {}
        )
        if (
            predecessor_provenance.get("plan_id") != plan.id
            or predecessor_provenance.get("plan_version") != plan.version
            or predecessor_provenance.get("study_id")
            != plan_model.study_id
        ):
            raise ValueError(
                "STUDY_REFERENCE_MISMATCH: replacement predecessor does not "
                "match the exact plan lineage"
            )

        feedback = self.require(feedback_ref)
        feedback_content = dict(feedback.content)
        if (
            feedback.kind != "dataset_review_feedback"
            or feedback.status != "active"
            or feedback_content.get("action") != "revise"
            or not str(feedback_content.get("feedback") or "").strip()
            or feedback_content.get("dataset_id") != predecessor.id
            or feedback_content.get("dataset_version") != predecessor.version
            or feedback_content.get("plan_id") != plan.id
            or feedback_content.get("plan_version") != plan.version
            or feedback_content.get("extraction_code_id") != predecessor_provenance.get("extraction_code_id")
            or feedback_content.get("extraction_code_version") != predecessor_provenance.get("extraction_code_version")
            or feedback_content.get("sql_id")
            != predecessor_provenance.get("sql_id")
            or feedback_content.get("sql_version")
            != predecessor_provenance.get("sql_version")
        ):
            raise ValueError(
                "Replacement requires an exact matching feedback audit event"
            )

        record = deepcopy(dict(artifact))
        replacement_id = str(record.get("id") or "").strip()
        replacement_provenance = dict(record.get("provenance") or {})
        if (
            not replacement_id
            or str(record.get("status") or "") != "pending_review"
            or replacement_provenance.get("plan_id") != plan.id
            or replacement_provenance.get("plan_version") != plan.version
            or replacement_provenance.get("study_id")
            != plan_model.study_id
        ):
            raise ValueError(
                "STUDY_REFERENCE_MISMATCH: replacement dataset must be "
                "pending review with exact plan lineage"
            )
        if replacement_id in dict(self._artifacts.get("datasets") or {}):
            raise ValueError(f"Replacement dataset already exists: {replacement_id}")

        transaction = StateArtifactStore(self._artifacts)
        replacement_ref = transaction.save_dataset(record, make_active=False)
        if not replacement_provenance.get("extraction_code_id"):
            transaction.transition_artifact_status(
                predecessor_ref,
                expected_status="pending_review",
                status="superseded",
                provenance={
                    **deepcopy(dict(provenance or {})),
                    "feedback_event_id": feedback.id,
                    "feedback_event_version": feedback.version,
                    "replacement_dataset_id": replacement_ref.id,
                    "replacement_dataset_version": replacement_ref.version,
                },
            )
        self._artifacts = transaction.snapshot()
        return replacement_ref

    def get_dataset_persistence_attempt(
        self,
        dataset_id: str,
    ) -> dict[str, Any] | None:
        attempt = dict(
            self._artifacts.get("dataset_persistence_attempts") or {}
        ).get(dataset_id)
        return deepcopy(attempt) if isinstance(attempt, dict) else None

    @staticmethod
    def _validate_persistence_attempt_payload(
        attempt: dict[str, Any],
    ) -> dict[str, Any]:
        record = deepcopy(dict(attempt))
        dataset_id = str(record.get("dataset_id") or "").strip()
        lineage = dict(record.get("lineage") or {})
        final_paths = dict(record.get("expected_final_paths") or {})
        staging_paths = dict(record.get("expected_staging_paths") or {})
        replacement = record.get("replacement")
        path_keys = {"path", "schema_path", "metadata_path"}
        allowed_keys = {
            "dataset_id",
            "state",
            "lineage",
            "expected_final_paths",
            "expected_staging_paths",
            "replacement",
        }
        replacement_keys = {
            "predecessor_id",
            "predecessor_kind",
            "predecessor_version",
            "feedback_id",
            "feedback_kind",
            "feedback_version",
        }
        if (
            not dataset_id
            or record.get("state") != "begun"
            or not set(record).issubset(allowed_keys)
            or set(lineage) != persistence_lineage_keys(lineage)
            or not str(lineage.get("study_id") or "").strip()
            or not re.fullmatch(
                r"[0-9a-f]{64}",
                str(lineage.get("plan_content_sha256") or ""),
            )
            or not re.fullmatch(
                r"[0-9a-f]{64}",
                str(lineage.get(execution_lineage_key(lineage) + "_content_sha256") or ""),
            )
            or not isinstance(lineage.get("expected_output_aliases"), list)
            or not all(
                isinstance(value, str) and value
                for value in lineage.get("expected_output_aliases") or []
            )
            or not isinstance(lineage.get("approved_selected_tables"), list)
            or not all(
                isinstance(value, str) and value
                for value in lineage.get("approved_selected_tables") or []
            )
            or not isinstance(lineage.get("approved_selected_columns"), list)
            or not all(
                isinstance(value, dict)
                for value in lineage.get("approved_selected_columns") or []
            )
            or set(final_paths) != path_keys
            or set(staging_paths) != path_keys
            or not all(
                isinstance(value, str) and value
                for value in [*final_paths.values(), *staging_paths.values()]
            )
        ):
            raise ValueError("Invalid dataset persistence attempt")
        if replacement is not None and (
            not isinstance(replacement, dict)
            or set(replacement) != replacement_keys
        ):
            raise ValueError("Invalid replacement persistence control")
        json.dumps(record, allow_nan=False)
        return record

    def begin_dataset_persistence_attempt(
        self,
        attempt: dict[str, Any],
    ) -> dict[str, Any]:
        record = self._validate_persistence_attempt_payload(attempt)
        dataset_id = record["dataset_id"]
        existing = self.get_dataset_persistence_attempt(dataset_id)
        if existing is not None:
            if existing != record:
                raise ValueError(
                    "Dataset persistence attempt identity collision"
                )
            return existing
        attempts = dict(
            self._artifacts.get("dataset_persistence_attempts") or {}
        )
        attempts[dataset_id] = record
        self._artifacts["dataset_persistence_attempts"] = attempts
        return deepcopy(record)

    @staticmethod
    def _validate_manifest(manifest: dict[str, Any]) -> None:
        if set(manifest) != {"path", "schema_path", "metadata_path"}:
            raise ValueError("Dataset persistence manifest is incomplete")
        for value in manifest.values():
            item = dict(value or {})
            if (
                set(item) != {"sha256", "size"}
                or not re.fullmatch(r"[0-9a-f]{64}", str(item.get("sha256") or ""))
                or not isinstance(item.get("size"), int)
                or item["size"] < 0
            ):
                raise ValueError("Dataset persistence manifest is invalid")

    def advance_dataset_persistence_attempt(
        self,
        dataset_id: str,
        *,
        lineage: dict[str, Any],
        expected_state: str,
        state: str,
        manifest: dict[str, Any] | None = None,
        dataset: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        attempt = self.get_dataset_persistence_attempt(dataset_id)
        if attempt is None:
            raise KeyError(f"Unknown dataset persistence attempt: {dataset_id}")
        if dict(attempt.get("lineage") or {}) != dict(lineage):
            raise ValueError("Dataset persistence attempt lineage collision")
        transitions = {
            ("begun", "staged"),
            ("staged", "promoted"),
        }
        if attempt.get("state") == state:
            if (
                manifest is not None
                and dict(attempt.get("manifest") or {}) != dict(manifest)
            ) or (
                dataset is not None
                and dict(attempt.get("dataset") or {}) != dict(dataset)
            ):
                raise ValueError("Dataset persistence attempt state collision")
            return attempt
        if (
            attempt.get("state") != expected_state
            or (expected_state, state) not in transitions
        ):
            raise ValueError(
                "Dataset persistence attempt has an invalid state transition"
            )
        updated = deepcopy(attempt)
        updated["state"] = state
        if state == "staged":
            if manifest is None or dataset is None:
                raise ValueError(
                    "Staged persistence requires manifest and dataset metadata"
                )
            allowed_dataset_keys = {
                "id",
                "kind",
                "path",
                "schema_path",
                "metadata_path",
                "row_count",
                "column_count",
                "columns",
                "created_at",
                "provenance",
                "version",
                "status",
            }
            if not set(dataset).issubset(allowed_dataset_keys):
                raise ValueError(
                    "Persistence attempt dataset metadata contains unsupported fields"
                )
            self._validate_manifest(dict(manifest))
            updated["manifest"] = deepcopy(dict(manifest))
            updated["dataset"] = deepcopy(dict(dataset))
        json.dumps(updated, allow_nan=False)
        attempts = dict(
            self._artifacts.get("dataset_persistence_attempts") or {}
        )
        attempts[dataset_id] = updated
        self._artifacts["dataset_persistence_attempts"] = attempts
        return deepcopy(updated)

    def commit_dataset_persistence_attempt(
        self,
        dataset_id: str,
        *,
        lineage: dict[str, Any],
        artifact: dict[str, Any],
        plan_ref: ArtifactRef,
        predecessor_ref: ArtifactRef | None = None,
        feedback_ref: ArtifactRef | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> ArtifactRef:
        attempt = self.get_dataset_persistence_attempt(dataset_id)
        if attempt is None:
            raise KeyError(f"Unknown dataset persistence attempt: {dataset_id}")
        record = deepcopy(dict(artifact))
        if (
            dict(attempt.get("lineage") or {}) != dict(lineage)
            or dict(attempt.get("dataset") or {}) != record
            or record.get("id") != dataset_id
        ):
            raise ValueError("Dataset persistence commit lineage collision")
        if (predecessor_ref is None) != (feedback_ref is None):
            raise ValueError(
                "Replacement persistence requires predecessor and feedback together"
            )
        replacement_control = attempt.get("replacement")
        if predecessor_ref is None:
            if replacement_control is not None:
                raise ValueError(
                    "Ordinary persistence cannot commit replacement control"
                )
        elif dict(replacement_control or {}) != {
            "predecessor_id": predecessor_ref.id,
            "predecessor_kind": predecessor_ref.kind,
            "predecessor_version": predecessor_ref.version,
            "feedback_id": feedback_ref.id,
            "feedback_kind": feedback_ref.kind,
            "feedback_version": feedback_ref.version,
        }:
            raise ValueError("Replacement persistence control collision")
        plan = self.require(plan_ref)
        plan_model = dataset_plan_from_artifact(plan)
        record_provenance = dict(record.get("provenance") or {})
        if (
            plan.kind != "dataset_plan"
            or plan.status != "approved"
            or record_provenance.get("plan_id") != plan.id
            or record_provenance.get("plan_version") != plan.version
            or record_provenance.get("study_id") != plan_model.study_id
            or lineage.get("study_id") != plan_model.study_id
        ):
            raise ValueError(
                "Dataset persistence commit requires exact approved plan lineage"
            )
        attempt_state = attempt.get("state")
        if attempt_state not in {"committed", "promoted"}:
            raise ValueError(
                "Dataset persistence commit requires promoted or committed state"
            )
        transaction = StateArtifactStore(self._artifacts)
        if dataset_id in dict(transaction._artifacts.get("datasets") or {}):
            existing = transaction.require(dataset_id)
            if (
                existing.status not in {"pending_review", "active"}
                or dataset_storage_content(existing.content) != dataset_storage_content(record)
            ):
                raise ValueError("Committed dataset registry collision")
            reference = ArtifactRef(id=existing.id, kind=existing.kind, version=existing.version)
        elif attempt_state == "committed":
            raise KeyError(f"Committed dataset registry is missing: {dataset_id}")
        elif predecessor_ref is None:
            reference = transaction.save_dataset(record, make_active=False)
        else:
            reference = transaction.save_replacement_dataset(
                record, predecessor_ref=predecessor_ref, plan_ref=plan_ref,
                feedback_ref=feedback_ref, provenance=provenance,
            )
        attempts = dict(
            transaction._artifacts.get("dataset_persistence_attempts") or {}
        )
        committed = deepcopy(attempt)
        committed["state"] = "committed"
        attempts[dataset_id] = committed
        transaction._artifacts["dataset_persistence_attempts"] = attempts
        self._artifacts = transaction.snapshot()
        return reference

    def _unambiguous_file_registration(self, artifact_id: str) -> dict[str, Any] | None:
        envelope = self._file_registration(artifact_id)
        if envelope is not None and isinstance((self._artifacts.get("datasets") or {}).get(artifact_id), dict):
            raise ValueError("Artifact has both a file registration and a native dataset registration.")
        return envelope

    def require_nhanes_reference(self, ref: ArtifactRef) -> StoredArtifact:
        """Bind a private NHANES lookup key to the raw stored identity before use."""
        if not _valid_artifact_identity(ref.id, ref.version):
            raise ValueError("NHANES requires an exact artifact ID and version.")
        envelope = self._unambiguous_file_registration(ref.id)
        artifact = self.require(ref)
        if envelope is not None and not _matches_file_reference(envelope, ref, artifact.status):
            raise ValueError("NHANES artifact envelope does not match its reference.")
        if artifact.id != ref.id or (ref.kind == "subset" and not _matches_reference(artifact.content, ref)):
            raise ValueError("NHANES stored artifact does not match its reference.")
        return artifact

    def dataset_for_review(
        self, dataset_id: str, version: int, *, kind: str | None = None,
    ) -> tuple[StoredArtifact, Literal["extraction_code", "sql"] | None]:
        """Bind the caller's ID first, including registries with legacy identity defaults."""
        if not _valid_artifact_identity(dataset_id, version):
            raise ValueError("Dataset review requires an exact ID and version.")
        envelope = self._unambiguous_file_registration(dataset_id)
        dataset = self.require(dataset_id)
        ref = ArtifactRef(id=dataset_id, kind=kind if kind is not None else dataset.kind, version=version)
        if ((dataset.id, dataset.kind, dataset.version) != (ref.id, ref.kind, ref.version)
                or not _matches_reference(dataset.content, ref, allow_missing=True)):
            raise ValueError("Stored dataset does not match the requested reference.")
        if envelope is not None and not _matches_file_reference(envelope, ref, dataset.status, allow_missing=True):
            raise ValueError("Stored dataset envelope does not match the requested reference.")
        if not _requires_nhanes_execution(dataset):
            return dataset, None
        execution = _nhanes_dataset_execution(dataset)
        if execution == "extraction_code":
            dataset = self.require_nhanes_reference(ref)
            _require_python_subset_identity(dataset, ref)
        return dataset, execution


    def _nhanes_predecessor(self, lineage: dict[str, Any]) -> StoredArtifact | None:
        """Resolve one direct or plan-feedback edge in the private artifact store."""
        plan = self.require_nhanes_reference(ArtifactRef(id=lineage["plan_id"], kind="dataset_plan", version=lineage["plan_version"]))
        if (plan.provenance.get("study_id") != lineage["study_id"]
                or plan.content.get("study_id", lineage["study_id"]) != lineage["study_id"]
                or plan.provenance.get("thread_id", lineage["thread_id"]) != lineage["thread_id"]):
            raise ValueError("Replacement plan belongs to a different study or thread.")
        # Same-plan extraction retries carry a direct dataset reference. A
        # semantic revision carries the feedback on its newly approved plan.
        predecessor_id = lineage.get("predecessor_dataset_id")
        feedback = None
        if "predecessor_dataset_id" in lineage or "predecessor_dataset_version" in lineage:
            version = lineage["predecessor_dataset_version"]
        elif "nhanes_revision_feedback" in plan.provenance:
            revision = plan.provenance["nhanes_revision_feedback"]
            if not isinstance(revision, dict) or set(revision) != {"id", "version"}:
                raise ValueError("Revision plan lacks an exact feedback reference.")
            feedback = self.require_nhanes_reference(ArtifactRef(kind="dataset_review_feedback", **revision))
            if (feedback.status != "active" or feedback.content.get("action") != "revise"
                    or feedback.provenance.get("thread_id") != lineage["thread_id"]):
                raise ValueError("Revision feedback no longer matches the prepared dataset.")
            predecessor_id = feedback.content["dataset_id"]
            version = feedback.content["dataset_version"]
            reviewed = feedback.provenance.get("dataset")
            if (not isinstance(reviewed, dict) or reviewed.get("id") != predecessor_id
                    or type(reviewed.get("version")) is not int or reviewed["version"] != version):
                raise ValueError("Revision feedback identifies a different reviewed dataset.")
        else:
            return None
        ref = ArtifactRef(id=predecessor_id, kind="subset", version=version)
        old = self.require_nhanes_reference(ref)
        if old.provenance.get("study_id") != lineage["study_id"]:
            raise ValueError("Replacement predecessor does not match the requested dataset and study.")
        if old.provenance.get("thread_id") != lineage["thread_id"]:
            raise ValueError("Replacement predecessor belongs to another thread.")
        if feedback is None:
            if (old.provenance.get("plan_id"), old.provenance.get("plan_version")) != (plan.id, plan.version):
                raise ValueError("Replacement predecessor belongs to a different plan.")
        else:
            if (old.provenance.get("study_id") != feedback.provenance.get("study_id")
                    or not _same_fields(old.provenance, feedback.content, NHANES_REVIEW_EXECUTION_FIELDS)):
                raise ValueError("Revision feedback and predecessor have different extraction lineage.")
        return old

    def nhanes_pending_ancestors(self, lineage: dict[str, Any]) -> tuple[ArtifactRef, ...]:
        """Read the exact pending subsets a Python dataset approval would supersede."""
        ancestors = []
        seen = set()
        while old := self._nhanes_predecessor(lineage):
            if old.id in seen or old.status != "pending_review":
                raise ValueError("Replacement ancestry requires distinct pending datasets.")
            ref = ArtifactRef(id=old.id, kind=old.kind, version=old.version)
            execution = nhanes_subset_execution(old, ref)
            ancestors.append(ref)
            seen.add(old.id)
            if execution == "sql":
                break
            lineage = old.provenance
        return tuple(ancestors)

    def activate_dataset(
        self,
        reference: ArtifactRef,
        *,
        expected_status: ArtifactStatus = "pending_review",
        provenance: dict[str, Any] | None = None,
    ) -> ArtifactRef:
        transaction = StateArtifactStore(self._artifacts)
        dataset, execution = transaction.dataset_for_review(reference.id, reference.version, kind=reference.kind)
        replacement = reference
        ancestors = transaction.nhanes_pending_ancestors(dataset.provenance) if execution == "extraction_code" else ()
        for predecessor in ancestors:
            transaction.transition_artifact_status(
                predecessor, expected_status="pending_review", status="superseded",
                provenance={**dict(provenance or {}), "replacement_dataset_id": replacement.id,
                            "replacement_dataset_version": replacement.version},
            )
            replacement = predecessor
        transaction.transition_artifact_status(reference, expected_status=expected_status, status="active", provenance=provenance)
        transaction._artifacts["active_dataset_id"] = reference.id
        self._artifacts = transaction.snapshot()
        return reference

    def transition_artifact_status(
        self,
        reference: ArtifactRef,
        *,
        expected_status: ArtifactStatus,
        status: ArtifactStatus,
        provenance: dict[str, Any] | None = None,
    ) -> ArtifactRef:
        artifact = self.require(reference)
        if artifact.status != expected_status:
            raise ValueError(
                f"Artifact {reference.id} expected status={expected_status}, "
                f"found status={artifact.status}."
            )
        transition = {
            **deepcopy(dict(provenance or {})),
            "from_status": expected_status,
            "to_status": status,
        }
        artifact_provenance = deepcopy(artifact.provenance)
        history = list(artifact_provenance.get("status_transitions") or [])
        history.append(transition)
        artifact_provenance["status_transitions"] = history
        self._replace_stored_artifact(
            artifact.model_copy(
                update={
                    "status": status,
                    "provenance": artifact_provenance,
                }
            )
        )
        return reference

    def transition_artifact_statuses(
        self,
        references: tuple[ArtifactRef, ...],
        *,
        expected_status: ArtifactStatus,
        status: ArtifactStatus,
        provenance: dict[str, Any] | None = None,
    ) -> tuple[ArtifactRef, ...]:
        transaction = StateArtifactStore(self._artifacts)
        for reference in references:
            transaction.transition_artifact_status(
                reference,
                expected_status=expected_status,
                status=status,
                provenance=provenance,
            )
        self._artifacts = transaction.snapshot()
        return references

    def _replace_stored_artifact(self, artifact: StoredArtifact) -> None:
        files = dict(self._artifacts.get("files") or {})
        record = self._file_registration(artifact.id)
        if record is not None:
            record = dict(record)
            record["status"] = artifact.status
            record["content"] = artifact.model_dump(mode="json")
            files[artifact.id] = record
            self._artifacts["files"] = files
            return

        datasets = dict(self._artifacts.get("datasets") or {})
        dataset = dict(datasets.get(artifact.id) or {})
        if dataset:
            dataset.update(
                {
                    "id": artifact.id,
                    "kind": artifact.kind,
                    "version": artifact.version,
                    "status": artifact.status,
                    "provenance": deepcopy(artifact.provenance),
                }
            )
            datasets[artifact.id] = dataset
            self._artifacts["datasets"] = datasets
            return
        raise KeyError(f"Unknown artifact: {artifact.id}")
