"""Durable metadata evidence and the approved-plan extraction operation."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from db_rag.catalog import SchemaCatalog
from db_rag.service.models import ValidatedExtractionSql
from utils.dataset_artifacts import dataset_attempt_family_ids, dataset_persistence_lock
from utils.run_cancellation import cancellation_point
from utils.user_storage import owner_storage_key
from epi_agent.db_rag import tools as db
from epi_agent.metadata_evidence import record_mcp_pages
from epi_agent.protocol import ArtifactRef, ToolExecutionError, ToolResult, ToolSpec, require_context_study
from . import provider
from . import cycles, preparation
from .transform import compile_plan, reject

Table = Annotated[str, StringConstraints(pattern=r"^[A-Z][A-Z0-9_]{0,39}$")]


class Search(db.CatalogSearchArguments):
    cycle: str | None = None


class Codebooks(BaseModel):
    model_config = ConfigDict(extra="forbid")
    study_id: str
    cycle: str | None = None
    tables: list[Table] = Field(min_length=1, max_length=8)
    columns: list[Table] = Field(default_factory=list, max_length=60, description="Return detailed coding for these fields. All fields are registered.")
    offset: int = Field(default=0, ge=0)
    value_offset: int = Field(default=0, ge=0, description="Continue value labels for a single named column.")


class Extraction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    plan_id: str
    plan_version: int = Field(ge=1)
    predecessor_dataset_id: str | None = Field(
        default=None,
        description=(
            "Pending dataset to retry under this exact approved plan after dataset feedback. "
            "Omit for a newly approved revised plan, which already records its feedback lineage."
        ),
    )
    predecessor_dataset_version: int | None = Field(
        default=None, ge=1, description="Exact version paired with predecessor_dataset_id for a same-plan retry."
    )


def require_source(study):
    source = provider.source_for(study)
    if source is None:
        reject("Black Swan is not configured for this study and cycle")
    return source


def search(arguments, context):
    study = require_context_study(context, arguments["study_id"])
    bound = require_source(study)
    source = bound.for_cycle(arguments.get("cycle"))
    query = {"cycle": source.cycle, "queries": arguments["queries"], "limit": arguments["limit"]}
    result, = provider.run_session(source, [("search_variables", query)])
    ref = db._save_observation(context, kind="nhanes_variable_search", content=result, producer="nhanes-search",
                               summary=f"CDC variable listing search for {source.cycle}", study_id=study.study_id, source_id=source.source_id)
    message = {"source": source.source_id, "cycle": source.cycle, "hits": {}}
    if bound.cycles:
        message["plan_source"] = bound.source_id
    for query, hits in result["hits"].items():
        shown = []
        budget = 7400 // len(result["hits"])
        for hit in hits:
            preview = {key: str(value)[:240] for key, value in hit.items()}
            if len(json.dumps([*shown, preview])) > budget:
                break
            shown.append(preview)
        message["hits"][query] = shown
    observation = ToolResult(message=json.dumps(message), artifacts=(ref,))
    return record_mcp_pages(context, observation, study, source, [result], arguments)


def codebooks(arguments, context):
    study = require_context_study(context, arguments["study_id"])
    bound = require_source(study)
    source = bound.for_cycle(arguments.get("cycle"))
    calls = [("table_codebook", {"cycle": source.cycle, "table": t}) for t in dict.fromkeys(arguments["tables"])]
    books = provider.run_session(source, calls)
    refs, results = [], []
    columns = set(arguments.get("columns") or [])
    offset = arguments.get("offset", 0)
    value_offset = arguments.get("value_offset", 0)
    budget = 7200 // len(books)
    for book in books:
        ref = db._save_observation(context, kind="nhanes_codebook", content=book, producer="nhanes-codebooks",
                                   summary=f"CDC {book['table']} codebook", study_id=study.study_id, source_id=source.source_id)
        refs.append(ref)
        fields = [(c, v) for c, v in book["fields"].items() if not columns or c in columns]
        page = []
        for name, definition in fields[offset:offset + 36]:
            codes = definition.get("values") or []
            preview = {"column": name, "label": (definition.get("label") or "")[:100],
                       "question": (definition.get("question") or "")[:180], "value_codes": [],
                       "total_codes": len(codes), "next_value_offset": None}
            for value in codes[value_offset:value_offset + (18 if columns else 6)]:
                item = {"code": str(value["code"])[:80], "description": str(value["description"])[:120]}
                preview["value_codes"].append(item)
                if len(json.dumps(preview)) > budget - 100 and len(preview["value_codes"]) > 1:
                    preview["value_codes"].pop()
                    break
            end = value_offset + len(preview["value_codes"])
            if end < len(codes):
                preview["next_value_offset"] = end
            if page and len(json.dumps([*page, preview])) > budget:
                break
            page.append(preview)
        end = offset + len(page)
        results.append({"table": book["table"], "has_participant_key": "SEQN" in book["fields"],
                        "sha256": book["sha256"], "total_matching_fields": len(fields),
                        "fields": page, "next_offset": end if end < len(fields) else None})
    observation = ToolResult(message=json.dumps({"study_id": study.study_id, "source": source.source_id,
                         **({"plan_source": bound.source_id, "cycle": source.cycle} if bound.cycles else {}),
                         "linkage": "CDC SEQN is the participant key in tables that document it. Record grain varies by table.",
                         "codebooks": results}), artifacts=tuple(refs))
    return record_mcp_pages(context, observation, study, source, books, arguments)


def bind_codebooks(plan, context, source):
    bound, resolved = cycles.bind(plan, context, source)
    return bound, resolved[0][3]


def validate_plan(plan, context, source):
    bound, resolved = cycles.bind(plan, context, source)
    preparation.build_program(bound, source, resolved)
    return bound


def schema_catalog(source, books, derived):
    rows = []
    for table, book in books.items():
        for column, entry in book["fields"].items():
            description = entry.get("question") or entry.get("label") or column
            annotation = derived.get((table, column))
            rows.append({"source": source.source_id, "table": table, "column": column,
                         "description": f"{annotation}. Source: {description}" if annotation else description,
                         "values": [] if annotation else entry.get("values", [])})
    return SchemaCatalog({"columns": rows}, default_source_id=source.source_id)


def _has_persistence_family(context, stored, predecessor, receipt):
    """A previous execution alone cannot authorize a retry with invalid replacement controls."""
    if receipt.exists():
        # This is only a read-only lookup hint. Replay authenticates the complete
        # envelope, execution identity and journal before restoring a dataset.
        try:
            record = json.loads(receipt.read_text())["artifact"]["content"]
            candidates = [(record["id"], record["version"])]
        except (KeyError, TypeError, ValueError):
            return False
    else:
        candidates = [
            (record.id, record.version)
            for kind in ("extraction_code", "validated_sql")
            for record in context.artifact_store.list_artifacts(kind=kind)
            if record.content.get("plan_id") == stored.id and record.content.get("plan_version") == stored.version
            and record.provenance.get("thread_id") == context.thread_id
        ]
    if not candidates:
        return False
    snapshot = context.artifact_store.snapshot()
    registered = tuple(set(snapshot.get("dataset_persistence_attempts", {})) | set(snapshot.get("datasets", {})))
    for record_id, version in candidates:
        bases = db._dataset_family_bases(
            thread_id=context.thread_id, plan_id=stored.id, plan_version=stored.version,
            execution_id=record_id, execution_version=version, predecessor=predecessor,
        )
        if any(
            dataset_attempt_family_ids(runtime_root=context.thread_storage, base_dataset_id=base, registered_ids=registered)
            for base in bases if base is not None
        ):
            return True
    return False


def extract_approved(arguments, context, stored, plan):
    try:
        requested = ArtifactRef(id=arguments["plan_id"], kind="dataset_plan", version=arguments["plan_version"])
        if context.artifact_store.require_nhanes_reference(requested) != stored:
            raise ValueError("Approved plan changed during lookup.")
    except (KeyError, TypeError, ValueError) as error:
        raise ToolExecutionError("PLAN_REFERENCE_MISMATCH", "The stored NHANES plan differs from the requested reference.",
                                 recoverable=True) from error
    source = require_source(require_context_study(context, plan.study_id))
    if not plan.source_codebooks:
        reject("This plan has no reviewed Black Swan codebooks")
    if bool(arguments.get("predecessor_dataset_id")) != bool(arguments.get("predecessor_dataset_version")):
        reject("A replacement requires both predecessor ID and version")
    if stored.provenance.get("thread_id", context.thread_id) != context.thread_id:
        reject("The approved plan belongs to a different thread")
    bound, resolved = cycles.bind(plan, context, source)
    if any(plan.source_codebooks.get(key) != value for key, value in bound.source_codebooks.items()):
        reject("The approved plan has incomplete codebook pins")
    storage = db._dataset_root(context)
    if storage.thread_id != context.thread_id:
        reject("Thread storage belongs to a different thread")
    key = hashlib.sha256(json.dumps([stored.id, stored.version, arguments.get("predecessor_dataset_id"),
                                     arguments.get("predecessor_dataset_version")]).encode()).hexdigest()
    jobs = storage.root / "nhanes-jobs"
    receipt = jobs / f"{key}.json"
    if jobs.is_symlink() or jobs.resolve().parent != storage.root.resolve():
        reject("NHANES staging must remain in authorized thread storage")
    if receipt.is_symlink():
        reject("Unexpected NHANES transformation receipt location")
    predecessor = db._predecessor_identity(arguments)
    if predecessor or "nhanes_revision_feedback" in stored.provenance:
        try:
            db._replacement_predecessor(arguments, context, plan_id=stored.id, plan_version=stored.version,
                                        python_study_id=plan.study_id)
        except ToolExecutionError:
            # Supersession or other lifecycle changes can follow a successful
            # commit. Only an existing exact family warrants opening the replay path.
            if not _has_persistence_family(context, stored, predecessor, receipt):
                raise
    with dataset_persistence_lock(runtime_root=storage, base_dataset_id=f"nhanes-{key}", cancellation_point=cancellation_point):
        if jobs.is_symlink() or jobs.resolve().parent != storage.root.resolve() or receipt.is_symlink():
            reject("Unexpected NHANES transformation receipt location")
        return run_or_resume(arguments, context, stored, plan, source, resolved, jobs, receipt)


def run_or_resume(arguments, context, stored, plan, source, resolved, jobs, receipt):
    plan_hash = db._canonical_content_sha256(stored.content)
    data = json.loads(receipt.read_text()) if receipt.exists() else None
    if data and data["artifact"]["kind"] == "extraction_code":
        owner = data["artifact"]["content"]["provenance"].get("owner_key")
        if owner != owner_storage_key(context.thread_storage.owner_user_id):
            reject("Stored preparation belongs to a different owner")
    if data and data["plan_content_sha256"] != plan_hash:
        reject("Stored NHANES receipt belongs to another approved plan")
    # A graph checkpoint can retain the historical SQL even when its sidecar is absent.
    prior_sql = []
    if data and data["artifact"]["kind"] == "validated_sql":
        code = data["artifact"]["content"]["content"]["sql"]
        prior_sql.append(context.artifact_store.restore_nhanes_sql(data["artifact"], plan=stored, thread_id=context.thread_id, sql=code))
    elif not data:
        prior_sql = [
            r for r in context.artifact_store.list_artifacts(kind="validated_sql")
            if r.status == "approved" and r.content.get("origin") == "nhanes_mcp_reviewed_plan"
            and r.content.get("plan_id") == stored.id and r.content.get("plan_version") == stored.version
            and r.provenance.get("thread_id") == context.thread_id and r.provenance.get("study_id") == plan.study_id
            and r.content.get("nhanes_mcp", {}).get("codebooks") == plan.source_codebooks
        ]
    if prior_sql:
        sql, _, derived = compile_plan(plan, source.source_id, resolved[0][3], allow_legacy_seqn_outputs=True)
        digest = hashlib.sha256(sql.encode()).hexdigest()
        for prior in prior_sql:
            if prior.content["sql"] != sql or prior.content["sql_sha256"] != digest:
                reject("Historical SQL differs from its reviewed plan")
            result = db._persist_extraction_result(arguments, context, stored_plan=stored, plan=plan,
                sql_artifact=prior, validated=ValidatedExtractionSql(sql=sql, sha256=digest),
                execution=None, source_catalog=schema_catalog(source, resolved[0][3], derived), resume_only=True)
            if result:
                return finish_review(context, result, stored, prior)
    program = preparation.build_program(plan, source, resolved, legacy_outputs=True)
    catalog = schema_catalog(source, resolved[0][3], program.derived)
    if data and data["artifact"]["kind"] == "extraction_code":
        envelope = data["artifact"]
        code = envelope["content"]["content"]["code"]
        previous = [context.artifact_store.restore_nhanes_execution(
            envelope, plan=stored, thread_id=context.thread_id, code=code, kind="extraction_code"
        )]
    elif not data:
        previous = [
            r for r in context.artifact_store.list_artifacts(kind="extraction_code")
            if r.content.get("plan_id") == stored.id and r.content.get("plan_version") == stored.version
            and r.provenance.get("thread_id") == context.thread_id and r.provenance.get("study_id") == plan.study_id
        ]
    else:
        previous = []
    for prior in previous:
        if (prior.content.get("plan_content_sha256") != plan_hash
                or prior.provenance.get("owner_key") != owner_storage_key(context.thread_storage.owner_user_id)
                or prior.content.get("execution", {}).get("code_sha256") != prior.content.get("code_sha256")
                or prior.content.get("nhanes_mcp", {}).get("codebooks") != plan.source_codebooks):
            reject("Stored preparation receipt does not match the approved plan and owner")
        # Replay verifies the journal's exact execution record and never runs its code.
        result = db._persist_extraction_result(arguments, context, stored_plan=stored, plan=plan,
            extraction_artifact=prior, execution=None, source_catalog=catalog, resume_only=True)
        if result:
            return finish_review(context, result, stored, prior)
    # A fresh execution creates a new code identity. Existing durable results
    # above can be replayed even after their predecessor has been superseded.
    db._replacement_predecessor(arguments, context, plan_id=stored.id, plan_version=stored.version,
                                python_study_id=plan.study_id)
    jobs.mkdir(mode=0o700, parents=True, exist_ok=True)
    exports, calls = [], []
    with TemporaryDirectory(dir=jobs) as tmp:
        job = Path(tmp)
        for cycle, tables in program.manifests.items():
            folder = job / cycle
            folder.mkdir(mode=0o700)
            manifest = {"plan_id":stored.id, "plan_version":stored.version, "cycle":cycle, "tables":tables}
            if source.cycles:
                manifest["cycle_codebooks"] = {
                    c: {t: selection["codebook_sha256"] for t,selection in files.items()}
                    for c,files in program.manifests.items()
                }
            (folder/"approved.json").write_text(json.dumps(manifest))
            batch = [("export_source", {"table":t}) for t in sorted(tables)]
            exports.extend(provider.run_session(source.for_cycle(cycle), batch, folder))
            calls.extend({"tool":name, "arguments":args, "cycle":cycle} for name,args in batch)
        frame, execution = preparation.execute(program, job, exports)
        evidence = {"provider":"Black Swan NHANES MCP", "cycle":source.cycle, "sources":exports, "calls":calls,
                    "codebooks":plan.source_codebooks, "plan_id":stored.id, "plan_version":stored.version,
                    "cycle_mappings":[m.model_dump() for m in plan.cycle_mappings],
                    "pool_derivations":[d.model_dump() for d in plan.pool_derivations],
                    "warnings":cycles.pooling_warnings(plan), "execution":execution}
        derived_outputs = {"CYCLE":"NHANES release from the approved input manifest"} if source.cycles else {}
        for d in plan.pool_derivations:
            derived_outputs[d.output_column] = (f"{d.input_column} multiplied by reviewed release factors {d.factors}"
                                                 if d.kind == "scaled_weight" else f"Release and original stratum {d.input_column}")
        ref = context.artifact_store.save_artifact(kind="extraction_code", status="approved", content={
            "language":"python", "code":program.code, "code_sha256":program.sha256,
            "origin":"nhanes_mcp_reviewed_plan", "plan_id":stored.id, "plan_version":stored.version,
            "plan_content_sha256":plan_hash, "projection":program.projection,
            "tables":sorted(resolved[0][1]), "columns":db._plan_columns(plan),
            "row_filters":db._plan_row_filters(plan, reference_keys=program.references),
            "derived_outputs":derived_outputs, "nhanes_mcp":evidence, "execution":execution,
        }, provenance={"study_id":plan.study_id,"thread_id":context.thread_id,"producer":"nhanes-extract",
                       "owner_key":owner_storage_key(context.thread_storage.owner_user_id),
                       "plan":{"id":stored.id,"version":stored.version}}, summary="Executed NHANES Python preparation")
        record = context.artifact_store.require(ref)
        payload = {"plan_content_sha256":plan_hash,"artifact":context.artifact_store.snapshot()["files"][ref.id]}
        with NamedTemporaryFile(mode="w", dir=jobs, delete=False) as pending:
            json.dump(payload, pending)
            pending.flush()
            os.fsync(pending.fileno())
        Path(pending.name).replace(receipt)
        result = db._persist_extraction_result(arguments, context, stored_plan=stored, plan=plan,
            extraction_artifact=record, execution={"dataframe":frame}, source_catalog=catalog)
    return finish_review(context, result, stored, record)


def finish_review(context, result, stored, record):
    dataset = context.artifact_store.require(result.artifacts[0])
    if dataset.status != "pending_review":
        return result
    existing = [r for r in context.artifact_store.list_artifacts(kind="dataset_quality_report")
                if r.status == "active" and r.content.get("dataset_id") == dataset.id and r.content.get("dataset_version") == dataset.version
                and r.content.get("plan_id") == stored.id and r.content.get("plan_version") == stored.version
                and r.content.get("extraction_code_id" if record.kind == "extraction_code" else "sql_id") == record.id]
    report = (ArtifactRef(id=existing[0].id, kind=existing[0].kind, version=existing[0].version) if existing else
              db._inspect_dataset(dict(dataset_id=dataset.id, dataset_version=dataset.version, plan_id=stored.id, plan_version=stored.version), context).artifacts[0])
    return ToolResult(message=f"{result.message} Quality report {report.id} version {report.version}. Call dbrag-request_dataset_review alone.",
                      artifacts=(*result.artifacts, report, ArtifactRef(id=record.id, kind=record.kind, version=record.version)))


def tools():
    return [
        db._FunctionTool(ToolSpec(name="nhanes-search", description="Search CDC NHANES variable names, labels and tables over Black Swan MCP. Use brief independent terms.",
                                  args_model=Search, read_only=True, interrupting=False, evidence_capabilities=("ground_schema",)), search),
        db._FunctionTool(ToolSpec(name="nhanes-codebooks", description="Inspect and register CDC codebooks before planning. Return field labels and codes. Supply columns or offset for more detail.",
                                  args_model=Codebooks, read_only=True, interrupting=False, evidence_capabilities=("ground_schema",)), codebooks),
        db._FunctionTool(ToolSpec(name="nhanes-extract", description="Acquire source files through Black Swan and execute only the exact reviewed plan; creates pending dataset and quality report.",
                                  args_model=Extraction, read_only=False, interrupting=False, evidence_capabilities=("retrieve_records", "create_dataset")), provider.extract),
    ]
