"""Validate physical evidence for participant requirements before asking for a decision."""
from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from epi_agent.db_rag.references import FieldRef
from epi_agent.metadata_evidence import (
    ASSESSMENT_KIND, METADATA_KINDS, RECEIPT_KIND, delivered_evidence, has_current_requirement_evidence,
    records, request_key, source_binding_is_current,
)
from epi_agent.protocol import ArtifactRef, ToolExecutionError, ToolResult, require_context_study


class Requirement(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    concept: str = Field(min_length=1, max_length=160, description="Neutral name of the requested concept.")
    status: Literal["available", "candidate_derivation", "not_found", "unverified"]
    fields: list[FieldRef] = Field(default_factory=list, max_length=16)
    evidence_refs: list[ArtifactRef] = Field(default_factory=list, max_length=24)
    notes: str = Field(default="", max_length=600)


class AssessRequirementsArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    study_id: str = Field(min_length=1, max_length=512)
    requirements: list[Requirement] = Field(min_length=1, max_length=32)


def _repair(message):
    raise ToolExecutionError("REQUIREMENT_EVIDENCE_REQUIRED", message, recoverable=True)


def _require_ref(store, data):
    try:
        ref = ArtifactRef(**data)
        item = store.require(ref)
    except (KeyError, TypeError, ValueError):
        _repair("Cite an exact current metadata or assessment artifact ID, kind and version.")
    if item.status != "active":
        _repair(f"Artifact {item.id} is no longer active. Read current metadata.")
    return item


def _require_metadata(store, citation, study):
    source = _require_ref(store, citation)
    if source.kind not in METADATA_KINDS or source.provenance.get("study_id") != study.study_id:
        _repair(f"Cite participant metadata from {study.study_id}.")
    if source.provenance.get("package_version") != study.package_version:
        _repair("Inspect and cite metadata for the currently installed study package.")
    if not source_binding_is_current(source, study):
        _repair("Inspect and cite metadata for a currently bound study source.")
    return source


def assess_requirements(arguments, context):
    study = require_context_study(context, arguments["study_id"])
    store = context.artifact_store
    snapshot = store.snapshot()
    key = request_key(snapshot)
    delivered = records(snapshot, RECEIPT_KIND)
    concepts = [" ".join(r["concept"].casefold().split()) for r in arguments["requirements"]]
    if len(set(concepts)) != len(concepts):
        _repair("Assess each requested concept once, with one availability status.")
    saved = []
    for requirement in arguments["requirements"]:
        pages = []
        unread = []
        for citation in requirement["evidence_refs"]:
            source = _require_metadata(store, citation, study)
            matching = [p for p in delivered if p["source_ref"] == citation
                        and p["study_id"] == study.study_id and p["package_version"] == study.package_version]
            if not matching:
                unread.append(source.id)
            pages.extend(matching)
        proven, scopes, incomplete = delivered_evidence(pages)
        status = requirement["status"]
        fields = requirement["fields"]
        if status in {"available", "candidate_derivation"} and not fields:
            _repair(f"{requirement['concept']} needs the documented physical field or candidate input fields.")
        if status in {"not_found", "unverified"} and fields:
            _repair("Use available or candidate_derivation for claims with documented fields.")
        for f in fields:
            identity = tuple(f[k] for k in ("study_id", "source_id", "table", "column"))
            if identity not in proven or f["study_id"] != study.study_id or f["source_id"] not in study.data_sources:
                _repair(f"Inspect and cite the exact definition for {f['table']}.{f['column']} in {study.study_id}.")
        if status == "not_found" and (not scopes or incomplete or unread):
            status = "unverified"
        saved.append({**requirement, "status": status, "checked_scopes": scopes,
                      "incomplete": incomplete, "unread_refs": unread})
    record = {"study_id": study.study_id, "study_label": study.label, "package_version": study.package_version,
              "request_key": key, "requirements": saved}
    if len(render_assessment(record)) > 2_000:
        _repair("The clarification exceeds the 2,000-character display limit. Use concise concept names and representative field citations.")
    ref = store.save_artifact(kind=ASSESSMENT_KIND, content=record,
                              provenance={"producer": "dbrag-assess_requirements", "study_id": study.study_id})
    summary = " | ".join(f"{r['concept']}: {r['status']}" for r in saved)
    for requirement in saved:
        if requirement["status"] != "unverified":
            continue
        concept = requirement["concept"]
        if requirement["incomplete"]:
            continuation = requirement["incomplete"][0]["continuation"]
            summary += f"\nFor {concept}, continue with {json.dumps(continuation)}."
        elif requirement["unread_refs"]:
            summary += (f"\nInspect the source metadata for {concept} again. "
                        f"The cited reference {requirement['unread_refs'][0]} has no delivered page.")
        elif not requirement["evidence_refs"]:
            summary += f"\nSearch the study metadata for {concept} and inspect the matching field definitions."
    return ToolResult(message="Use this exact assessment_ref in general-request_clarification. " + summary,
                      artifacts=(ref,))


def render_assessment(record):
    labels = {"available": "Confirmed fields", "candidate_derivation": "Candidate derivation inputs",
              "not_found": "Not found in checked metadata", "unverified": "Unverified"}
    lines = []
    for r in record["requirements"]:
        detail = ", ".join(dict.fromkeys(f["column"] for f in r["fields"]))
        if r["status"] == "not_found":
            detail = ", ".join(r["checked_scopes"])
        elif r["status"] == "unverified":
            detail = "Further metadata inspection is needed."
        lines.append(f"{labels[r['status']]} — {r['concept']}" + (f" ({detail})" if detail else ""))
    return "\n".join(lines)


def clarification_facts(arguments, context):
    store = context.artifact_store
    snapshot = store.snapshot()
    ref = arguments.get("assessment_ref")
    if not ref:
        if has_current_requirement_evidence(snapshot):
            _repair("Call dbrag-assess_requirements for the current request, then pass its exact assessment_ref.")
        return arguments["question"], arguments.get("reason", "")
    item = _require_ref(store, ref)
    record = item.content
    if (item.kind != ASSESSMENT_KIND or item.provenance.get("producer") != "dbrag-assess_requirements"
            or record.get("request_key") != request_key(snapshot)):
        _repair("Call dbrag-assess_requirements for the current request and use the returned assessment_ref.")
    study = require_context_study(context, record["study_id"])
    if study.package_version != record["package_version"] or item.provenance.get("study_id") != study.study_id:
        _repair("Refresh the assessment for the currently installed study version.")
    for requirement in record["requirements"]:
        for citation in requirement["evidence_refs"]:
            _require_metadata(store, citation, study)
    return f"How would you like to proceed with {study.label or study.study_id}?", render_assessment(record)
