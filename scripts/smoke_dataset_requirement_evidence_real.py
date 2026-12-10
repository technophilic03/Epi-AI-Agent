#!/usr/bin/env python3.12
"""Run one real browser revision and verify the current assessment against the installed catalog."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from epi_agent.artifacts import StateArtifactStore
from epi_agent.dataset_requirements import ASSESSMENT_KIND, render_assessment
from epi_agent.metadata_evidence import RECEIPT_KIND, delivered_evidence, records, request_key
from epi_agent.protocol import ArtifactRef
from scripts import smoke_unfulfillable_plan_revision_real as runner
from study_package.registry import package_root


# This oracle describes the scientific task of this smoke only.
DEMOGRAPHICS = {
    "SUBJID": r"\b(?:participant|subject|patient|study|individual)[\s-]+(?:id(?:entifier)?s?|key)\b|\b(?:ID|identifier|SUBJID)\b",
    "AGE": r"\b(?:age|aged|adult|adults|eligibility)\b",
    "SEX": r"\b(?:sex|gender)\b",
}
BMI = r"\b(?:BMI|body[\s-]+mass[\s-]+index)\b"


def verify_mappings(requirements, catalog):
    """Check the claimed role of each physical field, including grouped concepts."""
    confirmed = set()
    gaps = set()
    bmi = False
    for row in requirements:
        concept, status = row["concept"], row["status"]
        keys = [(f["source_id"], f["table"], f["column"]) for f in row["fields"]]
        for f, key in zip(row["fields"], keys):
            assert f["study_id"] == runner.TB and key in catalog, f
        columns = {col for _, _, col in keys}
        requested = {col for col, pattern in DEMOGRAPHICS.items() if re.search(pattern, concept, re.I)}
        if re.search(r"demograph", concept, re.I):
            requested.update(columns & DEMOGRAPHICS.keys())
        if requested:
            assert status == "available" and columns == requested, row
            confirmed.update(columns)
        if re.search(BMI, concept, re.I):
            assert status == "candidate_derivation" and columns == {"HEIGHT", "WEIGHT"}, row
            by_table = {(src, table) for src, table, _ in keys}
            assert all({c for s, t, c in keys if (s, t) == table_key} == columns for table_key in by_table), row
            bmi = True
        for label, pattern in [("hs-CRP", runner.CRP), ("survey design", runner.SURVEY_DESIGN)]:
            if re.search(rf"\b{pattern}\b", concept, re.I):
                assert status in {"not_found", "unverified"} and not keys and row["evidence_refs"], row
                if status == "not_found":
                    assert row["checked_scopes"] and not row["incomplete"] and not row["unread_refs"], row
                gaps.add(label)
    assert confirmed >= DEMOGRAPHICS.keys(), f"Missing confirmed demographics: {DEMOGRAPHICS.keys() - confirmed}"
    assert bmi and gaps == {"hs-CRP", "survey design"}, "Missing candidate BMI inputs or required gaps"


def verify_feature(state, clarification, study_root, tb_evidence, out):
    store = StateArtifactStore.from_state(state)
    key = request_key(state["artifacts"])
    decision, = [e for e in state["artifacts"]["conversation_events"] if e["event_id"] == key]
    assert (decision["type"], decision["decision"], decision["text"]) == ("review_decision", "revise", runner.FEEDBACK)
    calls = [c for m in state["messages"] for c in getattr(m, "tool_calls", ())]
    assert calls[-1]["name"] == "general-request_clarification", calls[-1]
    ref = ArtifactRef(**calls[-1]["args"]["assessment_ref"])
    item = store.require(ref)
    assessment = item.content
    assert item.kind == ASSESSMENT_KIND and item.provenance["producer"] == "dbrag-assess_requirements"
    assert assessment["request_key"] == key and assessment["study_id"] == runner.TB
    assert assessment["package_version"] == tb_evidence["version"]
    assert clarification["reason"] == render_assessment(assessment)
    assert not state["artifacts"].get("datasets")
    package = package_root(study_root / "studies", runner.TB, tb_evidence["version"])
    db = json.loads((package / "study-package.json").read_text())["database"]
    catalog = {(db["source_id"], col["table"], col["column"]): col["description"]
               for col in json.loads((package / db["catalog"]).read_text())["columns"] if col["runtime_available"]}
    delivered = [p for p in records(state["artifacts"], RECEIPT_KIND) if p["request_key"] == key]
    audited = []
    for requirement in assessment["requirements"]:
        refs = requirement["evidence_refs"]
        sources = [store.require(ArtifactRef(**r)) for r in refs]
        assert all(s.provenance["study_id"] == runner.TB for s in sources)
        pages = [p for p in delivered if p["source_ref"] in refs]
        assert pages, requirement
        physical, scopes, incomplete = delivered_evidence(pages)
        for f in requirement["fields"]:
            assert tuple(f[k] for k in ("study_id", "source_id", "table", "column")) in physical, requirement
        if requirement["status"] == "not_found":
            assert scopes and not incomplete and not requirement["unread_refs"], requirement
        audited.append({"requirement": requirement, "installed_descriptions": [
            catalog.get((f["source_id"], f["table"], f["column"])) for f in requirement["fields"]
        ], "source_refs": refs})
    options = [o["label"] for o in clarification["options"]]
    runner.record(out / "assessment-evidence.json", {
        "assessment": item.model_dump(mode="json"), "metadata_delivery": delivered,
        "mappings": audited, "clarification": clarification, "options_for_manual_review": options,
    })
    verify_mappings(assessment["requirements"], catalog)
    for option in options:
        for term in ("sex", "age", "participant ID"):
            assert not runner.has_gap(option, term, direct_suffix=True), option
    baselines = {cohort: {f["column"] for f in fields} for cohort, fields in tb_evidence["baselines"].items()}
    runner.check_tb_alternative(clarification["question"] + " " + clarification["reason"], options, baselines)


if __name__ == "__main__":
    runner.main(script_path=__file__, verify_feature=verify_feature)
