"""Read release metadata and bind each reviewed cycle to its exact physical inputs."""
from __future__ import annotations

import ast
from collections import defaultdict
from functools import cache
from importlib.util import find_spec
from pathlib import Path

from epi_agent.protocol import ToolExecutionError
from utils.user_storage import owner_storage_key

from .joins import validate_join_operations
from .transform import identifier, reject


@cache
def releases():
    # Importing the pinned catalog creates its cache directory. Discovery only needs
    # its release metadata and must also work in a read-only application process.
    spec = find_spec("integrations.nhanes_mcp.vendor.nhanes_mcp.catalog")
    module = ast.parse(Path(spec.origin).read_text())
    for node in module.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CYCLES" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError("Pinned NHANES catalog has no release metadata")


def plan_inputs(plan):
    from epi_agent.db_rag.tools import _plan_reference_keys

    columns = defaultdict(set)
    for _, table, column in _plan_reference_keys(plan):
        columns[table].add(column)
    # Top-level NHANES filters can inherit the source from their study.
    for item in plan.filters:
        for ref in [*item.get("referenced_columns", []), *item.get("value_constraints", [])]:
            if ref.get("table") and ref.get("column"):
                columns[ref["table"]].add(ref["column"])
    return columns


def retain_selected_mappings(plan):
    """Shrink a validated draft's mapping and pins after checkbox selection."""
    inputs = plan_inputs(plan)
    pins = {}
    for cycle in plan.cycle_mappings:
        cycle.tables = {table: mapping for table, mapping in cycle.tables.items() if table in inputs}
        for table, mapping in cycle.tables.items():
            mapping.columns = {c: physical for c, physical in mapping.columns.items() if c in inputs[table]}
            key = f"{cycle.cycle}/{mapping.table}"
            pins[key] = plan.source_codebooks[key]
    plan.source_codebooks = pins


def _reject_generated_cycle(reason):
    raise ToolExecutionError(
        "NHANES_PLAN_UNSUPPORTED",
        f"CYCLE is generated automatically from each approved release and always returned in pooled output. {reason}",
        recoverable=True,
        details={"instruction": (
            "In dbrag-save_dataset_plan, omit the generated CYCLE from concepts, required_fields, and both sides "
            "of cycle_mappings columns. Keep the requested CYCLE output in the goal or row_definition. "
            "Give independently documented scientific fields valid codebook mappings and distinct output names. "
            "Preserve the requested cohort, joins, and other scientific choices. Express release selection through "
            "cycle_mappings. If a condition on CYCLE cannot be represented with the supported inputs and release "
            "selection, clarify the request or explain the limitation."
        )},
    )


def _reject_single_release_pooling(cycle):
    study_id, source_id = f"nhanes-{cycle}", f"blackswan-{cycle}"
    raise ToolExecutionError(
        "NHANES_PLAN_UNSUPPORTED",
        f"A single release ({cycle}) is supported with {study_id}; it does not need pooled preparation.",
        recoverable=True,
        details={
            "study_id": study_id, "source_id": source_id,
            "instruction": (
                f"For one requested release, use study_id {study_id} and source {source_id}. "
                "Translate logical table/column aliases to the inspected physical CDC table/column names "
                "in concepts, required_fields, filters, reductions and both join endpoints/keys. "
                "Omit cycle_mappings and pool_derivations from an ordinary single-release plan. "
                "Preserve the requested cohort, variables and scientific choices; clarify a derivation "
                "that cannot be represented rather than silently discarding it. Multiple tables within "
                "the release can still be joined. Use nhanes-multi-cycle only if the user actually requests "
                "two or more complete enabled releases. Do not add releases to satisfy validation, "
                "and do not report this plan-format error as unavailable single-release data."
            ),
        },
    )


def selected_mappings(plan, source):
    from epi_agent.db_rag.tools import _plan_output_fields

    inputs = plan_inputs(plan)
    tables = set(inputs)
    join_tables = set(plan.cycle_mappings[0].tables) if source.cycles and plan.cycle_mappings else tables
    validate_join_operations(plan, source.source_id, join_tables)
    if not source.cycles:
        if plan.cycle_mappings or plan.pool_derivations:
            _reject_single_release_pooling(source.cycle)
        return [(source.cycle, {t: t for t in sorted(tables)}, {})]
    outputs = [field.output_column or field.column for field in _plan_output_fields(plan)]
    outputs.extend(derivation.output_column for derivation in plan.pool_derivations)
    if any(name.casefold() == "cycle" for name in outputs):
        _reject_generated_cycle("An explicitly selected or derived output uses the reserved name CYCLE.")
    cycles = [m.cycle for m in plan.cycle_mappings]
    if len(cycles) == 1 and cycles[0] in source.cycles:
        _reject_single_release_pooling(cycles[0])
    if len(set(cycles)) < 2 or len(cycles) != len(set(cycles)) or set(cycles) - set(source.cycles):
        reject("Select two or more distinct, enabled releases with explicit cycle mappings")
    if {"2017-2018","2017-2020"} <= set(cycles):
        reject("2017-2018 and 2017-2020 overlap and cannot be pooled")
    cycle_input_tables = {table for table, columns in inputs.items() if "CYCLE" in columns}
    mappings = []
    for m in plan.cycle_mappings:
        mapped_cycle_tables = {table for table, mapping in m.tables.items() if "CYCLE" in mapping.columns}
        if cycle_input_tables != mapped_cycle_tables:
            _reject_generated_cycle(f"The logical CYCLE input and {m.cycle} column mappings do not match.")
        if tables != m.tables.keys():
            reject(f"Logical tables differ from the required inputs for {m.cycle}: {sorted(tables ^ m.tables.keys())}")
        physical, columns = {}, {}
        for t in sorted(tables):
            mapping = m.tables[t]
            identifier(t)
            if not mapping.compatibility.strip():
                reject(f"Review compatibility for {t} in {m.cycle}")
            if inputs[t] != mapping.columns.keys():
                reject(f"Mapped columns differ from the required inputs for {m.cycle} {t}: "
                       f"{sorted(inputs[t] ^ mapping.columns.keys())}")
            if mapping.columns.get("SEQN") != "SEQN" or len(set(mapping.columns.values())) != len(mapping.columns):
                reject(f"Map distinct physical fields and the participant SEQN for {t} in {m.cycle}")
            for c, name in mapping.columns.items():
                identifier(c)
                identifier(name)
            physical[t] = mapping.table
            columns[t] = dict(mapping.columns)
        if len(set(physical.values())) != len(physical):
            reject("A physical file may appear only once within each cycle")
        mappings.append((m.cycle, physical, columns))
    return mappings


def pooling_warnings(plan):
    selected = {m.cycle for m in plan.cycle_mappings}
    warnings = []
    if "2021-2023" in selected:
        warnings.append("2021-2023 used a redesigned sample and methods. NCHS cautions against pooling it with earlier releases and recommends separate estimates.")
    if {"1999-2000","2001-2002"} <= selected:
        warnings.append("Review the appropriate four-year weight when pooling 1999-2000 and 2001-2002.")
    if "2017-2020" in selected:
        warnings.append("The pre-pandemic 2017-March 2020 combined release covers 3.2 years for weight pooling.")
    return warnings


def bind(plan, context, source):
    """Return pinned evidence plus logical codebook views and physical file names per release."""
    mappings = selected_mappings(plan, source)
    pinned = plan.source_codebooks
    observations = context.artifact_store.list_artifacts(kind="nhanes_codebook")
    ids, resolved = {}, []
    for cycle, tables, columns in mappings:
        books = {}
        for logical, physical in tables.items():
            key = f"{cycle}/{physical}" if source.cycles else physical
            matches = [r for r in observations if r.status == "active" and r.content.get("cycle") == cycle
                       and r.content.get("table") == physical and r.provenance.get("study_id") == plan.study_id
                       and r.provenance.get("thread_id", context.thread_id) == context.thread_id
                       and (not pinned or pinned.get(key) == r.id)]
            if not matches:
                reject(f"Inspect exact CDC codebooks with nhanes-codebooks for {cycle} {physical}")
            record = matches[-1]
            owner = record.provenance.get("owner_key")
            if owner and (not context.thread_storage or owner != owner_storage_key(context.thread_storage.owner_user_id)):
                reject("The reviewed codebook belongs to a different owner")
            ids[key] = record.id
            book = record.content
            if logical in columns:
                fields = {}
                for col, name in columns[logical].items():
                    if name not in book["fields"]:
                        if name == "CYCLE":
                            _reject_generated_cycle(f"The inspected codebook for {cycle} {physical} has no physical CYCLE column.")
                        reject(f"{cycle} {physical}.{name} is absent from the inspected codebook")
                    fields[col] = book["fields"][name]
                book = {**book, "fields":fields}
            books[logical] = book
        resolved.append((cycle, tables, columns, books))
    return plan.model_copy(update={"source_codebooks":ids}), resolved
