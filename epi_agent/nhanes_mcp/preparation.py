"""Translate reviewed NHANES participant operations into bounded, executable Python."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

from epi_agent.db_rag import tools as db
from .joins import validate_join_operations
from .predicates import predicates
from .transform import identifier, reject
from .worker import digest


@dataclass
class Program:
    code: str
    manifests: dict
    derived: dict
    projection: list
    references: set

    @property
    def sha256(self):
        return hashlib.sha256(self.code.encode()).hexdigest()


def reduction_steps(plan, source_id, books, needed, fields):
    """Validate and emit within-participant summaries before joining source tables."""
    derived, reduced = {}, set()
    transforms = []
    for r in plan.reductions:
        t = r.table
        if (t not in needed or r.source != source_id or t in reduced or r.order_by or r.tie_breakers
                or [(f.source,f.table,f.column) for f in r.group_by] != [(source_id,t,"SEQN")]):
            reject("Use one exact within-participant reduction grouped by the table's own SEQN")
        reduced.add(t)
        frame = f"tables[{t!r}]"
        group = f"{t}.SEQN"
        available = {"SEQN"}
        where, matched = predicates(r.filters, source_id, books, only_table=t, frame=frame)
        if r.strategy == "any_match" and len(matched) == 1 and not r.aggregates:
            _, c = next(iter(matched))
            if c == "SEQN":
                reject("An any_match indicator needs a field distinct from its participant grouping key SEQN")
            col = t + "." + c
            available.add(c)
            needed[t].add(c)
            transforms.extend([f"{frame}[{col!r}] = ({where}).fillna(False).astype('int8')",
                               f"{frame} = {frame}.groupby({group!r}, as_index=False)[[{col!r}]].max()"])
            derived[t,c] = "Indicator of any source record meeting the reviewed conditions"
        elif r.strategy == "aggregate" and r.aggregates and not r.filters:
            metric_lines = []
            for a in r.aggregates:
                f = a.field
                if f.source != source_id or f.table != t or f.column in available:
                    reject("Aggregate each approved repeated-table field at most once")
                available.add(f.column)
                column = t + "." + f.column
                method = {"avg":"mean"}.get(a.function, a.function)
                if a.function in {"avg", "sum"}:
                    error = f"{a.function} of {column} requires numeric measurements"
                    transforms.extend([
                        f"if not pd.api.types.is_numeric_dtype({frame}[{column!r}]):",
                        f"    raise ValueError({error!r})",
                    ])
                args = "min_count=1" if method == "sum" else ""
                metric_lines.append(f"{column!r}: groups[{column!r}].{method}({args})")
                derived[t,f.column] = f"{a.function} per participant"
            transforms.extend([f"groups = {frame}.groupby({group!r})",
                               f"{frame} = pd.DataFrame({{{', '.join(metric_lines)}}}).reset_index()"])
        else:
            reject("Use a supported aggregate or an any_match reduction on exactly one field")
        if any(f.table == t and f.column not in available for f in fields):
            reject("Every repeated-source output must be grouped or reduced")
    return transforms, derived


def join_steps(plan, needed, books):
    """Join on the specified left endpoint, including when an earlier left join missed."""
    anchor = plan.required_fields[0].table
    seen = {anchor}
    joins = []
    for op in plan.operations:
        left, right = op.left_table, op.right_table
        seen.add(right)
        joins.append(f"joined = joined.merge(tables[{right!r}], left_on={str(left+'.SEQN')!r}, "
                     f"right_on={str(right+'.SEQN')!r}, how={op.join_type!r}, validate='many_to_one')")
    if seen != set(needed) or any("SEQN" not in books[t]["fields"] for t in seen):
        reject("Connect every referenced table by an explicit documented SEQN join")
    return anchor, joins


def build_program(plan, source, cycles, *, legacy_outputs=False):
    fields = db._plan_output_fields(plan)
    if plan.unresolved or not any(c.fields for c in plan.concepts):
        reject("Resolve scientific choices and select a requested output")
    if len(plan.required_fields) != 1 or plan.required_fields[0].column != "SEQN":
        reject("Use one canonical SEQN required field for participant grain")
    if not legacy_outputs and any(f.column == "SEQN" for c in plan.concepts for f in c.fields):
        reject("Remove SEQN from concept fields. Keep SEQN in required_fields and declare join keys in operations.")
    if any(f.aggregation for f in fields):
        reject("Declare within-participant aggregation once in reductions")
    aliases = [f.output_column or f.column for f in fields]
    projected = (["CYCLE"] if source.cycles else []) + aliases + [d.output_column for d in plan.pool_derivations]
    for name in projected:
        identifier(name)
    if len({n.casefold() for n in projected}) != len(projected):
        reject("Each selected or derived output must have a unique name")
    validate_join_operations(plan, source.source_id, set(cycles[0][1]))
    selected_cycles = {c for c, *_ in cycles}
    for d in plan.pool_derivations:
        if d.input_column not in aliases:
            reject("Retain the original selected weight or stratum when deriving a pooled field")
        if d.kind == "scaled_weight" and (set(d.factors) != selected_cycles or min(d.factors.values()) <= 0):
            reject("Specify one positive weight multiplier per selected cycle")
        if d.kind == "cycle_stratum" and d.factors:
            reject("Cycle-specific strata do not take weighting factors")
    lines = ["import pandas as pd", "", "# load_input, compare and require_grain are supplied by the recorded preparation worker.",
             "cycles = []"]
    manifests, derived, references = {}, {}, set()
    for cycle, tables, mapping, books in cycles:
        needed = defaultdict(set)
        for sid, t, c in db._plan_reference_keys(plan):
            if sid != source.source_id or t not in books or c not in books[t]["fields"]:
                reject(f"{sid}.{t}.{c} is outside the inspected cycle codebooks for {cycle}")
            identifier(t)
            identifier(c)
            needed[t].add(c)
        cohort, filter_fields = predicates(plan.filters, source.source_id, books)
        for t, c in filter_fields:
            if c != "SEQN" and any(r.table == t for r in plan.reductions):
                reject("An outer filter cannot use raw fields from a reduced table")
            needed[t].add(c)
        transforms, annotations = reduction_steps(plan, source.source_id, books, needed, fields)
        derived.update(annotations)
        anchor, joins = join_steps(plan, needed, books)
        manifest = {}
        lines.extend(["", f"# {cycle}", "tables = {}"])
        for t in sorted(needed):
            physical = tables[t]
            rename = {mapping.get(t, {}).get(c,c): t+"."+c for c in sorted(needed[t])}
            cols = sorted(rename)
            manifest[physical] = {"columns": cols, "codebook_sha256": books[t].get("sha256")}
            references.update((source.source_id,t,c) for c in needed[t])
            filename = f"{cycle}/{physical}.parquet"
            lines.append(f"tables[{t!r}] = load_input({filename!r}, {cols!r}).rename(columns={rename!r})")
            lines.extend([f"if tables[{t!r}][{(t + '.SEQN')!r}].isna().any():",
                          "    raise ValueError('Missing source participant SEQN')"])
        manifests[cycle] = manifest
        lines.extend(transforms)
        lines.extend([f"joined = tables[{anchor!r}]", *joins])
        if cohort:
            lines.append(f"joined = joined.loc[({cohort}).fillna(False)]")
        projection = {f.table+"."+f.column: f.output_column or f.column for f in fields}
        lines.append(f"output = joined.loc[:, {list(projection)!r}].rename(columns={projection!r}).copy()")
        lines.append(f"require_grain(output, {[aliases[0]]!r})")
        if source.cycles:
            lines.append(f"output.insert(0, 'CYCLE', {cycle!r})")
        for d in plan.pool_derivations:
            expr = f"output[{d.input_column!r}]"
            if d.kind == "scaled_weight":
                expr += f" * {d.factors[cycle]!r}"
            else:
                expr = f"output['CYCLE'] + '|' + {expr}.astype('Int64').astype('string')"
            lines.append(f"output[{d.output_column!r}] = {expr}")
        lines.append("cycles.append(output)")
    lines.extend(["", "result = pd.concat(cycles, ignore_index=True)",
                  f"require_grain(result, {(['CYCLE',aliases[0]] if source.cycles else [aliases[0]])!r})"])
    return Program("\n".join(lines)+"\n", manifests, derived, projected, references)


def execute(program, job, exports):
    """A private, time/resource-bounded child receives only verified approved exports."""
    inputs = {}
    for item in exports:
        cycle, table = item["cycle"], item["table"]
        selection = program.manifests[cycle][table]
        name = f"{cycle}/{table}.parquet"
        if (name in inputs or item["codebook_sha256"] != selection["codebook_sha256"]
                or item["columns"] != selection["columns"] or item["parquet_sha256"] != digest(job/name)):
            reject("Participant export does not match the approved manifest or its content hash")
        inputs[name] = {"columns":selection["columns"],"parquet_sha256":item["parquet_sha256"]}
    if len(inputs) != sum(len(tables) for tables in program.manifests.values()):
        reject("A required participant file is missing")
    (job/"inputs.json").write_text(json.dumps(inputs))
    (job/"prepare.py").write_bytes(program.code.encode())
    worker = Path(__file__).with_name("worker.py").resolve()
    worker_bytes = worker.read_bytes()
    worker_hash = hashlib.sha256(worker_bytes).hexdigest()
    worker = job / "worker.py"
    worker.write_bytes(worker_bytes)
    try:
        child = subprocess.run([sys.executable,"-I","-B",str(worker),program.sha256,worker_hash],
            cwd=job, env={"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"},
            capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        reject("NHANES preparation exceeded its 120-second job limit")
    if child.returncode:
        reject(f"Isolated NHANES preparation failed: {child.stderr.strip().splitlines()[-1:]}")
    receipt = json.loads((job/"executed.json").read_text())
    if (receipt["code_sha256"] != program.sha256 or receipt["helper_sha256"] != worker_hash
            or digest(job/"result.parquet") != receipt["output_sha256"]):
        reject("NHANES preparation execution receipt or output hash changed")
    frame = pd.read_parquet(job/"result.parquet")
    if list(frame.columns) != program.projection:
        reject("Prepared output differs from the approved projection")
    return frame, receipt
