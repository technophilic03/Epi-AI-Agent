"""Compile the reviewed participant-level plan into a closed subset of DuckDB SQL."""
from __future__ import annotations

from collections import defaultdict
import math
import re

from epi_agent.db_rag import tools as db
from epi_agent.protocol import ToolExecutionError


def reject(message):
    raise ToolExecutionError("NHANES_PLAN_UNSUPPORTED", message, recoverable=True)


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,79}", value):
        reject(f"Invalid table, column or output identifier: {value!r}")
    return f'"{value}"'


def literal(value):
    if type(value) in (float, int) and math.isfinite(value):
        return str(value)
    if isinstance(value, str) and len(value) <= 256:
        return "'" + value.replace("'", "''") + "'"
    reject("Filter values must be finite numbers or short strings")


def check_value(book, operator, value):
    entries = book.get("values") or []
    numbers = {float(v["code"]) for v in entries if re.fullmatch(r"-?\d+(\.\d+)?", str(v["code"]))}
    # CDC uses descriptive ranges for measurements and unenumerated strings.
    is_coded = entries and all(v["code"] == "." or re.fullmatch(r"-?\d+(\.\d+)?", str(v["code"])) for v in entries)
    if is_coded and operator in {"=", "<>", "IN", "NOT IN"}:
        try:
            valid = float(value) in numbers
        except (TypeError, ValueError):
            valid = False
        if not valid:
            reject(f"Value {value!r} does not appear in the reviewed CDC value codes")


def predicate_sql(item, source, books, aliases, only_table):
    from sqlglot import exp, parse
    from sqlglot.errors import ParseError

    refs = set()
    for reference in item.get("referenced_columns", []):
        table, column = reference.get("table"), reference.get("column")
        if (reference.get("source", source) != source or table not in books or column not in books[table]["fields"]
                or only_table and table != only_table):
            reject("Canonical filter reference is outside the reviewed source")
        refs.add((table, column))
    raw = item["predicate"]
    if not refs or len(raw) > 4000:
        reject("Supply exact referenced_columns and a bounded canonical predicate")
    try:
        trees = parse(raw, dialect="duckdb")
    except ParseError:
        reject("Malformed reviewed filter predicate")
    if len(trees) != 1 or trees[0] is None or sum(1 for _ in trees[0].walk()) > 150:
        reject("Expected one bounded predicate")
    observed = set()
    def column(node):
        if not isinstance(node, exp.Column) or node.db or node.catalog:
            reject("Each comparison must refer to one reviewed column")
        matches = [(t, c) for t, c in refs if c.casefold() == node.name.casefold() and
                   (not node.table or t.casefold() == node.table.casefold())]
        if len(matches) != 1:
            reject("Ambiguous or undeclared canonical filter column")
        table, name = matches[0]
        observed.add((table, name))
        return identifier(aliases.get(table, table)) + "." + identifier(name), books[table]["fields"][name]

    def scalar(node):
        if isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal) and node.this.is_number:
            return -scalar(node.this)
        if not isinstance(node, exp.Literal):
            reject("A filter value must be a literal")
        if node.is_string:
            return node.this
        try:
            return int(node.this) if re.fullmatch(r"[0-9]+", node.this) else float(node.this)
        except ValueError:
            reject("Invalid numeric filter literal")

    ops = {exp.EQ: "=", exp.NEQ: "<>", exp.LT: "<", exp.LTE: "<=", exp.GT: ">", exp.GTE: ">=", exp.ILike: "ILIKE"}
    def render(node):
        typ = type(node)
        if typ is exp.Paren:
            return "(" + render(node.this) + ")"
        if typ in (exp.And, exp.Or):
            op = "AND" if typ is exp.And else "OR"
            return f"({render(node.this)} {op} {render(node.expression)})"
        if typ is exp.Not:
            return "(NOT " + render(node.this) + ")"
        if typ not in {*ops, exp.In, exp.Is, exp.Between}:
            reject("Use comparisons, IN, BETWEEN, IS NULL and AND/OR/NOT in canonical filters")
        left, book = column(node.this)
        if typ is exp.Is:
            if not isinstance(node.expression, exp.Null):
                reject("Only IS [NOT] NULL tests are supported")
            return f"{left} IS NULL"
        if typ is exp.In:
            if node.args.get("query") or not 1 <= len(node.expressions) <= 128:
                reject("IN requires one to 128 literal values")
            values = [scalar(v) for v in node.expressions]
            for v in values:
                check_value(book, "IN", v)
            return f"{left} IN ({', '.join(literal(v) for v in values)})"
        if typ is exp.Between:
            if node.args.get("symmetric"):
                reject("Symmetric BETWEEN is unsupported")
            return f"{left} BETWEEN {literal(scalar(node.args['low']))} AND {literal(scalar(node.args['high']))}"
        value = scalar(node.expression)
        check_value(book, ops[typ], value)
        return f"{left} {ops[typ]} {literal(value)}"

    result = render(trees[0])
    if observed != refs:
        reject("Canonical filter referenced_columns must exactly match all predicate fields")
    return result, observed


def filters_sql(filters, source, books, *, only_table=None, aliases=None):
    aliases = aliases or {}
    expressions = []
    fields = set()
    for item in filters:
        if not isinstance(item, dict) or set(item) - {"description", "predicate", "referenced_columns", "value_constraints"}:
            reject("Unsupported row filter fields; express every condition in an explicit reviewed predicate or value constraint")
        refs = item.get("referenced_columns") or []
        for ref in refs:
            if not isinstance(ref, dict) or set(ref) - {"source", "table", "column"}:
                reject("Unsupported filter column reference")
        constraints = item.get("value_constraints") or []
        if item.get("predicate"):
            if constraints:
                reject("Use either canonical predicate with exact referenced_columns or structured value_constraints")
            expression, observed = predicate_sql(item, source, books, aliases, only_table)
            expressions.append("(" + expression + ")")
            fields.update(observed)
            continue
        if not constraints:
            reject("Give every row filter explicit value_constraints")
        parts = []
        if refs:
            declared = {(ref.get("source", source), ref.get("table"), ref.get("column")) for ref in refs}
            applied = {(v.get("source", source), v.get("table"), v.get("column")) for v in constraints}
            if declared != applied:
                reject("Filter references must exactly identify the fields in its value constraints")
        for constraint in constraints:
            if not isinstance(constraint, dict) or set(constraint) - {"source", "table", "column", "operator", "value", "values"}:
                reject("Unsupported value constraint fields")
            table, column = constraint.get("table"), constraint.get("column")
            if constraint.get("source", source) != source or only_table and table != only_table:
                reject("Filter refers outside its approved source or reduction")
            if table not in books or column not in books[table]["fields"]:
                reject("Filter field is absent from the source codebook")
            field = identifier(aliases.get(table, table)) + "." + identifier(column)
            fields.add((table, column))
            operator = str(constraint.get("operator", "")).strip().upper()
            operator = {"==": "=", "!=": "<>"}.get(operator, operator)
            if operator in {"IS NULL", "IS NOT NULL"}:
                if constraint.get("value") is not None or "values" in constraint:
                    reject("NULL checks do not accept a value")
                parts.append(f"{field} {operator}")
                continue
            if operator not in {"=", "<>", ">", ">=", "<", "<=", "IN", "NOT IN", "ILIKE"}:
                reject("Unsupported reviewed filter operator")
            multiple = operator in {"IN", "NOT IN"}
            key = "values" if multiple else "value"
            if key not in constraint or ("value" in constraint and "values" in constraint):
                reject("Use values for IN/NOT IN and value for comparisons")
            values = constraint[key] if multiple else [constraint[key]]
            if not isinstance(values, list) or not 1 <= len(values) <= 128:
                reject("Expected one to 128 filter values")
            for value in values:
                check_value(books[table]["fields"][column], operator, value)
            literals = ", ".join(literal(value) for value in values)
            parts.append(f"{field} {operator} " + ("(" + literals + ")" if multiple else literals))
        expressions.extend(parts)
    return " AND ".join(expressions), fields


def compile_plan(plan, source, books, *, allow_legacy_seqn_outputs=False):
    if plan.unresolved or not any(concept.fields for concept in plan.concepts):
        reject("Resolve the scientific choices and include a requested output before review")
    identifiers = [f for f in plan.required_fields if f.column == "SEQN"]
    if len(identifiers) != 1 or len(plan.required_fields) != 1:
        reject("Use one canonical SEQN required field for participant grain")
    if not allow_legacy_seqn_outputs and any(
        field.column == "SEQN" for concept in plan.concepts for field in concept.fields
    ):
        reject(
            "Remove SEQN from concept fields. Keep a single SEQN in required_fields "
            "and declare SEQN join keys in operations."
        )
    columns = db._plan_output_fields(plan)
    anchor = identifiers[0].table
    refs = db._plan_reference_keys(plan)
    needed = defaultdict(set)
    for source_id, table, column in refs:
        if source_id != source or table not in books or column not in books[table]["fields"]:
            reject(f"{source_id}.{table}.{column} is outside the inspected cycle codebooks")
        identifier(table)
        identifier(column)
        needed[table].add(column)
    if len({(f.output_column or f.column).casefold() for f in columns}) != len(columns):
        reject("Each selected output must have a unique name")
    if any(f.aggregation for f in columns):
        reject("Declare within-participant aggregation once in reductions")
    aliases = {r.table: "reduced_" + r.table for r in plan.reductions}
    where, filter_fields = filters_sql(plan.filters, source, books, aliases=aliases)
    for table, column in filter_fields:
        if table in aliases and column != "SEQN":
            reject("An outer cohort filter cannot use raw or repurposed fields of a reduced table; apply record conditions inside a reduction or retain a separate raw source.")
        needed[table].add(column)
    ctes, aliases, derived = [], {}, {}
    for r in plan.reductions:
        t = r.table
        if r.source != source or t not in needed or t in aliases or r.order_by or r.tie_breakers:
            reject("Use one exact within-participant reduction per source table")
        if [(v.source, v.table, v.column) for v in r.group_by] != [(source, t, "SEQN")]:
            reject("A repeated source must be grouped by its own SEQN")
        projections = [identifier(t) + '."SEQN"']
        reduced_fields = {"SEQN"}
        predicate, matched = filters_sql(r.filters, source, books, only_table=t)
        if r.strategy == "any_match":
            if len(matched) != 1 or r.aggregates:
                reject("any_match requires conditions on exactly one field and no aggregates")
            _, col = next(iter(matched))
            projections.append(f"MAX(CASE WHEN {predicate} THEN 1 ELSE 0 END) AS {identifier(col)}")
            reduced_fields.add(col)
            derived[t, col] = f"Indicator of any source record matching {predicate}"
        elif r.strategy == "aggregate" and r.aggregates and not r.filters:
            for agg in r.aggregates:
                f = agg.field
                if (f.source, f.table) != (source, t) or f.column in reduced_fields:
                    reject("Aggregate each approved repeated-table field at most once")
                projections.append(f"{agg.function.upper()}({identifier(t)}.{identifier(f.column)}) AS {identifier(f.column)}")
                reduced_fields.add(f.column)
                derived[t, f.column] = f"{agg.function} per participant"
        else:
            reject("Supported reductions are aggregate and any_match")
        if any(f.table == t and f.column not in reduced_fields for f in columns):
            reject("Every output of a repeated source must be grouped or reduced")
        alias = "reduced_" + t
        aliases[t] = alias
        ctes.append(f"{identifier(alias)} AS (SELECT {', '.join(projections)} FROM {identifier(t)} GROUP BY {identifier(t)}.\"SEQN\")")
    relation = lambda table: identifier(aliases.get(table, table))
    seen = {anchor}
    joins = []
    for op in plan.operations:
        if op.name.lower() != "join":
            reject("Only joins belong in operations. Express projection through selected fields, cohort constraints in filters, and per-person summaries in reductions.")
        if op.source != source or op.join_type not in {"left", "inner"}:
            reject("Specify joins as ordered inner or left SEQN joins starting from the required identifier's table")
        left, right = op.left_table, op.right_table
        keys = {(source, left, "SEQN"), (source, right, "SEQN")}
        if (op.model_extra or op.relationship_artifact_id or op.relationship_artifact_version
                or any((ref.source, ref.table, ref.column) not in keys for ref in op.field_refs)):
            reject("A Black Swan join supports only the two documented SEQN endpoints. Put other conditions in the reviewed filters.")
        if left not in seen or right in seen or right not in needed or [(p.left_column, p.right_column) for p in op.key_pairs] != [("SEQN", "SEQN")]:
            reject("Each reviewed join must connect one new table by its documented SEQN")
        joins.append(f"{op.join_type.upper()} JOIN {relation(right)} ON {relation(left)}.\"SEQN\" = {relation(right)}.\"SEQN\"")
        seen.add(right)
    if seen != set(needed):
        reject("Every referenced table must be connected by an explicit SEQN join")
    if any("SEQN" not in books[t]["fields"] for t in seen):
        reject("A referenced table has no documented participant key")
    outputs = [f"{relation(f.table)}.{identifier(f.column)} AS {identifier(f.output_column or f.column)}" for f in columns]
    sql = (("WITH " + ", ".join(ctes) + " ") if ctes else "") + "SELECT " + ", ".join(outputs)
    sql += " FROM " + relation(anchor) + (" " + " ".join(joins) if joins else "") + (" WHERE " + where if where else "")
    return sql, dict(needed), derived
