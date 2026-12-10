"""Parse reviewed canonical and structured filters into literal-only Python comparisons."""
from __future__ import annotations

import math
import re

from sqlglot import exp, parse
from sqlglot.errors import ParseError

from .transform import check_value, reject


def _literal(value):
    if type(value) in (int, float) and math.isfinite(value):
        return value
    if type(value) is str and len(value) <= 256:
        return value
    reject("Filter values must be finite numbers or short strings")


def _scalar(node):
    if isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal) and node.this.is_number:
        return -_scalar(node.this)
    if not isinstance(node, exp.Literal):
        reject("A filter value must be a literal")
    if node.is_string:
        return _literal(node.this)
    return _literal(int(node.this) if re.fullmatch(r"[0-9]+", node.this) else float(node.this))


def predicates(filters, source, books, *, only_table=None, frame="joined"):
    expressions, observed = [], set()

    def reference(ref):
        t, c = ref.get("table"), ref.get("column")
        if (ref.get("source", source) != source or t not in books or c not in books[t]["fields"]
                or (only_table and only_table != t)):
            reject(f"{t}.{c} is outside the inspected cycle codebooks")
        return t, c

    def comparison(key, operator, values):
        table, column = key
        observed.add(key)
        for value in values:
            _literal(value)
            check_value(books[table]["fields"][column], operator, value)
        return f"compare({frame}[{(table + '.' + column)!r}], {operator!r}, {values!r})"

    def canonical(node, declared, used):
        typ = type(node)
        if typ is exp.Paren:
            return canonical(node.this, declared, used)
        if typ in (exp.And, exp.Or):
            op = "&" if typ is exp.And else "|"
            return f"({canonical(node.this, declared, used)} {op} {canonical(node.expression, declared, used)})"
        if typ is exp.Not:
            return f"(~{canonical(node.this, declared, used)})"
        operators = {exp.EQ:"=", exp.NEQ:"<>", exp.LT:"<", exp.LTE:"<=", exp.GT:">",
                     exp.GTE:">=", exp.ILike:"ILIKE", exp.In:"IN", exp.Is:"IS NULL", exp.Between:"BETWEEN"}
        if typ not in operators or not isinstance(node.this, exp.Column) or node.this.db or node.this.catalog:
            reject("Use reviewed comparisons, IN, BETWEEN, IS NULL and AND/OR/NOT in canonical filters")
        col = node.this
        matches = [(t,c) for t,c in declared if col.name.casefold()==c.casefold()
                   and (not col.table or col.table.casefold()==t.casefold())]
        if len(matches) != 1:
            reject("Ambiguous or undeclared canonical filter column")
        key, = matches
        used.add(key)
        if typ is exp.Is:
            if not isinstance(node.expression, exp.Null):
                reject("Only IS [NOT] NULL tests are supported")
            values = []
        elif typ is exp.In:
            if node.args.get("query") or not 1 <= len(node.expressions) <= 128:
                reject("IN requires one to 128 literal values")
            values = [_scalar(v) for v in node.expressions]
        elif typ is exp.Between:
            if node.args.get("symmetric"):
                reject("Symmetric BETWEEN is unsupported")
            values = [_scalar(node.args[k]) for k in ("low","high")]
        else:
            values = [_scalar(node.expression)]
        return comparison(key, operators[typ], values)

    for item in filters:
        if set(item) - {"description","predicate","referenced_columns","value_constraints"}:
            reject("Unsupported row filter fields")
        refs = item.get("referenced_columns") or []
        if any(set(ref) - {"source","table","column"} for ref in refs):
            reject("Unsupported filter column reference")
        declared = {reference(ref) for ref in refs}
        constraints = item.get("value_constraints") or []
        if raw := item.get("predicate"):
            if not declared or constraints or len(raw) > 4000:
                reject("Supply a bounded canonical predicate and its exact referenced_columns")
            try:
                trees = parse(raw, dialect="duckdb")
            except ParseError:
                reject("Malformed canonical filter predicate")
            if len(trees) != 1 or trees[0] is None or sum(1 for _ in trees[0].walk()) > 150:
                reject("Expected one bounded predicate")
            used = set()
            expressions.append(canonical(trees[0], declared, used))
            if used != declared:
                reject("Canonical filter referenced_columns must exactly match all predicate fields")
            continue
        if not constraints or (declared and declared != {reference(v) for v in constraints}):
            reject("Give every filter explicit value_constraints matching the referenced columns")
        for constraint in constraints:
            if set(constraint) - {"source","table","column","operator","value","values"}:
                reject("Unsupported value constraint fields")
            key = reference(constraint)
            op = str(constraint.get("operator", "")).strip().upper()
            op = {"==":"=","!=":"<>"}.get(op, op)
            if op in {"IS NULL","IS NOT NULL"}:
                if constraint.get("value") is not None or "values" in constraint:
                    reject("NULL checks do not accept a value")
                values = []
            elif op in {"IN","NOT IN"}:
                values = constraint.get("values")
                if "value" in constraint or not isinstance(values,list) or not 1 <= len(values) <= 128:
                    reject("IN requires one to 128 literal values")
            elif op in {"=","<>","<","<=",">",">=","ILIKE"} and "value" in constraint and "values" not in constraint:
                values = [constraint["value"]]
            else:
                reject("Unsupported reviewed filter operator or values")
            expressions.append(comparison(key, op, values))
    return " & ".join(f"({e})" for e in expressions), observed
