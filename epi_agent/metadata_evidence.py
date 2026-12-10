"""Record exactly which versioned metadata pages reached the model."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
import json

from epi_agent.protocol import serialize_tool_result


ASSESSMENT_KIND = "dataset_requirement_assessment"
RECEIPT_KIND = "metadata_delivery"
METADATA_KINDS = {"catalog_search", "table_profile", "nhanes_variable_search", "nhanes_codebook"}


def request_key(artifacts):
    for event in reversed(artifacts.get("conversation_events", [])):
        if event.get("type") in {"user", "review_decision", "clarification_exchange"} and event.get("event_id"):
            return event["event_id"]
    return "unscoped"


def records(artifacts, kind):
    # Filter envelopes first. Reading every dataset or publication would also
    # misattribute unrelated evidence to the current tool execution.
    return [entry["content"]["content"] for entry in artifacts.get("files", {}).values()
            if entry.get("kind") == kind]


def has_current_requirement_evidence(artifacts):
    key = request_key(artifacts)
    return any(p["request_key"] == key for kind in (RECEIPT_KIND, ASSESSMENT_KIND) for p in records(artifacts, kind))


def uses_assessed_clarification(tool_calls, artifacts):
    """The assessment and its clarification present availability through validated facts."""
    for call in tool_calls:
        if call["name"] == "dbrag-assess_requirements":
            return True
        if call["name"] == "general-request_clarification":
            if call["args"].get("assessment_ref") is not None or has_current_requirement_evidence(artifacts):
                return True
    return False


def source_binding_is_current(item, study):
    """Resolve the source identities carried by each metadata provider's exact artifact."""
    from epi_agent.nhanes_mcp.provider import BlackSwanSource, source_for

    content = item.content
    if item.kind == "catalog_search":
        ids = content.get("source_ids")
        if not isinstance(ids, list) or content.get("study_id") != study.study_id:
            return False
    elif item.kind == "table_profile":
        table = content.get("table_ref")
        if not isinstance(table, dict) or table.get("study_id") != study.study_id:
            return False
        ids = [table.get("source_id")]
    else:
        source = source_for(study)
        return (source is not None and content.get("cycle") in (source.cycles or (source.cycle,))
                and item.provenance.get("source_id", source.source_id) == source.for_cycle(content["cycle"]).source_id
                and study.data_sources.get(source.source_id) is source)
    return bool(ids) and all(isinstance(i, str) and i in study.data_sources
                             and not isinstance(study.data_sources[i], BlackSwanSource) for i in ids)


def _record(context, ref, study_id, page):
    store = context.artifact_store
    package_version = store.require(ref).provenance.get("package_version")
    if package_version is None:
        # The historical page was delivered, but its binding cannot certify a claim.
        page = {**page, "fields": [], "fragment_field": None, "spans": [], "terminal": False,
                "next_page": "Inspect metadata from the currently installed study package."}
    store.save_artifact(
        kind=RECEIPT_KIND,
        content={"request_key": request_key(store.snapshot()), "study_id": study_id,
                 "package_version": package_version, "source_ref": asdict(ref), **page},
        provenance={"producer": "metadata_delivery", "study_id": study_id},
    )


def record_local_page(context, result, study_id):
    """Offsets are absolute table/result positions, including definition text offsets."""
    ref, = result.artifacts
    page = json.loads(result.message)
    index = page["offset"]
    table = page.get("table_ref")
    rows = page["fields"] if "fields" in page else [hit for probe in page["probes"] for hit in probe["hits"]]
    fields = [row["field_ref"] for row in rows if row.get("field_ref")]
    start = [index, 0]
    end = [index + len(rows), 0]
    part = page.get("definition_part")
    fragment = None
    if part:
        start = [index, part["offset"]]
        end = [index + 1, 0] if part["is_last"] else [index, part["offset"] + len(part["text"])]
        fragment = part.get("reference")
    _record(context, ref, study_id, {
        "scope": ["table", table["source_id"], table["table"]] if table else ["search", ref.id],
        "scope_label": table["table"] if table else ", ".join(p["query"] for p in page.get("probes", [])),
        "start": start, "end": end, "terminal": not page["has_more"],
        "next_page": page["next_page"], "fragmented": bool(part),
        "fragment_field": fragment if fragment and "column" in fragment else None, "fields": fields,
    })
    return result


def _mcp_search_page(ref, content, shown):
    hits = shown.get("hits", {})
    fields = []
    fragmented = False
    for query, rows in hits.items():
        for row, original in zip(rows, content["hits"][query]):
            fragmented |= row != original
            if all(row.get(k) == original.get(k) for k in ("table", "column")):
                fields.append((row["table"], row["column"]))
    end = [sum(map(len, hits.values())), 0]
    complete = hits == content["hits"]
    return fields, {
        "scope": ["search", ref.id], "scope_label": ", ".join(content["hits"]),
        "start": [0, 0], "end": end, "spans": [[[0, 0], end]] if complete else [],
        "terminal": complete, "fragmented": fragmented,
        "next_page": None if complete else "Narrow the listing search or inspect matching codebooks.",
    }


def _mcp_codebook_page(source_id, content, shown, arguments):
    table = content["table"]
    book = next((b for b in shown.get("codebooks", []) if b["table"] == table), {})
    rows = book.get("fields", [])
    start = arguments.get("offset", 0)
    end = start + len(rows)
    selected = sorted(set(arguments.get("columns", [])))
    # Coordinates are (field index, value index). Only intact labels,
    # questions and code descriptions contribute coverage.
    spans = []
    value_start = arguments.get("value_offset", 0)
    for i, row in enumerate(rows, start):
        original = content["fields"][row["column"]]
        values = original.get("values") or []
        value_end = value_start + len(row["value_codes"])
        expected_codes = [{"code": str(v["code"]), "description": str(v["description"])}
                          for v in values[value_start:value_end]]
        intact = (row["label"] == (original.get("label") or "")
                  and row["question"] == (original.get("question") or "")
                  and row["value_codes"] == expected_codes)
        if intact and value_start <= len(values):
            span_end = [i + 1, 0] if value_end >= len(values) else [i, value_end]
            spans.append([[i, value_start], span_end])
    terminal = bool(book) and book.get("next_offset") is None
    fragmented = not _reaches(spans, [start, 0], [end, 0])
    next_page = None
    if fragmented or not terminal or start:
        next_page = {"next_offset": book.get("next_offset"),
                     "next_value_offsets": {r["column"]: r["next_value_offset"] for r in rows
                                            if r["next_value_offset"] is not None},
                     "guidance": "Inspect the exact field definitions and remaining codes from offset zero."}
    return [(table, row["column"]) for row in rows], {
        "scope": ["codebook", source_id, table, content["sha256"], *selected],
        "scope_label": f"{table} ({', '.join(selected)})" if selected else table,
        "start": [start, 0], "end": [end, 0], "terminal": terminal, "fragmented": fragmented,
        "spans": spans, "next_page": next_page,
    }


def record_mcp_pages(context, result, study, source, artifacts, arguments):
    """Compare the serialized model preview with the exact stored listing or codebook."""
    wire = json.loads(serialize_tool_result(result))
    for ref, content in zip(result.artifacts, artifacts, strict=True):
        shown = json.loads(wire["message"]) if asdict(ref) in wire["artifacts"] else {}
        if ref.kind == "nhanes_variable_search":
            fields, page = _mcp_search_page(ref, content, shown)
        else:
            fields, page = _mcp_codebook_page(source.source_id, content, shown, arguments)
        page["fields"] = [dict(study_id=study.study_id, source_id=source.source_id, table=t, column=c)
                          for t, c in fields]
        _record(context, ref, study.study_id, page)
    return result


def _reaches(spans, start, end):
    cursor = start
    for left, right in sorted(spans):
        if left <= cursor:
            cursor = max(cursor, right)
    return cursor >= end


def delivered_evidence(pages):
    """Return proven field identities, bounded scope labels and unresolved continuations."""
    fields = {tuple(p[k] for k in ("study_id", "source_id", "table", "column"))
              for page in pages for p in page["fields"]}
    scopes = defaultdict(list)
    fragments = defaultdict(list)
    for page in pages:
        scopes[tuple(page["scope"])].append(page)
        if part := page.get("fragment_field"):
            identity = tuple(part[k] for k in ("study_id", "source_id", "table", "column"))
            fragments[(page["source_ref"]["id"], page["start"][0], identity)].append(page)
    for (_, index, identity), parts in fragments.items():
        if _reaches([(p["start"], p["end"]) for p in parts], [index, 0], [index + 1, 0]):
            fields.add(identity)
    incomplete = []
    for scope_pages in scopes.values():
        spans = [span for p in scope_pages for span in p.get("spans", [[p["start"], p["end"]]])]
        if not any(p["terminal"] and _reaches(spans, [0, 0], p["end"]) for p in scope_pages):
            incomplete.append({"scope": scope_pages[0]["scope_label"],
                               "continuation": next((p["next_page"] for p in reversed(scope_pages)
                                                     if p["next_page"]), "Read the earlier metadata pages.")})
    return fields, list(dict.fromkeys(p["scope_label"] for p in pages)), incomplete
