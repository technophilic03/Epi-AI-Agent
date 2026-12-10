"""Extraction-only stdio facade over the pinned Black Swan NHANES catalog."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
from importlib.util import find_spec, module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import re
from shutil import copyfileobj
from tempfile import NamedTemporaryFile, TemporaryDirectory

import pandas as pd
import pyarrow as pa
from mcp.server.fastmcp import FastMCP

from epi_agent.nhanes_mcp.listing_cache import variable_list

# Upstream resolves a base name to several candidates, including two distinct
# CDC files in 1999-2000. Give this isolated server its own module globals so
# both upstream readers open only the physical filename chosen in the review.
_catalog_spec = find_spec("integrations.nhanes_mcp.vendor.nhanes_mcp.catalog")
def _load_catalog():
    spec = spec_from_file_location(__name__ + "._exact_catalog", _catalog_spec.origin)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


catalog = _load_catalog()
conventional_names = catalog.candidate_names


def _selected_name(table: str, cycle: str) -> list[str]:
    check_table(cycle, table)
    return [table]


UPSTREAM = "d3bbbabe9454fec2e68a15c6f46136e386a9154e"
server = FastMCP("Black Swan NHANES extraction")


def check_cycle(cycle: str) -> None:
    catalog.check_cycle(cycle)
    if cycle != os.environ.get("EPI_NHANES_SESSION_CYCLE", cycle):
        raise ValueError("Cycle differs from the bound study")


def check_table(cycle: str, table: str) -> None:
    check_cycle(cycle)
    if not re.fullmatch(r"[A-Z][A-Z0-9_]{0,39}", table) or table not in conventional_names(table, cycle):
        raise ValueError("Use the exact CDC table name for this cycle")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def _source_snapshot(table: str, cycle: str, extension: str, *, invalid_checksum=None):
    """Decode and hash a single private copy even if a shared cache path is replaced."""
    cached = catalog.CACHE / cycle / f"{table}.{extension}"
    cached.parent.mkdir(parents=True, exist_ok=True)
    candidates = []
    if extension == "xpt" and catalog.LOCAL_DATA:
        for suffix in ("xpt", "XPT"):
            candidates.append((Path(catalog.LOCAL_DATA) / f"{table}.{suffix}", "operator_file"))
    candidates.append((cached, "upstream_cache"))
    with cached.with_suffix("." + extension + ".lock").open("a+b") as lock, TemporaryDirectory(dir=os.environ.get("EPI_NHANES_JOB")) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        root = Path(tmp)
        path = root / cycle / f"{table}.{extension}"
        path.parent.mkdir()
        for source_path, kind in candidates:
            try:
                stream = source_path.open("rb")
            except FileNotFoundError:
                continue
            with stream:
                if invalid_checksum and kind == "upstream_cache":
                    if hashlib.file_digest(stream, "sha256").hexdigest() == invalid_checksum:
                        continue
                    stream.seek(0)
                with path.open("xb") as target:
                    copyfileobj(stream, target)
            acquisition = {"kind": kind, "filename": source_path.name}
            break
        else:
            data, url = catalog._get(catalog._urls(table, cycle, extension))
            path.write_bytes(data)
            acquisition = {"kind": "cdc_download", "url": url}
        path.chmod(0o400)
        reader = _load_catalog()
        reader.CACHE = root
        reader.LOCAL_DATA = None
        reader.candidate_names = _selected_name
        yield reader, digest(path), acquisition
        # Publish only after the reader has parsed and verified this exact snapshot.
        if acquisition["kind"] == "cdc_download":
            pending_path = None
            try:
                with NamedTemporaryFile(dir=cached.parent, delete=False) as pending, path.open("rb") as validated:
                    pending_path = Path(pending.name)
                    copyfileobj(validated, pending)
                    pending.flush()
                    os.fsync(pending.fileno())
                pending_path.replace(cached)
            finally:
                if pending_path:
                    pending_path.unlink(missing_ok=True)


@server.tool()
def table_codebook(cycle: str, table: str) -> dict:
    """Read CDC metadata without opening a participant file."""
    check_table(cycle, table)
    invalid = {}
    for attempt in range(2):
        with _source_snapshot(table, cycle, "htm", **invalid) as (reader, checksum, acquisition):
            try:
                fields = reader.codebook(table, cycle)
                if not fields:
                    raise ValueError(f"No exact CDC codebook for {table}")
            except (ValueError, UnicodeError) as error:
                if attempt or acquisition["kind"] != "upstream_cache":
                    raise ValueError(f"Invalid {cycle} {table} codebook: {error}") from error
                invalid = {"invalid_checksum": checksum}
                continue
            break
    return {"cycle": cycle, "table": table, "fields": fields, "sha256": checksum, "acquisition": acquisition,
            "canonical_url": catalog._urls(table, cycle, "htm")[0], "upstream": UPSTREAM}


@server.tool()
def search_variables(cycle: str, queries: list[str], limit: int = 8) -> dict:
    """Search public CDC variable listings across all NHANES components."""
    check_cycle(cycle)
    if not 1 <= len(queries) <= 8 or not 1 <= limit <= 20 or any(len(q) > 160 for q in queries):
        raise ValueError("Provide one to eight short catalog queries")
    rows = []
    for component in catalog.COMPONENTS:
        listing = variable_list(cycle, component, cache=catalog.CACHE, load_catalog=_load_catalog)
        for item in listing.fillna("").to_dict("records"):
            table = str(item.get("file", "")).upper()
            if table not in conventional_names(table, cycle):
                continue
            rows.append({"table": table, "column": str(item.get("variable", "")),
                         "label": str(item.get("description", "")), "description": str(item.get("file_description", ""))})
    hits = {}
    for query in queries:
        terms = set(re.findall(r"[a-z0-9_]+", query.lower()))
        ranked = []
        for row in rows:
            variable = row["column"].lower()
            label = row["label"].lower()
            words = set(re.findall(r"[a-z0-9_]+", label))
            score = (20 * (variable in terms) + 8 * (query.lower() in label) + 4 * len(terms & words)
                     + len(terms & set(re.findall(r"[a-z0-9_]+", row["description"].lower()))))
            if score:
                ranked.append((score, row))
        hits[query] = [row for _, row in sorted(ranked, key=lambda hit: -hit[0])[:limit]]
    return {"cycle": cycle, "hits": hits}


def export_source(table: str) -> dict:
    """Export just the columns authorized by the parent process's job manifest."""
    job = Path(os.environ["EPI_NHANES_JOB"])
    manifest = json.loads((job / "approved.json").read_text())
    cycle = manifest["cycle"]
    check_table(cycle, table)
    allowed = manifest["tables"][table]
    # Preflight every reviewed source before acquiring the first participant row.
    for release, checks in manifest.get("cycle_codebooks", {}).items():
        catalog.check_cycle(release)
        for name, checksum in checks.items():
            if not re.fullmatch(r"[A-Z][A-Z0-9_]{0,39}", name) or name not in conventional_names(name, release):
                raise ValueError("Invalid physical table in approved pooled release")
            path = catalog.CACHE / release / f"{name}.htm"
            if not path.is_file() or digest(path) != checksum:
                raise ValueError(f"Reviewed {release} {name} codebook changed")
    for approved_table, selection in manifest["tables"].items():
        check_table(cycle, approved_table)
        path = catalog.CACHE / cycle / f"{approved_table}.htm"
        if not path.is_file() or digest(path) != selection["codebook_sha256"]:
            raise ValueError(f"Reviewed {approved_table} codebook changed")
    book = table_codebook(cycle, table)
    if book["sha256"] != allowed["codebook_sha256"]:
        raise ValueError(f"Reviewed {table} codebook changed")
    if not set(allowed["columns"]) <= set(book["fields"]):
        raise ValueError("Requested columns are absent from the reviewed codebook")
    invalid = {}
    for attempt in range(2):
        with _source_snapshot(table, cycle, "xpt", **invalid) as (reader, checksum, acquisition):
            try:
                frame, info = reader.load_xpt(table, cycle)
                if info["file"] != table or not set(allowed["columns"]) <= set(frame.columns):
                    raise ValueError("Participant file is missing a required physical table or field")
            except (EOFError, ValueError, UnicodeError) as error:
                if attempt or acquisition["kind"] != "upstream_cache":
                    raise ValueError(f"Invalid required {cycle} {table} participant file: {error}") from error
                invalid = {"invalid_checksum": checksum}
                continue
            break
    path = job / f"{table}.parquet"
    selected = frame.loc[:, allowed["columns"]].copy()
    # SAS character missing values are blank-padded. Keep nonblank codes verbatim
    # and use nullable strings so Parquet and grouped MIN/MAX preserve missingness.
    for column in selected.select_dtypes(include=["object", "string"]):
        series = selected[column]
        physical_type = pd.api.types.infer_dtype(series, skipna=True)
        if physical_type in {"date", "time"}:
            # Carry the native Arrow type through joins and all-missing projections.
            selected[column] = pd.arrays.ArrowExtensionArray(pa.Array.from_pandas(series))
            continue
        if physical_type == "bytes":
            series = series.str.decode("latin-1")  # pandas XPORT fallback returns SAS bytes
        elif physical_type != "string":
            continue
        text = series.astype("string")
        selected[column] = text.mask(text.str.fullmatch(" *"))
    selected.to_parquet(path, index=False)
    from importlib.metadata import version
    return {"cycle": cycle, "table": table, "columns": allowed["columns"], "raw_rows": len(frame),
            "parquet_sha256": digest(path), "parser_versions": {p: version(p) for p in ("pandas","pyreadstat")},
            "xpt_sha256": checksum, "codebook_sha256": book["sha256"],
            "acquisition": acquisition, "canonical_url": catalog._urls(table, cycle, "xpt")[0], "upstream": UPSTREAM}


if __name__ == "__main__":
    if os.environ.get("EPI_NHANES_JOB"):
        server.tool()(export_source)
    server.run(transport="stdio")
