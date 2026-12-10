import fcntl
import multiprocessing
from pathlib import Path
import pickle
from types import SimpleNamespace

import pandas as pd
import pytest


CYCLE = "2017-2018"
COMPONENT = "Demographics"
DEADLINE = 15


def frame(cycle=CYCLE, component=COMPONENT):
    return pd.DataFrame({
        "variable": ["RIDAGEYR", "RIAGENDR"],
        "description": ["Age in years", "Gender"],
        "file": ["DEMO_J", "DEMO_J"],
        "file_description": ["Demographic Variables", "Demographic Variables"],
        "component": [component, component],
        "cycle": [cycle, cycle],
    })


def listing_path(cache, cycle=CYCLE, component=COMPONENT):
    return cache / "listings" / f"vars_{cycle}_{component}.pkl"


def cached_listing(cache, loader, cycle=CYCLE, component=COMPONENT):
    from epi_agent.nhanes_mcp.listing_cache import variable_list

    return variable_list(cycle, component, cache=cache, load_catalog=loader)


def unexpected_loader():
    pytest.fail("Tried to load upstream for this lookup")


def test_facade_recovers_interrupted_listing_and_keeps_search_response(tmp_path, monkeypatch):
    monkeypatch.setenv("NHANES_MCP_CACHE", str(tmp_path))
    from epi_agent.nhanes_mcp import server

    shared = listing_path(tmp_path)
    shared.parent.mkdir()
    shared.touch()
    monkeypatch.setattr(server.catalog, "CACHE", tmp_path)
    monkeypatch.setattr(server.catalog, "COMPONENTS", [COMPONENT])
    upstream_loader = server._load_catalog
    headers = ["Variable Name", "Variable Description", "Data File Name", "Data File Description"]
    html = frame().iloc[:, :4].set_axis(headers, axis=1).to_html(index=False).encode()

    def load_catalog():
        reader = upstream_loader()

        def download(urls):
            assert reader.CACHE != tmp_path
            assert shared.read_bytes() == b""
            return html, urls[0]

        reader._get = download
        return reader

    monkeypatch.setattr(server, "_load_catalog", load_catalog)
    result = server.search_variables(CYCLE, ["RIDAGEYR", "RIAGENDR"])
    pd.testing.assert_frame_equal(pd.read_pickle(shared), frame())
    assert result == {
        "cycle": CYCLE,
        "hits": {
            "RIDAGEYR": [{"column": "RIDAGEYR", "label": "Age in years", "table": "DEMO_J", "description": "Demographic Variables"}],
            "RIAGENDR": [{"column": "RIAGENDR", "label": "Gender", "table": "DEMO_J", "description": "Demographic Variables"}],
        },
    }


def test_valid_warm_listing_is_not_rewritten(tmp_path):
    path = listing_path(tmp_path)
    path.parent.mkdir()
    expected = frame().assign(**{"Use Constraints": ["None", "None"]})
    expected.to_pickle(path)
    before = path.stat()
    pd.testing.assert_frame_equal(cached_listing(tmp_path, unexpected_loader), expected)
    after = path.stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)


@pytest.mark.parametrize("bad_listing", [
    b"bad pickle",
    b"\x80\xff",
    {"variable": ["RIDAGEYR"]},
    frame().drop(columns="file_description"),
    frame().rename(columns={"description": "file"}),
    frame().iloc[:0],
    frame(cycle="2015-2016"),
    frame(component="Dietary"),
    frame().assign(cycle=pd.Series([CYCLE, pd.NA], dtype="string")),
], ids=["decode", "protocol", "type", "columns", "duplicate", "empty", "cycle", "component", "null-cycle"])
def test_invalid_cached_listing_is_replaced(tmp_path, bad_listing):
    path = listing_path(tmp_path)
    path.parent.mkdir()
    if isinstance(bad_listing, bytes):
        path.write_bytes(bad_listing)
    else:
        pd.to_pickle(bad_listing, path)
    expected = frame()
    reader = SimpleNamespace(variable_list=lambda cycle, component: expected)
    pd.testing.assert_frame_equal(cached_listing(tmp_path, lambda: reader), expected)
    pd.testing.assert_frame_equal(pd.read_pickle(path), expected)


@pytest.mark.parametrize("damage", ["utf8", "frame-length"])
def test_rebuilds_listing_with_damaged_pickle_bytes(tmp_path, damage):
    expected = frame()
    path = listing_path(tmp_path)
    path.parent.mkdir()
    payload = pickle.dumps(expected, protocol=4)
    if damage == "utf8":
        assert payload.count(b"Age in years") == 1
        payload = payload.replace(b"Age in years", b"\xffge in years")
    else:
        header = pickle.PROTO + b"\x04" + pickle.FRAME
        assert payload.startswith(header)
        offset = len(header)
        payload = header + b"\xff" * 8 + payload[offset + 8:]
    path.write_bytes(payload)

    reader = SimpleNamespace(variable_list=lambda cycle, component: expected)
    pd.testing.assert_frame_equal(cached_listing(tmp_path, lambda: reader), expected)
    pd.testing.assert_frame_equal(pd.read_pickle(path), expected)


def test_filesystem_error_reading_cache_propagates(tmp_path):
    path = listing_path(tmp_path)
    path.mkdir(parents=True)
    with pytest.raises(IsADirectoryError):
        cached_listing(tmp_path, unexpected_loader)


def test_cache_read_permission_error_propagates(tmp_path, monkeypatch):
    path = listing_path(tmp_path)
    path.parent.mkdir()
    frame().to_pickle(path)
    real_open = Path.open

    def access_denied(target, *args, **kwargs):
        if target == path:
            raise PermissionError("cannot read published listing")
        return real_open(target, *args, **kwargs)

    monkeypatch.setattr(Path, "open", access_denied)
    with pytest.raises(PermissionError, match="cannot read published listing"):
        cached_listing(tmp_path, unexpected_loader)


@pytest.mark.parametrize("error", [
    RuntimeError("unexpected decoder failure"),
    ValueError("unexpected decoder failure"),
    OverflowError("unexpected decoder failure"),
    UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"),
], ids=["runtime", "value", "overflow", "unrelated-utf8"])
def test_unexpected_decode_error_propagates(tmp_path, monkeypatch, error):
    path = listing_path(tmp_path)
    path.parent.mkdir()
    frame().to_pickle(path)

    def broken_reader(*args, **kwargs):
        raise error

    monkeypatch.setattr(pd, "read_pickle", broken_reader)
    with pytest.raises(type(error)) as raised:
        cached_listing(tmp_path, unexpected_loader)
    assert raised.value is error


@pytest.mark.parametrize("failure", ["download", "schema", "write", "fsync", "replace"])
def test_failed_population_releases_lock_and_cleans_private_paths(tmp_path, monkeypatch, failure):
    from epi_agent.nhanes_mcp import listing_cache

    path = listing_path(tmp_path)
    path.parent.mkdir()
    path.write_bytes(b"")
    reader = SimpleNamespace()

    def download(cycle, component):
        assert reader.CACHE != tmp_path
        (reader.CACHE / "upstream-pending").write_bytes(b"partial")
        if failure == "download":
            raise RuntimeError("download failed")
        if failure == "schema":
            return frame(component="Laboratory")
        return frame()

    def write_error(value, stream, *args, **kwargs):
        stream.write(b"partial")
        raise OSError("write failed")

    def fail(*args):
        raise OSError(f"{failure} failed")

    reader.variable_list = download
    with monkeypatch.context() as patch:
        if failure == "write":
            patch.setattr(listing_cache.pickle, "dump", write_error)
        elif failure in {"fsync", "replace"}:
            patch.setattr(listing_cache.os, failure, fail)
        error_type = {"download": RuntimeError, "schema": ValueError}.get(failure, OSError)
        message = "listing" if failure == "schema" else f"{failure} failed"
        with pytest.raises(error_type, match=message):
            cached_listing(tmp_path, lambda: reader)

    assert path.read_bytes() == b""
    assert not reader.CACHE.exists()
    lock, = set(path.parent.iterdir()) - {path}
    assert lock.is_file()
    inode = lock.stat().st_ino
    with lock.open("rb") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    good_reader = SimpleNamespace(variable_list=lambda cycle, component: frame())
    pd.testing.assert_frame_equal(cached_listing(tmp_path, lambda: good_reader), frame())
    assert lock.stat().st_ino == inode


def populate(cache, cycle, component, paused=None, resume=None, private_dir=None):
    from epi_agent.nhanes_mcp import listing_cache

    reader = SimpleNamespace(variable_list=lambda cycle, component: frame(cycle, component))
    if private_dir is not None:
        # A force-killed test process cannot run TemporaryDirectory cleanup.
        import tempfile
        tempfile.tempdir = str(private_dir)

    if paused is not None:
        dump = pickle.dump

        def paused_dump(value, stream, *args, **kwargs):
            stream.write(b"partial")
            stream.flush()
            paused.set()
            assert resume.wait(DEADLINE)
            stream.seek(0)
            stream.truncate()
            dump(value, stream, *args, **kwargs)

        listing_cache.pickle.dump = paused_dump

    pd.testing.assert_frame_equal(cached_listing(cache, lambda: reader, cycle, component), frame(cycle, component))


def read_while_locked(cache, blocked):
    # Confirm the follower reached the held lock, without relying on its startup speed.
    flock = fcntl.flock

    def observe_lock(handle, operation):
        try:
            flock(handle, operation | fcntl.LOCK_NB)
        except BlockingIOError:
            blocked.set()
            flock(handle, operation)

    fcntl.flock = observe_lock
    pd.testing.assert_frame_equal(cached_listing(cache, unexpected_loader), frame())


@pytest.fixture
def process_start():
    context = multiprocessing.get_context("spawn")
    running = []

    def start(target, *args):
        process = context.Process(target=target, args=args)
        process.start()
        running.append(process)
        return process

    yield context, start
    for process in running:
        if process.is_alive():
            process.kill()
        process.join(DEADLINE)
        process.close()


def join_ok(process):
    process.join(DEADLINE)
    assert process.exitcode == 0


def test_independent_processes_wait_for_one_complete_publication(tmp_path, process_start):
    context, start = process_start
    partial, release, blocked = context.Event(), context.Event(), context.Event()
    writer = start(populate, tmp_path, CYCLE, COMPONENT, partial, release)
    assert partial.wait(DEADLINE)
    reader = start(read_while_locked, tmp_path, blocked)
    assert blocked.wait(DEADLINE)
    path = listing_path(tmp_path)
    assert not path.exists()
    assert reader.is_alive()

    release.set()
    join_ok(writer)
    join_ok(reader)
    pd.testing.assert_frame_equal(pd.read_pickle(path), frame())
    assert len(list(path.parent.iterdir())) == 2  # final entry and its persistent lock


def test_different_cycle_and_component_keys_can_populate_independently(tmp_path, process_start):
    context, start = process_start
    partial, release = context.Event(), context.Event()
    writer = start(populate, tmp_path, CYCLE, COMPONENT, partial, release)
    assert partial.wait(DEADLINE)
    others = [
        start(populate, tmp_path, "2015-2016", COMPONENT),
        start(populate, tmp_path, CYCLE, "Laboratory"),
    ]
    for process in others:
        join_ok(process)
    assert not listing_path(tmp_path).exists()
    release.set()
    join_ok(writer)


def test_process_exit_releases_lock_and_allows_recovery(tmp_path, process_start):
    context, start = process_start
    partial, release = context.Event(), context.Event()
    writer = start(populate, tmp_path, CYCLE, COMPONENT, partial, release, tmp_path)
    assert partial.wait(DEADLINE)
    path = listing_path(tmp_path)
    lock, = path.parent.glob("*.lock")
    inode = lock.stat().st_ino
    writer.kill()
    writer.join(DEADLINE)
    assert writer.exitcode is not None and writer.exitcode < 0
    assert not path.exists()

    join_ok(start(populate, tmp_path, CYCLE, COMPONENT))
    pd.testing.assert_frame_equal(pd.read_pickle(path), frame())
    assert lock.stat().st_ino == inode
