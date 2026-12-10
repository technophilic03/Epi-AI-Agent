from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shutil

import pytest

from db_rag.study import build_study_bundle
from epi_agent.agent import build_epi_agent_context_prompt
from epi_agent.nhanes_mcp.client import server_parameters
from epi_agent.nhanes_mcp.provider import bind_studies, source_for
from epi_agent.studies import StudyRegistry
from epi_agent.tool_packs.studies import render_installed_study_context
from study_package.installer import install_study_archives
from study_package.registry import discover_studies
from tests.study_package_fixtures import create_package_archive, minimal_manifest


STUDY_ID = "nhanes-2017-2018"
LOCAL_SOURCE = "local-nhanes"
MCP_SOURCE = "blackswan-2017-2018"
OVERVIEW = "# NHANES overview\n\nThe fixture study uses a stratified design."


@pytest.fixture
def installed_nhanes(tmp_path):
    manifest = minimal_manifest(
        study_id=STUDY_ID,
        label="Installed NHANES",
        source_id=LOCAL_SOURCE,
        format_version=3,
    )
    manifest["knowledge"] = {"root": "knowledge"}
    archive = create_package_archive(
        tmp_path / "source",
        manifest=manifest,
        study_design_documents={"overview.md": OVERVIEW},
    )
    return install_study_archives([archive], tmp_path / "registry" / "studies")[0]


def mcp_environment(tmp_path):
    return {
        "EPI_NHANES_MCP_CYCLES": " 2017-2018 ",
        "NHANES_MCP_CACHE": str(tmp_path / "public-cache"),
        "NHANES_MCP_DATA_DIR": str(tmp_path / "operator-raw"),
    }


def test_metadata_only_bundle_preserves_installed_context(installed_nhanes):
    full = build_study_bundle(installed_nhanes)
    shutil.rmtree(installed_nhanes.package_root / "database")

    metadata = build_study_bundle(installed_nhanes, data_enabled=False)

    assert metadata.label == full.label
    assert metadata.package_version == full.package_version
    assert type(metadata.study_design) is type(full.study_design)
    assert metadata.study_overview is metadata.study_design
    assert metadata.study_overview.render_context() == full.study_overview.render_context() == OVERVIEW
    assert metadata.knowledge.search_lexical("knowledge marker") == full.knowledge.search_lexical("knowledge marker")
    assert metadata.catalog is None
    assert metadata.db_rag_paths is None
    assert metadata.data_sources == {}


def test_metadata_only_design_search_does_not_recreate_missing_index(tmp_path, installed_nhanes):
    from db_rag.embedding_routes import resolve_embedding_route

    study = build_study_bundle(installed_nhanes, data_enabled=False)
    design = study.study_design.with_embedding_route(
        resolve_embedding_route({"OPENAI_API_KEY": "test-key"}, study.study_design.embedding_model)
    )
    missing_index = tmp_path / "missing-index"
    design = replace(design, chroma_path=missing_index)

    outcome = design.search_with_status("stratified")

    assert outcome.status.reason_code == "EMBEDDING_INDEX_UNAVAILABLE"
    assert outcome.value[0].text == "The fixture study uses a stratified design."
    assert not missing_index.exists()


def test_metadata_only_design_search_skips_incompatible_embedding_route(installed_nhanes, monkeypatch):
    from db_rag.embedding_routes import EmbeddingRoute
    from db_rag.session_studies import bind_session_studies
    from study_package.manifest import BEDROCK_COHERE_EMBEDDING_MODEL

    study = build_study_bundle(installed_nhanes, data_enabled=False)
    route = EmbeddingRoute(
        model=BEDROCK_COHERE_EMBEDDING_MODEL,
        provider="bedrock",
        credential_env="BEDROCK_API_KEY",
        api_key="test-key",
        factory=lambda *_args: pytest.fail("Incompatible embedding route was used"),
    )
    bound = bind_session_studies(StudyRegistry([study]), embedding_route=route)
    design = bound.studies.require(STUDY_ID).study_design
    monkeypatch.setattr(design, "_open_client", lambda: pytest.fail("Incompatible index was opened"))

    outcome = design.search_with_status("stratified")

    assert outcome.status.reason_code == "EMBEDDING_INDEX_INCOMPATIBLE"
    assert outcome.value[0].text == "The fixture study uses a stratified design."


def test_metadata_only_discovery_preserves_other_studies(tmp_path, installed_nhanes):
    studies_root = tmp_path / "registry" / "studies"
    archive = create_package_archive(tmp_path / "private")
    private = install_study_archives([archive], studies_root)[0]
    shutil.rmtree(installed_nhanes.package_root / "database")

    studies = discover_studies(studies_root, metadata_only_study_ids={STUDY_ID})

    assert studies.require(STUDY_ID).study_overview.render_context() == OVERVIEW
    assert studies.require(STUDY_ID).data_sources == {}
    private_bundle = studies.require(private.study_id)
    assert private_bundle.catalog.inspect_table("example-source", "participants")
    assert private_bundle.data_sources["example-source"].path.is_file()

    with pytest.raises(ValueError, match=r"database\.duckdb is missing"):
        discover_studies(studies_root)


@pytest.mark.parametrize(
    ("relative_path", "field"),
    [
        ("database/study.duckdb", "duckdb"),
        ("database/schema_catalog.json", "catalog"),
        ("database/index", "index"),
        ("database", "duckdb"),
    ],
)
def test_metadata_only_discovery_rejects_symlinks_in_data_paths(tmp_path, relative_path, field):
    studies_root = tmp_path / "registry" / "studies"
    archive = create_package_archive(tmp_path / "source", manifest=minimal_manifest(study_id=STUDY_ID))
    installed = install_study_archives([archive], studies_root)[0]
    declared_path = installed.package_root / relative_path
    outside_path = declared_path.rename(tmp_path / "outside")
    declared_path.symlink_to(outside_path, target_is_directory=outside_path.is_dir())

    with pytest.raises(ValueError, match=rf"database\.{field} may not traverse a symlink"):
        discover_studies(studies_root, metadata_only_study_ids={STUDY_ID})


@pytest.mark.parametrize("mcp_only", [False, True], ids=["dual-source", "mcp-only"])
def test_binding_keeps_metadata_and_selects_data_sources(tmp_path, installed_nhanes, mcp_only):
    installed = build_study_bundle(installed_nhanes)
    studies = StudyRegistry([installed])
    environment = mcp_environment(tmp_path)
    if mcp_only:
        environment["EPI_NHANES_MCP_ONLY"] = "1"

    bound = bind_studies(studies, environment).require(STUDY_ID)

    assert bound.knowledge is installed.knowledge
    assert bound.study_design is installed.study_design
    assert bound.study_overview is installed.study_overview
    source = bound.data_sources[MCP_SOURCE]
    assert source.cache == Path(environment["NHANES_MCP_CACHE"]).resolve()
    if mcp_only:
        assert set(bound.data_sources) == {MCP_SOURCE}
        assert bound.source_id == MCP_SOURCE
        assert bound.catalog is None
        assert bound.db_rag_paths is None
        assert source.data_dir is None
        assert "NHANES_MCP_DATA_DIR" not in server_parameters(source).env
    else:
        assert set(bound.data_sources) == {MCP_SOURCE, LOCAL_SOURCE}
        assert bound.source_id == LOCAL_SOURCE
        assert bound.catalog is installed.catalog
        assert bound.db_rag_paths is installed.db_rag_paths
        assert source.data_dir == Path(environment["NHANES_MCP_DATA_DIR"]).resolve()


@pytest.mark.parametrize("mcp_only", [False, True], ids=["dual-source", "mcp-only"])
def test_mixed_study_routing_context_exposes_bound_providers(tmp_path, installed_nhanes, mcp_only):
    studies_root = tmp_path / "registry" / "studies"
    private_overview = "# Private study\n\nA hospital cohort."
    archive = create_package_archive(
        tmp_path / "private",
        manifest=minimal_manifest(format_version=3),
        study_design_documents={"overview.md": private_overview},
    )
    private = install_study_archives([archive], studies_root)[0]
    environment = mcp_environment(tmp_path)
    if mcp_only:
        environment["EPI_NHANES_MCP_ONLY"] = "1"
    studies = discover_studies(
        studies_root,
        metadata_only_study_ids={installed_nhanes.study_id} if mcp_only else set(),
    )
    bound = bind_studies(studies, environment)

    model_context = build_epi_agent_context_prompt(
        {"messages": []},
        installed_study_context=render_installed_study_context(bound),
    )
    routing = json.loads(model_context.split("\n\n")[-1])
    entries = {entry["study_id"]: entry for entry in routing["studies"]}
    nhanes = entries[STUDY_ID]
    assert nhanes["overview"] == OVERVIEW
    assert nhanes["discovery_provider_kind"] == "nhanes_mcp"
    assert nhanes["primary_source_id"] == (MCP_SOURCE if mcp_only else LOCAL_SOURCE)
    expected_sources = {MCP_SOURCE: "nhanes_mcp"}
    if not mcp_only:
        expected_sources[LOCAL_SOURCE] = "sql"
    assert nhanes["sources"] == expected_sources
    assert entries[private.study_id] == {
        "study_id": private.study_id,
        "label": private.manifest.label,
        "overview_available": True,
        "overview": private_overview,
        "primary_source_id": "example-source",
        "discovery_provider_kind": "sql",
        "sources": {"example-source": "sql"},
    }
    assert str(tmp_path) not in model_context


def test_mcp_only_binding_starts_without_an_installed_package(tmp_path):
    environment = {**mcp_environment(tmp_path), "EPI_NHANES_MCP_ONLY": "1"}

    bound = bind_studies(StudyRegistry(), environment).require(STUDY_ID)

    assert set(bound.data_sources) == {MCP_SOURCE}
    assert bound.source_id == MCP_SOURCE
    assert bound.catalog is None
    assert bound.db_rag_paths is None
    source = source_for(bound)
    assert source.data_dir is None
    assert bound.study_overview is source
    assert "2017-2018" in bound.study_overview.render_context()


def test_mcp_only_application_loads_metadata_before_data_validation(tmp_path, installed_nhanes, monkeypatch):
    import api.app as app_module
    from api.runtime import GraphBuildContext
    from db_rag.vectorstore import OpenAIEmbeddingFunction
    from utils.user_storage import UserStorageLayout

    database = installed_nhanes.package_root / "database"
    shutil.rmtree(database)
    environment = {
        **mcp_environment(tmp_path),
        "EPI_NHANES_MCP_ONLY": "1",
        "OPENAI_API_KEY": "startup-provider-key",
        "REPORT_AGENT_RUNTIME_ROOT": str(tmp_path / "runtime"),
        "REPORT_AGENT_STUDY_ROOT": str(tmp_path / "registry"),
        "REPORT_AGENT_ALLOWED_MODELS": "gpt-5.4",
        "OPENAI_MODEL": "gpt-5.4",
        "REPORT_AGENT_TITLE_MODEL": "gpt-5.4",
    }
    monkeypatch.setattr(OpenAIEmbeddingFunction, "embed_query", lambda *_args: [[0.0] * 3072])
    monkeypatch.setattr(app_module, "resolve_db_rag_reranker_model", lambda: None)
    monkeypatch.setattr(app_module, "build_openai_llm", lambda **_kwargs: "llm")
    monkeypatch.setattr(app_module, "build_graph", lambda _llm, *, studies, **_kwargs: studies)

    application = app_module.build_application(environ=environment)
    environment["EPI_NHANES_MCP_ONLY"] = "0"
    runtime = application.state.report_agent_runtime
    studies = runtime.graph_factory(
        runtime.runtime_info(),
        GraphBuildContext(
            owner_user_id="owner",
            session_id="11111111-1111-4111-8111-111111111111",
            thread_id="thread",
            provider_api_key="session-key",
            storage=UserStorageLayout(tmp_path / "runtime").thread("owner", "thread"),
        ),
    )

    assert runtime.capabilities.db_rag_dataset.status == "available"
    assert runtime.capabilities.study_design.status == "available"
    assert runtime.capabilities.publication_knowledge.status == "available"
    assert STUDY_ID not in runtime.embedding_startup_status.incompatible_study_ids
    bound = studies.require(STUDY_ID)
    assert set(bound.data_sources) == {MCP_SOURCE}
    assert bound.catalog is None
    assert bound.db_rag_paths is None
    assert bound.study_overview.render_context() == OVERVIEW
    assert bound.study_design.search("stratified")[0].text == "The fixture study uses a stratified design."
    assert bound.knowledge.search("knowledge marker")[0].title == "Package-relative knowledge marker"
    assert source_for(bound).data_dir is None
    assert not database.exists()
