from __future__ import annotations

from dataclasses import replace
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from epi_agent.tool_packs.publication.pubmed import PubMedClient, PubMedRequestError, PubMedSettings


class Clock:
    def __init__(self):
        self.value = 1.0
        self.sleeps = []
    def __call__(self):
        return self.value
    def sleep(self, delay):
        self.sleeps.append(delay)
        self.value += delay


def coordinator(tmp_path, request, clock=None):
    module = importlib.import_module('epi_agent.tool_packs.publication.pubmed_coordinator')
    clock = clock or Clock()
    return module.PubMedCoordinator(tmp_path / 'pubmed.sqlite3', request=request,
        monotonic=clock, sleep=clock.sleep, clock=clock), clock


def configured(shared, owner='alice'):
    return PubMedClient(settings_factory=lambda: PubMedSettings('operator@example.org', None, 'epi-agent'),
        request=shared.request, coordinator=shared, owner_user_id=owner,
        monotonic=shared.monotonic, sleep=shared.sleep)


def responses(calls):
    def request(url, *, params, timeout):
        calls.append((url, dict(params)))
        req = httpx.Request('GET', url, params=params)
        if url.endswith('esearch.fcgi'):
            return httpx.Response(200, request=req, json={'esearchresult': {'idlist': ['19304878']}})
        if url.endswith('esummary.fcgi'):
            return httpx.Response(200, request=req, json={'result': {'19304878': {
                'title': 'Example biomedical publication', 'fulljournalname': 'Example Journal',
                'pubdate': '2009', 'authors': [{'name': 'Author A'}], 'articleids': [],
            }}})
        return httpx.Response(200, request=req, text='<PubmedArticleSet><PubmedArticle><MedlineCitation>'
            '<PMID>19304878</PMID><Article><ArticleTitle>Example biomedical publication</ArticleTitle>'
            '<Abstract><AbstractText>Public abstract text.</AbstractText></Abstract></Article>'
            '</MedlineCitation></PubmedArticle></PubmedArticleSet>')
    return request


def test_shared_pacing_covers_separate_clients_and_failed_requests(tmp_path):
    starts = []
    clock = Clock()
    def request(*args, **kwargs):
        starts.append(clock())
        if len(starts) == 2:
            raise httpx.ReadTimeout('temporary failure')
        return httpx.Response(200)
    first, _ = coordinator(tmp_path, request, clock)
    second, _ = coordinator(tmp_path, request, clock)
    first.request('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi')
    with pytest.raises(httpx.ReadTimeout):
        second.request('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi')
    first.request('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi')
    assert all(later - earlier >= 0.349999 for earlier, later in zip(starts, starts[1:]))


def test_search_cache_is_owner_scoped_and_article_cache_contains_only_public_records(tmp_path):
    calls = []
    shared, _ = coordinator(tmp_path, responses(calls))
    alice, bob = configured(shared), configured(shared, 'bob')
    result = alice.search(query='private research term', limit=1)
    assert len(calls) == 2
    assert alice.search(query='private research term', limit=1) == result
    assert len(calls) == 2
    assert bob.search(query='private research term', limit=1) == result
    assert len(calls) == 4
    article = alice.open_article('19304878')
    assert article['abstract'] == 'Public abstract text.' and len(calls) == 5
    assert bob.open_article('19304878') == article and len(calls) == 5
    article['abstract'] = 'must not cross owners'
    assert bob.open_article('19304878')['abstract'] == 'Public abstract text.'
    assert all('api_key' not in params for _, params in calls)
    assert all(params['email'] == 'operator@example.org' and params['tool'] == 'epi-agent' for _, params in calls)
    assert b'private research term' not in (tmp_path / 'pubmed.sqlite3').read_bytes()


def test_cache_expires_and_does_not_cache_provider_failures(tmp_path):
    calls = []
    shared, clock = coordinator(tmp_path, responses(calls))
    client = configured(shared)
    client.search(query='asthma', limit=1)
    clock.value += 301
    client.search(query='asthma', limit=1)
    assert len(calls) == 4
    client.open_article('19304878')
    clock.value += 3601
    client.open_article('19304878')
    assert len(calls) == 6


def test_errors_never_expose_optional_keys_or_request_urls():
    secret = 'private-ncbi-key'
    def denied(url, *, params, timeout):
        return httpx.Response(403, request=httpx.Request('GET', url, params=params))
    client = PubMedClient(settings_factory=lambda: PubMedSettings('operator@example.org', secret, 'epi-agent'), request=denied)
    with pytest.raises(PubMedRequestError) as error:
        client.search(query='asthma', limit=1)
    assert secret not in str(error.value)
    assert 'https://' not in str(error.value).lower() and 'http://' not in str(error.value).lower()
    assert '403' in str(error.value)


def test_invalid_provider_json_is_a_recoverable_pubmed_error():
    client = PubMedClient(settings_factory=lambda: PubMedSettings('operator@example.org', None, 'epi-agent'),
        request=lambda url, **kwargs: httpx.Response(200, request=httpx.Request('GET', url), json={'error': 'backend error'}))
    with pytest.raises(PubMedRequestError):
        client.search(query='asthma', limit=1)


def test_explicit_application_settings_bind_contact_and_owner(tmp_path, monkeypatch):
    import api.app as module
    from api.runtime import GraphBuildContext
    from utils.user_storage import UserStorageLayout
    from tests.native_application_fixtures import native_env as hosted_env, mixed_catalog
    env = hosted_env(tmp_path) | {'NCBI_EMAIL': 'operator@example.org', 'NCBI_TOOL': 'epi-agent'}
    monkeypatch.delenv('NCBI_EMAIL', raising=False)
    monkeypatch.setattr(module, 'build_chat_llm', lambda **kwargs: object())
    captured = []
    monkeypatch.setattr(module, 'build_graph', lambda llm, **kwargs: captured.append(kwargs) or object())
    app = module.build_application(environ=env, model_availability=mixed_catalog())
    runtime = app.state.report_agent_runtime
    for owner in ('alice', 'bob'):
        scope = UserStorageLayout(tmp_path / 'runtime').thread(owner, 'thread')
        runtime.graph_factory(runtime.runtime_info(), GraphBuildContext(owner, 'session', 'thread', '', scope))
        client = captured[-1]['pubmed_client']
        assert client._settings_factory() == PubMedSettings('operator@example.org', None, 'epi-agent')
        assert client.owner_user_id == owner
    assert captured[0]['pubmed_client'].coordinator is captured[1]['pubmed_client'].coordinator


def test_invalid_summary_records_are_not_reported_as_successful_hits(tmp_path):
    def request(url, **kwargs):
        value = {'esearchresult': {'idlist': ['19304878']}} if url.endswith('esearch.fcgi') else {'result': {'19304878': {'error': 'provider failure'}}}
        return httpx.Response(200, request=httpx.Request('GET', url), json=value)
    shared, _ = coordinator(tmp_path, request)
    with pytest.raises(PubMedRequestError):
        configured(shared).search(query='asthma', limit=1)


def test_actual_publication_observations_keep_citations_for_large_records():
    from epi_agent.protocol import ToolContext, serialize_tool_result
    from epi_agent.studies import StudyRegistry
    from epi_agent.tool_packs.publication.tools import build_publication_tool_registry
    from types import SimpleNamespace
    saved = []
    def save_artifact(**kwargs):
        from epi_agent.protocol import ArtifactRef
        saved.append(kwargs)
        return ArtifactRef(id='pubmed-artifact', kind=kwargs['kind'], version=1)
    client = SimpleNamespace(search=lambda **kwargs: [{
        'pmid': str(index + 1), 'source_id': f'pubmed:{index+1}',
        'title': '研究' * 500, 'authors': ['"' * 200] * 20,
        'pubmed_url': f'https://pubmed.ncbi.nlm.nih.gov/{index+1}/',
    } for index in range(10)])
    context = ToolContext(studies=StudyRegistry(()), artifact_store=SimpleNamespace(save_artifact=save_artifact), thread_id='thread', policy=None)
    result = build_publication_tool_registry(pubmed_client=client).invoke('publication-search_pubmed', {'query': 'asthma', 'limit': 10}, context=context)
    observation = json.loads(json.loads(serialize_tool_result(result))['message'])
    assert observation.get('code') != 'MODEL_TOOL_MESSAGE_TOO_LARGE'
    assert observation['hits'] and all(hit['pubmed_url'].startswith('https://pubmed.ncbi.nlm.nih.gov/') for hit in observation['hits'])
    assert saved and len(saved[0]['content']['hits']) == 10


def test_explicit_disabled_contact_cannot_inherit_another_application_settings(tmp_path, monkeypatch):
    import api.app as module
    from api.runtime import GraphBuildContext
    from utils.user_storage import UserStorageLayout
    from tests.native_application_fixtures import native_env as hosted_env, mixed_catalog
    monkeypatch.setenv('NCBI_EMAIL', 'unrelated@example.org')
    monkeypatch.setattr(module, 'build_chat_llm', lambda **kwargs: object())
    captured = {}
    monkeypatch.setattr(module, 'build_graph', lambda llm, **kwargs: captured.update(kwargs) or object())
    app = module.build_application(environ=hosted_env(tmp_path) | {'NCBI_EMAIL': ''}, model_availability=mixed_catalog())
    runtime = app.state.report_agent_runtime
    scope = UserStorageLayout(tmp_path / 'runtime').thread('alice', 'thread')
    runtime.graph_factory(runtime.runtime_info(), GraphBuildContext('alice', 'session', 'thread', '', scope))
    assert captured['pubmed_client'] is None and captured['pubmed_enabled'] is False


def test_pacing_survives_delay_between_state_write_and_http_dispatch(tmp_path, monkeypatch):
    import os
    clock = Clock()
    starts = []
    shared, _ = coordinator(tmp_path, lambda *args, **kwargs: starts.append(clock()) or httpx.Response(200), clock)
    original = os.fsync
    delayed = [False]
    def fsync(descriptor):
        if not delayed[0]:
            clock.value += 1
            delayed[0] = True
        return original(descriptor)
    monkeypatch.setattr(os, 'fsync', fsync)
    shared.request('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi')
    shared.request('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi')
    assert starts[1] - starts[0] >= 0.349999


def test_busy_gate_is_bounded_and_never_dispatches(tmp_path):
    import fcntl
    from epi_agent.tool_packs.publication.pubmed_coordinator import PubMedCoordinationError
    calls = []
    shared, clock = coordinator(tmp_path, lambda *args, **kwargs: calls.append(args))
    with shared.rate_path.open('w') as locked:
        fcntl.flock(locked.fileno(), fcntl.LOCK_EX)
        with pytest.raises(PubMedCoordinationError, match='busy'):
            shared.request('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi')
    assert not calls and 10 <= clock() <= 11.1


def test_corrupt_cache_falls_back_to_paced_requests(tmp_path):
    calls = []
    shared, clock = coordinator(tmp_path, responses(calls))
    shared.path.write_bytes(b'corrupt cache')
    client = configured(shared)
    assert client.search(query='asthma', limit=1)
    assert len(calls) == 2 and clock.sleeps


def test_failed_responses_are_not_cached(tmp_path):
    calls = []
    def request(url, **kwargs):
        calls.append(url)
        return httpx.Response(503, request=httpx.Request('GET', url))
    shared, _ = coordinator(tmp_path, request)
    client = configured(shared)
    for _ in range(2):
        with pytest.raises(PubMedRequestError):
            client.search(query='asthma', limit=1)
    assert len(calls) == 2


def test_xml_entities_are_rejected(tmp_path):
    text = '<!DOCTYPE foo [<!ENTITY unsafe SYSTEM "file:///etc/passwd">]><PubmedArticleSet>&unsafe;</PubmedArticleSet>'
    shared, _ = coordinator(tmp_path, lambda url, **kwargs: httpx.Response(200, request=httpx.Request('GET', url), text=text))
    with pytest.raises(PubMedRequestError, match='invalid article XML'):
        configured(shared).open_article('19304878')


def test_empty_pacing_state_after_interruption_remains_conservative(tmp_path):
    starts = []
    shared, clock = coordinator(tmp_path, lambda *args, **kwargs: starts.append(clock()) or httpx.Response(200))
    shared.request('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi')
    shared.rate_path.write_text('')
    shared.request('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi')
    assert starts[1] - starts[0] >= 0.349999


@pytest.mark.parametrize('field', ['authors', 'articleids'])
def test_malformed_summary_lists_raise_safe_request_error(tmp_path, field):
    def request(url, **kwargs):
        value = {'esearchresult': {'idlist': ['19304878']}} if url.endswith('esearch.fcgi') else {'result': {'19304878': {field: 1}}}
        return httpx.Response(200, request=httpx.Request('GET', url), json=value)
    shared, _ = coordinator(tmp_path, request)
    with pytest.raises(PubMedRequestError, match='invalid summary'):
        configured(shared).search(query='asthma', limit=1)
