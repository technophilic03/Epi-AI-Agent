from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from decimal import Decimal
import io
import json
import sqlite3

from langchain_core.messages import AIMessage
import pytest

from utils.ai_budget import BudgetLedger, BudgetedModel, ModelPrice
from utils.conversation_cost import ConversationCostStore, MeteredModel


def tracker(tmp_path, owner='owner', thread='thread'):
    return ConversationCostStore(tmp_path / 'cost.sqlite').tracker(owner, thread)


def test_costs_are_persistent_and_scoped_to_owner_and_conversation(tmp_path):
    meter = tracker(tmp_path)
    model = meter.start('model', 'model')
    meter.finish(model, Decimal('0.00234567'))
    embedding = meter.start('embedding', 'cohere.embed-v4:0')
    meter.finish(embedding, Decimal('0.00000014'))
    meter.finish(embedding, Decimal('10'))  # settlement is idempotent
    reopened = ConversationCostStore(tmp_path / 'cost.sqlite')
    summary = reopened.summary('owner', 'thread')
    assert summary['estimated_total_usd'] == pytest.approx(0.00234581)
    assert summary['model_cost_usd'] == pytest.approx(0.00234567)
    assert summary['embedding_cost_usd'] == pytest.approx(0.00000014)
    assert summary['tracked_calls'] == 2
    assert summary['is_partial'] is False
    assert reopened.summary('other', 'thread')['estimated_total_usd'] == 0
    assert reopened.summary('owner', 'other')['estimated_total_usd'] == 0


def test_missing_usage_and_historical_gaps_never_report_a_complete_zero(tmp_path):
    store = ConversationCostStore(tmp_path / 'cost.sqlite')
    meter = store.tracker('owner', 'thread')
    pending = meter.start('embedding', 'cohere.embed-v4:0')
    assert store.summary('owner', 'thread')['pending_calls'] == 1
    meter.finish(pending, None)
    summary = store.summary('owner', 'thread')
    assert summary['estimated_total_usd'] is None
    assert summary['unpriced_calls'] == 1 and summary['is_partial']
    historical = store.summary('owner', 'old', has_prior_usage=True)
    assert historical['estimated_total_usd'] is None and historical['is_partial']
    priced = meter.start('model', 'model')
    meter.finish(priced, Decimal('0.1'))
    summary = store.summary('owner', 'thread')
    assert summary['estimated_total_usd'] == 0.1 and summary['is_partial']


class Model:
    def __init__(self, *, missing=False, error=False):
        self.missing = missing
        self.error = error
        self.tool_args = None

    def bind_tools(self, tools, **kwargs):
        self.tool_args = (tools, kwargs)
        return self

    def invoke(self, messages, config=None, **kwargs):
        if self.error:
            raise TimeoutError('uncertain provider outcome')
        return AIMessage(content='response', usage_metadata=None if self.missing else {
            'input_tokens': 1000, 'output_tokens': 100, 'total_tokens': 1100,
        })

    async def ainvoke(self, messages, config=None, **kwargs):
        return self.invoke(messages, config=config, **kwargs)


def test_sync_async_and_tool_bound_calls_accumulate_reported_usage(tmp_path):
    store = ConversationCostStore(tmp_path / 'cost.sqlite')
    original = Model()
    model = MeteredModel(original, store.tracker('owner', 'thread'), 'model',
                         ModelPrice('1', '2', 100000))
    bound = model.bind_tools(['tool'], tool_choice='auto')
    assert bound.invoke(['prompt']).content == 'response'
    assert asyncio.run(bound.ainvoke(['another'])).content == 'response'
    assert original.tool_args == (['tool'], {'tool_choice': 'auto'})
    summary = store.summary('owner', 'thread')
    assert summary['model_cost_usd'] == 0.0024
    assert summary['tracked_calls'] == 2 and summary['pending_calls'] == 0
    with sqlite3.connect(store.path) as connection:
        stored = str(connection.execute('SELECT * FROM conversation_ai_calls').fetchall())
    assert 'prompt' not in stored and 'response' not in stored


@pytest.mark.parametrize('missing,error,price', [(True, False, True), (False, True, True), (False, False, False)])
def test_unpriced_and_failed_model_calls_are_visibly_incomplete(tmp_path, missing, error, price):
    store = ConversationCostStore(tmp_path / 'cost.sqlite')
    model = MeteredModel(Model(missing=missing, error=error), store.tracker('owner', 'thread'),
                         'unknown', ModelPrice('1', '2', 100000) if price else None)
    if error:
        with pytest.raises(TimeoutError):
            model.invoke(['prompt'])
    else:
        model.invoke(['prompt'])
    summary = store.summary('owner', 'thread')
    assert summary['estimated_total_usd'] is None
    assert summary['unpriced_calls'] == 1 and summary['pending_calls'] == 0


def test_owner_exemption_and_guest_budget_remain_independent(tmp_path):
    store = ConversationCostStore(tmp_path / 'cost.sqlite')
    budget = BudgetLedger(tmp_path / 'budget.sqlite', exempt_user_ids={'owner'})
    price = ModelPrice('1', '2', 100000)
    for owner in ['owner', 'guest']:
        metered = MeteredModel(Model(), store.tracker(owner, 'thread'), 'model', price)
        guarded = BudgetedModel(metered, budget, owner, 'model', price, 1000)
        guarded.invoke(['prompt'])
        assert store.summary(owner, 'thread')['estimated_total_usd'] == 0.0012
    assert budget.spent_today() == Decimal('0.0012')


def test_tracking_storage_failure_does_not_lose_provider_response(tmp_path):
    store = ConversationCostStore(tmp_path / 'cost.sqlite')
    store.path.unlink()
    store.path.mkdir()
    model = MeteredModel(Model(), store.tracker('owner', 'thread'), 'model', ModelPrice('1', '2', 100000))
    assert model.invoke(['prompt']).content == 'response'
    summary = store.summary('owner', 'thread')
    assert summary['estimated_total_usd'] is None and summary['is_partial']


@pytest.mark.parametrize('token_header,expected', [('12', 0.00000148), (None, None), ('bad', None)])
def test_cohere_uses_reported_tokens_and_preserves_persisted_contract(tmp_path, token_header, expected):
    from db_rag.bedrock_embeddings import BedrockCohereEmbeddingFunction
    class Client:
        def invoke_model(self, **kwargs):
            return {'body': io.BytesIO(json.dumps({'embeddings': [[1.0]*1536]*2}).encode()),
                    'ResponseMetadata': {'HTTPHeaders': ({'x-amzn-bedrock-input-token-count': token_header}
                                                        if token_header is not None else {})}}
    store = ConversationCostStore(tmp_path / 'cost.sqlite')
    function = BedrockCohereEmbeddingFunction(api_key='', region_name='us-east-1',
        model_name='cohere.embed-v4:0', dimensions=1536, client=Client())
    bound = function.with_cost_tracker(store.tracker('owner', 'thread'))
    assert len(bound.embed_query(['one', 'two'])) == 2
    summary = store.summary('owner', 'thread')
    assert summary['estimated_total_usd'] == expected
    assert summary['is_partial'] == (expected is None)
    assert bound.get_config() == function.get_config() == {
        'model_name': 'cohere.embed-v4:0', 'region_name': 'us-east-1', 'dimensions': 1536,
    }


def test_stale_pending_calls_stop_updating_and_become_uncertain(tmp_path):
    clock = [datetime(2026, 11, 23, tzinfo=UTC)]
    store = ConversationCostStore(tmp_path / 'cost.sqlite', now=lambda: clock[0].isoformat())
    store.tracker('owner', 'thread').start('model', 'model')
    clock[0] += timedelta(minutes=11)
    summary = store.summary('owner', 'thread')
    assert summary['pending_calls'] == 0 and summary['unpriced_calls'] == 1
    assert summary['is_partial'] and summary['estimated_total_usd'] is None


def test_runtime_projects_owner_authorized_cost_and_historical_gap(tmp_path):
    from api.auth import AuthenticatedUser, RequestIdentity
    from api.conversation_history import ConversationHistoryStore
    from api.runtime import ReportAgentApiRuntime
    history = ConversationHistoryStore(tmp_path / 'history.sqlite')
    history.create('owner', 'old-thread', model_name='gpt-5.6-terra')
    store = ConversationCostStore(tmp_path / 'cost.sqlite')
    runtime = ReportAgentApiRuntime(lambda *args: None, {'model_name': 'gpt-5.6-terra'},
        ['gpt-5.6-terra'], history_store=history, conversation_cost_store=store)
    owner = RequestIdentity(user=AuthenticatedUser(owner_user_id='owner'), session_id='session')
    other = RequestIdentity(user=AuthenticatedUser(owner_user_id='other'), session_id='other')
    new = runtime.create_thread(owner)
    assert runtime.state(owner, new).conversation_cost.estimated_total_usd == 0
    assert runtime.state(owner, 'old-thread').conversation_cost.is_partial
    assert runtime.state(owner, 'old-thread').conversation_cost.estimated_total_usd is None
    meter = store.tracker('owner', new)
    meter.finish(meter.start('model', 'model'), Decimal('0.002'))
    assert runtime.state(owner, new).conversation_cost.estimated_total_usd == 0.002
    with pytest.raises(KeyError):
        runtime.state(other, new)


def test_native_factory_meters_model_and_title_with_thread_id(tmp_path, monkeypatch):
    import api.app as module
    from api.runtime import GraphBuildContext
    from utils.user_storage import UserStorageLayout
    from tests.native_application_fixtures import native_env as hosted_env, mixed_catalog
    captured = {}
    monkeypatch.setattr(module, 'build_chat_llm', lambda **kwargs: Model())
    monkeypatch.setattr(module, 'build_graph', lambda llm, **kwargs: captured.update(llm=llm) or object())
    app = module.build_application(environ=hosted_env(tmp_path), model_availability=mixed_catalog())
    runtime = app.state.report_agent_runtime
    owner = 'cost-test-owner'
    scope = UserStorageLayout(tmp_path / 'runtime').thread(owner, 'thread')
    runtime.graph_factory(runtime.runtime_info(), GraphBuildContext(owner, 'session', 'thread', '', scope))
    captured['llm'].invoke(['question'])
    title = runtime.title_generator_factory(runtime.runtime_info(), '', owner_user_id=owner, thread_id='thread')
    title.generate('Question')
    summary = runtime.conversation_cost_store.summary(owner, 'thread')
    assert summary['model_cost_usd'] == 0.00704
    assert summary['tracked_calls'] == 2 and not summary['is_partial']


def test_storage_gap_remains_partial_after_storage_recovers_and_reopens(tmp_path, monkeypatch):
    store = ConversationCostStore(tmp_path / 'cost.sqlite')
    original = store._connect
    def broken():
        raise sqlite3.OperationalError('temporarily unavailable')
    monkeypatch.setattr(store, '_connect', broken)
    assert store.tracker('owner', 'thread').start('model', 'model') is None
    monkeypatch.setattr(store, '_connect', original)
    assert store.summary('owner', 'thread')['is_partial']
    assert ConversationCostStore(store.path).summary('owner', 'thread')['is_partial']


def test_missing_cache_prices_are_unpriced_instead_of_normal_input_rate(tmp_path):
    store = ConversationCostStore(tmp_path / 'cost.sqlite')
    class CachedModel(Model):
        def invoke(self, *args, **kwargs):
            return AIMessage(content='cached', usage_metadata={
                'input_tokens': 1000, 'output_tokens': 100, 'total_tokens': 1100,
                'input_token_details': {'cache_read': 900},
            })
    MeteredModel(CachedModel(), store.tracker('owner', 'thread'), 'model', ModelPrice('1', '2', 100000)).invoke([])
    summary = store.summary('owner', 'thread')
    assert summary['is_partial'] and summary['estimated_total_usd'] is None


def test_conversation_prices_use_terra_standard_and_long_context_tiers():
    from dataclasses import replace
    from tests.native_application_fixtures import mixed_catalog
    from utils.conversation_cost import conversation_price_for, estimate_model_cost
    profile = mixed_catalog().registered_profiles['bedrock:openai.gpt-5.6-terra']
    price = conversation_price_for(profile)
    assert estimate_model_cost(price, {'input_tokens': 272000, 'output_tokens': 1000}) == Decimal('0.6116')
    assert estimate_model_cost(price, {'input_tokens': 272001, 'output_tokens': 1000}) == Decimal('1.2166044')
    assert estimate_model_cost(price, {'input_tokens': 1000, 'output_tokens': 100,
        'input_token_details': {'cache_read': 900}}) == Decimal('0.001738')
    assert estimate_model_cost(price, {'input_tokens': 1000, 'output_tokens': 100,
        'input_token_details': {'cache_creation': 900}}) == Decimal('0.004015')
    assert conversation_price_for(replace(profile, remote_model_id='global.openai.gpt-5.6-terra')) is None
    assert conversation_price_for(replace(profile, bedrock_region='us-west-2')) is None
    assert conversation_price_for(replace(profile, provider='openai')) is None


def test_state_reads_cost_after_terminal_run_status_to_include_last_call(tmp_path):
    from types import SimpleNamespace
    from api.auth import AuthenticatedUser, RequestIdentity
    from api.runtime import ReportAgentApiRuntime
    store = ConversationCostStore(tmp_path / 'cost.sqlite')
    runtime = ReportAgentApiRuntime(lambda *args: None, {'model_name': 'gpt-5.6-terra'},
        ['gpt-5.6-terra'], conversation_cost_store=store)
    identity = RequestIdentity(user=AuthenticatedUser(owner_user_id='owner'), session_id='session')
    thread_id = runtime.create_thread(identity)
    meter = store.tracker('owner', thread_id)
    def status(_thread):
        meter.finish(meter.start('model', 'model'), Decimal('0.001'))
        return {'state': 'done', 'steps': 1}
    thread = runtime._threads[('owner', thread_id)]
    thread.app = SimpleNamespace(get_state=lambda *args, **kwargs: SimpleNamespace(values={}, next=[], interrupts=[]))
    thread.runner = SimpleNamespace(status=status)
    state = runtime.state(identity, thread_id)
    assert state.run.state == 'done'
    assert state.conversation_cost.estimated_total_usd == 0.001


@pytest.mark.parametrize('retry_attempts,partial', [(0, False), (1, True), (3, True), ('1', True), (-1, True), (True, True)])
def test_model_retry_metadata_never_prices_only_the_last_attempt_as_complete(tmp_path, retry_attempts, partial):
    store = ConversationCostStore(tmp_path / 'cost.sqlite')
    class RetriedModel(Model):
        def invoke(self, *args, **kwargs):
            answer = super().invoke(*args, **kwargs)
            answer.response_metadata = {'ResponseMetadata': {'RetryAttempts': retry_attempts}}
            return answer
    answer = MeteredModel(RetriedModel(), store.tracker('owner', 'thread'),
        'model', ModelPrice('1', '2', 100000)).invoke(['question'])
    assert answer.content == 'response'
    summary = store.summary('owner', 'thread')
    assert summary['is_partial'] is partial
    assert summary['estimated_total_usd'] == (None if partial else 0.0012)
    assert summary['unpriced_calls'] == int(partial)
    assert summary['pending_calls'] == 0


@pytest.mark.parametrize('usage,expected', [
    ({'input_tokens': 8535, 'output_tokens': 67,
      'input_token_details': {'cache_creation': 8533, 'cache_read': 0}}, '0.02435455'),
    ({'input_tokens': 9592, 'output_tokens': 57,
      'input_token_details': {'cache_creation': 1057, 'cache_read': 8533}}, '0.00554081'),
    ({'input_tokens': 272000, 'output_tokens': 1000,
      'input_token_details': {'cache_creation': 270000, 'cache_read': 1999}}, '0.75614198'),
    ({'input_tokens': 272001, 'output_tokens': 1000,
      'input_token_details': {'cache_creation': 270000, 'cache_read': 2000}}, '1.5056844'),
])
def test_terra_implicit_30_minute_cache_writes_are_priced(usage, expected):
    from tests.native_application_fixtures import mixed_catalog
    from utils.conversation_cost import conversation_price_for, estimate_model_cost
    profile = mixed_catalog().registered_profiles['bedrock:openai.gpt-5.6-terra']
    assert estimate_model_cost(conversation_price_for(profile), usage) == Decimal(expected)


def test_cache_counts_exceeding_total_and_unreviewed_cache_write_prices_are_unpriced():
    from dataclasses import replace
    from tests.native_application_fixtures import mixed_catalog
    from utils.conversation_cost import conversation_price_for, estimate_model_cost
    profile = mixed_catalog().registered_profiles['bedrock:openai.gpt-5.6-terra']
    invalid = {'input_tokens': 100, 'output_tokens': 1,
               'input_token_details': {'cache_creation': 60, 'cache_read': 50}}
    assert estimate_model_cost(conversation_price_for(profile), invalid) is None
    other = replace(profile, remote_model_id='deepseek.v3.2')
    assert estimate_model_cost(conversation_price_for(other), {
        'input_tokens': 100, 'output_tokens': 1,
        'input_token_details': {'cache_creation': 60},
    }) is None


@pytest.mark.parametrize('raw_usage,content,expected', [
    ({}, 'answer', None),
    ({'inputTokens': 10}, 'answer', None),
    ({'outputTokens': 5}, 'answer', None),
    ({'inputTokens': 10, 'outputTokens': 5}, 'answer', 0.00002),
    ({'inputTokens': 10, 'outputTokens': 0}, '', 0.00001),
])
def test_installed_converse_usage_defaults_are_not_priced_as_real_zero(tmp_path, raw_usage, content, expected):
    from langchain_aws.chat_models.bedrock_converse import _parse_response
    answer = _parse_response({
        'output': {'message': {'role': 'assistant', 'content': [{'text': content}]}},
        'usage': raw_usage, 'ResponseMetadata': {'RetryAttempts': 0},
    })
    class ConverseModel(Model):
        def invoke(self, *args, **kwargs):
            return answer
    store = ConversationCostStore(tmp_path / 'cost.sqlite')
    metered = MeteredModel(ConverseModel(), store.tracker('owner', 'thread'), 'model', ModelPrice('1', '2', 100000))
    assert metered.invoke(['nonempty input']) is answer
    summary = store.summary('owner', 'thread')
    assert summary['estimated_total_usd'] == expected
    assert summary['is_partial'] == (expected is None)


@pytest.mark.parametrize('tool_field,tool_value', [
    ('tool_calls', [{'id': 'call', 'name': 'check', 'args': {}}]),
    ('invalid_tool_calls', [{'id': 'call', 'name': 'check', 'args': '{', 'error': 'invalid'}]),
])
def test_zero_output_with_generated_tools_is_unpriced(tmp_path, tool_field, tool_value):
    class ToolModel(Model):
        def invoke(self, *args, **kwargs):
            return AIMessage(content='', **{tool_field: tool_value}, usage_metadata={
                'input_tokens': 10, 'output_tokens': 0, 'total_tokens': 10,
            })
    store = ConversationCostStore(tmp_path / 'cost.sqlite')
    MeteredModel(ToolModel(), store.tracker('owner', 'thread'), 'model', ModelPrice('1', '2', 100000)).invoke(['question'])
    assert store.summary('owner', 'thread')['is_partial']


@pytest.mark.parametrize('retry_header,partial', [(None, True), ('unknown', True), ('1', True), ('0', False)])
def test_mantle_priced_model_requires_actual_sdk_retry_evidence(tmp_path, retry_header, partial):
    from utils.conversation_cost import ConversationModelPrice
    class MantleModel(Model):
        def invoke(self, *args, **kwargs):
            answer = super().invoke(*args, **kwargs)
            answer.response_metadata = {'headers': ({'x-epi-sdk-retry-count': retry_header}
                                                    if retry_header is not None else {})}
            return answer
    store = ConversationCostStore(tmp_path / 'cost.sqlite')
    MeteredModel(MantleModel(), store.tracker('owner', 'thread'), 'google.gemma-4-31b',
        ConversationModelPrice('0.14', '0.40')).invoke(['question'])
    summary = store.summary('owner', 'thread')
    assert summary['is_partial'] is partial
    assert summary['estimated_total_usd'] == (None if partial else 0.00018)
