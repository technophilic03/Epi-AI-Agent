"""Release routing uses catalog/source facts, not disease or question keywords."""
from copy import deepcopy

import pandas as pd
import pytest

from epi_agent.agent import build_general_system_prompt
from epi_agent.db_rag.tools import build_db_rag_tool_registry
from epi_agent.nhanes_mcp import provider
from epi_agent.protocol import ToolExecutionError
from test_nhanes_python_extraction import context, exporter


@pytest.mark.parametrize(('cycle', 'suffix'), [
    ('2011-2012', 'G'), ('2015-2016', 'I'), ('2021-2023', 'L'),
])
@pytest.mark.parametrize('route', ['single', 'pooled'])
def test_one_release_pooling_error_offers_physical_repair_without_adding_cycles(tmp_path, monkeypatch, cycle, suffix, route):
    ctx = context(tmp_path, cycle + ',2009-2010')
    registry = build_db_rag_tool_registry(studies=ctx.studies)
    demo, measurement = 'DEMO_' + suffix, 'MEASURE_' + suffix
    frames = {(cycle, demo): pd.DataFrame({'SEQN': [1, 2], 'AGE': [19, 60]}),
              (cycle, measurement): pd.DataFrame({'SEQN': [1, 2], 'VALUE': [10., 20.]})}
    exports = []
    monkeypatch.setattr(provider, 'run_session', exporter(frames, exports))
    registry.invoke('nhanes-codebooks', {'study_id': 'nhanes-' + cycle, 'tables': [demo, measurement]}, context=ctx)
    source = 'blackswan-' + (cycle if route == 'single' else 'multi-cycle')
    def field(table, column):
        return {'source': source, 'table': table, 'column': column}
    raw = {
        'study_id': 'nhanes-' + (cycle if route == 'single' else 'multi-cycle'),
        'goal': 'Return adult measurements from the one selected release.',
        'required_fields': [field('demographics', 'SEQN')],
        'concepts': [{'concept_id': 'value', 'label': 'Measurement', 'fields': [field('measurement', 'VALUE')]}],
        'filters': [{'value_constraints': [{**field('demographics', 'AGE'), 'operator': '>=', 'value': 20}]}],
        'operations': [{'name': 'join', 'source': source, 'left_table': 'demographics',
                        'right_table': 'measurement', 'join_type': 'inner',
                        'key_pairs': [{'left_column': 'SEQN', 'right_column': 'SEQN'}]}],
        'cycle_mappings': [{'cycle': cycle, 'tables': {
            'demographics': {'table': demo, 'columns': {'SEQN': 'SEQN', 'AGE': 'AGE'}, 'compatibility': 'Reviewed age.'},
            'measurement': {'table': measurement, 'columns': {'SEQN': 'SEQN', 'VALUE': 'VALUE'}, 'compatibility': 'Reviewed measurement.'},
        }}],
    }
    before = ctx.artifact_store.snapshot()
    original = deepcopy(raw)
    with pytest.raises(ToolExecutionError) as rejected:
        registry.invoke('dbrag-save_dataset_plan', {'plan': raw}, context=ctx)
    error = rejected.value
    assert error.code == 'NHANES_PLAN_UNSUPPORTED' and error.recoverable
    assert isinstance(error.details, dict), 'Missing actionable single-release repair evidence'
    assert error.details['study_id'] == 'nhanes-' + cycle
    assert error.details['source_id'] == 'blackswan-' + cycle
    instruction = error.details['instruction']
    assert all(word in instruction for word in ('physical', 'cycle_mappings', 'pool_derivations'))
    assert 'Do not add releases' in instruction and 'Preserve the requested' in instruction
    assert raw == original and ctx.artifact_store.snapshot() == before and not exports

    # Exercise the advised normal route, with the same scientific selection.
    def physical(table, column):
        return {'source': 'blackswan-' + cycle, 'table': table, 'column': column}
    repaired = {
        'study_id': error.details['study_id'], 'goal': raw['goal'],
        'required_fields': [physical(demo, 'SEQN')],
        'concepts': [{'concept_id': 'value', 'label': 'Measurement', 'fields': [physical(measurement, 'VALUE')]}],
        'filters': [{'value_constraints': [{**physical(demo, 'AGE'), 'operator': '>=', 'value': 20}]}],
        'operations': [{'name': 'join', 'source': error.details['source_id'], 'left_table': demo,
                        'right_table': measurement, 'join_type': 'inner',
                        'key_pairs': [{'left_column': 'SEQN', 'right_column': 'SEQN'}]}],
    }
    ref, = registry.invoke('dbrag-save_dataset_plan', {'plan': repaired}, context=ctx).artifacts
    saved = ctx.artifact_store.require(ref)
    assert saved.status == 'draft' and saved.content['study_id'] == 'nhanes-' + cycle
    assert not saved.content.get('cycle_mappings') and not exports


@pytest.mark.parametrize('cycle', ['2011-2012', '2021-2023', '2017-2020'])
def test_single_source_context_states_catalog_coverage_and_physical_route(tmp_path, cycle):
    from epi_agent.nhanes_mcp.cycles import releases
    source = provider.BlackSwanSource(cycle, tmp_path / 'cache', None)
    rendered = source.render_context()
    assert releases()[cycle].get('label', cycle) in rendered
    assert 'single release' in rendered and 'physical' in rendered
    assert 'cycle_mappings' in rendered


def test_agent_prompt_distinguishes_complete_releases_and_calendar_subsets():
    prompt = build_general_system_prompt(include_db_rag=True, include_nhanes=True)
    rules = ' '.join(prompt.split('For the configured Black Swan NHANES cycles')[1].split())
    assert 'one complete release' in rules and 'physical CDC table and column names' in rules
    assert 'Multiple tables within one release' in rules
    assert 'public annual samples' in rules and 'calendar years' in rules
    assert 'RIDEXMON' in rules and 'season' in rules
    assert 'Do not silently expand' in rules and 'actual coverage' in rules
    assert 'general-request_clarification' in rules
    assert 'event year' in rules and 'survey collection period' in rules
