#!/usr/bin/env python3.12
"""Real single-release recovery and collection-period routing checks.

EPI_RELEASE_ROUTING_CASE selects single, partial, or whole. Each case runs once
in a fresh evidence directory under the existing sub-five-minute watchdog.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.review_continuation_smoke import main
from scripts.smoke_nhanes_mcp_extraction_real import MODEL, checkpoint_store, record
from scripts.smoke_nhanes_mcp_only_real import PROMPT_LABEL
from scripts.smoke_nhanes_python_extraction_real import prepare_environment

QUESTIONS = {
    'partial': (
        'Using NHANES participants surveyed in calendar years 2012 and 2013 only, '
        'estimate the overall mean BMI among adults aged 20 or older. I need those '
        'two calendar years specifically. Show the dataset plan before extracting data.'
    ),
    'whole': (
        'Using NHANES 2011-2014, extract all participants aged 20 or older with their '
        'participant ID, age and survey-release indicator. One row per participant within '
        'each release. This is a data extract only, without estimates or analysis. '
        'Show the dataset plan for approval before extracting data.'
    ),
}


def inspect_routing(page, conversation, out, stage):
    mode = os.environ['EPI_RELEASE_ROUTING_CASE']
    question = QUESTIONS[mode]
    timeout = lambda: min(8000, conversation.remaining_ms())
    page.get_by_label('Model', exact=True).select_option(MODEL, timeout=timeout())
    page.get_by_label(PROMPT_LABEL).fill(question, timeout=timeout())
    page.get_by_role('button', name='Send', exact=True).click(timeout=timeout())
    conversation.wait_for_thread()

    def ready():
        state = conversation.state()
        conversation.check_run(state)
        if state.get('active_interrupt') or state['run']['state'] == 'done':
            return state
        return None

    state = conversation.wait_until(ready, 'release routing decision')
    record(out / 'routing-state.json', state)
    store = checkpoint_store(conversation.checkpoint, conversation.thread, out / 'routing-checkpoint.json')
    page.screenshot(path=str(out / 'routing.png'), timeout=timeout())
    event = state.get('active_interrupt')
    assert event, 'Agent ended without the required release-selection pause; inspect saved response'
    forbidden = {'subset', 'db_rag_result', 'dataset', 'analysis_dataset', 'analysis_run', 'extraction_code', 'validated_sql'}
    assert not any(store.list_artifacts(kind=kind) for kind in forbidden)
    assert not state['datasets']
    assert not list((out / 'cache').rglob('*.xpt'))
    assert not list((out / 'runtime').rglob('*.parquet'))
    if mode == 'partial':
        assert event['type'] == 'agent_clarification', 'A partial calendar range requires a choice before plan construction'
        assert not store.list_artifacts(kind='dataset_plan'), 'Agent proposed a substitute period before clarification'
        region = page.get_by_role('region', name='Clarification needed', exact=True)
        text = region.inner_text(timeout=timeout())
        record(out / 'visible-clarification.json', {'text': text, 'interrupt': event})
        assert event['options'] and len(event['options']) >= 2
        stage('partial_period_paused_without_plan_or_data', scientific_review_required=True)
    else:
        assert event['type'] == 'dataset_plan_review', 'A complete two-release range should reach ordinary plan review'
        plan = store.require(event['artifact']['id'])
        assert plan.content['study_id'] == 'nhanes-multi-cycle'
        mappings = plan.content['cycle_mappings']
        assert {m['cycle'] for m in mappings} == {'2011-2012', '2013-2014'}
        assert len(mappings) == 2
        physical = {m['cycle']: {t['table'] for t in m['tables'].values()} for m in mappings}
        assert physical == {'2011-2012': {'DEMO_G'}, '2013-2014': {'DEMO_H'}}
        record(out / 'whole-range-plan.json', plan.model_dump(mode='json'))
        stage('whole_period_pooled_plan_paused_before_data', scientific_review_required=True)


if __name__ == '__main__':
    mode = os.environ.get('EPI_RELEASE_ROUTING_CASE')
    if mode == 'single':
        from scripts.smoke_clarified_goal_generalization_real import CASES, exercise
        os.environ['EPI_GOAL_GENERALIZATION_CASE'] = 'cholesterol_age'
        question = CASES['cholesterol_age']['question']
        callback = exercise
    elif mode in QUESTIONS:
        question, callback = QUESTIONS[mode], inspect_routing
    else:
        raise SystemExit('Set EPI_RELEASE_ROUTING_CASE to single, partial, or whole')
    main('nhanes_release_routing_' + mode, exercise_callback=callback,
         initial_request=question, prepare_environment=prepare_environment, require_empty=True)
