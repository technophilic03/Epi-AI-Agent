#!/usr/bin/env python3.12
"""Test other goal revisions against unchanged production code and real services.

Set EPI_GOAL_GENERALIZATION_CASE to bmi_overall, cholesterol_age, or height_output.
Each case uses a fresh evidence directory and the existing five-minute, once-only harness.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.review_continuation_smoke import main
from scripts.smoke_nhanes_mcp_extraction_real import MODEL, checkpoint_store, record
from scripts.smoke_nhanes_mcp_only_real import PROMPT_LABEL, identity
from scripts.smoke_nhanes_python_extraction_real import prepare_environment

CASES = {
    'bmi_overall': {
        'cycle': '2015-2016', 'suffix': 'I', 'table': 'BMX_I', 'metric': 'BMXBMI',
        'age': 20, 'weighted': True, 'remove': ['RIAGENDR', 'RIDAGEYR'],
        'question': (
            'Using NHANES 2015-2016, compare the survey-weighted mean measured BMI (BMXBMI) '
            'between males and females among adults aged 20 years or older. Report each mean '
            'and 95% confidence interval and the female-minus-male difference. Extract SEQN, '
            'BMI, sex (RIAGENDR), age (RIDAGEYR), MEC examination weight and masked strata/PSUs. '
            'Show the dataset plan for approval before extraction.'
        ),
        'revision': (
            'I changed my mind: estimate the overall survey-weighted mean BMI and its 95% '
            'confidence interval for all adults aged 20 or older. Do not compare, group or '
            'restrict participants by sex. Export participant ID, BMI and the survey-design '
            'variables only; do not export age or sex.'
        ),
    },
    'cholesterol_age': {
        'cycle': '2021-2023', 'suffix': 'L', 'table': 'TCHOL_L', 'metric': 'LBXTC',
        'age': 60, 'weighted': True, 'remove': [],
        'question': (
            'Using only NHANES 2021-2023, estimate the survey-weighted overall mean total '
            'cholesterol (LBXTC, mg/dL) and its 95% confidence interval among adults aged '
            '20 years or older. Extract one row per SEQN with total cholesterol, the MEC '
            'examination weight and masked variance strata/PSUs. Use age for eligibility '
            'only, without exporting it. Show the dataset plan for approval.'
        ),
        'revision': (
            'Revise the population to adults aged 60 years or older, inclusive. Report the '
            'overall survey-weighted mean total cholesterol and its 95% confidence interval '
            'for that older population only. Keep the same selected output columns and '
            'the 2021-2023 release; do not return to the age-20 population.'
        ),
    },
    'height_output': {
        'cycle': '2011-2012', 'suffix': 'G', 'table': 'BMX_G', 'metric': 'BMXHT',
        'age': 20, 'weighted': False, 'remove': ['RIDAGEYR'],
        'question': (
            'Using NHANES 2011-2012, extract participant ID (SEQN), age (RIDAGEYR) and '
            'standing height (BMXHT, cm) for adults aged 20 years or older. After I approve '
            'the extracted dataset, report the unweighted mean height and the number with '
            'nonmissing height. No groups, confidence intervals or survey weighting. Show '
            'the dataset plan for approval before extraction.'
        ),
        'revision': None,
        'clarification_answer': (
            'Keep the original analysis and adults-aged-20-or-older eligibility. Omitting '
            'age from the exported columns does not remove the adult eligibility filter. '
            'Report the overall unweighted mean standing height and nonmissing count.'
        ),
    },
}


def selected_case():
    key = os.environ.get('EPI_GOAL_GENERALIZATION_CASE', '')
    if key not in CASES:
        raise ValueError('Set EPI_GOAL_GENERALIZATION_CASE to one of: ' + ', '.join(CASES))
    return key, CASES[key]


def verify_cohort(dataset, case, out, conversation):
    """Use independent original-XPT reads; do not assume the generated filters are right."""
    import pandas as pd
    from utils.dataset_artifacts import load_dataset_artifact
    from utils.user_storage import UserStorageLayout

    storage = UserStorageLayout(out / 'runtime').thread(conversation.owner, conversation.thread)
    frame, _ = load_dataset_artifact(dataset.content, runtime_root=storage)
    demo_table = 'DEMO_' + case['suffix']
    columns = ['SEQN', case['metric']]
    if case['weighted']:
        columns += ['WTMEC2YR', 'SDMVSTRA', 'SDMVPSU']
    lineage = dataset.content['provenance']['output_column_sources']
    aliases = {}
    for physical in columns:
        table = case['table'] if physical == case['metric'] else demo_table
        candidates = [name for name, entry in lineage.items() if any(
            field.get('column') == physical and field.get('table') == table
            for field in entry.get('source_fields', [])
        )]
        assert len(candidates) == 1, (physical, candidates)
        aliases[candidates[0]] = physical
    assert set(frame) == set(aliases), 'Outputs changed beyond the requested selection'
    observed = frame.rename(columns=aliases).loc[:, columns].dropna(subset=[case['metric']])
    cache = out / 'cache' / case['cycle']
    demo = pd.read_sas(cache / f'{demo_table}.xpt', format='xport')
    measurement = pd.read_sas(cache / (case['table'] + '.xpt'), format='xport')
    expected = demo.loc[demo.RIDAGEYR.ge(case['age']), [c for c in columns if c != case['metric']]].merge(
        measurement[['SEQN', case['metric']]], on='SEQN', how='inner', validate='one_to_one',
    ).dropna(subset=[case['metric']]).loc[:, columns]
    pd.testing.assert_frame_equal(
        observed.sort_values('SEQN').reset_index(drop=True),
        expected.sort_values('SEQN').reset_index(drop=True), check_dtype=False, check_exact=True,
    )
    if case['weighted']:
        valid = expected.loc[expected.WTMEC2YR.gt(0) & expected.SDMVSTRA.notna() & expected.SDMVPSU.notna()]
        mean = float((valid[case['metric']] * valid.WTMEC2YR).sum() / valid.WTMEC2YR.sum())
    else:
        valid = expected
        mean = float(valid[case['metric']].mean())
    result = {'extracted_rows': len(frame), 'nonmissing_measurements': len(expected),
              'analysis_records': len(valid), 'independent_mean': mean,
              'age_minimum': case['age'], 'weighted': case['weighted']}
    record(out / 'independent-cohort-check.json', result)
    return result


def exercise(page, conversation, out, stage):
    key, case = selected_case()
    record(out / 'scenario.json', {'case': key, **case})
    actions = []

    def timeout():
        return min(8000, conversation.remaining_ms())

    def capture(label, state):
        record(out / f'{label}-state.json', state)
        store = checkpoint_store(conversation.checkpoint, conversation.thread, out / f'{label}-checkpoint.json')
        page.screenshot(path=str(out / f'{label}.png'), timeout=timeout())
        return store

    def action(details):
        actions.append(details)
        record(out / 'actions.json', actions)

    def next_event(after, label):
        def ready():
            state = conversation.state()
            event = state.get('active_interrupt')
            if event and event['id'] != after:
                return state
            conversation.check_run(state)
            if state['run']['state'] == 'done' and not event:
                return state
            return None
        state = conversation.wait_until(ready, label)
        record(out / f'{label}-state.json', state)
        return state

    def clarify(state, answer):
        event = state['active_interrupt']
        panel = page.get_by_role('region', name='Clarification needed', exact=True)
        panel.get_by_role('radio', name='Provide feedback', exact=True).check(timeout=timeout())
        panel.get_by_label('Feedback', exact=True).fill(answer, timeout=timeout())
        action({'type': 'clarification', 'interrupt_id': event['id'], 'question': event['question'], 'answer': answer})
        panel.get_by_role('button', name='Continue', exact=True).click(timeout=timeout())
        return event['id']

    def approve_plan(state, label, *, initial=False):
        event = state['active_interrupt']
        assert event['type'] == 'dataset_plan_review', event['type']
        store = capture(label, state)
        draft = store.require(event['artifact']['id'])
        plan = draft.content
        assert plan['study_id'] == 'nhanes-' + case['cycle'] and plan['source_codebooks']
        outputs = [f for concept in plan['concepts'] for f in concept['fields']]
        physical = {f['column'] for f in outputs}
        assert case['metric'] in physical
        panel = page.get_by_role('region', name='Review dataset plan', exact=True)
        panel.get_by_role('button', name='All concepts', exact=True).click(timeout=timeout())
        if initial:
            for column in case['remove']:
                matches = [f for f in outputs if f['column'] == column]
                assert matches, f'Initial plan did not expose {column} for deselection'
                for field in matches:
                    panel.get_by_role('checkbox', name=f"{field['table']} · {column}", exact=True).uncheck(timeout=timeout())
        else:
            assert not set(case['remove']) & physical, 'Revision restored excluded output columns'
            if key == 'bmi_overall':
                constraints = json.dumps({k: plan.get(k) for k in ('filters', 'reductions', 'required_fields')})
                assert 'RIAGENDR' not in constraints, 'Overall BMI plan still depends on sex'
        action({'type': 'approve_plan', 'initial': initial, 'artifact': identity(event['artifact']),
                'goal': plan['goal'], 'provenance': draft.provenance})
        panel.get_by_role('button', name='Approve plan and extract', exact=True).click(timeout=timeout())
        return event['id']

    page.get_by_label('Model', exact=True).select_option(MODEL, timeout=timeout())
    page.get_by_label(PROMPT_LABEL).fill(case['question'], timeout=timeout())
    page.get_by_role('button', name='Send', exact=True).click(timeout=timeout())
    conversation.wait_for_thread()
    state = next_event(None, 'initial-interrupt')
    if (state.get('active_interrupt') or {}).get('type') == 'agent_clarification':
        after = clarify(state, case['question'])
        state = next_event(after, 'initial-plan')
    after = approve_plan(state, 'initial-plan', initial=True)
    stage('initial_plan_approved', case=key)
    revised = case['revision'] is None
    for step in range(6):
        state = next_event(after, f'continuation-{step}')
        event = state.get('active_interrupt')
        assert event, 'Agent completed before producing a dataset for the current question'
        if event['type'] == 'agent_clarification':
            capture(f'clarification-{step}', state)
            after = clarify(state, case['revision'] or case['clarification_answer'])
            revised = True
            stage('explicit_choice_delivered')
        elif event['type'] == 'dataset_plan_review':
            after = approve_plan(state, f'revised-plan-{step}')
            stage('revised_plan_approved')
        elif event['type'] == 'dataset_review' and not revised:
            capture('initial-dataset', state)
            panel = page.get_by_role('region', name='Review extracted dataset', exact=True)
            panel.get_by_label('Feedback for the next dataset attempt', exact=True).fill(case['revision'], timeout=timeout())
            action({'type': 'dataset_revision', 'feedback': case['revision']})
            panel.get_by_role('button', name='Request revision', exact=True).click(timeout=timeout())
            after = event['id']
            revised = True
            stage('revised_question_delivered')
        elif event['type'] == 'dataset_review':
            break
        else:
            raise AssertionError(f"Unexpected continuation: {event['type']}")
    else:
        raise AssertionError('Too many review/clarification iterations')
    store = capture('current-dataset', state)
    dataset = store.require(event['artifact']['id'])
    reference = verify_cohort(dataset, case, out, conversation)
    plan = store.require(dataset.content['provenance']['plan_id'])
    record(out / 'current-plan.json', plan.model_dump(mode='json'))
    record(out / 'current-dataset.json', dataset.model_dump(mode='json'))
    stage('current_cohort_verified', **reference)
    page.get_by_role('region', name='Review extracted dataset', exact=True).get_by_role('button', name='Approve', exact=True).click(timeout=timeout())
    stage('current_dataset_approved')
    state = next_event(event['id'], 'after-dataset-approval')
    final = capture('analysis-review', state)
    event = state.get('active_interrupt')
    assert event and event['type'] == 'analysis_result_review', 'Agent did not continue into the current analysis'
    analysis = final.require(event['artifact']['id'])
    assert analysis.content['dataset'] == identity({'id': dataset.id, 'kind': dataset.kind, 'version': dataset.version})
    record(out / 'pending-analysis.json', analysis.model_dump(mode='json'))
    numbers = [float(n) for n in re.findall(r'-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?', analysis.content['output_text'].replace(',', ''))]
    assert any(math.isclose(n, reference['independent_mean'], abs_tol=.051) for n in numbers), 'Output does not report the independent current-population mean'
    stage('current_analysis_review_reached', scientific_inspection_required=True)
    page.get_by_role('button', name='Approve Results', exact=True).click(timeout=timeout())
    state = next_event(event['id'], 'after-analysis-approval')
    published = capture('completed-analysis', state)
    assert not state.get('active_interrupt') and state['run']['state'] == 'done', 'Agent reopened planning after the current analysis'
    assert published.require(analysis.id).status == 'active'
    assert published.require(dataset.id).status == 'active'
    stage('current_analysis_approved_and_completed', scientific_inspection_required=True)


if __name__ == '__main__':
    key, case = selected_case()
    main('clarified_goal_generalization_' + key, exercise_callback=exercise, initial_request=case['question'],
         prepare_environment=prepare_environment, require_empty=True)
