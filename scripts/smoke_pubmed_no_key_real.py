#!/usr/bin/env python3.12
"""One real browser/Bedrock/NCBI smoke, with a five-minute hard deadline.

No dependency responses or credentials are substituted. The optional backend
factory records real NCBI dispatches without changing requests or responses.
Failure evidence is preserved; there is no automatic retry.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
from urllib.parse import urlsplit
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import smoke_bedrock_provider_real as runner

TERRA = 'bedrock:openai.gpt-5.6-terra'
PMID = '19304878'
QUERY = PMID + '[PMID]'
CONTACT = 'xw488@njms.rutgers.edu'


def build_application():
    from api import app as production
    original = production.PubMedCoordinator
    directory = Path(os.environ['REPORT_AGENT_RUNTIME_ROOT']).parent

    def observed_coordinator(*args, **kwargs):
        coordinator = original(*args, **kwargs)
        request = coordinator._request
        def observed(url, **options):
            params = options['params']
            record = {'endpoint': Path(urlsplit(url).path).name,
                'started': time.monotonic(), 'api_key_present': 'api_key' in params,
                'contact_matches': params.get('email') == CONTACT,
                'tool_matches': params.get('tool') == 'epi-agent'}
            with (directory / 'ncbi-dispatches.jsonl').open('a') as log:
                log.write(json.dumps(record) + '\n')
            return request(url, **options)
        coordinator._request = observed
        return coordinator

    production.PubMedCoordinator = observed_coordinator
    return production.build_application()


def server_command(port, **kwargs):
    return [sys.executable, '-m', 'uvicorn', 'scripts.smoke_pubmed_no_key_real:build_application',
        '--factory', '--host', '127.0.0.1', '--port', str(port)]


def browser_flow(args, evidence, base_url, deadline):
    from playwright.sync_api import expect, sync_playwright
    from langchain_core.messages import ToolMessage
    from langgraph.checkpoint.sqlite import SqliteSaver
    from epi_agent.tool_packs.publication.pubmed import PubMedClient, PubMedSettings
    from epi_agent.tool_packs.publication.pubmed_coordinator import PubMedCoordinator
    from utils.conversation_cost import ConversationCostStore

    page = None
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=args.browser_channel, timeout=runner.timeout_ms(deadline))
        try:
            page = browser.new_page(viewport={'width': 1440, 'height': 1000})
            evidence.json('browser-status.json', {'opened': True})
            page.goto(base_url, wait_until='domcontentloaded', timeout=runner.timeout_ms(deadline))
            evidence.page('browser-opened', page)
            page.get_by_label('Model', exact=True).select_option(TERRA, timeout=runner.timeout_ms(deadline))
            marker = 'PUBMED_' + uuid4().hex[:10]
            question = (f'Call publication-search_pubmed with query "{QUERY}" and limit=1, '
                f'then call publication-open_pubmed_article for PMID {PMID}. '
                'Use these two tools exactly once each. Report the actual article title, a '
                'one-sentence summary of its abstract and a clickable PubMed source link. '
                f'Include {marker}. Do not use web search or other tools or run data analysis.')
            evidence.stage = 'real_browser_pubmed'
            page.get_by_label(runner.MESSAGE_LABEL, exact=True).fill(question)
            with page.expect_response(lambda response: response.request.method == 'POST' and response.url.endswith('/messages'),
                                      timeout=runner.timeout_ms(deadline)) as posted:
                page.get_by_role('button', name='Send', exact=True).click()
            response = posted.value
            assert response.ok, response.status
            evidence.thread_id = response.url.split('/threads/', 1)[1].split('/', 1)[0]
            while True:
                state = runner.get_json(f'{base_url}/api/threads/{evidence.thread_id}/state', deadline)
                evidence.state = state
                evidence.json('conversation-pubmed-state.json', state)
                cost = state.get('conversation_cost') or {}
                if state['run']['state'] in {'done', 'error', 'timeout', 'cancelled', 'interrupted'} and not cost.get('pending_calls'):
                    break
                time.sleep(runner.remaining(deadline, 0.25))
            runner.assert_completed_state(state, TERRA, marker, expected_target='us.openai.gpt-5.6-terra')
            runtime = evidence.directory / 'runtime'
            delivered = {}
            with sqlite3.connect(runtime / 'agent_memory_fastapi.db') as connection:
                checkpoint_thread = connection.execute('SELECT thread_id FROM checkpoints ORDER BY checkpoint_id DESC LIMIT 1').fetchone()[0]
                checkpoint = SqliteSaver(connection).get_tuple({'configurable': {'thread_id': checkpoint_thread}})
                for message in checkpoint.checkpoint['channel_values']['messages']:
                    if isinstance(message, ToolMessage):
                        assert message.name in {'publication-search_pubmed', 'publication-open_pubmed_article'}, message.name
                        assert message.name not in delivered, 'Unexpected repeated PubMed tool call'
                        outer = json.loads(message.content)
                        assert outer['artifacts'], 'Missing real owner/thread artifact reference'
                        delivered[message.name] = json.loads(outer['message'])
            evidence.json('pubmed-tool-observations.json', delivered)
            search = delivered['publication-search_pubmed']
            article = delivered['publication-open_pubmed_article']
            assert search['query'] == QUERY and search['hits'][0]['pmid'] == PMID
            assert article['pmid'] == PMID and article['title'] and article['abstract']
            source_url = f'https://pubmed.ncbi.nlm.nih.gov/{PMID}/'
            assert article['pubmed_url'] == source_url
            assistant = page.locator('.message-assistant').filter(has_text=marker).last
            expect(assistant).to_be_visible(timeout=runner.timeout_ms(deadline))
            expect(assistant.locator(f'a[href="{source_url}"]')).to_be_visible(timeout=runner.timeout_ms(deadline))
            assert article['title'].rstrip('.') in assistant.inner_text()
            assert cost['model_cost_usd'] > 0 and cost.get('search_cost_usd', 0) == 0
            assert not cost['is_partial'] and cost['unpriced_calls'] == 0
            dispatches = [json.loads(line) for line in (evidence.directory / 'ncbi-dispatches.jsonl').read_text().splitlines()]
            assert [row['endpoint'] for row in dispatches] == ['esearch.fcgi', 'esummary.fcgi', 'efetch.fcgi']
            assert all(not row['api_key_present'] and row['contact_matches'] and row['tool_matches'] for row in dispatches)
            assert all(later['started'] - earlier['started'] >= 0.349 for earlier, later in zip(dispatches, dispatches[1:]))
            # Reuse the actual production client and on-disk cache across processes.
            # Any unexpected cache miss performs a genuine request and fails below.
            shared = PubMedCoordinator(runtime / 'pubmed_cache.sqlite3')
            actual = shared._request
            cache_misses = []
            def record_miss(*args, **kwargs):
                cache_misses.append(True)
                return actual(*args, **kwargs)
            shared._request = record_miss
            client = PubMedClient(settings_factory=lambda: PubMedSettings(CONTACT, None, 'epi-agent'),
                request=shared.request, coordinator=shared, owner_user_id='local-user')
            assert client.search(query=QUERY, limit=1)[0]['pmid'] == PMID
            assert client.open_article(PMID)['abstract']
            assert not cache_misses, 'Repeat retrieval bypassed the production shared cache'
            store = ConversationCostStore(runtime / 'conversation_costs.sqlite3')
            assert store.summary('other-user', evidence.thread_id)['tracked_calls'] == 0
            page.reload(wait_until='domcontentloaded', timeout=runner.timeout_ms(deadline))
            page.locator('.conversation-history-open-button').first.click(timeout=runner.timeout_ms(deadline))
            expect(page.locator('.message-assistant').filter(has_text=marker).last).to_be_visible(timeout=runner.timeout_ms(deadline))
            evidence.page('successful-pubmed', page)
            evidence.json('result.json', {'status': 'passed', 'retry_performed': False,
                'model': TERRA, 'pmid': PMID, 'ncbi_dispatches': len(dispatches),
                'api_key_required': False, 'repeat_cache_verified': True,
                'source_link_verified': True, 'search_cost_usd': 0,
                'conversation_cost': cost, 'live_cognito_browser_verified': False})
        except BaseException as error:
            evidence.failure(error, page)
            raise
        finally:
            evidence.page('final', page)
            browser.close()


def main():
    prefix = argparse.ArgumentParser(add_help=False)
    prefix.add_argument('--environment-root', type=Path, default=Path(os.environ.get('EPI_AGENT_SMOKE_ENV_ROOT', ROOT)))
    settings, remaining = prefix.parse_known_args()
    os.environ['EPI_AGENT_SMOKE_ENV_ROOT'] = str(settings.environment_root.resolve())
    from utils.env_loader import load_app_environment
    load_app_environment(settings.environment_root)
    os.environ.update(REPORT_AGENT_AUTH_MODE='local', REPORT_AGENT_EXECUTION_BACKEND='local',
        REPORT_AGENT_AI_BUDGET_ENABLED='true', NCBI_API_KEY='', NCBI_EMAIL=CONTACT, NCBI_TOOL='epi-agent',
        TAVILY_API_KEY='', DB_RAG_EMBEDDING_PROFILE='bedrock-cohere-embed-v4',
        DB_RAG_EMBEDDING_MODEL='Bedrock/cohere-embed-v4-1536')
    runner.__file__ = str(Path(__file__).resolve())
    runner.server_command = server_command
    runner.browser_flow = browser_flow
    args = runner.parse_args(remaining)
    assert args.models == [TERRA] and args.expected_default == TERRA
    os.environ['REPORT_AGENT_CUSTOM_MODELS_PATH'] = str(args.artifact_dir.resolve() / 'absent-custom-models.json')
    return runner.worker(args) if args.worker else runner.run(args)


if __name__ == '__main__':
    raise SystemExit(main())
