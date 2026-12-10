"""IAM-authenticated AgentCore search with conversation-scoped accounting.

The pinned botocore model predates InvokeWebSearch. Use the documented HTTP
operation with the same standard SigV4 signer and refreshing credential chain.
One invocation makes one request; no invisible paid SDK retries are enabled.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import json
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

import boto3
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
import httpx

from utils.ai_budget import BudgetLedger
from utils.conversation_cost import ConversationCostTracker


SEARCH_MODEL_ID = 'agentcore:web-search.v1'
# https://aws.amazon.com/bedrock/agentcore/pricing/ (reviewed 2026-12-01).
# Organization-wide free queries are invoice credits, not a per-user allowance.
SEARCH_PRICE_USD = Decimal('0.007')
_REGIONS = frozenset({'us-east-1', 'us-east-2', 'us-west-2', 'eu-west-1',
                      'ap-southeast-2', 'ap-northeast-1'})


def validate_search(query, max_results):
    if not isinstance(query, str) or not 1 <= len(query.strip()) <= 200:
        raise ValueError('Search query must contain 1–200 nonblank characters.')
    if type(max_results) is not int or not 1 <= max_results <= 10:
        raise ValueError('Search must request 1–10 results.')
    return query.strip()


class AgentCoreWebSearch:
    def __init__(self, *, region_name: str = 'us-east-1', session: Any = None,
                 transport: httpx.BaseTransport | None = None):
        if region_name not in _REGIONS:
            raise ValueError('AWS web search requires a supported commercial Region.')
        self.region_name = region_name
        self.endpoint = f'https://bedrock-agentcore.{region_name}.amazonaws.com/web-search/web-search.v1/invoke'
        self._session = session if session is not None else boto3.Session(region_name=region_name)
        self._transport = transport

    def search(self, query: str, max_results: int = 5, *,
               before_dispatch: Callable[[], None] | None = None) -> dict[str, Any]:
        query = validate_search(query, max_results)
        try:
            credentials = self._session.get_credentials()
            if credentials is None:
                raise ValueError('missing credentials')
            credentials = credentials.get_frozen_credentials()
        except Exception:
            raise RuntimeError('AWS credentials are required for web search; use the application IAM role or an AWS profile.') from None
        body = json.dumps({'searchQuery': query, 'maxResults': max_results}, separators=(',', ':')).encode()
        request = AWSRequest(method='POST', url=self.endpoint, data=body,
                             headers={'Content-Type': 'application/json'})
        SigV4Auth(credentials, 'bedrock-agentcore', self.region_name).add_auth(request)
        try:
            with httpx.Client(timeout=30.0, follow_redirects=False, transport=self._transport) as client:
                # This hook must be after all local preparation and before the
                # first possible network dispatch. A failed reservation aborts.
                if before_dispatch is not None:
                    before_dispatch()
                response = client.post(self.endpoint, content=body, headers=dict(request.headers))
        except httpx.TimeoutException:
            raise RuntimeError('AWS web search timed out; the request was not retried.') from None
        except httpx.RequestError:
            raise RuntimeError('AWS web search could not complete; the request was not retried.') from None
        if response.status_code != 200:
            raise RuntimeError(f'AWS web search failed (HTTP {response.status_code}); check the application IAM role and service availability.')
        try:
            payload = response.json()
            rows = payload['results']
            if not isinstance(rows, list):
                raise ValueError('results must be a list')
            results = []
            for row in rows[:max_results]:
                if not isinstance(row, dict) or not isinstance(row.get('text'), str):
                    raise ValueError('invalid result')
                url = row.get('url')
                if not isinstance(url, str):
                    continue
                parsed = urlsplit(url)
                if parsed.scheme not in {'https', 'http'} or not parsed.hostname or parsed.username or parsed.password:
                    continue
                result = {'title': str(row.get('title') or url)[:300], 'url': url, 'content': row['text'][:2000]}
                if row.get('publishedAt'):
                    result['published_at'] = row['publishedAt']
                results.append(result)
            result = {'provider': 'amazon-bedrock-agentcore', 'query': query, 'results': results}
            # ToolResult limits model-visible messages to 12,000 characters.
            # Bound extracts here so truncation cannot cut off citation URLs
            # or turn the serialized search result into incomplete JSON.
            def observation_size():
                message = json.dumps(result, ensure_ascii=True, separators=(',', ':'), sort_keys=True)
                # The model sees an outer JSON object whose message is itself
                # serialized JSON. Include that second escaping layer.
                return len(json.dumps({'artifacts': [], 'message': message}, ensure_ascii=True,
                                      separators=(',', ':'), sort_keys=True))

            while results and observation_size() > 11_000:
                longest = max(results, key=lambda item: len(item['content']))
                if len(longest['content']) > 100:
                    longest['content'] = longest['content'][:len(longest['content']) // 2]
                else:
                    results.pop()
            return result
        except (ValueError, KeyError, TypeError):
            raise RuntimeError('AWS web search returned an invalid response.') from None


class BrokerWebSearch:
    """Call only the private search operation; never expose role credentials.

    Hosted systemd blocks IMDS for the web process. The existing Unix broker
    owns IAM signing, while the authenticated web process owns user accounting.
    """
    def __init__(self, socket_path: Path, *, transport: httpx.BaseTransport | None = None):
        self.socket_path = Path(socket_path)
        if not self.socket_path.is_absolute():
            raise ValueError('Web search broker socket must be absolute.')
        self._transport = transport

    def search(self, query: str, max_results: int = 5, *, before_dispatch=None):
        query = validate_search(query, max_results)
        transport = self._transport if self._transport is not None else httpx.HTTPTransport(uds=str(self.socket_path), retries=0)
        try:
            with httpx.Client(transport=transport, base_url='http://executor', timeout=35, follow_redirects=False) as client:
                if before_dispatch is not None:
                    before_dispatch()
                response = client.post('/v1/web-search', json={'protocol_version': 1, 'query': query, 'max_results': max_results})
        except httpx.RequestError:
            raise RuntimeError('AWS web search broker could not complete; the request was not retried.') from None
        if response.status_code != 200:
            raise RuntimeError(f'AWS web search broker failed (HTTP {response.status_code}); check broker service and IAM permissions.')
        try:
            result = response.json()
            if result['provider'] != 'amazon-bedrock-agentcore' or not isinstance(result['results'], list):
                raise ValueError
            return result
        except (ValueError, TypeError, KeyError):
            raise RuntimeError('AWS web search broker returned an invalid response.') from None


@dataclass(frozen=True)
class MeteredWebSearch:
    client: AgentCoreWebSearch | BrokerWebSearch
    tracker: ConversationCostTracker
    ledger: BudgetLedger | None = None

    def search(self, query: str, max_results: int = 5) -> dict[str, Any]:
        reservation = identifier = None
        dispatched = False
        cost = None

        def before_dispatch():
            nonlocal reservation, identifier, dispatched
            if self.ledger is not None:
                reservation = self.ledger.reserve(self.tracker.owner_user_id, SEARCH_MODEL_ID, SEARCH_PRICE_USD)
            identifier = self.tracker.start('search', SEARCH_MODEL_ID)
            dispatched = True

        try:
            result = self.client.search(query, max_results, before_dispatch=before_dispatch)
            cost = SEARCH_PRICE_USD
            if self.ledger is not None:
                self.ledger.settle(reservation, cost)
            return result
        finally:
            # Unknown outcomes retain the conservative budget reservation and
            # show an incomplete estimate instead of claiming free usage.
            if dispatched:
                self.tracker.finish(identifier, cost)
