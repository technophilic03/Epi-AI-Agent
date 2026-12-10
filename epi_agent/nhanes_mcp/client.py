"""One child server and initialized MCP session per discovery or approved export."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from epi_agent.protocol import ToolExecutionError


def server_parameters(source, job: Path | None = None):
    if source.cycles:
        raise ValueError("Select one exact physical release for the MCP session")
    environment = {"NHANES_MCP_CACHE": str(source.cache), "EPI_NHANES_SESSION_CYCLE": source.cycle,
                   "PYTHONDONTWRITEBYTECODE": "1"}
    if source.data_dir:
        environment["NHANES_MCP_DATA_DIR"] = str(source.data_dir)
    if job is not None:
        environment["EPI_NHANES_JOB"] = str(job)
    return StdioServerParameters(command=sys.executable, args=["-m", "epi_agent.nhanes_mcp.server"],
                                 cwd=Path(__file__).resolve().parents[2], env=environment)


async def _run(source, calls, job):
    allowed = {"export_source"} if job is not None else {"search_variables", "table_codebook"}
    if any(name not in allowed for name, _ in calls):
        raise ValueError("Operation outside this extraction-only session")
    results = []
    async with asyncio.timeout(120):
        async with stdio_client(server_parameters(source, job)) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                for name, arguments in calls:
                    result = await session.call_tool(name, arguments)
                    if result.isError:
                        raise ValueError(result.content[0].text[:400])
                    results.append(json.loads(result.content[0].text))
    return results


def run_session(source, calls, job=None):
    # The graph also invokes synchronous tools from an already-running event loop.
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            return executor.submit(asyncio.run, _run(source, calls, job)).result()
    except Exception as exc:
        cause = exc
        while isinstance(cause, BaseExceptionGroup):
            cause = cause.exceptions[0]
        raise ToolExecutionError("NHANES_MCP_FAILED", f"Black Swan MCP: {cause}", recoverable=True) from exc
