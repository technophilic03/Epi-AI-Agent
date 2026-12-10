import asyncio
import json

from mcp import ClientSession
from mcp.client.stdio import stdio_client


def test_real_stdio_exposes_only_metadata_until_approval(tmp_path):
    from epi_agent.nhanes_mcp.client import server_parameters
    from epi_agent.nhanes_mcp.provider import BlackSwanSource

    cache = tmp_path / "cache"
    book = cache / "2017-2018" / "DEMO_J.htm"
    book.parent.mkdir(parents=True)
    book.write_text("<dl><dt>Variable Name:</dt><dd>SEQN</dd><dt>SAS Label:</dt><dd>Sequence number</dd></dl>")
    source = BlackSwanSource("2017-2018", cache, None)

    async def invoke():
        async with stdio_client(server_parameters(source)) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                assert {tool.name for tool in (await session.list_tools()).tools} == {"table_codebook", "search_variables"}
                for name in ("export_source", "survey_mean", "fit_regression"):
                    assert (await session.call_tool(name, {})).isError
                result = await session.call_tool("table_codebook", {"cycle": source.cycle, "table": "DEMO_J"})
                assert not result.isError
                assert "SEQN" in json.loads(result.content[0].text)["fields"]
                wrong = await session.call_tool("table_codebook", {"cycle": "2015-2016", "table": "DEMO_J"})
                assert wrong.isError
    asyncio.run(invoke())
