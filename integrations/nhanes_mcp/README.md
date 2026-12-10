# Black Swan NHANES source

The vendor directory contains the MIT-licensed Black Swan Causal Labs nhanes-mcp 0.5.1 source at commit `d3bbbabe9454fec2e68a15c6f46136e386a9154e`. Its license and project documentation accompany the files. [Pinned source](https://github.com/Black-Swan-Causal-Labs/nhanes-mcp/tree/d3bbbabe9454fec2e68a15c6f46136e386a9154e)

Epi-Agent launches `epi_agent.nhanes_mcp.server` over MCP stdio. The facade imports the vendored catalog by repository namespace. Metadata calls use CDC variable listings and codebook HTML. An approved extraction session uses the upstream XPT loader and exports the authorized physical columns with the original row grain. Dataset transformations and analysis belong to Epi-Agent. The upstream survey server and statistical dispatch are never started by the integration.

## Public variable listing cache

The Epi-Agent facade serializes listing access across processes for each CDC cycle and component. On a cache miss or interrupted listing, it uses the pinned catalog to populate a private cache, validates the returned columns and cycle/component, then atomically publishes the complete listing. A valid listing is reused as-is, and download or filesystem errors reach the caller.

The dedicated internal smoke uses the production MCP client and stdio server against public CDC metadata. It saves concurrent cold and recovery search responses, listing hashes, and the DEMO_J codebook. It checks that warm listings stay intact and that the metadata calls create no participant files or extraction jobs.

```sh
.venv/bin/python scripts/smoke_nhanes_listing_cache_real.py --output /path/to/new-evidence-directory
```

## MCP-only acquisition

Set `EPI_NHANES_MCP_ONLY=1` to expose every release in the pinned catalog. Set `EPI_NHANES_MCP_CYCLES=all` explicitly or supply a comma-separated restriction such as `2015-2016,2017-2018`. These startup settings bind Black Swan as the sole acquisition source for those NHANES releases and disable `NHANES_MCP_DATA_DIR`. The public CDC cache remains available. When a matching NHANES package is installed and registered, its publication knowledge, study design, and overview remain available. Other studies retain their existing source configuration.

The dedicated cold-cache smoke uses the compiled UI, the production FastAPI and MCP servers, and GPT-5.6 Terra through Bedrock. It creates an empty package registry and public cache in the output directory. It checks plan revision and approval, verifies acquisition from fresh CDC downloads, and independently checks the extracted cohort and survey design fields against the original XPTs. It also checks dataset approval, CSV download, native Python result review, and publication of the captured PNG. The analysis check validates every reported numeric occurrence of the requested labels against the independent reference, including counts repeated in a frequency table.

Provide an environment root with the local Bedrock configuration, a Terra model-profile file, and a JSON scenario with the scientific requests in `question`, `plan_revision`, and `analysis_question`. The scenario is specific to the 2017–2018 diabetes workflow and revises the eligibility age to 40 through 64. The script records one attempt per output directory and retains the startup bindings, requests, review states, checkpoints, and artifacts reached during that attempt.

```sh
.venv/bin/python scripts/smoke_nhanes_mcp_only_real.py \
  --output /path/to/evidence \
  --environment-root /path/to/local/checkout \
  --model-profile /path/to/model-profile.json \
  --scenario /path/to/scenario.json
```

## Approved Python preparation

The single-release studies retain their original IDs. With two or more enabled releases the registry also exposes `nhanes-multi-cycle`. Pass its study ID and the desired physical `cycle` to each `nhanes-search` and `nhanes-codebooks` call. Propose the plan using `blackswan-multi-cycle` as its logical source. Each entry in `cycle_mappings` names a release and maps logical table and column names to inspected physical identities. Record the scientific compatibility of definitions, coding and units in each table mapping.

Plan review displays the physical mappings, ordered joins, filters, reductions, pooling warnings, and any proposed design-field derivations. The Python worker prepares each release independently and stacks the outputs at the unique `CYCLE`, participant-ID grain. An overlap such as 2017–2018 plus 2017–March 2020 fails validation. The 2021–2023 redesign prompts a warning about cross-release estimates.

A reviewed `scaled_weight` derivation retains the selected input weight and adds a column using the explicitly approved multiplier for each release. Null input weights remain null. For example, pooling two comparable two-year cycles with corresponding original weights can use factors of 0.5 each. The pinned catalog assigns 3.2 years to 2017–March 2020. The early 1999–2002 combination requires attention to four-year weights. A reviewed `cycle_stratum` derivation retains its input and combines the release and original stratum in a separate column. The appropriate weight depends on the component and subsample in the requested analysis.

After approval, MCP checks pinned codebooks and acquires whole public XPTs under `NHANES_MCP_CACHE`. A change to a cutoff or another column in that XPT reuses the file. A new table or release acquires its own file. Successful parsing precedes atomic cache publication. A malformed cached XPT or discovery codebook triggers one checksum-aware retry. An approved extraction requires the exact pinned codebook digest. Configure a shared persistent path such as `/srv/epi-agent/runtime/nhanes-mcp-cache` outside the release directory.

At the XPORT-to-Parquet boundary, SAS blank character responses become nullable strings with missing values. Nonblank character codes retain their spelling, including leading zeroes. The private preparation job receives only the approved physical columns. A time- and resource-bounded Python child verifies the exported Parquet and generated program hashes and runs the exact program stored in `extraction_code`. Its receipt identifies the preparation helper, helper hash, Python, pandas and PyArrow versions, and output hash. Plans, programs, derived data, receipts and quality reports live in the owner's thread. The original plan and cohort remain available through semantic revision and replacement review. Historical SQL datasets retain their original execution records.

## Persistent public cache and private review records

The service account shares complete CDC XPT and codebook bytes across users
and jobs at `NHANES_MCP_CACHE/<cycle>/<TABLE>.xpt` and `<TABLE>.htm`.
Acquisition provenance distinguishes `cdc_download` and `upstream_cache`
and records SHA-256 for both files. Retain the cache outside each release
directory. To prepare a cache from existing public sources, inventory trusted
CDC URLs, release/table identities and digests, stage verified regular XPT
and HTML files, verify the staged XPORT member, participant rows and physical fields against the trusted inventory, and parse the exact codebook before atomic publication. Let the service rebuild its
metadata listing pickles from CDC. Transfer private runtime records through
the owner-scoped application recovery procedure. The hosted cache is prepared
and inactive pending release authorization. [Staged import validation and publication](../../docs/aws/nhanes-mcp-cutover.md#prepare-or-move-public-source-files)

The real pooled smoke uses the compiled frontend, production API, Bedrock
model and Black Swan MCP. Its first review requests ages 20 and above from
2015–2016 and 2017–2018. After an isolated API restart, dataset feedback
requests ages 40 and above with original BMI. The smoke checks fresh and
cached acquisition, both pending reviews' exact **Code used** bytes, the
earlier pending dataset, and the final CSV against an independent XPORT
reader. Its watchdog reserves one attempt per evidence directory. That
directory contains private prompts, checkpoint records and selected outputs.

```sh
.venv/bin/python scripts/smoke_nhanes_python_extraction_real.py \
  --output /path/to/fresh-private-evidence \
  --environment-root /path/to/local/checkout \
  --model-profile /path/to/model-profile.json
```
