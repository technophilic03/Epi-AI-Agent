# Epi-AI-Agent

A local AI assistant for epidemiological research, with a browser interface
for exploring study data, reviewing evidence, and running analyses.
Supports macOS and Linux with Python 3.12.

[Watch the demo video](https://drive.google.com/file/d/1A-N8pTOn6tKcZ_D6DLPc62EWvb2e_68E/view?usp=sharing)

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```bash
git clone https://github.com/xutao-wang/Epi-AI-Agent.git
cd Epi-AI-Agent

uv python install 3.12
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt

cp .env.example .env
```

Add a provider API key to `.env`, or configure one when you first start the app.

## Start the app

```bash
python run_fastapi.py
```

Open <http://127.0.0.1:8080/>.

First startup asks you to choose a data folder, configure a model provider,
and acknowledge the generated Python execution warning.
To change providers later, run `python run_fastapi.py --reconfigure`.

## Study data

Install a study package to ask questions about its data. For example, use the
RePORT India Synthetic package:

```bash
python study_installer.py --study report-india-synthetic-0.4.0.tar.gz
```

The installer asks where to store study packages. Install other studies with
the same command and their archive paths, then restart the app.
NHANES uses public CDC data through the bundled MCP integration. Set
`EPI_NHANES_MCP_ONLY=1` and `EPI_NHANES_MCP_CYCLES=all` in `.env`; no
local NHANES package or SQL database is needed. When a data request omits
the survey cycle, the agent asks you to choose one before discovery or planning.
An explicit choice is retained for revisions.

## Model providers

Configure the providers you want in `.env`:

- **OpenAI:** `OPENAI_API_KEY`.
- **Anthropic:** `ANTHROPIC_API_KEY`.
- **OpenRouter:** `OPENROUTER_API_KEY` and models registered in
  `config/custom_models.json`; start from
  [the example configuration](config/custom_models.example.json).
- **Amazon Bedrock (optional):** `BEDROCK_API_KEY` and `BEDROCK_REGION`.


For a local vLLM server, run `python run_fastapi.py --reconfigure` and choose
**Connect to a compatible endpoint**. For HPC setup, see
[the Amarel instructions](config/vllm_amarel/load_llm_amarel_instruction.md).

You need at least one API key or a local vLLM server to start the application.

## Semantic search

The default profile uses OpenAI text-embedding-3-large and `OPENAI_API_KEY`.
If you separately install RePORT India Synthetic 0.5.0, set
`BEDROCK_API_KEY` (or `AWS_BEARER_TOKEN_BEDROCK`) and select the Cohere profile
in `.env` before restarting the app.

```dotenv
DB_RAG_EMBEDDING_PROFILE=bedrock-cohere-embed-v4
```

This profile calls Cohere Embed v4 in `us-east-1` and matches package indexes
declaring `Bedrock/cohere-embed-v4-1536`. Searches fall back to lexical
matching if the selected profile is unavailable or differs from a package's
embedding identity.

## Python analyses

Generated Python runs with your account's permissions and is not an
operating-system sandbox. Read the startup warning before enabling it.
Analysis results are staged for your review.

To add a Python package, update `requirements.txt`, stop the app, and run
`uv pip install -r requirements.txt` before restarting. See
[the execution policy](tools/python_execution_policy.md) for details.

## Feedback

Use the Feedback button to save a support request locally. Export saved requests
with `python scripts/export_feedback.py --db <runtime-root>/feedback.sqlite3`.
