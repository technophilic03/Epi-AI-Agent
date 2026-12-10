#!/usr/bin/env python3
"""Run the five curated Bedrock choices through the production browser once.

Uses real dependencies, exact API/rendered catalogs and AWS usage targets.
Maximum duration: 300 seconds; preserves failure evidence without retrying.
"""
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import smoke_bedrock_provider_real as runner

SELECTED_APP_IDS = (
    "bedrock:deepseek.v3.2", "bedrock:minimax.minimax-m2.5",
    "bedrock:qwen.qwen3-coder-next", "bedrock:openai.gpt-5.6-terra",
    "bedrock:google.gemma-4-31b",
)


def parse_args(argv=None):
    args = runner.parse_args(argv)
    args.models = list(SELECTED_APP_IDS)
    args.expected_default = "bedrock:openai.gpt-5.6-terra"
    args.exact_catalog = True
    args.excluded_providers = ["anthropic"]
    args.expected_targets = {model: model.removeprefix("bedrock:") for model in args.models}
    args.expected_targets[args.expected_default] = "us.openai.gpt-5.6-terra"
    return args


if __name__ == "__main__":
    arguments = parse_args()
    raise SystemExit(runner.worker(arguments) if arguments.worker else runner.run(arguments))
