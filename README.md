# Running Finance Agent Benchmark

Our Finance Agent benchmark evaluates LLMs on their ability to use tools to research and answer complex financial questions about companies, financial statements, and SEC filings.

The agent has access to the following tools:

- `web_search`: Search the web for information (via Tavily)
- `edgar_search`: Search the SEC's EDGAR database for filings
- `parse_html_page`: Parse and extract content from web pages
- `retrieve_information`: Access stored information from previous steps
- `price_history`: Fetch historical daily OHLCV price data for supported equities/ETFs, crypto, and FX using a single tool with `asset_class` routing

For more details on the benchmark, please refer to our [public website](https://www.vals.ai/benchmarks/fabv2).

## Set up

### Dependencies

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) for dependency management. Then run:

```
make install
source .venv/bin/activate
```

### Platform

Access to the Vals platform is gated and requires approval. Please reach out to us at [vals.ai](https://www.vals.ai/) to request access.

Once approved, make an account on [platform.vals.ai](https://www.platform.vals.ai/auth) with your company email address. Go to the admin page and create a new API key for yourself.

### Environment Variables

Create a `.env` file in the root of the project and add the following:

```
# Shared OpenAI-compatible endpoint for all models
AGENT_BASE_URL=https://your-endpoint.example.com/v1
AGENT_API_KEY=<api_key>

# Tool API Keys
TAVILY_API_KEY=<tavily_api_key>  # supports semicolon-separated failover keys, e.g. key1;key2;key3
SEC_EDGAR_API_KEY=<sec_api_key>  # supports semicolon-separated keys for round-robin rotation, e.g. key1;key2;key3
PRICING_DATA_API_KEY=<pricing_data_api_key> # Tiingo API key
```

You can create a Tavily API key [here](https://tavily.com/), and an SEC API key [here](https://sec-api.io/).

The `.env` takes precedence over set environment variables.

All models use `AGENT_BASE_URL` and `AGENT_API_KEY` through the OpenAI-compatible
Chat Completions API. The `--model` value is sent unchanged as the request's
`model` field, including names containing `/` such as `Qwen/Qwen3-8B`.
The base URL may be either an API base such as `https://host/v1` or a full
`https://host/v1/chat/completions` URL. Both the main agent and the retrieval
helper use this shared endpoint.

Set the shared endpoint to your vLLM server or relay service. To select a model
served by that endpoint, change `--model`. A gateway that serves both deployments
can route each request using its `model` field. To connect directly to a different
server, update the shared URL and API key.

Finally, you should add the "Test Suite IDs" to suites.json. These should have generally been provided to you via email, but you can also find them in the platform, by navigating to the "Test Suites" page, clicking the relevant test suite, and looking on the right sidebar under "Test Suite ID".

## Running the benchmark

For a list of command line options, run `finance-agent --help`

To run, for example, a single question on openai/gpt-5.2-2025-12-11:

```
finance-agent --questions "What was Apple's revenue in 2023?" --model openai/gpt-5.2-2025-12-11
```

You can specify multiple questions at once:

```
finance-agent --questions "What was Apple's revenue in 2023?" "What was NFLX's revenue in 2024?"
```

You can also specify a list of questions in a text file, one question per line:

```
finance-agent --question-file data/public.txt
```

The default configuration is the one we used to run the benchmark.

### Reasoning and custom request options

Use `--reasoning-effort` to select a value supported by your model endpoint:

```bash
finance-agent --model my-model --question-file data/public.txt --reasoning-effort high
```

The value is forwarded through model-library; supported values depend on the
model and service. Omitting this option preserves the model/server defaults.
`--reasoning-effort none` sends the literal string `none`, which is different
from omitting the option. `--max-tokens` controls the generation limit and
`--temperature` controls sampling; neither selects a reasoning effort.

Use `--extra-body` to send a JSON object of backend-specific fields.
For example, a vLLM Qwen deployment whose
chat template supports `enable_thinking` can be called with:

```bash
finance-agent --model qwen3.5-9b --question-file data/public.txt \
  --extra-body '{"chat_template_kwargs":{"enable_thinking":true}}'
```

Set `enable_thinking` to `false` to disable thinking on a template that supports
that switch. On servers that support a separate reasoning token budget, include
the server's documented field, for example:

```bash
finance-agent --model qwen3.5-9b --question-file data/public.txt \
  --extra-body '{"chat_template_kwargs":{"enable_thinking":true},"thinking_token_budget":8192}'
```

These fields are passed through without translating effort levels into budgets;
support depends on the server version and model template. Both the main agent
and the `retrieve_information` helper receive the options; the helper continues
to disable prompt caching. Nested objects are merged, with per-query overrides
taking precedence over configured defaults.

`--extra-body` requires a JSON object. Setting `reasoning_effort` in both the
flag and the JSON object is rejected. Python callers passing an existing
`llm=` to `get_agent` must configure that model directly instead of using
`Parameters.extra_body`.

### List of Models

Use the model IDs exposed by the endpoint configured in `AGENT_BASE_URL`.
For vLLM, use the deployed model's served name. For a relay service, use its
documented model ID.

## Logs

The agent writes detailed logs to the `logs/` directory. Each run creates a timestamped directory with per-question log files containing tool usage, token counts, and error tracking.

## Converting trajectories to SFT

Run `convert.py` from the project directory to export successful trajectories in
ms-swift Agent JSONL format. For a layout such as
`1121_top/trajectories/q001`, pass `1121_top` as the input root. The converter
automatically masks failed tool calls, the assistant message before `Continue`,
and system/user/tool-response context. It preserves assistant reasoning in
`<think>` tags.

To keep only trajectories whose evaluated rubric score is **strictly above 90%**:

```bash
python3 convert.py \
  --input /path/to/1121_top \
  --scores evaluations \
  --score-above 90 \
  --output /path/to/sft.jsonl
```

`--scores` accepts either a `scores.json` file produced by
`finance_agent/evaluate_rollouts.py`, or a directory in which those reports are
found recursively. The filter uses each item's `score.percent` (0–100). Use
`--min-score 90` instead of `--score-above 90` to include scores equal to 90.
Omit both the scores path and the threshold to retain the original conversion
behavior. `--limit N` limits the number exported after filtering; multiple
input roots can be supplied after `--input`.

Scores are matched by source result path, then by the shared model/run/question
path suffix when a server path prefix has changed. If the downloaded folders
were renamed, a question ID and matching final answer can identify a unique
source. The final answer must match in every case (ignoring surrounding
whitespace). Missing, failed, or stale evaluations are skipped; ambiguous
sources and conflicting or invalid scores are reported as conversion errors.

The converter also writes `<output>.report.json`, including the score threshold,
reports used, match counts, reasons for skipping trajectories, mask counts, and
conversion errors. A successful trajectory must still have `success: true`,
`stop_reason: "done_tool"`, and a nonempty final answer, and pass the existing
history/tool-call validation.
