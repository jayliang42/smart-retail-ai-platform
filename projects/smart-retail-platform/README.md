# AI-Powered Smart Retail Operations Platform

An evolving portfolio project for ingesting retail and IoT events, serving operational data,
detecting anomalies, forecasting demand, and providing a grounded, controlled Store Operations
Copilot.

## Current milestone: production-oriented Copilot release candidate

The evolving vertical product now supports:

- store and SKU creation;
- inventory lookup;
- non-negative inventory adjustments;
- idempotent adjustment requests;
- device registration and lookup;
- idempotent device-event ingestion with observed and received timestamps;
- bounded per-device event queries;
- an in-memory repository for fast tests;
- a PostgreSQL repository for the Docker runtime;
- FastAPI/OpenAPI endpoints and automated tests.
- versioned analytics inputs and immutable batch runs;
- a versioned daily sales/inventory CSV contract;
- canonical parsing and explicit data-quality reports;
- a minimal stockout-only detector;
- an explainable inventory-risk detector using only prior observations; and
- last-value and trailing-mean demand forecasts evaluated with walk-forward validation;
- versioned SOP/manual ingestion into PostgreSQL and pgvector;
- cited retrieval and structured Copilot answers;
- typed inventory, device, pricing, and work-order tools;
- persistent human approval for high-risk Agent writes;
- API-key-derived approver identities and role policies;
- role-protected direct operations writes with transactionally persisted actor audit events;
- bounded model retries, timeout, Agent steps, cache, and transient fallback;
- JSON request tracing plus Agent token, latency, tool, and optional cost telemetry; and
- a 60-case deterministic Copilot regression suite in CI.

## Talk to the Copilot

The Copilot has one entry point, `POST /copilot/chat`. The quickest way in is the browser console
at `http://localhost:8000/console` (the API root redirects there): a chat on the left and the
"Needs you" inbox on the right, with Approve and Reject buttons on pending changes. Paste an API
key from `SMART_RETAIL_API_KEYS` to see live data; the key stays in that browser tab only.

There is also a terminal client:

```bash
SMART_RETAIL_URL=http://localhost:8000 SMART_RETAIL_API_KEY=replace-with-your-key \
  .venv/bin/smart-retail-chat
> 牛奶在 Loop 店还有多少？
[answered] Chicago Loop has 12 units of Whole Milk.
> 把价格改成 3.49
[needs_approval] The price change is waiting for a pricing lead.
  waiting for admin, pricing_lead: Set the price of sku-1 at store-1 to 3.49 USD (...) [approval-...]
> /inbox
P0 Dairy case (sensor-1) at store-1 has been above 5°C for 16 minutes
   * Move exposed product to a safe case, notify the store manager and open a critical ...
   - Check product temperature with a calibrated handheld thermometer first
   why: The manual says a reading above 5°C for 15 minutes needs product moved ...
```

(The transcript shows the shape of the output; wording comes from the model.)

- Name stores, products and devices in plain words. The agent looks up the IDs itself and asks
  when several match.
- Send `conversation_id` from the last reply to continue a conversation.
- Every reply has a `status`: `answered`, `needs_approval`, `needs_more_info` or `failed`.
- Price and inventory changes wait for an approver. `GET /approvals` lists the ones your role can
  decide; after a decision, the next chat turn tells the agent what happened.
- Without a model API key, or without `X-API-Key`, chat still answers from the procedures
  (`mode: knowledge_only`).
- `GET /copilot/inbox` shows what needs you now: patrol findings (P0 most urgent), each with
  options, a recommended choice and the reason, plus approvals for your role. The patrol checks
  refrigeration devices and, when an analytics run exists, the newest stockout, low-coverage and
  demand-spike signals from the latest run. It also checks prices changed in the last 14 days:
  P1 for an unexpected currency or a price at least 5 times away from the store's earlier price or
  from the median of at least 3 other stores, P2 for more than double or less than half. The
  thresholds are patrol defaults, not SOP rules, and the patrol never changes a price itself.
- `smart-retail-patrol --fail-on-p0` runs the same patrol from cron and exits 2 on a P0. Add
  `--notify-url` (or `SMART_RETAIL_PATROL_WEBHOOK_URL`) to post new findings to a Slack-style
  incoming webhook, `--notify-min-priority P1` to include P1, and `--state-file` (or
  `SMART_RETAIL_PATROL_STATE_FILE`) so each finding is sent only once. A failed post exits 3.
- Questions can be in Chinese. In knowledge-only mode a built-in store-operations glossary adds
  the English terms before searching the English procedures; the agent translates its own
  `search_knowledge` queries.
- `SMART_RETAIL_COPILOT_MISSION` adds standing rules for your deployment to the agent's
  instructions.

`/copilot/ask` and `/copilot/agent` still work for existing callers.

### Choose a model

The agent runs on OpenAI or on Claude. Both use an API key billed per token; a ChatGPT or Claude
chat subscription cannot be used here. Put the variables in `.env` (see `.env.example`) or export
them; `docker compose` passes them to the API container.

| Variable | Provider | Meaning |
| --- | --- | --- |
| `SMART_RETAIL_LLM_PROVIDER` | both | `openai` or `anthropic`. Optional: without it, OpenAI is used when `OPENAI_API_KEY` is set, otherwise Claude when `ANTHROPIC_API_KEY` is set. |
| `OPENAI_API_KEY` | OpenAI | API key. |
| `OPENAI_MODEL` | OpenAI | Model name, default `gpt-5.6-luna`. |
| `ANTHROPIC_API_KEY` | Claude | API key from the Claude Console. |
| `ANTHROPIC_MODEL` | Claude | Model name, default `claude-opus-5-6`. |
| `ANTHROPIC_EFFORT` | Claude | `low`, `medium` (default), `high`, `xhigh` or `max`. Higher is more thorough and costs more. |
| `SMART_RETAIL_INPUT_COST_PER_MILLION_USD`, `SMART_RETAIL_OUTPUT_COST_PER_MILLION_USD` | both | Optional prices for the per-run cost estimate. |

To try Claude on your own machine without creating a key:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
SMART_RETAIL_LLM_PROVIDER=anthropic .venv/bin/uvicorn --app-dir src smart_retail.api.app:app
```

A server or container needs `ANTHROPIC_API_KEY`. Notes on the Claude adapter:

- Tools are sent in strict mode and the final answer uses structured output with the same schema
  as the OpenAI path, so the citation checks are unchanged.
- It enables Anthropic's server-side fallback (`fallbacks: "default"`): if the model declines a
  request, the API retries it on Anthropic's default fallback model instead of failing the turn.
- `claude-opus-5-6` needs an organization with 30-day data retention; under zero data retention
  set `ANTHROPIC_MODEL=claude-opus-5-5`.
- `OPENAI_BASE_URL` and `ANTHROPIC_BASE_URL` work as in each SDK when you run outside Docker; add
  them to `compose.yaml` if you need them in the container.

See [the architecture](docs/ARCHITECTURE.md), [English demo script](docs/DEMO_SCRIPT.md), and
[delivery checklist](PROJECT_PLAN.md).

## Evaluate the inventory anomaly baselines

Run the evaluation from the project root:

```bash
PYTHONPATH=src .venv/bin/python -m smart_retail.analytics.cli \
  data/evaluation/inventory_anomalies_v1.csv
```

The checked-in `inventory_anomalies_v1` dataset is a small synthetic, hand-labeled contract and
regression dataset. It verifies data validation, time ordering, detector behavior, and metric
calculation. Its perfect score for the richer rule set is **not** evidence of production accuracy;
the labels closely follow the documented rules. A later evaluation version will use held-out,
human-reviewed operational cases.

The same command evaluates one-step demand forecasts on 24 comparable target dates. In v1, the
last-value baseline has MAE `4.75` and the trailing-mean baseline has MAE `3.29`. This comparison
validates the no-future-data evaluation path; the sample is too small and synthetic to select a
production forecasting method.

## Persist a batch and query results

Start PostgreSQL and the API so that Alembic applies the analytics schema:

```bash
docker compose up --build --detach
```

Then run the validated batch against PostgreSQL:

```bash
DATABASE_URL='postgresql+psycopg://smart_retail:local-development-only@localhost:5432/smart_retail' \
PYTHONPATH=src .venv/bin/python -m smart_retail.analytics.batch \
  data/evaluation/inventory_anomalies_v1.csv --run-id local-analytics-v1
```

The run ID binds the dataset version, detector configuration, forecaster configuration, and output
rows. Results can be filtered and bounded through:

```text
GET /analytics/runs/{run_id}
GET /analytics/runs/{run_id}/anomalies?store_id=...&sku=...&limit=...
GET /analytics/runs/{run_id}/forecasts?store_id=...&sku=...&limit=...
```

The anomaly result table stores only flagged cases; the forecast table stores all target dates after
the warm-up period.

## Ingest knowledge and run the Copilot

With PostgreSQL running, ingest the versioned manifest. Replaying an unchanged source is safe.

```bash
DATABASE_URL='postgresql+psycopg://smart_retail:local-development-only@localhost:5432/smart_retail' \
PYTHONPATH=src .venv/bin/python -m smart_retail.knowledge.ingestion \
  data/knowledge/manifest.json
```

Search and ask for a cited answer:

```bash
curl -X POST http://localhost:8000/knowledge/search \
  -H 'content-type: application/json' \
  -d '{"query":"verified dairy temperature above 5 degrees","limit":3}'

curl -X POST http://localhost:8000/copilot/ask \
  -H 'content-type: application/json' \
  -d '{"question":"What should I do after a verified 15-minute high-temperature alarm?"}'
```

Without `OPENAI_API_KEY`, `/copilot/ask` uses the deterministic extractive fallback. Without a
model key (OpenAI or Claude, see [Choose a model](#choose-a-model)), the multi-step
`/copilot/agent` endpoint returns 503. With a key, the agent uses strict structured output and
strict function schemas: the OpenAI Responses API or the Claude Messages API.

## Evaluate the Copilot contracts

```bash
PYTHONPATH=src .venv/bin/python -m smart_retail.copilot.evaluation \
  data/evaluation/copilot_eval_v1.jsonl data/knowledge/manifest.json
```

`copilot_eval_v1` has 60 cases: 30 retrieval cases, 10 citation/grounding cases, 10 tool-contract
cases, and 10 approval-policy cases. The checked-in baseline has Recall@3 `1.0`, MRR `0.9778`, and
accuracy `1.0` for the other three categories. This is a small synthetic English regression set;
it does not measure live-model answer quality or real-store performance.

An additional 12-case end-to-end suite is ready for an explicitly configured live model:

```bash
PYTHONPATH=src .venv/bin/python -m smart_retail.copilot.live_evaluation \
  data/evaluation/copilot_live_agent_v1.jsonl data/knowledge/manifest.json
```

It measures exact tool/status sequences, approval behavior, required knowledge sections, tokens,
latency, and optional cost. It uses the same provider settings as the API (`--model` overrides the
model name) and fails fast when no provider is configured; there is no checked-in live score yet.

## Approve a high-risk Agent action

Configure opaque keys as a JSON mapping. Identities and roles come from the server configuration,
not from request bodies.

```bash
export SMART_RETAIL_API_KEYS='{
  "replace-with-random-operator-key":{"actor_id":"operator-1","role":"operator"},
  "replace-with-random-pricing-key":{"actor_id":"pricing-lead-1","role":"pricing_lead"},
  "replace-with-random-admin-key":{"actor_id":"admin-1","role":"admin"}
}'
```

The authenticated Agent may create a pending request. A pricing lead can then execute an approved
price change:

```bash
curl -X POST http://localhost:8000/approvals/APPROVAL_ID/decision \
  -H 'content-type: application/json' \
  -H 'X-API-Key: replace-with-random-pricing-key' \
  -d '{"approved":true}'
```

Direct operations writes also require a configured key. Catalog writes require `admin`; device
registration accepts `manager` or `admin`; device-event and inventory writes accept `operator`,
`manager`, or `admin`. The write and its actor audit event commit in the same database transaction,
and only `admin` can query `GET /audit-events`.

Do not commit real API keys. The current API-key boundary is suitable for a portfolio deployment;
a production enterprise deployment should integrate a managed identity provider, key rotation,
scoped service accounts, and an external append-only audit sink.

## Observability and cost configuration

Every HTTP response carries `X-Request-ID`. Logs include a JSON event with method, path, status, and
latency. Agent responses include provider attempts, input/output tokens, tool calls, latency, and an
optional cost estimate. Cost is only computed when both deployment-specific rates are configured:

```bash
export SMART_RETAIL_INPUT_COST_PER_MILLION_USD='replace-with-current-rate'
export SMART_RETAIL_OUTPUT_COST_PER_MILLION_USD='replace-with-current-rate'
```

The older `OPENAI_INPUT_COST_PER_MILLION_USD` and `OPENAI_OUTPUT_COST_PER_MILLION_USD` names still
work.

Rates are intentionally not hardcoded because model pricing can change.

## Run locally

Use Python 3.12 or 3.13. The host's default Python may be newer than the supported project
runtime.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/pytest
.venv/bin/uvicorn --app-dir src smart_retail.api.app:app --reload
```

Without `DATABASE_URL`, the API uses the in-memory repository. Open
`http://localhost:8000/console` to talk to the Copilot, or `http://localhost:8000/docs` to explore
the API.

## Run with PostgreSQL

```bash
export SMART_RETAIL_API_KEYS='{
  "local-admin-key":{"actor_id":"local-admin","role":"admin"}
}'
# Optional, to use the agent: also set OPENAI_API_KEY or ANTHROPIC_API_KEY (see Choose a model)
docker compose up --build
```

The API is available at `http://localhost:8000`; PostgreSQL is exposed on port `5432` for
local inspection. Docker runs the one-shot `migrate` service first and starts the API only after
`alembic upgrade head` succeeds.

The application image runs as the non-root `appuser` user. The database image includes pgvector.

Run the PostgreSQL integration test while the database container is running:

```bash
TEST_DATABASE_URL='postgresql+psycopg://smart_retail:local-development-only@localhost:5432/smart_retail' \
  .venv/bin/pytest tests/test_postgres_repository.py
```

## Database migrations

Alembic is the only owner of schema changes. Do not add `metadata.create_all()` to application
startup.

```bash
DATABASE_URL='postgresql+psycopg://smart_retail:local-development-only@localhost:5432/smart_retail' \
  .venv/bin/alembic upgrade head

DATABASE_URL='postgresql+psycopg://smart_retail:local-development-only@localhost:5432/smart_retail' \
  .venv/bin/alembic check
```

Create a new migration after changing SQLAlchemy metadata:

```bash
DATABASE_URL='postgresql+psycopg://smart_retail:local-development-only@localhost:5432/smart_retail' \
  .venv/bin/alembic revision --autogenerate -m 'describe the schema change'
```

Review generated migrations before applying them; autogeneration cannot infer every data-migration
or deployment-safety requirement.

## CI and cloud release

`.github/workflows/ci.yml` runs Ruff, basedpyright, the full test suite against pgvector PostgreSQL,
`alembic check`, the 60-case Copilot regression suite, and an OCI image build.

`render.yaml` defines a Docker web service plus managed PostgreSQL. Its pre-deploy command applies
migrations and idempotently ingests the checked-in knowledge manifest. `OPENAI_API_KEY` (or
`ANTHROPIC_API_KEY` with `SMART_RETAIL_LLM_PROVIDER=anthropic`) and `SMART_RETAIL_API_KEYS` are
dashboard-provided secrets. Creating the external resources is
intentionally left to an authorized cloud account owner.

## Example flow

```bash
curl -X POST http://localhost:8000/stores \
  -H 'content-type: application/json' \
  -H 'X-API-Key: local-admin-key' \
  -d '{"store_id":"store-1","name":"Chicago Loop"}'

curl -X POST http://localhost:8000/skus \
  -H 'content-type: application/json' \
  -H 'X-API-Key: local-admin-key' \
  -d '{"sku":"sku-1","name":"Milk"}'

curl -X POST http://localhost:8000/inventory/adjustments \
  -H 'content-type: application/json' \
  -H 'X-API-Key: local-admin-key' \
  -d '{"request_id":"delivery-1","store_id":"store-1","sku":"sku-1","quantity_delta":12,"reason":"morning delivery"}'

curl -X POST http://localhost:8000/devices \
  -H 'content-type: application/json' \
  -H 'X-API-Key: local-admin-key' \
  -d '{"device_id":"sensor-1","store_id":"store-1","device_type":"temperature_sensor","display_name":"Dairy sensor"}'

curl -X POST http://localhost:8000/device-events \
  -H 'content-type: application/json' \
  -H 'X-API-Key: local-admin-key' \
  -d '{"event_id":"event-1","device_id":"sensor-1","event_type":"temperature_reading","observed_at":"2026-08-11T10:00:00Z","payload":{"temperature_c":3.2}}'

curl 'http://localhost:8000/audit-events?resource_type=inventory' \
  -H 'X-API-Key: local-admin-key'
```

## Planned evolution

1. Add cursor pagination and structured error envelopes to the operations API.
2. Replace synthetic analytics labels with independently reviewed operational incidents and compare
   stronger forecasting candidates.
3. Run live-model evaluation with human-reviewed English and Chinese cases; record groundedness,
   task success, p95 latency, and real cost.
4. Deploy the checked-in blueprint to an authorized account and run public migration, health,
   retrieval, authentication, and approval smoke tests.
