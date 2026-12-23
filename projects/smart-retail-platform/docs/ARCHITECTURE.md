# Architecture

```mermaid
flowchart LR
    Client["Store systems / operator"] --> API["FastAPI + API-key identity"]
    API --> Repo["RetailRepository boundary"]
    Repo --> PG["PostgreSQL + pgvector"]

    Events["Inventory, sales, device events"] --> API
    Batch["Validated analytics batch"] --> Repo
    Batch --> Models["Anomaly rules + demand forecast baselines"]

    API --> Chat["/copilot/chat: conversation + status"]
    Chat --> Copilot["Copilot service / bounded AgentRunner"]
    Patrol["Store patrol: manual-based P0/P1/P2 rules"] --> Repo
    API --> Inbox["/copilot/inbox: findings + approvals by role"]
    Inbox --> Patrol
    Cron["smart-retail-patrol (cron)"] --> Patrol
    Copilot --> Cache["Bounded embedding cache"]
    Cache --> Retrieval["Versioned knowledge retrieval"]
    Retrieval --> PG
    Copilot --> LLM["OpenAI Responses or Claude Messages, structured output"]
    LLM --> Tools["Typed tool gateway"]
    Tools --> Repo
    Tools --> Approval["Persistent approval state machine"]
    Approval --> Human["Authenticated manager / pricing lead"]
    Human --> Tools

    API --> Telemetry["JSON request logs + trace ID + latency"]
    Copilot --> Telemetry
    CI["GitHub Actions"] --> Tests["Unit + PostgreSQL + 60-case eval + image build"]
```

## Trust boundaries

- The model never writes directly to PostgreSQL. It can only request a named, schema-validated
  tool call.
- Inventory adjustments and price changes requested by the Agent are persisted as pending
  approvals. Execution requires a server-resolved API-key identity with an allowed role.
- Direct operations writes require a server-resolved role and persist an actor audit event in the
  same transaction as the business mutation. Audit queries are admin-only.
- Conversations belong to the API-key identity that started them; another identity gets 404.
  Without a key, chat answers from the procedures only and cannot call tools.
- Write tools get their idempotency key from the server (conversation ID + model call ID), so a
  model cannot reuse or invent one.
- Generated citations are checked against the exact knowledge chunks and tool results available in
  that run. Invented citation IDs fail the request.
- PostgreSQL constraints and idempotency keys remain the final defense against invalid or repeated
  writes.
- A context-local request ID propagates from HTTP middleware through model attempts and tool calls,
  allowing one request to be reconstructed from JSON events without logging tool arguments or API
  secrets.

## Conversation storage

- With `DATABASE_URL`, conversations are rows in `copilot_conversations`: the owner's actor ID
  (`anonymous` without a key), the last 20 messages as plain text, and the IDs of approvals still
  to be reported. Whatever people type is therefore data at rest and is included in database
  backups. Without `DATABASE_URL` it stays in the memory of one API process.
- A conversation expires 12 hours after its last activity and is unreadable from then on. The next
  chat request from anyone deletes all expired rows. On an API that receives no chat requests, they
  stay until one arrives; run `DELETE FROM copilot_conversations WHERE updated_at < now() -
  interval '12 hours'` on a schedule if you need a strict limit.
- Each owner keeps at most 500 conversations; the least recently active go first. Callers without a
  key share one owner, so they cannot push out an authenticated user's conversations.
- No transaction or connection is held while the model runs. A finished turn is added to the newest
  stored state in one transaction. Two turns running at once on one conversation do not see each
  other; both are kept, in the order they finish.
- A requested approval is saved as soon as the tool call returns, and a decision stays listed as
  unreported until the turn that reports it is saved. If the API dies mid-turn, the next turn
  reports the decision again rather than losing it.
- If the database fails while a finished turn is being saved, the reply is still returned, with a
  `notice` that it was not saved, because the turn may already have made a change. The
  `conversation_id` stays usable; it only lacks that turn.

## Runtime paths

The local path uses Docker Compose with a pgvector-enabled PostgreSQL container. The cloud blueprint
uses the same application image, a managed Render PostgreSQL instance, an Alembic pre-deploy gate,
and deterministic knowledge ingestion. The API can run without a model key for retrieval and
extractive cited answers; the live multi-step Agent intentionally returns 503 when no model provider
is configured.

## Known boundaries

- The offline hashing embedder is lexical and English-oriented. It is a deterministic development
  baseline, not a production semantic-retrieval model.
- The 60-case suite exercises deterministic retrieval, citation, tool, and policy contracts. It
  does not yet measure a live LLM's answer quality because no API key is available in this runtime.
- The separate 12-case live Agent suite is executable but has no recorded result until an authorized
  API key is configured.
- API keys are a deliberately narrow portfolio identity boundary, not an enterprise identity
  platform. Production use still needs managed identity, rotation, service-account scopes, and an
  external append-only audit sink.
