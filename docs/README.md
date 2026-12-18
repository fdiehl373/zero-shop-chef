# Zero-Shop Weeknight Chef: Architecture and Approach

This document explains how Zero-Shop Weeknight Chef works, why it uses a multi-agent design, and what operational trade-offs come with it. It targets an IT-savvy senior manager reviewing the system for reliability, cost, security, and maintainability. For developer setup commands, see the [project README](../README.md). For hosting the app for a household on a personal Google Cloud account, see the [deployment cookbook](DEPLOYMENT_COOKBOOK.md).

## Problem

Busy households often skip cooking on weeknights because they lack time to shop, lose track of expiring groceries, and throw away usable food. A generic chatbot does not solve that workflow reliably. It has no durable view of what sits in the fridge, assumes ingredients the household does not own, mixes up fresh and expired food, and combines casual advice with destructive edits in one unconstrained prompt.

Zero-Shop Weeknight Chef addresses four concrete workflows:

1. Track two inventory tiers: separate perishable fridge and freezer items (with expiry dates and food-safety risk classes) from pantry staples such as pasta, rice, flour, salt, and oil (with low-stock thresholds).
2. Plan grounded meals: propose dinners that use only owned ingredients within a stated time budget, suggest optional 1-to-2-item unlock meals and pantry substitutions, and chain prep or leftovers across multiple weeknights.
3. Run Friday rescue and restock: turn remaining soon-to-expire ingredients into a low-waste dinner and produce one categorized weekend shopping list.
4. Capture receipts and taste memory: parse pasted receipt text or uploaded receipt photos into staged inventory updates, deduct ingredients after cooking, and learn durable taste preferences from feedback.

## Design approach

The architecture follows one main rule: use language models for flexible interpretation and prose, and use deterministic Python code for facts, math, and hard safety boundaries.

Models excel at reading messy grocery receipts, matching a dinner request to a mood, chaining Monday's extra rice into Tuesday's fried rice, and writing clear instructions. They are poor replacements for a database or a policy engine. Therefore, the application never lets a model invent stock, calculate unit conversions in its head, approve its own allergen compliance, or execute a high-impact change without a runtime gate.

The codebase runs on [Google ADK for Python](https://google.github.io/adk-docs/) and was scaffolded with the [Google Agents CLI](https://google.github.io/agents-cli/). All sample recipes, inventory rows, allergies, and test receipts are synthetic.

## System architecture

Instead of one large agent holding 15 tools and a sprawling prompt, a lightweight coordinator routes each request to one of three focused specialists. Three application-level plugins wrap the entire agent graph so safety, logging, tracing, and memory sync apply uniformly regardless of which agent handles a turn.

```mermaid
flowchart TD
    User["User (Web UI / CLI / A2A / API)"] --> Plugins["App Plugins: Safety, Observability, Memory Sync"]
    Plugins --> Root["Coordinator (zero_shop_chef)"]
    Root --> Inv["Inventory and Intake Agent"]
    Root --> Pipe["Meal Planning Pipeline (Sequential)"]
    Root --> Rescue["Friday Rescue Agent"]
    Pipe --> Loop["Refinement Loop (max 3 passes)"]
    Loop --> Planner["Meal Planner (structured draft)"]
    Planner --> Critic["Safety Critic (structured verdict)"]
    Critic --> Gate["Approval Gate (deterministic code)"]
    Gate -- "violations found" --> Planner
    Loop --> Presenter["Plan Presenter (Markdown reply)"]
    Inv --> Tools["15 Typed Tools (4 with HITL gate)"]
    Planner --> Tools
    Critic --> Tools
    Rescue --> Tools
    Tools --> Store[("Kitchen Store: SQLite or Firestore")]
    Plugins -. "background task" .-> Mem[("Memory Store: SQLite or Memory Bank")]
```

Splitting the system into specialists keeps each agent's prompt short, narrows the tools a model can call on a given turn, and lets each role run on a model sized for its difficulty.

| Component | Pattern | Responsibility | Writes state? |
| :--- | :--- | :--- | :--- |
| Coordinator | LLM router | Handles greetings, preference lookups, and standalone feedback; delegates other tasks | Feedback only |
| Inventory and intake | Specialist LLM agent | Lists and edits stock, parses receipts, deducts cooked meals, manages allergens | Yes (gated for high risk) |
| Meal planning pipeline | Sequential + bounded loop | Drafts, audits, validates, and formats single-night and multi-day plans | No (read-only) |
| Approval gate | Deterministic code agent | Re-runs the constraint validator and exits the loop only on a clean pass | Session state only |
| Friday rescue | Specialist LLM agent | Builds clear-the-fridge meals and consolidated weekend shopping lists | Lists and exports |

Notice that the meal planning pipeline has no write access to inventory or allergens. A planning request cannot mutate household stock even if a prompt tries to trick it.

## Request lifecycle

When a user asks, "I have 20 minutes tonight. What can I cook without buying anything?", the application processes the turn in seven steps:

1. The safety plugin scans the incoming message for prompt-injection patterns (and calls Google Cloud Model Armor when configured). It replaces blocked prompts with a neutral placeholder before session storage so malicious text cannot poison later turns.
2. The coordinator recognizes a dinner-planning request and transfers control to the meal planning pipeline.
3. The planner loads household allergens and taste memories, reads current inventory, and runs hybrid recipe search. It returns a typed draft listing zero-shop meals, optional unlocks, and any excluded items.
4. The safety critic runs the deterministic constraint validator against the draft and checks time caps, steps, and refusal notes. It emits a typed pass or fail verdict with specific fixes.
5. The approval gate executes the same constraint validator directly in Python, independent of the critic's verdict. If any violation remains, it overrides the verdict to fail and sends the draft back to the planner, up to three total iterations.
6. The presenter turns the verified draft into concise Markdown. If the loop hit its iteration cap with unresolved issues, the presenter withholds the failing meals and states why.
7. The safety plugin checks the outgoing reply for leaked prompt markers, unsafe expired-food claims, and echoed personal data. After the run finishes, the memory sync plugin queues a background task that scrubs a copy of the session and stores it in long-term memory.

High-impact actions follow a pause-and-resume path. When a user asks to purge expired food, the runtime stops before running the tool, emits a confirmation event, and waits for an explicit approve or reject response. Because the app enables ADK resumability, the session stays intact across that pause and the database remains untouched until the user approves.

## Model routing

Running one frontier model for every step wastes money and adds latency on simple routing or validation calls. The application maps each workload to one of three Gemini tiers, all configurable through environment variables, plus an embedding model for semantic recipe search.

| Tier | Default model | Thinking level | Assigned workloads |
| :--- | :--- | :--- | :--- |
| Planning | `gemini-4-neon` | Medium | Multi-day chaining, per-night time budgets, substitutions |
| Fast | `gemini-4-hydrogen` | Low | Coordinator routing, multimodal receipt intake, Friday rescue, presentation |
| Lite | `gemini-3.5-flash-lite` | Default | Safety critic, history compaction, background taste-memory extraction |
| Embeddings | `gemini-embedding-001` | N/A | Optional 768-dimension recipe vectors (offline hash vectors by default) |

Inference calls target the `global` Vertex AI endpoint because Gemini 4 models are served there, while stateful and regional services (Firestore, Agent Runtime, and Model Armor) stay pinned to a chosen region such as `us-central1`. Each agent puts its fixed constitution in ADK's static instruction block to benefit from implicit prefix caching. Explicit ADK context caching is intentionally omitted because `gemini-4-hydrogen` does not support it.

## Data and memory

The application separates operational data from conversational memory across three stores so each can scale, expire, and be audited independently.

| Store | What it holds | Local default | Google Cloud option |
| :--- | :--- | :--- | :--- |
| Kitchen store | Inventory, staged receipts, allergens, 20-recipe catalog, feedback, taste memories, shopping lists | SQLite with stored vectors | Firestore Native with 768-dim vector index |
| Session store | Active multi-turn chat events, tool calls, and resumable approval pauses | SQLite (`DatabaseSessionService`) | Vertex AI Session Service (or SQL URI) |
| Long-term memory | Searchable cross-session history preloaded into new chats | SQLite (`SqliteMemoryService`) | Vertex AI Memory Bank |

Recipe retrieval combines semantic vector similarity with exact ingredient overlap, expiry urgency, and hard filtering for allergens and expired high-risk foods. When Gemini embeddings are enabled, the provider truncates vectors to 768 dimensions and L2-normalizes them to stay within Firestore's 2048-dimension vector index limit.

Long conversations are kept bounded by ADK event compaction. Once a session crosses 6 turns or 24,000 tokens, the lite model summarizes older events while retaining recent turns verbatim for continuity.

Taste-memory extraction runs off the critical path. When a user logs feedback ("loved it, less chili next time"), the tool saves the scrubbed feedback immediately and starts a tracked background task to extract structured likes, dislikes, and spice preferences. On server shutdown, the FastAPI lifespan waits up to 10 seconds for in-flight memory tasks to finish so updates are not dropped.

## Safety and governance

No single check catches every failure mode, so the application layers deterministic checks around the models.

| Layer | Threat or risk | Control |
| :--- | :--- | :--- |
| Input guardrail | Prompt injection, jailbreaks, session poisoning | Pattern scanner plus optional regional Model Armor; overwrites blocked user text |
| Tool I/O guardrail | Indirect injection in receipts or external recipes | Scans receipt input and recipe/receipt outputs before the model acts on them |
| Tool contracts | Malformed arguments, silent crashes | Strict Pydantic schemas rejecting unknown fields, explicit enum lists, guided error envelopes |
| Food safety | Allergens (including hidden sources like satay) and spoiled food | Hard filters in search, critic audit, and mandatory Python gate before presentation |
| Privacy (PII) | Emails, phones, cards, IBANs, SSNs, loyalty IDs, names, addresses | Local regex and Luhn scrubber plus optional Cloud DLP on logs, records, memory sync, and egress |
| Secrets and egress | Leaked API keys, SSRF on webhook export | Secret Manager resolver with per-secret IAM; HTTPS-only public-IP check and HMAC-SHA256 signing |

Four actions require explicit human confirmation before execution:

1. Committing a staged grocery receipt batch into inventory.
2. Purging expired items from inventory.
3. Removing a recorded household allergen.
4. Exporting a weekend shopping list to an external webhook (local Markdown and JSON exports run immediately).

When a tool fails validation or hits a missing record, it returns a structured error containing an error code, a plain message, and a recovery hint rather than raising an unhandled exception. The model uses that hint to correct its call or explain the limit to the user.

If you enable Model Armor, you can choose between availability and strictness. By default an unreachable Model Armor endpoint logs a warning and falls back to local checks; setting `MODEL_ARMOR_FAIL_CLOSED` to `true` blocks the request or response instead.

## Observability and testing

Operations teams need to reconstruct why an agent took an action without leaking user data into logs. The observability plugin emits single-line structured JSON logs with Cloud Logging severity fields and records both sides of every model and tool call: the intended action and redacted arguments beforehand, and the actual status, error code, and duration afterward.

OpenTelemetry links those events into one trace from initial query to final answer, including storage queries and background memory tasks. Raw prompt and response content capture in spans stays disabled by default.

Quality checks run in three layers:

1. Offline CI runs on every push and pull request with no cloud credentials. It checks that the lockfile uses only public PyPI, then runs linting, formatting, spell checking, type checking, secret scanning, Terraform formatting and validation, and unit tests including 17 static golden regression cases.
2. Live integration tests exercise the running FastAPI server across the ADK streaming endpoint, the A2A agent card and stream, and the Agent Runtime adapter against real Gemini models.
3. Live agent evaluations score end-to-end traces from curated datasets (core, 8-case golden, 2-case cross-session memory, and 3-case HITL pause) using a claim-based LLM rubric judge alongside deterministic safety and confirmation-gate metrics.

## Portability and interfaces

One container image exposes three entry points over HTTP: the ADK web UI and streaming API for interactive users, the [Agent2Agent (A2A)](https://a2a-protocol.org/latest/) protocol for composing this agent with other agents, and the Agent Runtime adapter for managed Vertex AI hosting.

Switching from a laptop to Google Cloud requires configuration changes rather than code edits. The repository includes Terraform for both a single-project setup and a multi-environment staging and production setup with Workload Identity Federation. Cloud-dependent GitHub Actions jobs stay skipped until you configure project variables and federation secrets.

## Trade-offs and limits

| Area | Current behavior and limit |
| :--- | :--- |
| Latency vs. rigor | A meal-planning turn invokes the coordinator, planner, critic, and presenter in sequence. In live runs, single-night plans took roughly 40 to 50 seconds and a four-day chained plan took just over two minutes with `gemini-4-neon` at medium thinking, in exchange for grounded tool reads and an independent safety check. |
| Built-in catalog | The seeded catalog holds 20 synthetic recipes. An optional TheMealDB lookup sits behind a feature flag and Secret Manager key, and v1 omits live grocery ordering, calendar sync, and voice streaming. |
| Household identity | The built-in ADK web UI is a developer interface and sends one default user ID. That suits one trusted family sharing a fridge behind an access proxy; a multi-household product needs a custom frontend mapping authenticated users to distinct household IDs. |
| Scale-to-zero sessions | On Cloud Run, Firestore preserves inventory, allergens, and taste memories across restarts, while the default SQLite session and memory files in `/tmp` reset when an instance shuts down. Persistent chat transcripts require a managed backend such as Vertex AI Session Service or PostgreSQL. |
| PII scrubbing scope | Logs, staged receipts, feedback, taste memories, synced long-term memory, and model replies are scrubbed before storage or output, and receipt image bytes are omitted from long-term memory. The active session store keeps the original user message for the current conversation, and offline regex rules do not catch arbitrary unlabeled personal names without Cloud DLP. |
| ADK 2.x orchestration | The planning pipeline uses `SequentialAgent` and `LoopAgent`, which emit deprecation warnings in ADK 2.15 in favor of `Workflow`. They remain in place because ADK does not yet allow a `Workflow` to sit directly as a sub-agent under an LLM coordinator. |
