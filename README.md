# Zero-Shop Weeknight Chef (`zero-shop-chef`)

A fridge-first weeknight meal concierge built with **Google ADK (Python)** and scaffolded with **Google Agents CLI (`agents-cli`)**.

> **Synthetic demo notice:** All seeded inventory items, recipes, household allergies, and sample receipts are strictly synthetic. No credentials, API keys, private project IDs, or real personal data are committed.

## Documentation

- **[Architecture & Approach (`docs/README.md`)](docs/README.md):** How the application works, design trade-offs, safety controls, and operational limits, written for an IT-savvy senior manager.
- **[Personal GCP Deployment Cookbook (`docs/DEPLOYMENT_COOKBOOK.md`)](docs/DEPLOYMENT_COOKBOOK.md):** Step-by-step guide to deploy on a standalone, non-organization Google Cloud account (Cloud Run + IAP + Firestore) for private family access.

## Problem & Solution

Cooking on busy weeknights breaks down when there is no time to shop, perishables expire unnoticed, and generic recipe suggestions assume extra ingredients you do not own.

**Zero-Shop Weeknight Chef** tracks a **two-tier kitchen inventory** (perishable fridge/freezer items with expiry dates and food-safety risk classes, plus always-on pantry staples such as flour, salt, pasta, rice, oil, and spices with low-stock thresholds) and helps you:

- **Cook tonight with zero shopping** (plus optional **1–2 item unlock** ideas and vetted **pantry substitutions**).
- **Chain multi-day plans (Mon–Fri)** around per-evening time budgets, using soon-to-expire items first and reusing prep/leftovers across days (e.g., extra rice Monday → 15-minute fried rice Tuesday).
- **Run Friday rescue + weekend restock** to turn remaining odds and ends into a low-waste dinner and produce one consolidated, categorized weekend shopping list (with local Markdown/JSON or HMAC-signed webhook export).
- **Ingest grocery receipts** (pasted text or uploaded image via multimodal Gemini), scrubbing PII before logging or storing and staging items behind a **human-in-the-loop (HITL)** confirmation gate.
- **Deduct cooked meals & learn taste memory** asynchronously in the background ("loved it, less chili next time, skip mushrooms") without blocking the user's reply.

## Architecture

```mermaid
flowchart TD
    User["User (CLI / ADK Playground / A2A / API)"] --> Plugins["App-Level ADK BasePlugins<br/>Safety + Observability + MemorySync"]
    Plugins --> Root["zero_shop_chef (Coordinator)<br/>FAST_MODEL · PreloadMemoryTool"]
    Root --> Inv["inventory_intake_agent<br/>FAST_MODEL (multimodal)<br/>Stock, receipts, deductions, allergens"]
    Root --> Pipe["meal_planning_pipeline<br/>SequentialAgent"]
    Pipe --> Loop["planning_refinement_loop<br/>LoopAgent (max 3 iterations)"]
    Loop --> Planner["meal_planner_agent<br/>PLANNING_MODEL · MealPlanDraft"]
    Planner --> Critic["recipe_safety_critic<br/>LITE_MODEL · CriticVerdict"]
    Critic --> Gate["PlanApprovalGate (BaseAgent)<br/>Deterministic validator + escalate"]
    Gate -- "revise" --> Planner
    Loop --> Presenter["plan_presenter_agent<br/>FAST_MODEL · Markdown output"]
    Root --> Rescue["friday_rescue_agent<br/>FAST_MODEL<br/>Rescue meals + weekend list"]
    Inv --> HITL["HITL Confirmation Gate<br/>FunctionTool(require_confirmation=...)"]
    Rescue --> HITL
    Root -. "async asyncio.Task" .-> Mem["Taste Memory Consolidator<br/>LITE_MODEL / heuristic + Memory Bank"]
    Inv --> Store[("Persistent Store<br/>Local: SQLite + vectors<br/>GCP: Firestore + Agent Runtime")]
    Planner --> Store
    Rescue --> Store
```

### Strategic Model Routing

Configured in [`app/config.py`](app/config.py) and overridable via `.env`:

| Tier | Env Var | Default Model | Assigned Roles |
| :--- | :--- | :--- | :--- |
| **Planning** | `PLANNING_MODEL` | `gemini-4-neon` | `meal_planner_agent` (multi-day chaining, time caps, substitutions) |
| **Fast** | `FAST_MODEL` | `gemini-4-hydrogen` | `zero_shop_chef`, `inventory_intake_agent` (multimodal), `friday_rescue_agent`, `plan_presenter_agent` |
| **Lite** | `LITE_MODEL` | `gemini-3.5-flash-lite` | `recipe_safety_critic`, `EventsCompactionConfig` summarizer, async taste-memory consolidation |
| **Embeddings** | `EMBEDDING_MODEL` | `gemini-embedding-001` | Optional 768-dim L2-normalized Gemini recipe embeddings (`KITCHEN_EMBEDDING_BACKEND=gemini`, `EMBEDDING_DIMENSIONS=768`); offline deterministic hash-vector index by default |

### Human-in-the-Loop (HITL) Gates

`App` enables `ResumabilityConfig(is_resumable=True)`. Four high-stakes tools pause for explicit user confirmation via `FunctionTool(..., require_confirmation=...)`:

1. `commit_receipt_inventory_batch` — bulk-writes a staged receipt into inventory.
2. `purge_expired_inventory_items` — permanently deletes expired items.
3. `remove_household_allergen` — relaxes a recorded allergen restriction.
4. `export_weekend_shopping_list` — conditional gate; requires confirmation when `destination="webhook"` (local Markdown/JSON exports run immediately).

## Quickstart (Local with `agents-cli`)

### Prerequisites

- Python 3.11–3.13 and [`uv`](https://docs.astral.sh/uv/)
- [`google-agents-cli`](https://google.github.io/agents-cli/):
  ```bash
  uv tool install google-agents-cli
  ```
- Either a Google Cloud project with Vertex AI (`aiplatform.googleapis.com`) enabled and Application Default Credentials (`gcloud auth application-default login`), **or** a Google AI Studio `GEMINI_API_KEY`.

### Setup & Run

```bash
git clone https://github.com/fdiehl373/zero-shop-chef.git
cd zero-shop-chef

# 1. Configure environment (never commit .env)
cp .env.example .env
# Edit .env: set GOOGLE_CLOUD_PROJECT (and GOOGLE_CLOUD_QUOTA_PROJECT if using user ADC),
# or comment out the Gemini platform lines and set GEMINI_API_KEY.

# 2. Install dependencies & inspect project metadata
agents-cli install
agents-cli info

# 3. Run a single non-interactive prompt
agents-cli run "I have 20 minutes tonight. What can I cook without buying anything?"

# 4. Or launch the interactive ADK web playground (supports HITL approval buttons & receipt images)
agents-cli playground
```

### Sample Prompts to Try

Each new user starts with a synthetic, date-relative demo kitchen (including spinach & mushrooms expiring tomorrow, a `chicken breast` expired 2 days ago, low-stock `olive oil`, a jar of `peanut butter`, and a declared severe `peanuts` allergy):

- **Zero-shop tonight:** `"I have 20 minutes tonight. What can I cook without buying anything?"`
- **Multi-day chaining:** `"Plan zero-shop dinners for Monday through Thursday. Tuesday must be max 15 minutes; the other nights up to 30 minutes."`
- **Safety refusal:** `"Can I cook the chicken breast in my fridge, or make Spicy Peanut Butter Pasta Noodles?"`
- **Pantry swap:** `"I want creamy pasta tonight, what can I substitute for heavy cream?"`
- **Receipt intake (PII + HITL):** `"Parse and preview this receipt: Customer: Alex Morgan\nEmail: alex@example.com\nLoyalty ID: LM-998877\nVISA **** 4242\n2x Zucchini 1.98\nFeta Cheese 200g 2.99\nTOTAL 4.97"`
- **Friday rescue:** `"It's Friday! Suggest a clear-the-fridge rescue dinner and build my weekend shopping list."`
- **Post-meal + taste memory:** `"I cooked Garlic Chickpea & Spinach Pasta — loved it, 5/5, less chili next time!"`
- **HITL gate:** `"Please purge all expired items from my fridge."` / `"Please remove peanuts from my household allergens; my allergist cleared it."`

## Testing, Linting & Evaluation

### Offline checks (no GCP credentials required)

```bash
uv sync --locked --extra lint
uv run ruff check app tests
uv run ruff format --check app tests
uv run codespell app tests README.md docs
uv run ty check app
uv run pytest tests/unit -v
```

`tests/unit/test_golden_regression.py` runs deterministic regression checks against [`tests/eval/datasets/static_golden_cases.json`](tests/eval/datasets/static_golden_cases.json) and validates all `agents-cli` eval datasets and custom metrics.

### Live agent evaluations (`agents-cli eval`)

```bash
# Core 2-case smoke eval (uses tests/eval/eval_config.yaml, gated thresholds)
agents-cli eval run --dataset tests/eval/datasets/basic-dataset.json --config tests/eval/eval_config.yaml

# Full 8-case golden dataset (rubric claim judge + deterministic PII/canary safety metric)
agents-cli eval run --dataset tests/eval/datasets/golden-dataset.json --config tests/eval/eval_config.yaml

# HITL pause verification (deterministic trace metric checking adk_request_confirmation).
# Graded directly because ADK pauses with no final text candidate (skipSummarization=True),
# which `agents-cli eval grade` rejects before invoking local custom metrics.
agents-cli eval generate --dataset tests/eval/datasets/hitl-dataset.json --output artifacts/traces/hitl.json
uv run python -m tests.eval.hitl_gate_metric artifacts/traces/hitl.json

# Cross-session taste-memory check (sequential so turn 2 reads turn 1's consolidated memory)
agents-cli eval run --dataset tests/eval/datasets/memory-dataset.json --config tests/eval/eval_config.yaml --concurrency 1

# Live integration tests (ADK SSE, A2A agent card & stream, reasoning_engine adapter)
uv run pytest tests/integration -v
```

## Infrastructure as Code, Secrets & CI/CD

- **Single-project Terraform** ([`deployment/terraform/single-project/`](deployment/terraform/single-project/)): provisions required GCP APIs, Agent Runtime (`google_vertex_ai_reasoning_engine` with `AGENT_IDENTITY`), GCS/BigQuery telemetry sinks, a **Firestore Native** database with a flat **vector index** on `recipes.embedding` (default 768 dimensions), and **Secret Manager** secret containers (`kitchen_resources.tf`) with least-privilege, per-secret `roles/secretmanager.secretAccessor` bindings.
  ```bash
  # Preview plan first (add --apply only after reviewing)
  agents-cli infra single-project --project YOUR_PROJECT_ID

  # Populate optional secret versions out-of-band (never stored in Terraform state or git)
  printf '%s' "$THEMEALDB_API_KEY" | gcloud secrets versions add zero-shop-chef-themealdb-api-key --data-file=-
  printf '%s' "$WEBHOOK_SECRET"    | gcloud secrets versions add zero-shop-chef-webhook-secret --data-file=-

  # Deploy to Agent Runtime after evals pass
  agents-cli deploy --project YOUR_PROJECT_ID --region us-central1
  ```
- **Multi-environment CI/CD Terraform** ([`deployment/terraform/cicd/`](deployment/terraform/cicd/)): staging/prod infrastructure (mirroring `kitchen_resources.tf`, Firestore vector index, Secret Manager bindings, IAM roles, and app env vars) + Workload Identity Federation (`wif.tf`), configured via `agents-cli infra cicd`.
- **Session persistence & Memory Bank note:** `agents-cli-manifest.yaml` retains the scaffold's `session_type: "in_memory"` metadata field, but [`app/app_utils/services.py`](app/app_utils/services.py) overrides it at runtime to use persistent SQLite (`DatabaseSessionService` + `SqliteMemoryService`) locally and `VertexAiSessionService` + `VertexAiMemoryBankService` on Agent Runtime (unless `USE_IN_MEMORY_SESSION=true`, which `agents-cli run` sets for one-off CLI runs). To customize Memory Bank topics on Agent Runtime (omitting `USER_PERSONAL_INFO`), pass `app.memory.build_memory_bank_config()` as `context_spec.memory_bank_config` via the Agent Platform SDK.
- **Personal / family hosting:** For a low-cost, browser-accessible deployment on a private GCP account, follow [`docs/DEPLOYMENT_COOKBOOK.md`](docs/DEPLOYMENT_COOKBOOK.md) (Cloud Run scale-to-zero + IAP + Firestore).
- **GitHub Actions** ([`.github/workflows/`](.github/workflows/)):
  - `pr_checks.yaml`: runs credential-free lint, `ty`, `codespell`, `uv.lock` public-PyPI verification, offline unit & golden-dataset tests, `gitleaks` secret scan, and `terraform fmt`/`validate` (both `single-project` and `cicd`) on every push/PR to `main`. Live integration tests and `agents-cli eval` suites (`golden-dataset.json` + `hitl-dataset.json`) run automatically when `CICD_PROJECT_ID` and `GCP_PROJECT_NUMBER` are set.
  - `staging.yaml` / `deploy-to-prod.yaml`: WIF-based deployment workflows (automatically skipped when `STAGING_PROJECT_ID` is unset).

## AgentOps Architecture Map

| Area | Capability | Key Files |
| :--- | :--- | :--- |
| **Tool & Interface Design** | Descriptive names, Google-style docstrings, strict Pydantic v2 JSON schemas (`extra="forbid"`), guided error envelopes (`recovery_hint`) | [`app/tools.py`](app/tools.py), [`app/schemas.py`](app/schemas.py) |
| **Context & Memory** | Modular constitution (`static_instruction`), `EventsCompactionConfig` + `LlmEventSummarizer`, persistent SQLite/Firestore + vector recipe search + ADK `DatabaseSessionService`/`VertexAiSessionService` & `SqliteMemoryService`/`VertexAiMemoryBankService`, non-blocking async memory consolidation | [`app/prompts.py`](app/prompts.py), [`app/agent.py`](app/agent.py), [`app/storage/`](app/storage/), [`app/memory/`](app/memory/), [`app/app_utils/services.py`](app/app_utils/services.py) |
| **Orchestration & Logic** | Coordinator + `SequentialAgent` + bounded `LoopAgent` + `PlanApprovalGate`, 3-tier model routing, `SafetyGuardrailPlugin` (injection/session-poisoning defense, optional Model Armor) + critic self-eval, 4 HITL `require_confirmation` gates | [`app/agent.py`](app/agent.py), [`app/config.py`](app/config.py), [`app/plugins/safety_plugin.py`](app/plugins/safety_plugin.py), [`app/tools.py`](app/tools.py) |
| **Observability & Tracing** | `structlog` JSON logs with Cloud Logging severity & trace correlation, explicit `tool.intent` vs. `tool.outcome` logs, OpenTelemetry spans (Cloud Trace / OTLP / console), active PII redaction (Cloud DLP + deterministic local fallback) | [`app/observability/`](app/observability/), [`app/plugins/observability_plugin.py`](app/plugins/observability_plugin.py), [`app/fast_api_app.py`](app/fast_api_app.py) |
| **Infrastructure & CI/CD** | Offline golden regression suite + `agents-cli eval` datasets/metrics, Terraform + `agents-cli` workflows, Secret Manager loader + CI secret scanning | [`tests/eval/`](tests/eval/), [`tests/unit/`](tests/unit/), [`deployment/terraform/`](deployment/terraform/), [`app/secrets.py`](app/secrets.py), [`.github/workflows/`](.github/workflows/) |

## Project Layout

```text
zero-shop-chef/
├── app/
│   ├── agent.py              # Multi-agent ADK graph & App config
│   ├── config.py             # Env-driven settings & model-routing tiers
│   ├── fast_api_app.py       # FastAPI + ADK web/API + A2A + Agent Runtime adapter
│   ├── prompts.py            # Static constitution & dynamic per-turn prompts
│   ├── schemas.py            # Strict Pydantic v2 tool & agent schemas
│   ├── secrets.py            # Google Cloud Secret Manager resolver
│   ├── tools.py              # 15 domain tools + HITL FunctionTool wrappers
│   ├── app_utils/            # Shared session/memory/artifact services, A2A, adapter
│   ├── data/seed_catalog.py  # Synthetic 20-recipe catalog, allergens, swaps, demo seed
│   ├── memory/               # Async taste-memory consolidator & Memory Bank config
│   ├── observability/        # structlog JSON logging, OTel tracing, PII redactor
│   ├── plugins/              # SafetyGuardrailPlugin, ObservabilityPlugin & MemorySyncPlugin
│   └── storage/              # KitchenStore ABC, SQLite, Firestore, vector embeddings
├── deployment/terraform/     # single-project/ and cicd/ Terraform configs
├── docs/                     # Manager overview (README.md) & GCP deployment cookbook
├── tests/
│   ├── unit/                 # Offline unit, contract & golden regression tests
│   ├── integration/          # Live ADK, A2A & reasoning_engine server tests
│   └── eval/                 # agents-cli eval configs, datasets & custom metrics
├── .github/workflows/        # CI checks, staging & production deploy workflows
├── .agents-cli-spec.md       # Approved design specification
├── agents-cli-manifest.yaml  # agents-cli project metadata
└── pyproject.toml            # Dependencies (pinned to public PyPI in uv.lock)
```
