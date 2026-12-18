# Personal GCP Deployment Cookbook

This cookbook walks through deploying Zero-Shop Weeknight Chef to a standalone, personal Google Cloud project (with no Google Workspace organization) so invited family members can open it from a phone or laptop browser, sign in with their own Google accounts, and share one kitchen inventory.

For how the application works, see the [architecture overview](README.md). For local development, see the [project README](../README.md).

## Hosting choice

The repository supports two Google Cloud hosting paths. For a household, deploy the existing container to Cloud Run behind Identity-Aware Proxy (IAP) with Firestore Native as the database.

| Option | Browser access for family | Idle cost | Session persistence | Best fit |
| :--- | :--- | :--- | :--- | :--- |
| Cloud Run + IAP + Firestore (recommended) | Direct HTTPS link to the built-in ADK web UI | Scales to zero | Kitchen and taste data in Firestore; chat threads in `/tmp` | Private household use on a personal budget |
| Agent Runtime via Terraform | API and A2A only (requires a separate frontend) | Always on (`min_instances = 1`, 4 vCPU, 8 GiB) | Managed Vertex AI Session Service and Memory Bank | Enterprise or multi-service API hosting |

The Cloud Run setup keeps the container private at the network edge. Only Google accounts you explicitly allow can reach the app.

```mermaid
flowchart LR
    Family["Family Browser (Phone / Laptop)"] --> IAP["Cloud Run IAP (Google Sign-In + Allowlist)"]
    IAP --> Run["Cloud Run: zero-shop-chef (min 0, max 1)"]
    Run --> FS[("Firestore Native (Shared Kitchen + Recipes)")]
    Run --> Vertex["Vertex AI Gemini (global endpoint)"]
    Run -. "optional" .-> SM["Secret Manager"]
```

## Prerequisites

- A personal Google account with two-factor authentication enabled and a Google Cloud billing account (see [Google Cloud Billing](https://console.cloud.google.com/billing)).
- The [Google Cloud CLI](https://cloud.google.com/sdk/docs/install) (`gcloud`) and `git` installed locally, or [Cloud Shell](https://shell.cloud.google.com/) in your browser (no local Docker required because Cloud Build builds the image).
- The Google account email address (for example `partner@gmail.com`) of each family member you want to invite. If someone uses a non-Gmail address, they can link it to a free Google account before you invite them.

## Project setup

Create a dedicated `gcloud` configuration first if you also use `gcloud` for a work account. This prevents accidental commands against the wrong project.

```bash
gcloud config configurations create personal
gcloud auth login
```

Set your shell variables. Choose a globally unique `PROJECT_ID` and a `REGION` close to your household that supports both Cloud Run and Firestore Native (for example `europe-west3`, `europe-west1`, or `us-central1`). Gemini 4 inference still uses the `global` endpoint in a later step.

```bash
export PROJECT_ID="family-zero-shop-chef-01"   # change to a unique ID
export REGION="europe-west3"                   # or us-central1, europe-west1, etc.
export SERVICE_NAME="zero-shop-chef"
```

Create the project, link billing, and enable the required APIs:

```bash
gcloud projects create "${PROJECT_ID}" --name="Zero-Shop Chef"
gcloud config set project "${PROJECT_ID}"

# Find your billing account ID (format: XXXXXX-XXXXXX-XXXXXX)
gcloud billing accounts list
export BILLING_ACCOUNT_ID="XXXXXX-XXXXXX-XXXXXX"

gcloud billing projects link "${PROJECT_ID}" \
  --billing-account="${BILLING_ACCOUNT_ID}"

export PROJECT_NUMBER="$(gcloud projects describe "${PROJECT_ID}" --format='value(projectNumber)')"

gcloud services enable \
  run.googleapis.com \
  cloudbuild.googleapis.com \
  artifactregistry.googleapis.com \
  aiplatform.googleapis.com \
  firestore.googleapis.com \
  iap.googleapis.com \
  secretmanager.googleapis.com \
  iam.googleapis.com \
  billingbudgets.googleapis.com
```

## Cost controls

Set a monthly budget alert before deploying. Note that Google Cloud budgets send email alerts and do not automatically stop billing or shut down resources.

```bash
gcloud billing budgets create \
  --billing-account="${BILLING_ACCOUNT_ID}" \
  --display-name="zero-shop-chef-monthly" \
  --budget-amount=15 \
  --filter-projects="projects/${PROJECT_ID}" \
  --threshold-rule=percent=0.50 \
  --threshold-rule=percent=0.80 \
  --threshold-rule=percent=1.00 \
  --threshold-rule=percent=1.00,basis=forecasted-spend
```

The amount uses your billing account's default currency (or append a matching code such as `15EUR` or `15USD`). Four deployment defaults in this cookbook keep recurring spend low:

1. Setting `min-instances=0` avoids idle compute charges, and `max-instances=1` caps runaway concurrency while keeping the local session file on one container.
2. Leaving `KITCHEN_EMBEDDING_BACKEND=local` avoids embedding API calls for the 20-recipe starter catalog.
3. Keeping Cloud DLP, Model Armor, and the BigQuery telemetry sink disabled avoids extra per-request charges until you need them. Local PII scrubbing and prompt-injection checks still run automatically.
4. Overriding `PLANNING_MODEL=gemini-4-hydrogen` in the deploy command below reduces token spend further if you prefer the faster tier for planning.

## Firestore database

Create the Firestore Native database for shared inventory, staged receipts, allergens, feedback, taste memories, shopping lists, and the recipe catalog:

```bash
gcloud firestore databases create \
  --project="${PROJECT_ID}" \
  --database="(default)" \
  --location="${REGION}" \
  --type=firestore-native
```

The app talks to Firestore strictly from the backend using IAM, not from browser clients. If you later enable Gemini embeddings (`KITCHEN_EMBEDDING_BACKEND=gemini`, 768 dimensions), also create the matching flat vector index:

```bash
gcloud firestore indexes composite create \
  --project="${PROJECT_ID}" \
  --database="(default)" \
  --collection-group=recipes \
  --query-scope=collection \
  --field-config='[{"field-path":"embedding","vector-config":{"dimension":768,"flat":{}}}]'
```

Skip that index command when using `KITCHEN_EMBEDDING_BACKEND=local`. For the 20-recipe catalog, the store falls back cleanly to in-process cosine similarity.

## Service account

Create a dedicated runtime service account instead of reusing the default Compute Engine service account, and grant only the three roles the app needs:

```bash
export SA_NAME="zero-shop-chef-run"
export SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"

gcloud iam service-accounts create "${SA_NAME}" \
  --display-name="Zero-Shop Chef Cloud Run runtime"

for role in roles/aiplatform.user roles/datastore.user roles/logging.logWriter; do
  gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
    --member="serviceAccount:${SA_EMAIL}" \
    --role="${role}"
done
```

## Optional secrets

Skip this section unless you want the external TheMealDB recipe lookup or webhook shopping-list export. For a household, the built-in catalog and in-chat shopping list work without any secrets.

```bash
# Example: webhook URL and HMAC signing secret (replace placeholders)
gcloud secrets create zero-shop-chef-webhook-url --replication-policy=automatic
printf '%s' "https://example.com/your-webhook" \
  | gcloud secrets versions add zero-shop-chef-webhook-url --data-file=-

gcloud secrets create zero-shop-chef-webhook-secret --replication-policy=automatic
openssl rand -hex 32 | tr -d '\n' \
  | gcloud secrets versions add zero-shop-chef-webhook-secret --data-file=-

for secret_id in zero-shop-chef-webhook-url zero-shop-chef-webhook-secret; do
  gcloud secrets add-iam-policy-binding "${secret_id}" \
    --member="serviceAccount:${SA_EMAIL}" \
    --role="roles/secretmanager.secretAccessor"
done
```

If you create these secrets, flip `ENABLE_SECRET_MANAGER=true` in the deploy command below (and set `ENABLE_EXTERNAL_RECIPE_API=true` if you also add `zero-shop-chef-themealdb-api-key`).

## Deploy to Cloud Run

Clone the repository and deploy from source. Cloud Build uses the repository's `Dockerfile` and respects `.gcloudignore` (which includes `.gitignore`), so local `.env` and `.data/` files are not uploaded.

```bash
git clone https://github.com/fdiehl373/zero-shop-chef.git
cd zero-shop-chef

gcloud run deploy "${SERVICE_NAME}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --source=. \
  --service-account="${SA_EMAIL}" \
  --no-allow-unauthenticated \
  --iap \
  --min-instances=0 \
  --max-instances=1 \
  --cpu=1 \
  --memory=1Gi \
  --concurrency=10 \
  --timeout=300 \
  --cpu-boost \
  --set-env-vars="GOOGLE_GENAI_USE_ENTERPRISE=true,GOOGLE_CLOUD_PROJECT=${PROJECT_ID},GOOGLE_CLOUD_LOCATION=global,FAST_MODEL=gemini-4-hydrogen,PLANNING_MODEL=gemini-4-neon,LITE_MODEL=gemini-3.5-flash-lite,KITCHEN_STORAGE_BACKEND=firestore,FIRESTORE_DATABASE=(default),KITCHEN_EMBEDDING_BACKEND=local,EMBEDDING_DIMENSIONS=768,KITCHEN_DATA_DIR=/tmp/zero-shop-chef,KITCHEN_SEED_DEMO_DATA=false,USE_IN_MEMORY_SESSION=false,ENABLE_LLM_MEMORY_CONSOLIDATION=true,ENABLE_CLOUD_DLP=false,ENABLE_SECRET_MANAGER=false,ENABLE_EXTERNAL_RECIPE_API=false,GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY=false,LOG_LEVEL=INFO"
```

Keep three deployment details in mind:

1. `KITCHEN_SEED_DEMO_DATA=false` starts your family with an empty fridge and no fake peanut allergy, while still seeding the 20 starter recipes. Set it to `true` only if you want to test with the synthetic demo kitchen first.
2. Cloud Run throttles CPU between HTTP requests by default. Because taste-memory consolidation runs as a background task after replying, it completes on the next request or during the 10-second shutdown drain. Add `--no-cpu-throttling` if you want background consolidation to finish immediately after a turn (slightly higher cost while the instance stays warm; it still scales to zero).
3. Increase `--memory=2Gi` if your family frequently uploads large receipt photos. If `--iap` fails on a brand-new project before the OAuth consent screen exists, deploy without `--iap` (keeping `--no-allow-unauthenticated`), finish steps 1 and 2 below, and then run `gcloud run services update "${SERVICE_NAME}" --region="${REGION}" --iap`.

Do not pass `--allow-unauthenticated`. A public URL would let anyone read or edit your family's kitchen and spend your Gemini quota.

## Family access with IAP

Cloud Run's default Google-managed IAP OAuth client only permits users inside a Google Workspace organization. On a personal project without an organization, you must create an **External** OAuth consent screen and attach a custom OAuth client so personal `@gmail.com` accounts can sign in.

### 1. Configure the consent screen

1. Open [Google Auth Platform / OAuth consent screen](https://console.cloud.google.com/auth/overview) for your project.
2. Set the app name (for example `Zero-Shop Chef`), user support email, and contact email.
3. Choose **External** as the audience and keep the publishing status in **Testing** (no Google app verification required; supports up to 100 listed test users).
4. Under **Audience > Test users**, add your own email and each family member's Google account email.

### 2. Create a custom OAuth client

1. Open **Clients** (or **APIs & Services > Credentials**) and click **Create client > OAuth client ID**.
2. Choose **Web application** as the application type and name it `zero-shop-chef-iap`.
3. Click **Create**, then copy the **Client ID** (ending in `.apps.googleusercontent.com`) and **Client secret**.
4. Re-open the newly created client and add this exact **Authorized redirect URI** (replace `YOUR_CLIENT_ID` with the full Client ID):

```text
https://iap.googleapis.com/v1/oauth/clientIds/YOUR_CLIENT_ID:handleRedirect
```

5. Save the client.

### 3. Bind the client to Cloud Run IAP

Write a temporary settings file with restricted permissions, replacing `YOUR_CLIENT_ID` with the full Client ID (ending in `.apps.googleusercontent.com`) and `YOUR_CLIENT_SECRET` with the client secret. Apply it to your Cloud Run service, then delete the file immediately so the secret does not stay on disk:

```bash
(
  umask 077
  cat <<'EOF' > /tmp/iap-oauth.yaml
accessSettings:
  oauthSettings:
    clientId: YOUR_CLIENT_ID
    clientSecret: YOUR_CLIENT_SECRET
EOF
)

gcloud iap settings set /tmp/iap-oauth.yaml \
  --project="${PROJECT_ID}" \
  --resource-type=cloud-run \
  --region="${REGION}" \
  --service="${SERVICE_NAME}"

rm -f /tmp/iap-oauth.yaml
```

### 4. Allowlist family members

Grant `roles/iap.httpsResourceAccessor` to each person (each email must appear in **both** OAuth Test users and this IAM binding):

```bash
for member in you@gmail.com partner@gmail.com; do
  gcloud iap web add-iam-policy-binding \
    --project="${PROJECT_ID}" \
    --resource-type=cloud-run \
    --region="${REGION}" \
    --service="${SERVICE_NAME}" \
    --member="user:${member}" \
    --role="roles/iap.httpsResourceAccessor"
done
```

Also ensure the IAP service agent can invoke your Cloud Run service:

```bash
gcloud beta services identity create \
  --service=iap.googleapis.com \
  --project="${PROJECT_ID}"

gcloud run services add-iam-policy-binding "${SERVICE_NAME}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --member="serviceAccount:service-${PROJECT_NUMBER}@gcp-sa-iap.iam.gserviceaccount.com" \
  --role="roles/run.invoker"
```

### 5. Verify and share the link

Print the URL to share with your family:

```bash
SERVICE_URL="$(gcloud run services describe "${SERVICE_NAME}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --format='value(status.url)')"
echo "${SERVICE_URL}/dev-ui/?app=app"
```

Wait one to two minutes for IAM propagation, then test two things:

1. Open the URL as an invited family account, complete Google sign-in, and confirm the ADK web UI loads.
2. Open the URL in a private window signed into a non-invited Google account (or run `curl -i "${SERVICE_URL}"`) and confirm access is blocked or redirected to sign-in.

Family members can pin the URL with **Add to Home Screen** in mobile Safari or Chrome for quick access in the kitchen.

## Family onboarding

| Topic | What your family should know |
| :--- | :--- |
| Shared household | The built-in ADK web UI sends a single default user ID (`user`), so all signed-in family members share one Firestore household (`households/user`) for fridge stock, allergens, taste memories, and shopping lists. |
| Allergies and first run | Start with a prompt such as `"Add a severe peanut allergy"` (if applicable), then add pantry staples and fridge items or paste a grocery receipt. Removing an allergen, purging expired items, and importing a staged receipt all display an Approve/Reject confirmation card. |
| Chat threads vs. kitchen data | Inventory, allergens, recipes, shopping lists, and consolidated taste memories persist in Firestore. Active chat threads and ADK's local session/memory SQLite files live in `/tmp/zero-shop-chef` and reset when the container scales to zero. After an idle period, click **New Session** to start a fresh chat with your saved Firestore kitchen intact. |
| Shopping-list exports | Local Markdown and JSON exports write inside the container's `/tmp` directory, which family members cannot download directly. Copy the formatted list from chat, or configure the optional webhook export to send it to a notes or messaging tool. |
| Developer UI | `/dev-ui/` is ADK's built-in developer interface, so it includes side panels for events and traces. For a simpler consumer UI or separate per-person chat histories, put a small custom frontend in front of `/run_sse` and pass a shared `household_id` in session state. |
| Persistent chat transcripts | To keep chat history across scale-to-zero (or set `max-instances` above 1), add an async PostgreSQL driver such as `asyncpg` to `pyproject.toml` and point `SESSION_SERVICE_URI` at a shared SQL database such as Cloud SQL for PostgreSQL. Do not place SQLite files on a Cloud Storage FUSE mount, because SQLite locking is unsafe there. |

## Updates and cleanup

Pull new commits and redeploy while preserving existing environment variables and IAP settings:

```bash
cd zero-shop-chef
git pull origin main
gcloud run deploy "${SERVICE_NAME}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --source=.
```

To change a single setting without repeating the full list, use `--update-env-vars`:

```bash
gcloud run services update "${SERVICE_NAME}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --update-env-vars="PLANNING_MODEL=gemini-4-hydrogen"
```

Source deploys store container images in the `cloud-run-source-deploy` Artifact Registry repository in `${REGION}`. Add a cleanup policy in the Artifact Registry console (for example, keep the 3 most recent versions) so old images do not accumulate storage charges.

If you want automated deploys from GitHub Actions on a personal project, use Workload Identity Federation rather than downloading a service-account JSON key.

## Optional upgrades

| Upgrade | What to enable | Extra IAM role on runtime SA |
| :--- | :--- | :--- |
| Gemini semantic embeddings | Create the 768-dim Firestore index above; set `KITCHEN_EMBEDDING_BACKEND=gemini` | None (covered by `roles/aiplatform.user`) |
| Cloud DLP PII scrubbing | Enable `dlp.googleapis.com`; set `ENABLE_CLOUD_DLP=true` | `roles/dlp.user` |
| Model Armor guardrails | Enable `modelarmor.googleapis.com`, create a regional template; set `MODEL_ARMOR_LOCATION=${REGION}` (or another supported Model Armor region), `MODEL_ARMOR_TEMPLATE_ID=<id>`, and optionally `MODEL_ARMOR_FAIL_CLOSED=true` | `roles/modelarmor.user` |
| Cloud Trace export | Enable `cloudtrace.googleapis.com` and `telemetry.googleapis.com`; set `GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY=true` | `roles/cloudtrace.agent` |
| Custom domain | Put an External Application Load Balancer with IAP in front of Cloud Run (adds a fixed monthly forwarding-rule cost; the `*.run.app` URL is free) | None |

## Alternative: Agent Runtime

If you prefer managed Vertex AI hosting (for example, as an API or A2A backend with `VertexAiSessionService` and `VertexAiMemoryBankService` behind your own frontend), use the repository's Terraform configuration and `agents-cli` instead of Cloud Run. Review the plan and cost first, because `deployment/terraform/single-project/service.tf` configures `min_instances = 1` with 4 vCPU and 8 GiB of memory.

```bash
uv tool install google-agents-cli
agents-cli infra single-project --project "${PROJECT_ID}"          # preview Terraform plan
agents-cli infra single-project --project "${PROJECT_ID}" --apply  # apply after reviewing
agents-cli deploy --project "${PROJECT_ID}" --region us-central1
```

To customize Memory Bank topics so `USER_PERSONAL_INFO` is omitted, pass `app.memory.build_memory_bank_config()` as `context_spec.memory_bank_config` when updating the engine through the Agent Platform SDK.

## Troubleshooting

| Symptom | Likely cause | Fix |
| :--- | :--- | :--- |
| `404 NOT_FOUND` on `gemini-4-hydrogen` or `gemini-4-neon` | `GOOGLE_CLOUD_LOCATION` set to a region instead of `global` | Update `GOOGLE_CLOUD_LOCATION=global` with `--update-env-vars` |
| IAP `Error 9`, `Error 11`, or `502` after login | Missing custom OAuth client, wrong client type, or redirect URI mismatch | Use a **Web application** client, verify the exact `:handleRedirect` URI, and re-run `gcloud iap settings set` |
| `Access blocked` or `403` for a family member | Email missing from OAuth Test users, IAP IAM, or IAP service agent lacks invoker | Add email to **Test users** and `roles/iap.httpsResourceAccessor`; grant `roles/run.invoker` to the IAP service agent |
| `--source=.` fails during Cloud Build | Default build service account lacks build permissions in a new project | Grant `roles/cloudbuild.builds.builder` and `roles/run.builder` to `${PROJECT_NUMBER}-compute@developer.gserviceaccount.com` |
| `Session not found` after returning later | Container scaled to zero and cleared `/tmp` | Click **New Session** in `/dev-ui/`; Firestore kitchen data is preserved |
| `firestore.vector_search_fallback` in logs | Gemini embeddings enabled without the 768-dim vector index | Create the composite vector index shown in the Firestore section |
| Slow first response after hours idle | Cold start from `min-instances=0` | Expected with scale-to-zero; `--cpu-boost` is already enabled to shorten startup |

## Teardown

To remove only the Cloud Run service while keeping your Firestore data:

```bash
gcloud run services delete "${SERVICE_NAME}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}"
```

To stop all charges and delete the entire dedicated project (including Firestore data, secrets, and container images):

```bash
gcloud projects delete "${PROJECT_ID}"
```
