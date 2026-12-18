# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Application-specific GCP resources for Zero-Shop Weeknight Chef:
# - Firestore Native database (inventory, staged receipts, allergens, taste
#   memories, shopping lists, and vector-indexed recipe catalog).
# - Secret Manager secret containers (no secret values in Terraform state;
#   populate versions out-of-band via `gcloud secrets versions add`).
# - Least-privilege per-secret IAM bindings for the Agent Identity principal.

locals {
  app_secrets = {
    themealdb_api_key = "${var.project_name}-themealdb-api-key"
    webhook_secret    = "${var.project_name}-webhook-secret"
    webhook_url       = "${var.project_name}-webhook-url"
  }
}

resource "google_firestore_database" "kitchen" {
  count = var.create_firestore_database ? 1 : 0

  project                           = var.project_id
  name                              = var.firestore_database_id
  location_id                       = var.region
  type                              = "FIRESTORE_NATIVE"
  concurrency_mode                  = "OPTIMISTIC"
  deletion_policy                   = "DELETE"
  delete_protection_state           = "DELETE_PROTECTION_DISABLED"
  point_in_time_recovery_enablement = "POINT_IN_TIME_RECOVERY_DISABLED"

  depends_on = [google_project_service.services]
}

# Flat vector index powering FirestoreKitchenStore.search_recipes_semantic().
# Firestore requires vector fields to appear after __name__.
resource "google_firestore_index" "recipes_embedding" {
  project     = var.project_id
  database    = var.firestore_database_id
  collection  = "recipes"
  query_scope = "COLLECTION"

  fields {
    field_path = "__name__"
    order      = "ASCENDING"
  }

  fields {
    field_path = "embedding"
    vector_config {
      dimension = var.embedding_dimensions
      flat {}
    }
  }

  depends_on = [
    google_firestore_database.kitchen,
    google_project_service.services,
  ]
}

resource "google_secret_manager_secret" "app_secrets" {
  for_each = local.app_secrets

  project   = var.project_id
  secret_id = each.value

  labels = {
    app        = var.project_name
    managed_by = "terraform"
  }

  replication {
    auto {}
  }

  depends_on = [google_project_service.services]
}

# Grant secretAccessor strictly on each app secret (not project-wide).
resource "google_secret_manager_secret_iam_member" "agent_identity_secret_accessor" {
  for_each = google_secret_manager_secret.app_secrets

  project   = var.project_id
  secret_id = each.value.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "principal://${google_vertex_ai_reasoning_engine.app.spec[0].effective_identity}"
}

output "firestore_database_id" {
  description = "Firestore database ID for kitchen persistence."
  value       = var.firestore_database_id
}

output "secret_manager_secret_ids" {
  description = "Secret Manager secret IDs provisioned for optional integrations."
  value       = { for k, s in google_secret_manager_secret.app_secrets : k => s.secret_id }
}
