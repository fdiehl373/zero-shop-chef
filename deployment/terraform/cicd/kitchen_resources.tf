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

# Application-specific GCP resources mirrored across staging and prod:
# - Firestore Native database and flat vector index for recipe embeddings.
# - Secret Manager secret containers (no secret values in Terraform state;
#   populate versions out-of-band via `gcloud secrets versions add`).
# - Least-privilege per-secret IAM bindings for each Agent Identity principal.

locals {
  app_secrets = {
    themealdb_api_key = "${var.project_name}-themealdb-api-key"
    webhook_secret    = "${var.project_name}-webhook-secret"
    webhook_url       = "${var.project_name}-webhook-url"
  }

  env_secrets = {
    for pair in setproduct(keys(local.deploy_project_ids), keys(local.app_secrets)) :
    "${pair[0]}-${pair[1]}" => {
      env        = pair[0]
      project_id = local.deploy_project_ids[pair[0]]
      secret_key = pair[1]
      secret_id  = local.app_secrets[pair[1]]
    }
  }
}

resource "google_firestore_database" "kitchen" {
  for_each = var.create_firestore_database ? local.deploy_project_ids : {}

  project                           = each.value
  name                              = var.firestore_database_id
  location_id                       = var.region
  type                              = "FIRESTORE_NATIVE"
  concurrency_mode                  = "OPTIMISTIC"
  deletion_policy                   = "DELETE"
  delete_protection_state           = "DELETE_PROTECTION_DISABLED"
  point_in_time_recovery_enablement = "POINT_IN_TIME_RECOVERY_DISABLED"

  depends_on = [google_project_service.deploy_project_services]
}

# Flat vector index powering FirestoreKitchenStore.search_recipes_semantic().
# Firestore requires vector fields to appear after __name__.
resource "google_firestore_index" "recipes_embedding" {
  for_each = local.deploy_project_ids

  project     = each.value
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
    google_project_service.deploy_project_services,
  ]
}

resource "google_secret_manager_secret" "app_secrets" {
  for_each = local.env_secrets

  project   = each.value.project_id
  secret_id = each.value.secret_id

  labels = {
    app         = var.project_name
    environment = each.value.env
    managed_by  = "terraform"
  }

  replication {
    auto {}
  }

  depends_on = [google_project_service.deploy_project_services]
}

# Grant secretAccessor strictly on each app secret (not project-wide).
resource "google_secret_manager_secret_iam_member" "agent_identity_secret_accessor" {
  for_each = local.env_secrets

  project   = each.value.project_id
  secret_id = google_secret_manager_secret.app_secrets[each.key].secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "principal://${google_vertex_ai_reasoning_engine.app[each.value.env].spec[0].effective_identity}"
}

output "firestore_database_id" {
  description = "Firestore database ID for kitchen persistence in staging and prod."
  value       = var.firestore_database_id
}

output "secret_manager_secret_ids" {
  description = "Secret Manager secret IDs provisioned per environment."
  value       = { for k, s in google_secret_manager_secret.app_secrets : k => s.secret_id }
}
