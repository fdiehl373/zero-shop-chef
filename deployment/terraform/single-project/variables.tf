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

variable "project_name" {
  type        = string
  description = "Project name used as a base for resource naming"
  default     = "zero-shop-chef"
}

variable "project_id" {
  type        = string
  description = "Google Cloud Project ID for resource deployment."
}

variable "region" {
  type        = string
  description = "Google Cloud region for resource deployment."
  default     = "us-central1"
}

variable "telemetry_logs_filter" {
  type        = string
  description = "Log Sink filter for capturing telemetry data. Captures logs with the `traceloop.association.properties.log_type` attribute set to `tracing`."
  default     = "labels.service_name=\"zero-shop-chef\" labels.type=\"agent_telemetry\""
}

variable "app_sa_roles" {
  description = "List of roles to assign to the application service account"
  type        = list(string)
  default = [

    "roles/aiplatform.user",
    "roles/aiplatform.sessionUser",
    "roles/logging.logWriter",
    "roles/cloudtrace.agent",
    "roles/storage.admin",
    "roles/serviceusage.serviceUsageConsumer",
  ]
}

variable "agent_framework" {
  description = "Framework label on the Agent Runtime deployment. The Google Cloud console reads it to pick a playground; override it when the container is not an ADK app."
  type        = string
  default     = "google-adk"
}

variable "agent_identity_roles" {
  description = "List of roles to assign to the agent's Agent Identity principal. Keep the first six in sync with AGENT_IDENTITY_ROLES in agents-cli, which `agents-cli deploy` grants."
  type        = list(string)
  default = [
    "roles/aiplatform.user",
    "roles/serviceusage.serviceUsageConsumer",
    "roles/browser",
    "roles/cloudapiregistry.viewer",
    "roles/logging.logWriter",
    "roles/monitoring.metricWriter",
    "roles/cloudtrace.agent",
    "roles/datastore.user",
    "roles/dlp.user",
    "roles/modelarmor.user",
  ]
}

variable "firestore_database_id" {
  type        = string
  description = "Firestore Native database ID used for persistent kitchen state and recipe vectors."
  default     = "(default)"
}

variable "create_firestore_database" {
  type        = bool
  description = "Set to false if the target Firestore database already exists in the project."
  default     = true
}

variable "embedding_dimensions" {
  type        = number
  description = "Output dimensionality for Gemini recipe embeddings and the Firestore vector index (max 2048)."
  default     = 768

  validation {
    condition     = var.embedding_dimensions >= 64 && var.embedding_dimensions <= 2048
    error_message = "embedding_dimensions must be between 64 and 2048 to satisfy Firestore vector index limits."
  }
}

variable "model_armor_template_id" {
  type        = string
  description = "Optional pre-created regional Model Armor template ID (leave empty to use local guardrails only)."
  default     = ""
}

variable "model_armor_fail_closed" {
  type        = bool
  description = "When true, block prompts/responses if a configured Model Armor template call fails."
  default     = false
}
