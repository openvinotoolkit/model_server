#
# Copyright (c) 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Existing external command-test coverage, without GUI or notebook expansion."""

import platform


NO_COMMANDS = {
    "security.md", "client/python/README.md", "demos/README.md", "demos/benchmark/README.md",
    "demos/classic_models_demos.md", "demos/continuous_batching/accuracy/README.md",
    "demos/image_classification/README.md", "demos/integrations.md", "demos/mediapipe_demos.md",
    "demos/object_detection/python/README.md", "demos/omni/README.md", "demos/python_node.md",
    "demos/text_generation.md",
    *{f"demos/benchmark/openai/results/{name}.md" for name in (
        "lru", "priority", "priority_retention", "priority_retention_pressure", "shared_prefix",
    )},
    "demos/integration_with_deepagents_code/.deepagents/agents/mcp-tester/AGENTS.md",
    "demos/integration_with_deepagents_code/.deepagents/skills/python-mcp-sdk-skill/SKILL.md",
    "tests/documentation/README.md",
    *{f"docs/{name}.md" for name in (
        "advanced_topics", "clients_genai", "contributing", "custom_metrics", "custom_model_loader",
        "deploying_server", "deploying_server_kubernetes", "developer_guide", "features", "genai",
        "idle_servable_management", "llm/reference", "mediapipe", "mediapipe_conversion",
        "model_server_c_api", "model_server_grpc_api_kfs", "model_server_rest_api_chat",
        "model_server_rest_api_completions", "model_server_rest_api_embeddings",
        "model_server_rest_api_responses", "model_server_rest_api_image_edit",
        "model_server_rest_api_image_generation", "model_server_rest_api_kfs",
        "model_server_rest_api_rerank", "model_server_rest_api_speech_to_text",
        "model_server_rest_api_text_to_speech", "models_repository", "models_repository_classic",
        "models_repository_graph", "model_version_policy", "omni", "online_config_changes",
        "parameters", "performance_tuning", "prepare_generative_use_cases", "pull_hf_models",
        "python_runtime_setup_and_troubleshooting", "python_support/reference",
        "shape_batch_size_and_layout", "speech_generation/reference", "streaming_endpoints",
        "text_handling", "troubleshooting", "writing_app", "security_considerations",
    )},
}
WINDOWS_NO_COMMANDS = {
    "demos/bert_question_answering/python/README.md", "demos/c_api_minimal_app/README.md",
    "demos/copilot_integration/README.md", "demos/continuous_batching/long_context/README.md",
    "demos/continuous_batching/scaling/README.md", "demos/image_classification/python/README.md",
    "demos/integration_with_OpenHands/README.md", "demos/mediapipe/bytetrack/README.md",
    "demos/python_demos/clip_image_classification/README.md", "demos/using_onnx_model/python/README.md",
    *{f"docs/{name}.md" for name in (
        "build_from_source", "clients_kfs", "custom_model_loader", "deploying_server_docker",
        "developer_guide", "image_composer", "image_generation/reference", "metrics", "model_cache",
        "model_server_rest_api_tokenizer", "pull_hf_models", "python_support/quickstart",
        "speech_recognition/reference", "tf_model_binary_input", "using_cloud_storage",
    )},
}
SPECIALIZED = {
    "demos/audio/README.md": "audio",
    "demos/c_api_minimal_app/README.md": "capi",
    "demos/continuous_batching/scaling/README.md": "scaling",
    "docs/build_from_source.md": "build",
    "docs/deploying_server_baremetal.md": "package",
    "docs/model_cache.md": "cache",
    "docs/using_cloud_storage.md": "cloud",
    "extras/nginx-mtls-auth/README.md": "mtls",
}
CPU_UNSUPPORTED = {
    "demos/code_local_assistant/README.md", "demos/continuous_batching/offload_moe/README.md",
    "demos/continuous_batching/long_context/README.md",
    "demos/integration_with_OpenWebUI/README.md", "demos/llm_npu/README.md",
    "demos/vlm_npu/README.md", "docs/llm/quickstart.md",
}
NO_PYTHON_EXAMPLES = {
    "demos/universal-sentence-encoder/README.md",
    "docs/python_support/quickstart.md",
    "extras/llama_swap/README.md",
}


def coverage_mode(path, windows):
    """Classify a page using the original platform exclusions."""
    if path == "docs/image_generation/reference.md":
        return "manual"
    if path == "docs/using_cloud_storage.md":
        return "manual"
    if path == "extras/nginx-mtls-auth/README.md":
        return "manual"
    if path.startswith("docs/test_optimum/ovms/thirdparty-licenses/"):
        return "excluded"
    if windows and path in {"docs/windows_service.md", "docs/windows_developer_guide.md",
                            "docs/deploying_server_baremetal.md", "extras/llama_swap/README.md",
                            "demos/embeddings/README.md",
                            "demos/real_time_stream_analysis/python/README.md"}:
        return "manual"
    if windows and (path in WINDOWS_NO_COMMANDS or path.startswith(("client/", "src/", "tests/",
                                                                   "extras/nginx-mtls-auth/"))):
        return "sanity"
    if path in SPECIALIZED:
        return SPECIALIZED[path]
    if path in NO_COMMANDS:
        return "sanity"
    if not windows and path in {"docs/windows_developer_guide.md", "extras/llama_swap/README.md",
                                "docs/windows_service.md"}:
        return "excluded"
    return "commands"


def device_skip_reason(path, device, windows):
    mode = coverage_mode(path, windows)
    if mode in {"audio", "scaling"} and device not in {"AUTO", "CPU", "GPU"}:
        return "Existing specialized test covers CPU/GPU only"
    if mode in {"capi", "mtls"} and device not in {"AUTO", "CPU"}:
        return "Existing specialized test covers CPU only"
    if device == "CPU" and (path in CPU_UNSUPPORTED or
                            windows and path in {"demos/continuous_batching/README.md",
                                                 "demos/continuous_batching/rag/README.md"}):
        return "CPU excluded by the existing documentation tests"
    if device == "CPU" and path == "demos/image_generation/README.md":
        if not any(name in platform.node().lower() for name in ("spr", "gnr")):
            return "Existing image-generation CPU tests require an SPR/GNR host"
    return None