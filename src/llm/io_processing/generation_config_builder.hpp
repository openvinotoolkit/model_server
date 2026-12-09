//*****************************************************************************
// Copyright 2025 Intel Corporation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//*****************************************************************************

#pragma once
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <openvino/genai/generation_config.hpp>
#include <openvino/genai/tokenizer.hpp>
#include "base_generation_config_builder.hpp"
#include "output_parsing_config.hpp"
#include "phi4/generation_config_builder.hpp"
#include "llama3/generation_config_builder.hpp"
#include "hermes3/generation_config_builder.hpp"
#include "devstral/generation_config_builder.hpp"
#include "qwen3coder/generation_config_builder.hpp"
#include "mistral/generation_config_builder.hpp"
#include "gptoss/generation_config_builder.hpp"
#include "../apis/openai_request.hpp"
#include "../../logging.hpp"

namespace ovms {
class GenerationConfigBuilder {
    std::unique_ptr<BaseGenerationConfigBuilder> builder_impl;
    std::optional<uint32_t> maxTokensLimit;
    std::optional<uint32_t> maxModelLength;
    std::optional<int> requestedMaxTokens;

public:
    GenerationConfigBuilder() = delete;
    // Using tool parser name to select appropriate builder implementation to avoid introducing additional parameters. Might be insufficient in the future.
    explicit GenerationConfigBuilder(const ov::genai::GenerationConfig& baseConfig, const std::string& toolParserName, bool enableToolGuidedGeneration, DecodingMethod decodingMethod,
        std::optional<uint32_t> maxTokensLimit = std::nullopt, std::optional<uint32_t> maxModelLength = std::nullopt) :
        maxTokensLimit(maxTokensLimit),
        maxModelLength(maxModelLength) {
        if (toolParserName == "llama3") {
            builder_impl = std::make_unique<Llama3GenerationConfigBuilder>(baseConfig, enableToolGuidedGeneration, decodingMethod);
        } else if (toolParserName == "qwen3") {
            // Qwen3 and Hermes3 share the same mechanism for generating tool calls, so we can use Hermes3GenerationConfigBuilder
            builder_impl = std::make_unique<Hermes3GenerationConfigBuilder>(baseConfig, enableToolGuidedGeneration, decodingMethod);
        } else if (toolParserName == "hermes3") {
            builder_impl = std::make_unique<Hermes3GenerationConfigBuilder>(baseConfig, enableToolGuidedGeneration, decodingMethod);
        } else if (toolParserName == "phi4") {
            builder_impl = std::make_unique<Phi4GenerationConfigBuilder>(baseConfig, enableToolGuidedGeneration, decodingMethod);
        } else if (toolParserName == "devstral") {
            builder_impl = std::make_unique<DevstralGenerationConfigBuilder>(baseConfig, enableToolGuidedGeneration, decodingMethod);
        } else if (toolParserName == "qwen3coder") {
            builder_impl = std::make_unique<Qwen3CoderGenerationConfigBuilder>(baseConfig, enableToolGuidedGeneration, decodingMethod);
        } else if (toolParserName == "mistral") {
            builder_impl = std::make_unique<MistralGenerationConfigBuilder>(baseConfig, enableToolGuidedGeneration, decodingMethod);
        } else if (toolParserName == "gptoss") {
            builder_impl = std::make_unique<GptOssGenerationConfigBuilder>(baseConfig, enableToolGuidedGeneration, decodingMethod);
        } else {
            if (enableToolGuidedGeneration) {
                SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Option enable_tool_guided_generation is set, but will not be effective since no valid tool parser has been provided.");
            }
            builder_impl = std::make_unique<BaseGenerationConfigBuilder>(baseConfig, enableToolGuidedGeneration, decodingMethod);
        }
    }

    ov::genai::GenerationConfig& getConfig() {
        return builder_impl->getConfig();
    }

    std::optional<int> getRequestedMaxTokens() const {
        return requestedMaxTokens;
    }

    void adjustConfigForDecodingMethod() {
        builder_impl->adjustConfigForDecodingMethod();
    }

    void validateStructuredOutputConfig(ov::genai::Tokenizer& tokenizer) {
        builder_impl->validateStructuredOutputConfig(tokenizer);
    }

    void unsetStructuredOutputConfig() {
        builder_impl->unsetStructuredOutputConfig();
    }

    void parseConfigFromRequest(const TokenGenerationOptions& requestOptions, bool echo = false) {
        builder_impl->parseConfigFromRequest(requestOptions, echo);
    }
    // TODO: Remove this OpenAI overload after migrating compatibility callers in the next refactor PR.
    void parseConfigFromRequest(const OpenAIRequest& request) {
        parseConfigFromRequest(request.toTokenGenerationOptions(), request.echo);
    }

    void configureStructuredGeneration(const ConversationRequest::Options::Guidance& guidance, std::optional<bool> enableThinking, const PreparedToolInputs& tools, const ModelGenerationContext& generationContext, const std::string& reasoningParserName) {
        builder_impl->configureStructuredGeneration(guidance, enableThinking, tools, generationContext, reasoningParserName);
    }
    void configureStructuredGeneration(const ConversationRequest::Options& requestOptions, std::optional<bool> enableThinking, const PreparedToolInputs& tools, const ModelGenerationContext& generationContext, const std::string& reasoningParserName) {
        configureStructuredGeneration(requestOptions.guidance, enableThinking, tools, generationContext, reasoningParserName);
    }
    // TODO: Remove this OpenAI overload after migrating compatibility callers in the next refactor PR.
    void configureStructuredGeneration(const OpenAIRequest& request, const ModelGenerationContext& generationContext, const std::string& reasoningParserName) {
        configureStructuredGeneration(request.toConversationOptions(), request.enableThinking, PreparedToolInputs::fromOpenAIRequest(request), generationContext, reasoningParserName);
    }

    /** Builds sampling and structured-output parameters; automatic guidance retains fallback, explicit tool choices do not. */
    void build(const TokenGenerationOptions& requestOptions, bool echo, const ConversationRequest::Options::Guidance& guidance, std::optional<bool> enableThinking, const PreparedToolInputs& tools, const ModelGenerationContext& generationContext, const std::string& reasoningParserName, ov::genai::Tokenizer& tokenizer) {
        requestedMaxTokens = requestOptions.stopping.maxTokens;
        parseConfigFromRequest(requestOptions, echo);
        adjustConfigForDecodingMethod();
        try {
            configureStructuredGeneration(guidance, enableThinking, tools, generationContext, reasoningParserName);
            validateStructuredOutputConfig(tokenizer);
        } catch (const ResponseFormatInvariantError& e) {
            SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Response format invariant failed during structured generation setup: {}", e.what());
            throw;
        } catch (const ToolGuidanceRequestError&) {
            throw;
        } catch (const std::exception& e) {
            if (tools.choice == ToolChoiceMode::Required || tools.choice == ToolChoiceMode::NamedFunction) {
                throw std::invalid_argument("Unable to enforce the explicitly requested tool_choice: " + std::string(e.what()));
            }
            SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Structured output will not be applied due to grammar validation failure: {}", e.what());
            unsetStructuredOutputConfig();
        }
    }

    void build(const ConversationRequest::Options& requestOptions, std::optional<bool> enableThinking, const PreparedToolInputs& tools, const ModelGenerationContext& generationContext, const std::string& reasoningParserName, ov::genai::Tokenizer& tokenizer) {
        build(requestOptions.generation, false, requestOptions.guidance, enableThinking, tools, generationContext, reasoningParserName, tokenizer);
    }

    void build(const CompletionRequest& request, const ModelGenerationContext& generationContext, const std::string& reasoningParserName, ov::genai::Tokenizer& tokenizer) {
        build(request.options.generation, request.options.echo, {}, std::nullopt, {}, generationContext, reasoningParserName, tokenizer);
    }

    void build(const ConversationRequest& request, const ModelGenerationContext& generationContext, const std::string& reasoningParserName, ov::genai::Tokenizer& tokenizer) {
        const auto tools = PreparedToolInputs::fromChatHistory(request.chatHistory, request.options.toolCalling);
        build(request.options, getChatTemplateEnableThinking(request.chatHistory), tools, generationContext, reasoningParserName, tokenizer);
    }

    void build(const SpeechToTextRequest& request, const ModelGenerationContext& generationContext, const std::string& reasoningParserName, ov::genai::Tokenizer& tokenizer) {
        TokenGenerationOptions options;
        options.stopping.maxTokens = maxTokensLimit;
        options.maxModelLength = maxModelLength;
        options.sampling.temperature = request.options.temperature;
        build(options, false, {}, std::nullopt, {}, generationContext, reasoningParserName, tokenizer);
    }

    void addStopString(const std::string& decodedStopString) {
        builder_impl->addStopString(decodedStopString);
    }
};
}  // namespace ovms
