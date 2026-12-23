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

#include "../../logging.hpp"
#include <limits>
#include <random>
#include <string>
#include <stdexcept>
#include <type_traits>
#include <vector>
#include <openvino/genai/generation_config.hpp>
#include "src/port/rapidjson_document.hpp"
#include "src/port/rapidjson_stringbuffer.hpp"
#include "src/port/rapidjson_writer.hpp"
#include "base_generation_config_builder.hpp"
#include "output_parsing_config.hpp"

namespace ovms {

void BaseGenerationConfigBuilder::adjustConfigForDecodingMethod() {
    switch (decodingMethod) {
    case DecodingMethod::STANDARD:
        // No special adjustments needed for standard decoding
        break;
    case DecodingMethod::FAST_DRAFT:
        if (config.num_assistant_tokens.has_value() && config.assistant_confidence_threshold != 0.f)
            throw std::invalid_argument("num_assistant_tokens and assistant_confidence_threshold are mutually exclusive; set only one");
        if (config.num_assistant_tokens.has_value() && config.num_assistant_tokens.value() == 0)
            throw std::invalid_argument("num_assistant_tokens must be greater than 0 for Fast Draft speculative decoding");
        if (!config.num_assistant_tokens.has_value() && config.assistant_confidence_threshold == 0.f) {
            config.num_assistant_tokens = 5;
            SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "WARNING: Overriding num_assistant_tokens to default value of 5 for fast draft decoding as neither num_assistant_tokens nor assistant_confidence_threshold were set.");
        }
        // Enforce greedy decoding
        if (config.do_sample || config.num_beams != 1) {
            config.do_sample = false;  // Fast Draft does not support random sampling
            config.num_beams = 1;      // Fast Draft does not support beam search
            SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "WARNING: Fast Draft greedy decoding enforced: setting do_sample to false and num_beams to 1.");
        }
        break;
    case DecodingMethod::EAGLE3:
        if (config.assistant_confidence_threshold != 0.f)
            throw std::invalid_argument("assistant_confidence_threshold is not supported for EAGLE3; dynamic-length drafting is a Fast Draft feature");
        if (!config.num_assistant_tokens.has_value()) {
            config.num_assistant_tokens = 5;
            SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "WARNING: Overriding num_assistant_tokens to default value of 5 for eagle3 decoding as it was not set.");
        }
        // Enforce greedy decoding
        config.do_sample = false;  // Eagle3 does not support random sampling
        config.num_beams = 1;      // Eagle3 does not support beam search
        SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "WARNING: Eagle3 greedy decoding enforced: setting do_sample to false and num_beams to 1.");
        break;
    case DecodingMethod::DFLASH:
        // DFlash rejects assistant_confidence_threshold (same as EAGLE3)
        if (config.assistant_confidence_threshold != 0.f)
            throw std::invalid_argument("assistant_confidence_threshold is not supported for DFlash speculative decoding");
        if (config.num_assistant_tokens.has_value() && config.num_assistant_tokens.value() == 0)
            throw std::invalid_argument("num_assistant_tokens must be greater than 0 for DFlash decoding");
        if (!config.num_assistant_tokens.has_value()) {
            config.num_assistant_tokens = 5;
            SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "WARNING: Overriding num_assistant_tokens to default value of 5 for DFlash decoding as it was not set.");
        }
        // Enforce greedy decoding
        if (config.do_sample || config.num_beams != 1) {
            config.do_sample = false;  // DFlash does not support random sampling
            config.num_beams = 1;      // DFlash does not support beam search
            SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "WARNING: DFlash greedy decoding enforced: setting do_sample to false and num_beams to 1.");
        }
        break;
    case DecodingMethod::MTP:
        if (config.assistant_confidence_threshold != 0.f)
            throw std::invalid_argument("assistant_confidence_threshold is not supported for MTP decoding");
        if (config.num_assistant_tokens.has_value() && config.num_assistant_tokens.value() == 0)
            throw std::invalid_argument("num_assistant_tokens must be greater than 0 for MTP decoding");
        if (!config.num_assistant_tokens.has_value()) {
            config.num_assistant_tokens = 5;
            SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "WARNING: Overriding num_assistant_tokens to default value of 5 for MTP decoding as it was not set.");
        }
        // TEMPORARY WORKAROUND: OpenVINO GenAI's Gemma4 MTP strategy does
        // generated_tokens.reserve(config.get_max_new_tokens()), which crashes when
        // max_new_tokens is left at its SIZE_MAX default (the request has neither max_tokens
        // nor a model-derived max_length). Remove once fixed upstream.
        if (config.max_new_tokens == std::numeric_limits<size_t>::max() && config.max_length == std::numeric_limits<size_t>::max()) {
            config.max_new_tokens = 1'000'000;
            SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "WARNING: Overriding unset max_tokens to 1000000 for MTP decoding to avoid an unbounded reserve() call upstream.");
        }
        // Enforce greedy decoding
        if (config.do_sample || config.num_beams != 1) {
            config.do_sample = false;  // MTP does not support random sampling
            config.num_beams = 1;      // MTP does not support beam search
            SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "WARNING: MTP greedy decoding enforced: setting do_sample to false and num_beams to 1.");
        }
        break;
    case DecodingMethod::PROMPT_LOOKUP:
        if (config.assistant_confidence_threshold != 0.f)
            throw std::invalid_argument("assistant_confidence_threshold is not supported for prompt lookup decoding");
        if (config.num_assistant_tokens.has_value() && config.num_assistant_tokens.value() == 0)
            throw std::invalid_argument("num_assistant_tokens must be greater than 0 for prompt lookup decoding");
        if (!config.num_assistant_tokens.has_value()) {
            config.num_assistant_tokens = 5;
            SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "WARNING: Overriding num_assistant_tokens to default value of 5 for prompt lookup as it was not set.");
        }
        // Set max_ngram_size to a default value if not already set
        if (config.max_ngram_size == 0) {
            config.max_ngram_size = 3;  // default value for prompt lookup
            SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "WARNING: Overriding max_ngram_size to default value of 3 for prompt lookup as it was not set.");
        }
        break;
    }
}

void BaseGenerationConfigBuilder::setStructuralTagsConfig(const ov::genai::StructuredOutputConfig::StructuralTag& structuralTag) {
    if (config.structured_output_config) {
        config.structured_output_config->structural_tags_config = structuralTag;
    } else {
        ov::genai::StructuredOutputConfig structuredOutputConfig;
        structuredOutputConfig.structural_tags_config = structuralTag;
        config.structured_output_config = structuredOutputConfig;
    }
}

std::optional<bool> getChatTemplateEnableThinking(const ov::genai::ChatHistory& history) {
    const auto& kwargs = history.get_extra_context();
    if (!kwargs.contains("enable_thinking")) {
        return std::nullopt;
    }
    return kwargs["enable_thinking"].as_bool();
}

PreparedToolInputs PreparedToolInputs::fromChatHistory(const ov::genai::ChatHistory& history, const ConversationRequest::Options::ToolCallingOptions& toolCalling) {
    PreparedToolInputs inputs;
    inputs.choice = toolCalling.choice;
    if (toolCalling.choice == ToolChoiceMode::None) {
        return inputs;
    }
    if (toolCalling.choice == ToolChoiceMode::NamedFunction &&
        (!toolCalling.functionName.has_value() || toolCalling.functionName->empty())) {
        throw std::invalid_argument("Named tool choice requires a function name");
    }
    const auto& definitions = history.get_tools();
    if (definitions.empty()) {
        if (toolCalling.choice == ToolChoiceMode::NamedFunction) {
            throw std::invalid_argument("Named tool choice does not match any tool");
        }
        return inputs;
    }
    if (!definitions.is_array()) {
        throw std::invalid_argument("Tool definitions must be an array");
    }
    for (size_t index = 0; index < definitions.size(); ++index) {
        const auto definition = definitions[index];
        if (!definition.is_object()) {
            throw std::invalid_argument("Tool definition must be an object");
        }
        const auto function = definition.contains("function") ? definition["function"] : definition;
        if (!function.is_object() || !function.contains("name") || !function.contains("parameters")) {
            throw std::invalid_argument("Tool definition requires a name and parameters");
        }
        const auto name = function["name"].as_string();
        const auto parameters = function["parameters"];
        if (!name.has_value() || !parameters.is_object()) {
            throw std::invalid_argument("Tool definition has invalid name or parameters");
        }
        if (toolCalling.choice == ToolChoiceMode::NamedFunction && *name != *toolCalling.functionName) {
            continue;
        }
        inputs.schemas[*name] = parameters.to_json_string();
    }
    if (toolCalling.choice == ToolChoiceMode::NamedFunction && inputs.schemas.empty()) {
        throw std::invalid_argument("Named tool choice does not match any tool");
    }
    return inputs;
}

bool BaseGenerationConfigBuilder::requiresNamedToolCall(const PreparedToolInputs& requestOptions) {
    return requestOptions.choice == ToolChoiceMode::NamedFunction;
}

bool BaseGenerationConfigBuilder::shouldApplyToolGuidance(const PreparedToolInputs& requestOptions) const {
    const bool autoChoiceWithServerGuidance = enableToolGuidedGeneration && requestOptions.choice == ToolChoiceMode::Auto;
    const bool forcedToolChoice = requestOptions.choice == ToolChoiceMode::Required || requiresNamedToolCall(requestOptions);
    return supportsToolGuidance() && !requestOptions.schemas.empty() &&
           (autoChoiceWithServerGuidance || forcedToolChoice);
}

bool BaseGenerationConfigBuilder::shouldApplyResponseFormatGuidance(const ConversationRequest::Options::Guidance& guidance) {
    return guidance.responseFormat.has_value();
}

// Applies shared call-count policy to format-specific tool tags and, when reasoning is unfinished,
// composes the reasoning continuation before the tool grammar.
void BaseGenerationConfigBuilder::setToolGrammar(const PreparedToolInputs& requestOptions,
    const std::shared_ptr<ov::genai::StructuredOutputConfig::TriggeredTags>& tags,
    const ModelGenerationContext& generationContext) {
    using SOC = ov::genai::StructuredOutputConfig;
    config.structured_output_config.emplace();
    const bool namedChoice = requiresNamedToolCall(requestOptions);
    tags->at_least_one = requestOptions.choice == ToolChoiceMode::Required || namedChoice;
    tags->stop_after_first = namedChoice;
    const auto& reasoning = generationContext.reasoning;
    SOC::StructuralTag grammar = tags;
    if (reasoning.implicitStart && !reasoning.end.empty()) {
        auto reasoningPrefix = std::make_shared<SOC::Tag>("", SOC::AnyText{}, reasoning.end);
        grammar = std::make_shared<SOC::Concat>(std::vector<SOC::StructuralTag>{reasoningPrefix, grammar});
    }
    setStructuralTagsConfig(grammar);
}

ov::genai::StructuredOutputConfig::StructuralTag BaseGenerationConfigBuilder::buildToolArgumentGrammar(const std::string& schema) {
    return ov::genai::StructuredOutputConfig::JSONSchema(schema);
}

// Covers formats expressible as a trigger and begin/name/arguments/end markers; ToolCallFormat
// supplies the differences between Hermes/Llama/Devstral without duplicating grammar assembly.
void BaseGenerationConfigBuilder::setTaggedToolGrammar(const PreparedToolInputs& requestOptions, const ToolCallFormat& format,
    const ModelGenerationContext& generationContext) {
    using SOC = ov::genai::StructuredOutputConfig;
    auto tags = std::make_shared<SOC::TriggeredTags>();
    tags->triggers.push_back(format.trigger);
    for (const auto& [name, schema] : requestOptions.schemas) {
        const std::string encodedName = format.encodeFunctionNameAsJson ? SOC::format_for_json(name) : name;
        tags->tags.emplace_back(format.begin + encodedName + format.arguments,
            buildToolArgumentGrammar(schema), format.end);
    }
    setToolGrammar(requestOptions, tags, generationContext);
}

void BaseGenerationConfigBuilder::addStopString(const std::string& decodedStopString) {
    config.stop_strings.insert(decodedStopString);
}

void BaseGenerationConfigBuilder::validateStructuredOutputConfig(ov::genai::Tokenizer& tokenizer) {
    if (config.structured_output_config.has_value()) {
        config.structured_output_config.value().validate(tokenizer);
    }
}

void BaseGenerationConfigBuilder::unsetStructuredOutputConfig() {
    config.structured_output_config.reset();
}

void BaseGenerationConfigBuilder::applyToolGuidance(const PreparedToolInputs&, const ModelGenerationContext&) {
}

void BaseGenerationConfigBuilder::configureStructuredGeneration(const ConversationRequest::Options::Guidance& guidance, std::optional<bool> enableThinking, const PreparedToolInputs& tools, const ModelGenerationContext& generationContext, const std::string& reasoningParserName) {
    const bool explicitToolChoice = tools.choice == ToolChoiceMode::Required || requiresNamedToolCall(tools);
    if (explicitToolChoice && !supportsToolGuidance()) {
        throw ToolGuidanceRequestError("The selected tool parser cannot enforce the requested tool_choice");
    }

    const bool toolGuidanceActive = shouldApplyToolGuidance(tools);
    if (toolGuidanceActive && shouldApplyResponseFormatGuidance(guidance)) {
        throw ToolGuidanceRequestError("Tool-guided generation cannot be combined with response_format");
    }

    if (toolGuidanceActive) {
        applyToolGuidance(tools, generationContext);
    } else if (shouldApplyResponseFormatGuidance(guidance)) {
        applyResponseFormatGuidance(guidance, enableThinking, generationContext, reasoningParserName);
    } else {
        // No request-specific guidance; preserve model defaults.
    }
}

void BaseGenerationConfigBuilder::applyResponseFormatGuidance(const ConversationRequest::Options::Guidance& guidance, std::optional<bool> enableThinking, const ModelGenerationContext& generationContext, const std::string& reasoningParserName) {
    using SOC = ov::genai::StructuredOutputConfig;
    const auto& reasoningContext = generationContext.reasoning;
    config.structured_output_config.emplace();
    SOC::StructuralTag answerFormat = *guidance.responseFormat;
    // TODO: Hardcoded for qwen3 now - should be generalized
    const bool shouldAllowReasoningWithResponseFormat = reasoningParserName == "qwen3" && !reasoningContext.completedInPrompt &&
                                                        !reasoningContext.begin.empty() && !reasoningContext.end.empty() &&
                                                        (reasoningContext.implicitStart || enableThinking.value_or(true));
    if (shouldAllowReasoningWithResponseFormat) {
        rapidjson::Document format;
        format.Parse(guidance.responseFormat->c_str());
        if (format.HasParseError() || !format.IsObject() || !format.HasMember("format")) {
            throw ResponseFormatInvariantError("Expected response format converter to produce a structural tag with a format member");
        }
        rapidjson::StringBuffer buffer;
        rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
        format["format"].Accept(writer);
        answerFormat = std::string(buffer.GetString(), buffer.GetSize());
        auto reasoningTag = std::make_shared<SOC::Tag>(
            reasoningContext.implicitStart ? std::string{} : reasoningContext.begin,
            SOC::AnyText{}, reasoningContext.end);
        auto sequence = std::make_shared<SOC::Concat>(std::vector<SOC::StructuralTag>{reasoningTag, answerFormat});
        if (reasoningContext.implicitStart) {
            // Allow free-form until reasoning end marker, then enforce the structured answer format
            answerFormat = sequence;
        } else {
            // Allow either free-form reasoning followed by the structured answer format, or just the structured answer format
            answerFormat = std::make_shared<SOC::Union>(std::vector<SOC::StructuralTag>{answerFormat, sequence});
        }
    }
    setStructuralTagsConfig(answerFormat);
}

namespace {
template <typename T, typename = void>
struct HasCacheRetention : std::false_type {};

template <typename T>
struct HasCacheRetention<T, std::void_t<decltype(std::declval<T&>().cache_retention)>> : std::true_type {};

template <typename Config>
void applyCacheRetentionImpl(Config&, const TokenGenerationOptions&, std::false_type) {
    throw std::invalid_argument("Cache retention is not supported by this GenAI build");
}

template <typename Config>
void applyCacheRetentionImpl(Config& config, const TokenGenerationOptions& requestOptions, std::true_type) {
    typename decltype(config.cache_retention)::value_type cacheRetention;
    cacheRetention.priority = requestOptions.cacheRetentionPriority;
    cacheRetention.ttl = requestOptions.cacheRetentionTtl;
    cacheRetention.scope = requestOptions.cacheRetentionScope;
    config.cache_retention = cacheRetention;
    if (llm_calculator_logger->should_log(spdlog::level::debug)) {
        SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Generation config cache retention: scope='{}', priority={}, ttl_ms={}",
            cacheRetention.scope, cacheRetention.priority,
            cacheRetention.ttl.has_value() ? std::to_string(cacheRetention.ttl->count()) : "unset");
    }
}

template <typename Config>
void applyCacheRetention(Config& config, const TokenGenerationOptions& requestOptions) {
    if (!requestOptions.cacheRetentionSet)
        return;
    applyCacheRetentionImpl(config, requestOptions, HasCacheRetention<Config>{});
}
}  // namespace

void BaseGenerationConfigBuilder::applyGenerationOptions(const TokenGenerationOptions& requestOptions, bool echo) {
    // Generic
    config.apply_chat_template = false;  // template is applied on the serving side
    applyCacheRetention(config, requestOptions);
    if (requestOptions.stopping.maxTokens.has_value())
        config.max_new_tokens = requestOptions.stopping.maxTokens.value();
    if (requestOptions.maxModelLength.has_value())
        config.max_length = requestOptions.maxModelLength.value();
    if (requestOptions.stopping.ignoreEOS.has_value())
        config.ignore_eos = requestOptions.stopping.ignoreEOS.value();

    config.echo = echo;

    // Beam search specific
    config.num_beam_groups = 1;  // OpenAI hardcoded
    config.num_beams = 1;        // OpenAI hardcoded
    config.no_repeat_ngram_size = std::numeric_limits<size_t>::max();

    if (requestOptions.decoding.bestOf.has_value())
        config.num_beams = requestOptions.decoding.bestOf.value();

    // TODO: stop_criteria = ?
    if (requestOptions.decoding.numReturnSequences.has_value())
        config.num_return_sequences = requestOptions.decoding.numReturnSequences.value();
    if (requestOptions.sampling.repetitionPenalty.has_value())
        config.repetition_penalty = requestOptions.sampling.repetitionPenalty.value();
    if (requestOptions.decoding.lengthPenalty.has_value())
        config.length_penalty = requestOptions.decoding.lengthPenalty.value();
    // TODO: no_repeat_ngram_size = ?
    // TODO: early_finish = ?

    // Multinomial sampling specific
    if (requestOptions.sampling.temperature.has_value())
        config.temperature = requestOptions.sampling.temperature.value();
    if (requestOptions.sampling.topK.has_value())
        config.top_k = (requestOptions.sampling.topK.value() == -1) ? std::numeric_limits<size_t>::max() : static_cast<size_t>(requestOptions.sampling.topK.value());
    if (requestOptions.sampling.topP.has_value())
        config.top_p = requestOptions.sampling.topP.value();
    if (requestOptions.sampling.minP.has_value())
        config.min_p = requestOptions.sampling.minP.value();
    if (requestOptions.sampling.seed.has_value())
        config.rng_seed = requestOptions.sampling.seed.value();
    if (requestOptions.stopping.stop.has_value())
        config.stop_strings = requestOptions.stopping.stop.value();
    if (requestOptions.stopping.includeStopStrInOutput.has_value())
        config.include_stop_str_in_output = requestOptions.stopping.includeStopStrInOutput.value();
    if (requestOptions.sampling.frequencyPenalty.has_value())
        config.frequency_penalty = requestOptions.sampling.frequencyPenalty.value();
    if (requestOptions.sampling.presencePenalty.has_value())
        config.presence_penalty = requestOptions.sampling.presencePenalty.value();
    config.do_sample = config.temperature > 0.0f && config.num_beams == 1;

    // Apply multinomial sampling defaults when not explicitly set
    if (config.do_sample) {
        if (!requestOptions.sampling.topK.has_value() && config.top_k == std::numeric_limits<size_t>::max()) {
            config.top_k = 40;
            SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Defaulting top_k to 40 for multinomial sampling.");
        }
        // Use random seed for multinomial sampling to ensure non-deterministic behavior by default.
        // Note: rng_seed from generation_config.json is not honoured — only an explicit per-request
        // seed produces deterministic output.
        // Use a thread_local mt19937 seeded once via std::random_device to avoid per-request overhead.
        if (!requestOptions.sampling.seed.has_value()) {
            static thread_local std::mt19937 rng{std::random_device{}()};
            size_t seed = 0;
            while (seed == 0)
                seed = rng();
            config.rng_seed = seed;
            SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Randomizing rng_seed for multinomial sampling: {}.", config.rng_seed);
        }
    }

    if (requestOptions.returnLogprobs)
        config.logprobs = 1;
    // Assisted decoding specific
    if (requestOptions.decoding.numAssistantTokens.has_value())
        config.num_assistant_tokens = requestOptions.decoding.numAssistantTokens.value();
    if (requestOptions.decoding.assistantConfidenceThreshold.has_value())
        config.assistant_confidence_threshold = requestOptions.decoding.assistantConfidenceThreshold.value();
    if (requestOptions.decoding.maxNgramSize.has_value())
        config.max_ngram_size = requestOptions.decoding.maxNgramSize.value();
    if (requestOptions.decoding.branchingFactor.has_value())
        config.branching_factor = requestOptions.decoding.branchingFactor.value();
    if (requestOptions.decoding.treeDepth.has_value())
        config.tree_depth = requestOptions.decoding.treeDepth.value();
}
}  // namespace ovms
