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
#include <cmath>
#include <memory>
#include <optional>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#pragma warning(push)
#pragma warning(disable : 4005 4309 6001 6385 6386 6326 6011 4005 4456 6246 6313)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include "mediapipe/framework/calculator.pb.h"
#include "mediapipe/framework/port/ret_check.h"
#include <rapidjson/document.h>
#include <rapidjson/prettywriter.h>
#pragma GCC diagnostic pop
#pragma warning(pop)

#include "../config.hpp"
#include "../http_payload.hpp"
#include "../logging.hpp"
#include "../mediapipe_internal/mediapipe_utils.hpp"
#include "../profiler.hpp"
#include "apis/openai_completions.hpp"
#include "apis/openai_responses.hpp"
#include "apis/openai_transcriptions.hpp"
#include "io_processing/generation_config_builder.hpp"
#include "io_processing/input_processor.hpp"
#include "llm_calculators_plugin_api.hpp"
#include "ovms_text_streamer.hpp"
#include "servable.hpp"
#include "text_utils.hpp"
#include "../tokenize/tokenize_parser.hpp"

namespace ovms {

namespace {

bool isTranscriptionEndpoint(const std::string& uri) {
    return uri == "/v3/audio/transcriptions" ||
           uri == "/v3/v1/audio/transcriptions" ||
           uri == "/v1/audio/transcriptions";
}

}  // namespace

double calculatePrefillSpeed(size_t inputTokenCount, double ttftMs) {
    return ttftMs > 0.0 ? (1000.0 * inputTokenCount) / ttftMs : 0.0;
}

std::shared_ptr<GenAiServableExecutionContext> createGenAiServableExecutionContext(GenAiServable& servable) {
    return servable.createExecutionContext();
}

absl::Status GenAiServable::acquireExecutionAdmission(std::shared_ptr<GenAiServableExecutionContext>& executionContext) {
    auto properties = getProperties();
    if (properties->executionEngine == nullptr) {
        return absl::OkStatus();
    }
    auto cancellation = std::make_shared<DeviceExecutionRegistry::Cancellation>();
    executionContext->payload.client->registerDisconnectionCallback(
        [weakCancellation = std::weak_ptr<DeviceExecutionRegistry::Cancellation>(cancellation)]() {
            if (auto c = weakCancellation.lock()) {
                c->cancel();
            }
        });
    // The callback is not invoked for a connection that closed before registration.
    if (executionContext->payload.client->isDisconnected()) {
        return absl::CancelledError();
    }
    auto admission = properties->executionEngine->deviceExecutionRegistry.acquire(properties->device, properties->executionPriority, *cancellation);
    if (!admission.has_value()) {
        SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Client disconnected while waiting for device admission");
        return absl::CancelledError();
    }
    executionContext->executionAdmission = std::move(*admission);
    return absl::OkStatus();
}

void GenAiServable::determineDecodingMethod() {
    getProperties()->decodingMethod = DecodingMethod::STANDARD;
    auto& pluginConfig = getProperties()->pluginConfig;
    if (pluginConfig.find("draft_model") != pluginConfig.end()) {
        using DS = GenAiServableProperties::DraftModelStrategy;
        switch (getProperties()->draftModelStrategy) {
        case DS::EAGLE3:
            getProperties()->decodingMethod = DecodingMethod::EAGLE3;
            break;
        case DS::DFLASH:
            getProperties()->decodingMethod = DecodingMethod::DFLASH;
            break;
        case DS::MTP:
            getProperties()->decodingMethod = DecodingMethod::MTP;
            break;
        default:
            getProperties()->decodingMethod = DecodingMethod::FAST_DRAFT;
            break;
        }
    }
    auto it = pluginConfig.find("prompt_lookup");
    if (it != pluginConfig.end() && it->second.as<bool>() == true) {
        getProperties()->decodingMethod = DecodingMethod::PROMPT_LOOKUP;
    }
}

absl::Status GenAiServable::loadRequest(std::shared_ptr<GenAiServableExecutionContext>& executionContext, const ovms::HttpPayload& payload) {
    if (spdlog::default_logger_raw()->level() <= spdlog::level::debug) {
        logRequestDetails(payload);
    }
    HttpPayload normalizedPayload = payload;
    if (normalizedPayload.uri.find("/v3/v1/") != std::string::npos) {
        SPDLOG_LOGGER_WARN(llm_calculator_logger, "Endpoint {} is deprecated. Use /v1/ prefix instead.", normalizedPayload.uri);
    }
    if (normalizedPayload.uri == "/v3/chat/completions" || normalizedPayload.uri == "/v3/v1/chat/completions" ||
        normalizedPayload.uri == "/v1/chat/completions") {
        executionContext->endpoint = Endpoint::CHAT_COMPLETIONS;
    } else if (normalizedPayload.uri == "/v3/completions" || normalizedPayload.uri == "/v3/v1/completions" ||
               normalizedPayload.uri == "/v1/completions") {
        executionContext->endpoint = Endpoint::COMPLETIONS;
    } else if (normalizedPayload.uri == "/v3/responses" || normalizedPayload.uri == "/v3/v1/responses" ||
               normalizedPayload.uri == "/v1/responses") {
        executionContext->endpoint = Endpoint::RESPONSES;
    } else if (isTranscriptionEndpoint(normalizedPayload.uri)) {
        executionContext->endpoint = Endpoint::TRANSCRIPTIONS;
    } else if (TokenizeParser::isTokenizeEndpoint(normalizedPayload.uri)) {
        executionContext->endpoint = Endpoint::TOKENIZE;
    } else {
        return absl::InvalidArgumentError("Wrong endpoint. Allowed endpoints: /v[13]/chat/completions, /v[13]/completions, /v[13]/responses, /v[13]/audio/transcriptions, /v[13]/tokenize");
    }
    auto endpointStatus = validateEndpoint(executionContext->endpoint);
    if (!endpointStatus.ok()) {
        return endpointStatus;
    }
    if (executionContext->endpoint == Endpoint::TRANSCRIPTIONS) {
        auto status = OpenAITranscriptionsHandler::normalizeMultipartRequest(normalizedPayload);
        if (!status.ok()) {
            return status;
        }
    }
    if (!normalizedPayload.parsedJson || normalizedPayload.parsedJson->HasParseError()) {
        return absl::InvalidArgumentError("Non-json request received in text generation calculator");
    }
    executionContext->payload = std::move(normalizedPayload);
    return absl::OkStatus();
}

absl::Status GenAiServable::processTokenizeRequest(std::shared_ptr<GenAiServableExecutionContext>& executionContext) {
    ovms::TokenizeRequest tokenizeRequest;
    auto status = ovms::TokenizeParser::parseTokenizeRequest(*executionContext->payload.parsedJson, tokenizeRequest, getProperties()->maxModelLength);
    if (status != absl::OkStatus()) {
        return status;
    }

    ov::genai::TokenizedInputs tokens;

    if (auto strings = std::get_if<std::vector<std::string>>(&tokenizeRequest.input)) {
        tokens = getProperties()->tokenizer.encode(*strings, tokenizeRequest.parameters);
        RET_CHECK(tokens.input_ids.get_shape().size() == 2);
    } else {
        SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "LLM tokenize input is of not supported type");
        return absl::InvalidArgumentError("Input should be string or array of strings");
    }

    StringBuffer responseBuffer;
    auto responseStatus = ovms::TokenizeParser::parseTokenizeResponse(responseBuffer, tokens, tokenizeRequest.parameters, tokenizeRequest.inputIsBatch);

    if (!responseStatus.ok()) {
        return responseStatus;
    }

    executionContext->response = responseBuffer.GetString();

    return absl::OkStatus();
}

void GenAiServable::initializeTextStreamer(std::shared_ptr<GenAiServableExecutionContext>& executionContext) {
    auto ovmsCallback = [&ctx = *executionContext](Delta delta, bool isLast) -> ov::genai::StreamingStatus {
        ctx.deltaChannel.push(std::move(delta), isLast);
        return ov::genai::StreamingStatus::RUNNING;
    };
    ov::AnyMap streamerConfig;
    const auto* generationOptions = executionContext->getTokenGenerationOptions();
    if (generationOptions != nullptr && !generationOptions->skipSpecialTokens) {
        streamerConfig.insert(ov::genai::skip_special_tokens(false));
    }
    executionContext->textStreamer = std::make_shared<OVMSTextStreamer>(
        getProperties()->tokenizer,
        executionContext->apiHandler->getOutputParser(),
        executionContext->apiHandler->areToolsAvailable(),
        std::move(ovmsCallback),
        streamerConfig);
}

absl::Status GenAiServable::parseRequest(std::shared_ptr<GenAiServableExecutionContext>& executionContext) {
    auto properties = getProperties();
    try {
        if (executionContext->endpoint == Endpoint::RESPONSES) {
            executionContext->apiHandler = std::make_shared<OpenAIResponsesHandler>(*executionContext->payload.parsedJson,
                executionContext->endpoint,
                std::chrono::system_clock::now(),
                properties->tokenizer,
                properties->toolParserName,
                properties->reasoningParserName);
        } else if (executionContext->endpoint == Endpoint::TRANSCRIPTIONS) {
            executionContext->apiHandler = std::make_shared<OpenAITranscriptionsHandler>(*executionContext->payload.parsedJson,
                executionContext->endpoint,
                std::chrono::system_clock::now(),
                properties->tokenizer);
        } else {
            executionContext->apiHandler = std::make_shared<OpenAIChatCompletionsHandler>(*executionContext->payload.parsedJson,
                executionContext->endpoint,
                std::chrono::system_clock::now(),
                properties->tokenizer,
                properties->toolParserName,
                properties->reasoningParserName);
        }
    } catch (const std::exception& e) {
        SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Failed to create API handler: {}", e.what());
        return absl::InvalidArgumentError(std::string("Failed to create API handler: ") + e.what());
    }
    auto& config = ovms::Config::instance();
    std::optional<uint32_t> videoMaxFrames;
    const auto& visionInputConfig = properties->inputProcessorContext.config.visionInputConfig;
    if (visionInputConfig.has_value()) {
        videoMaxFrames = visionInputConfig->videoMaxFrames;
    }

    auto status = executionContext->apiHandler->parseRequest(getProperties()->maxTokensLimit, getProperties()->bestOfLimit, getProperties()->maxModelLength, config.getServerSettings().allowedLocalMediaPath, config.getServerSettings().allowedMediaDomains, videoMaxFrames);
    if (!status.ok()) {
        SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Failed to parse request: {}", status.message());
        return status;
    }

    if (executionContext->endpoint == Endpoint::TRANSCRIPTIONS) {
        const auto transcriptionHandler = std::static_pointer_cast<OpenAITranscriptionsHandler>(executionContext->apiHandler);
        auto speechRequest = transcriptionHandler->extractRequest(executionContext->payload);
        if (!speechRequest.ok()) {
            return speechRequest.status();
        }
        executionContext->request.emplace(std::move(*speechRequest));
    } else {
        const auto textGenerationHandler = std::static_pointer_cast<OpenAITextGenerationHandler>(executionContext->apiHandler);
        auto request = textGenerationHandler->extractRequest();
        if (!request.ok()) {
            return request.status();
        }
        std::visit([&](auto& task) { executionContext->request.emplace(std::move(task)); }, *request);
    }
    return absl::OkStatus();
}

absl::Status GenAiServable::validateInputCompatibility(std::shared_ptr<GenAiServableExecutionContext>& executionContext) {
    if (!executionContext->request.has_value()) {
        return absl::InvalidArgumentError("Request is not initialized");
    }
    const auto* conversationRequest = std::get_if<ConversationRequest>(&*executionContext->request);
    const auto* speechRequest = std::get_if<SpeechToTextRequest>(&*executionContext->request);
    const bool chatInput = speechRequest != nullptr || conversationRequest != nullptr;

    // Reject chat requests if the chat template is not available.
    if (chatInput && getProperties()->chatTemplateStatus != ChatTemplateStatus::AVAILABLE) {
        std::string reason;
        switch (getProperties()->chatTemplateStatus) {
        case ChatTemplateStatus::MISSING:
            reason = "the model has no chat template";
            break;
        case ChatTemplateStatus::LOAD_FAILED:
            reason = "the chat template could not be loaded";
            break;
        case ChatTemplateStatus::INCOMPATIBLE:
            reason = "the chat template is incompatible with the selected engine";
            break;
        case ChatTemplateStatus::NOT_CHECKED:
            reason = "chat template initialization has not completed";
            break;
        case ChatTemplateStatus::AVAILABLE:
            break;
        }
        SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Rejecting chat request: {}", reason);
        return absl::InvalidArgumentError("Chat requests are unavailable because " + reason + ".");
    }

    // Multimodal entries are preserved as JsonContainer arrays in chatHistory until
    // compatibility is checked.
    if (chatInput) {
        const auto& inputProcessingConfig = getProperties()->inputProcessorContext.config;
        if (speechRequest != nullptr && !inputProcessingConfig.audioInputConfig.has_value()) {
            return absl::Status(absl::StatusCode::kInvalidArgument, "This servable does not support audio input");
        }
        if (speechRequest != nullptr) {
            // S2T currently checks only shared template/audio prerequisites; add task-specific compatibility checks here.
            return absl::OkStatus();
        }
        const auto& ch = conversationRequest->chatHistory;
        for (size_t i = 0; i < ch.size(); i++) {
            const auto content = ch[i]["content"];
            if (content.is_array()) {
                for (size_t j = 0; j < content.size(); j++) {
                    const auto type = content[j]["type"].as_string().value_or("");
                    if (type == "input_audio" && !inputProcessingConfig.audioInputConfig.has_value()) {
                        return absl::Status(absl::StatusCode::kInvalidArgument, "This servable does not support audio input");
                    }
                    if (!inputProcessingConfig.visionInputConfig.has_value() && type == "image_url") {
                        return absl::Status(absl::StatusCode::kInvalidArgument, "This servable supports only text input, but image_url has been provided");
                    }
                    if (!inputProcessingConfig.visionInputConfig.has_value() && type == "video_url") {
                        return absl::Status(absl::StatusCode::kInvalidArgument, "This servable supports only text input, but video input has been provided");
                    }
                }
            }
        }
    }
    return absl::OkStatus();
}

absl::Status GenAiServable::prepareInputs(std::shared_ptr<GenAiServableExecutionContext>& executionContext) {
    if (executionContext->apiHandler == nullptr) {
        return absl::Status(absl::StatusCode::kInvalidArgument, "API handler is not initialized");
    }

    auto status = validateInputCompatibility(executionContext);
    if (!status.ok()) {
        return status;
    }

    if (!executionContext->request.has_value()) {
        return absl::InvalidArgumentError("Request is not initialized");
    }
    InputProcessor processor(getProperties()->inputProcessorContext);
    auto& request = *executionContext->request;
    auto pipelineInput = std::visit([&](const auto& task) { return processor.process(task); }, request);
    if (!pipelineInput.ok()) {
        return pipelineInput.status();
    }
    executionContext->pipelineInput = std::move(*pipelineInput);

    auto generationContext = determineModelGenerationContext(
        getDefaultReasoningParsingConfig(getProperties()->reasoningParserName), executionContext->pipelineInput.promptText);
    generationContext.reasoning.tagsAreSpecialTokens = getProperties()->reasoningTagsAreSpecialTokens;

    GenerationConfigBuilder configBuilder(getProperties()->baseGenerationConfig,
        getProperties()->toolParserName,
        getProperties()->enableToolGuidedGeneration,
        getProperties()->decodingMethod,
        getProperties()->maxTokensLimit,
        getProperties()->maxModelLength);
    try {
        std::visit([&](const auto& task) {
            configBuilder.build(task, generationContext, getProperties()->reasoningParserName, getProperties()->tokenizer);
        },
            request);
    } catch (const ResponseFormatInvariantError&) {
        return absl::InternalError("Request processing failed");
    } catch (const std::invalid_argument& e) {
        return absl::InvalidArgumentError(e.what());
    }
    executionContext->pipelineInput.generationConfig = configBuilder.getConfig();
    if (Config::instance().getServerSettings().verboseResponse) {
        executionContext->apiHandler->enableVerboseResponse(executionContext->pipelineInput.promptText);
    }
    // TODO: Further refactor could move below checks either to config building or dedicated validation block
    if (getProperties()->maxModelLength.has_value()) {
        if (executionContext->pipelineInput.inputIds.get_size() > getProperties()->maxModelLength.value()) {
            std::stringstream ss;
            ss << "Number of prompt tokens: " << executionContext->pipelineInput.inputIds.get_size()
               << " exceeds model max length: " << getProperties()->maxModelLength.value();
            SPDLOG_LOGGER_WARN(llm_calculator_logger, ss.str());
            return absl::Status(absl::StatusCode::kInvalidArgument, ss.str());
        }
        const auto requestedMaxTokens = configBuilder.getRequestedMaxTokens();
        if (requestedMaxTokens.has_value() &&
            static_cast<size_t>(requestedMaxTokens.value()) >
                getProperties()->maxModelLength.value() - executionContext->pipelineInput.inputIds.get_size()) {
            std::stringstream ss;
            ss << "Number of prompt tokens: " << executionContext->pipelineInput.inputIds.get_size()
               << " + max tokens value: " << requestedMaxTokens.value()
               << " exceeds model max length: " << getProperties()->maxModelLength.value();
            SPDLOG_LOGGER_WARN(llm_calculator_logger, ss.str());
            return absl::Status(absl::StatusCode::kInvalidArgument, ss.str());
        }
    }
    executionContext->apiHandler->setPromptTokensUsage(executionContext->pipelineInput.inputIds.get_size());
    SPDLOG_LOGGER_TRACE(llm_calculator_logger, "{}", getPromptTokensString(executionContext->pipelineInput.inputIds));
    SPDLOG_LOGGER_TRACE(llm_calculator_logger, "Pipeline input text: {}", executionContext->pipelineInput.promptText);

    executionContext->apiHandler->initOutputParser(generationContext, getProperties()->contentParserName);
    initializeTextStreamer(executionContext);
    return absl::OkStatus();
}

absl::Status GenAiServable::prepareCompleteResponse(std::shared_ptr<GenAiServableExecutionContext>& executionContext) {
    const auto* generationOptions = executionContext->getTokenGenerationOptions();
    const bool hasLogprobs = generationOptions != nullptr && generationOptions->returnLogprobs;
    const size_t numOutputs = executionContext->generationOutputs.size();

    // Build streamer config once; shared across all per-sequence streamers.
    ov::AnyMap streamerConfig;
    if (generationOptions != nullptr && !generationOptions->skipSpecialTokens) {
        streamerConfig.insert(ov::genai::skip_special_tokens(false));
    }

    std::vector<std::vector<Delta>> choices;
    std::vector<ov::genai::GenerationFinishReason> finishReasons;
    std::vector<UnaryChoiceLogprobs> logprobs;
    choices.reserve(numOutputs);
    finishReasons.reserve(numOutputs);

    for (size_t i = 0; i < numOutputs; ++i) {
        const auto& output = executionContext->generationOutputs[i];

        if (executionContext->apiHandler->isVerboseResponse()) {
            executionContext->apiHandler->appendVerboseRawTokens(output.generated_ids);
        }
        executionContext->apiHandler->incrementProcessedTokens(output.generated_ids.size());

        std::vector<Delta> localDeltas;
        if (numOutputs == 1) {
            // Single sequence: reuse the OVMSTextStreamer and deltaChannel built in parseRequest.
            executionContext->textStreamer->write(output.generated_ids);
            executionContext->textStreamer->end();
            localDeltas = executionContext->deltaChannel.drain();
        } else {
            // Multiple sequences: each beam requires its own independent stateful streamer
            // (hold-back buffer, parser state are per-sequence).
            auto cb = [&localDeltas](Delta delta, bool) -> ov::genai::StreamingStatus {
                localDeltas.push_back(std::move(delta));
                return ov::genai::StreamingStatus::RUNNING;
            };
            auto outputParser = executionContext->apiHandler->getOutputParser();
            if (outputParser) {
                outputParser->resetStreamingState();
            }
            auto tempStreamer = std::make_shared<OVMSTextStreamer>(
                getProperties()->tokenizer,
                outputParser,
                executionContext->apiHandler->areToolsAvailable(),
                std::move(cb),
                streamerConfig);
            tempStreamer->write(output.generated_ids);
            tempStreamer->end();
        }

        choices.push_back(std::move(localDeltas));
        finishReasons.push_back(output.finish_reason);
        if (hasLogprobs) {
            logprobs.push_back({output.generated_ids, output.generated_log_probs});
        }
    }

    if (executionContext->perfMetrics) {
        auto& perfMetrics = *executionContext->perfMetrics;
        executionContext->apiHandler->setPromptTokensUsage(perfMetrics.get_num_input_tokens());
        executionContext->apiHandler->setCachedPromptTokensUsage(perfMetrics.get_num_prefix_cache_hit_tokens());
        // For beam search we do not rely on perfMetrics for completion tokens usage, as multiple beams may contribute.
        if (numOutputs == 1 && executionContext->pipelineInput.generationConfig.num_beams == 1) {
            executionContext->apiHandler->setCompletionTokensUsage(perfMetrics.get_num_generated_tokens());
        }
    }

    if (executionContext->endpoint == Endpoint::COMPLETIONS) {
        executionContext->response = executionContext->apiHandler->serializeUnaryResponse(
            CompletionResponse{std::move(choices), std::move(finishReasons), std::move(logprobs)});
    } else if (executionContext->endpoint == Endpoint::TRANSCRIPTIONS) {
        executionContext->response = executionContext->apiHandler->serializeUnaryResponse(choices, finishReasons, logprobs);
    } else {
        executionContext->response = executionContext->apiHandler->serializeUnaryResponse(
            ConversationResponse{std::move(choices), std::move(finishReasons), std::move(logprobs)});
    }
    SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Complete unary response: {}", executionContext->response);
    executionContext->executionAdmission.release();
    return absl::OkStatus();
}

absl::Status GenAiServable::preparePartialResponse(std::shared_ptr<GenAiServableExecutionContext>& executionContext) {
    if (executionContext->generationOutputs.size() != 1) {
        return absl::InternalError("For streaming we expect exactly one generation output");
    }
    auto& generationOutput = executionContext->generationOutputs[0];
    executionContext->apiHandler->incrementProcessedTokens(generationOutput.generated_ids.size());
    if (executionContext->apiHandler->isVerboseResponse()) {
        executionContext->apiHandler->appendVerboseRawTokens(generationOutput.generated_ids);
    }

    bool isFirstToken = GenerationPhase::INPUT_TOKEN_PROCESSING == executionContext->generationPhase;
    if (isFirstToken) {
        executionContext->generationPhase = GenerationPhase::OUTPUT_TOKEN_PROCESSING;
    }

    ov::genai::GenerationFinishReason finishReason = generationOutput.finish_reason;
    const bool isFinishing = (finishReason != ov::genai::GenerationFinishReason::NONE);
    if (isFinishing && executionContext->perfMetrics) {
        auto& perfMetrics = *executionContext->perfMetrics;
        executionContext->apiHandler->setPromptTokensUsage(perfMetrics.get_num_input_tokens());
        executionContext->apiHandler->setCompletionTokensUsage(perfMetrics.get_num_generated_tokens());
        executionContext->apiHandler->setCachedPromptTokensUsage(perfMetrics.get_num_prefix_cache_hit_tokens());
    }

    // OVMSTextStreamer::write() fires the callback for each flush event, pushing
    // Documents into executionContext->deltaChannel.
    executionContext->textStreamer->write(generationOutput.generated_ids);
    if (executionContext->textStreamer->hadParserError()) {
        return absl::InternalError(executionContext->textStreamer->parserErrorMessage());
    }

    if (isFinishing) {
        executionContext->executionAdmission.release();
        OVMS_PROFILE_SCOPE("Generation of last streaming response");
        // end() flushes held-back tokens and calls parseChunk(STOP). Any resulting
        // Document is pushed into deltaChannel by the callback.
        executionContext->textStreamer->end();
        if (executionContext->textStreamer->hadParserError()) {
            return absl::InternalError(executionContext->textStreamer->parserErrorMessage());
        }
    }

    // Drain all deltas accumulated during this write()/end() cycle.
    std::vector<Delta> deltas = executionContext->deltaChannel.drain();
    const size_t count = deltas.size();

    if (!isFinishing) {
        // For RESPONSES endpoint, always call serializeStreamingChunk so lifecycle
        // events (output_item.added, content_part.added) are emitted on the first
        // call, even before the tokenizer produces text.
        if (count > 0 || executionContext->apiHandler->getEndpoint() == Endpoint::RESPONSES) {
            // Emit each delta. All are mid-stream so finishReason is NONE.
            for (size_t i = 0; i < count; ++i) {
                std::string serialized = executionContext->apiHandler->serializeStreamingChunk(
                    std::move(deltas[i]),
                    ov::genai::GenerationFinishReason::NONE);
                if (!serialized.empty()) {
                    executionContext->response += wrapTextInServerSideEventMessage(serialized);
                    SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Generated subsequent streaming response: {}", serialized);
                }
            }
            if (count == 0) {
                // No delta generated yet — emit lifecycle events (response.created, response.in_progress)
                // for the RESPONSES endpoint before any content arrives.
                if (!executionContext->lifecyclePrimed) {
                    std::string serialized = executionContext->apiHandler->serializeStreamingChunk(
                        FinishDelta{}, ov::genai::GenerationFinishReason::NONE);
                    if (!serialized.empty()) {
                        executionContext->response += wrapTextInServerSideEventMessage(serialized);
                        executionContext->lifecyclePrimed = true;
                    }
                }
            }
        } else if (isFirstToken) {
            std::string serializedChunk = executionContext->apiHandler->serializeStreamingHandshakeChunk();
            if (!serializedChunk.empty()) {
                executionContext->response = wrapTextInServerSideEventMessage(serializedChunk);
            }
        }
        executionContext->sendLoopbackSignal = true;
    } else {
        // Finishing: handlers can require a separate terminal event after content deltas.
        const bool requiresSeparateFinishEvent = executionContext->apiHandler->requiresSeparateStreamingFinishEvent();
        if (count > 0) {
            for (size_t i = 0; i < count; ++i) {
                const bool isLast = (i == count - 1);
                std::string serialized = executionContext->apiHandler->serializeStreamingChunk(
                    std::move(deltas[i]),
                    isLast && !requiresSeparateFinishEvent ? finishReason : ov::genai::GenerationFinishReason::NONE);
                if (!serialized.empty()) {
                    executionContext->response += wrapTextInServerSideEventMessage(serialized);
                }
            }
            if (requiresSeparateFinishEvent) {
                std::string serialized = executionContext->apiHandler->serializeStreamingChunk(
                    FinishDelta{}, finishReason);
                if (!serialized.empty()) {
                    executionContext->response += wrapTextInServerSideEventMessage(serialized);
                }
            }
        } else {
            // No delta produced (generation ended on a swallowed token).
            // Still emit a chunk carrying the finish_reason with an empty Document.
            std::string serialized = executionContext->apiHandler->serializeStreamingChunk(
                FinishDelta{}, finishReason);
            if (!serialized.empty()) {
                executionContext->response += wrapTextInServerSideEventMessage(serialized);
            }
        }
        if (executionContext->apiHandler->getStreamOptions().includeUsage) {
            std::string usageChunk = executionContext->apiHandler->serializeStreamingUsageChunk();
            if (!usageChunk.empty()) {
                executionContext->response += wrapTextInServerSideEventMessage(usageChunk);
            }
        }
        executionContext->response += wrapTextInServerSideEventMessage("[DONE]");
        SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Generated complete streaming response: {}", executionContext->response);
        executionContext->sendLoopbackSignal = false;
    }

    return absl::OkStatus();
}

absl::Status prepareLegacyPartialResponse(std::shared_ptr<GenAiServableExecutionContext>& executionContext) {
    auto legacyCtx = std::static_pointer_cast<LegacyServableExecutionContextBase>(executionContext);
    if (legacyCtx->payload.client->isDisconnected()) {
        return absl::CancelledError();
    }
    std::vector<Delta> deltas = executionContext->deltaChannel.drain();
    const bool isFinishing = executionContext->deltaChannel.complete();

    // Helper: accumulate verbose raw text from a delta's content field.
    // Both LLM-Legacy (switched from token-based) and VLM-Legacy use per-delta
    // text extraction, which is correct because OVMSTextStreamer is configured with
    // skip_special_tokens(false) in verbose mode, so delta content already includes
    // special tokens.
    auto appendVerboseContent = [&](const Delta& delta) {
        if (executionContext->apiHandler->isVerboseResponse()) {
            if (const auto* cd = std::get_if<ContentDelta>(&delta))
                executionContext->apiHandler->appendVerboseRawText(cd->text);
        }
    };

    if (!isFinishing) {
        // For RESPONSES endpoint, always call serializeStreamingChunk so that
        // output item initialization events are emitted even before the tokenizer produces text.
        if (deltas.size() > 0 || executionContext->apiHandler->getEndpoint() == Endpoint::RESPONSES) {
            for (auto& delta : deltas) {
                appendVerboseContent(delta);
                std::string serialized = executionContext->apiHandler->serializeStreamingChunk(
                    std::move(delta), ov::genai::GenerationFinishReason::NONE);
                if (!serialized.empty()) {
                    executionContext->response += wrapTextInServerSideEventMessage(serialized);
                    SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Generated subsequent streaming response: {}", serialized);
                }
            }
            if (deltas.empty()) {
                // No delta generated yet — emit lifecycle events for RESPONSES endpoint.
                if (!executionContext->lifecyclePrimed) {
                    std::string serialized = executionContext->apiHandler->serializeStreamingChunk(
                        FinishDelta{}, ov::genai::GenerationFinishReason::NONE);
                    if (!serialized.empty()) {
                        executionContext->response = wrapTextInServerSideEventMessage(serialized);
                        executionContext->lifecyclePrimed = true;
                    }
                }
            }
        }
        executionContext->sendLoopbackSignal = true;
    } else {
        // Wait for the readySignal
        // (set right after pipe->generate() returns and results are assigned)
        // to guarantee results is populated before we read finish_reasons and perf_metrics.
        // Also ensures success flag is accurate.
        legacyCtx->finished.wait();
        if (!legacyCtx->success) {
            return absl::InvalidArgumentError("Request processing failed, check its correctness.");
        }
        OVMS_PROFILE_SCOPE("Generation of last streaming response");
        // end() was already called by pipe->generate() internally; all deltas are
        // already in deltaChannel before signalComplete() fired. Drain any remaining.
        for (auto& d : executionContext->deltaChannel.drain()) {
            deltas.push_back(std::move(d));
        }
        // Legacy generation path always runs with deltas=1, so we read the single finish reason at index 0.
        const ov::genai::GenerationFinishReason finishReason = legacyCtx->legacyFinishReason();
        legacyCtx->setLegacyUsage(*executionContext->apiHandler);
        const bool requiresSeparateFinishEvent = executionContext->apiHandler->requiresSeparateStreamingFinishEvent();
        if (!deltas.empty()) {
            for (size_t i = 0; i < deltas.size(); ++i) {
                const bool isLast = (i == deltas.size() - 1);
                appendVerboseContent(deltas[i]);
                std::string serialized = executionContext->apiHandler->serializeStreamingChunk(
                    std::move(deltas[i]),
                    isLast && !requiresSeparateFinishEvent ? finishReason : ov::genai::GenerationFinishReason::NONE);
                if (!serialized.empty()) {
                    executionContext->response += wrapTextInServerSideEventMessage(serialized);
                }
            }
            if (requiresSeparateFinishEvent) {
                std::string serialized = executionContext->apiHandler->serializeStreamingChunk(
                    FinishDelta{}, finishReason);
                if (!serialized.empty()) {
                    executionContext->response += wrapTextInServerSideEventMessage(serialized);
                }
            }
        } else {
            // Parser produced no delta (generation ended on a swallowed token).
            std::string serialized = executionContext->apiHandler->serializeStreamingChunk(
                FinishDelta{}, finishReason);
            if (!serialized.empty()) {
                executionContext->response += wrapTextInServerSideEventMessage(serialized);
            }
        }
        if (executionContext->apiHandler->getStreamOptions().includeUsage) {
            std::string usageChunk = executionContext->apiHandler->serializeStreamingUsageChunk();
            if (!usageChunk.empty()) {
                executionContext->response += wrapTextInServerSideEventMessage(usageChunk);
            }
        }
        executionContext->response += wrapTextInServerSideEventMessage("[DONE]");
        SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Generated complete streaming response: {}", executionContext->response);
        executionContext->sendLoopbackSignal = false;
    }
    return absl::OkStatus();
}

absl::Status LegacyServableBase::preparePartialResponse(std::shared_ptr<GenAiServableExecutionContext>& executionContext) {
    return prepareLegacyPartialResponse(executionContext);
}

void logRequestDetails(const ovms::HttpPayload& payload) {
    if (payload.parsedJson) {
        rapidjson::StringBuffer buffer;
        rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
        payload.parsedJson->Accept(writer);
        SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Request body: {}", buffer.GetString());
    }
    SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Request uri: {}", payload.uri);
}

}  // namespace ovms
