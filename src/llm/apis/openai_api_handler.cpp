//*****************************************************************************
// Copyright 2026 Intel Corporation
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

#include "openai_api_handler.hpp"

#include <algorithm>
#include <charconv>
#include <cctype>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include "src/port/rapidjson_stringbuffer.hpp"
#include "src/port/rapidjson_writer.hpp"
#include <set>

#include "../../logging.hpp"
#include "../../profiler.hpp"
#pragma warning(push)
#pragma warning(disable : 6001 4324 6385 6386)
#include "absl/strings/str_cat.h"
#pragma warning(pop)

using namespace rapidjson;

namespace ovms {

namespace {
constexpr char TOOL_CHOICE_FIELD[] = "tool_choice";
constexpr char TOOL_CHOICE_NONE[] = "none";
constexpr char TOOL_CHOICE_AUTO[] = "auto";
constexpr char TOOL_CHOICE_REQUIRED[] = "required";

std::optional<std::chrono::milliseconds> parsePromptCacheTtl(std::string_view ttl) {
    if (ttl == "0") {
        return std::chrono::milliseconds(0);
    }

    size_t suffixStart = ttl.size();
    while (suffixStart > 0 && std::isalpha(static_cast<unsigned char>(ttl[suffixStart - 1]))) {
        --suffixStart;
    }
    if (suffixStart == 0 || suffixStart == ttl.size()) {
        return std::nullopt;
    }

    uint64_t amount = 0;
    const auto [end, error] = std::from_chars(ttl.data(), ttl.data() + suffixStart, amount);
    if (error != std::errc{} || end != ttl.data() + suffixStart) {
        return std::nullopt;
    }

    const std::string_view unit = ttl.substr(suffixStart);
    uint64_t multiplier = 0;
    if (unit == "ms") {
        multiplier = 1;
    } else if (unit == "s") {
        multiplier = 1000;
    } else if (unit == "m") {
        multiplier = 60 * 1000;
    } else if (unit == "h") {
        multiplier = 60 * 60 * 1000;
    } else {
        return std::nullopt;
    }
    if (amount > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / multiplier) {
        return std::nullopt;
    }
    return std::chrono::milliseconds(static_cast<int64_t>(amount * multiplier));
}
}  // namespace

constexpr size_t DEFAULT_MAX_STOP_WORDS = 16;  // same as deep-seek

ov::genai::JsonContainer rapidJsonValueToJsonContainer(const rapidjson::Value& value) {
    if (value.IsNull()) {
        return ov::genai::JsonContainer(nullptr);
    }
    if (value.IsBool()) {
        return ov::genai::JsonContainer(value.GetBool());
    }
    if (value.IsInt()) {
        return ov::genai::JsonContainer(value.GetInt());
    }
    if (value.IsUint()) {
        return ov::genai::JsonContainer(static_cast<int64_t>(value.GetUint()));
    }
    if (value.IsInt64()) {
        return ov::genai::JsonContainer(value.GetInt64());
    }
    if (value.IsUint64()) {
        auto uintValue = value.GetUint64();
        if (uintValue <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return ov::genai::JsonContainer(static_cast<int64_t>(uintValue));
        }
        return ov::genai::JsonContainer(static_cast<double>(uintValue));
    }
    if (value.IsDouble()) {
        return ov::genai::JsonContainer(value.GetDouble());
    }
    if (value.IsString()) {
        return ov::genai::JsonContainer(std::string(value.GetString(), value.GetStringLength()));
    }
    if (value.IsArray()) {
        ov::genai::JsonContainer arrayContainer = ov::genai::JsonContainer::array();
        for (const auto& item : value.GetArray()) {
            arrayContainer.push_back(rapidJsonValueToJsonContainer(item));
        }
        return arrayContainer;
    }
    if (value.IsObject()) {
        ov::genai::JsonContainer objectContainer = ov::genai::JsonContainer::object();
        for (auto member = value.MemberBegin(); member != value.MemberEnd(); ++member) {
            const std::string key(member->name.GetString(), member->name.GetStringLength());
            objectContainer[key] = rapidJsonValueToJsonContainer(member->value);
        }
        return objectContainer;
    }
    throw std::invalid_argument("Unsupported JSON value type");
}

// Default no-op implementations for streaming lifecycle events
std::string OpenAIApiHandler::serializeStreamingCreatedEvent() {
    return "";
}

std::string OpenAIApiHandler::serializeStreamingInProgressEvent() {
    return "";
}

std::string OpenAIApiHandler::serializeFailedEvent(const std::string& errorMessage, ResponsesErrorCode errorCode) {
    return "";
}

std::string OpenAIApiHandler::serializeStreamingError(const std::string& errorMessage) {
    return serializeFailedEvent(errorMessage);
}

absl::Status OpenAIApiHandler::parseResponseFormat() {
    auto it = doc.FindMember("response_format");
    if (it != doc.MemberEnd()) {
        if (it->value.IsNull())
            return absl::OkStatus();
        if (!it->value.IsObject())
            return absl::InvalidArgumentError("response_format is not an object");
        const rapidjson::Value& responseFormat = it->value;
        request.responseFormat = convertOpenAIResponseFormatToStructuralTagStringFormat(responseFormat);
    }
    return absl::OkStatus();
}

absl::Status OpenAIApiHandler::parseThinkingFromChatTemplateKwargs() {
    request.enableThinking.reset();
    const auto kwargs = doc.FindMember("chat_template_kwargs");
    if (kwargs != doc.MemberEnd() && kwargs->value.IsObject()) {
        const auto thinking = kwargs->value.FindMember("enable_thinking");
        if (thinking != kwargs->value.MemberEnd() && thinking->value.IsBool()) {
            request.enableThinking = thinking->value.GetBool();
        }
    }
    return absl::OkStatus();
}

absl::Status OpenAIApiHandler::applyReasoningEffort(const std::string& effort) {
    // Muse/Onyx models only understand low/medium/high/xhigh; fold the wider OpenAI enum onto that set.
    // Also serves as the single source of truth for valid effort values.
    static const std::unordered_map<std::string, std::string> effortToReasoningStrength{
        {"none", "low"}, {"minimal", "low"}, {"low", "low"}, {"medium", "medium"},
        {"high", "high"}, {"xhigh", "xhigh"}, {"max", "xhigh"}};
    auto reasoningStrengthIt = effortToReasoningStrength.find(effort);
    if (reasoningStrengthIt == effortToReasoningStrength.end()) {
        const std::string fieldName = (endpoint == Endpoint::RESPONSES) ? "reasoning.effort" : "reasoning_effort";
        return absl::InvalidArgumentError(absl::StrCat(fieldName, " must be one of: none, minimal, low, medium, high, xhigh, max"));
    }
    const bool enableThinking = (effort != "none");
    const std::string& reasoningStrength = reasoningStrengthIt->second;
    auto& allocator = doc.GetAllocator();
    auto kwargsIt = doc.FindMember("chat_template_kwargs");
    if (kwargsIt != doc.MemberEnd()) {
        if (kwargsIt->value.IsNull()) {
            kwargsIt->value.SetObject();
        } else if (!kwargsIt->value.IsObject()) {
            return absl::InvalidArgumentError("chat_template_kwargs must be an object");
        }
        if (kwargsIt->value.FindMember("reasoning_effort") == kwargsIt->value.MemberEnd()) {
            kwargsIt->value.AddMember("reasoning_effort", Value(effort.c_str(), allocator), allocator);
        }
        if (kwargsIt->value.FindMember("reasoning_strength") == kwargsIt->value.MemberEnd()) {
            kwargsIt->value.AddMember("reasoning_strength", Value(reasoningStrength.c_str(), allocator), allocator);
        }
        if (kwargsIt->value.FindMember("enable_thinking") == kwargsIt->value.MemberEnd()) {
            kwargsIt->value.AddMember("enable_thinking", enableThinking, allocator);
        }
    } else {
        Value kwargs(kObjectType);
        kwargs.AddMember("reasoning_effort", Value(effort.c_str(), allocator), allocator);
        kwargs.AddMember("reasoning_strength", Value(reasoningStrength.c_str(), allocator), allocator);
        kwargs.AddMember("enable_thinking", enableThinking, allocator);
        doc.AddMember("chat_template_kwargs", kwargs, allocator);
    }
    return absl::OkStatus();
}

// --- Shared parsing methods ---

absl::Status OpenAIApiHandler::ensureArgumentsInToolCalls(Value& messageObj) {
    auto& allocator = doc.GetAllocator();
    auto toolCallsIt = messageObj.FindMember("tool_calls");
    if (toolCallsIt != messageObj.MemberEnd() && toolCallsIt->value.IsArray()) {
        const auto& toolCallsArray = toolCallsIt->value.GetArray();
        for (rapidjson::SizeType j = 0; j < toolCallsArray.Size(); ++j) {
            auto& toolCall = toolCallsArray[j];
            if (!toolCall.IsObject()) {
                return absl::InvalidArgumentError("Each tool_call must be an object");
            }
            auto functionIt = toolCall.FindMember("function");
            if (functionIt == toolCall.MemberEnd() || !functionIt->value.IsObject()) {
                return absl::InvalidArgumentError("Each tool_call must have a 'function' object");
            }
            const auto& functionObj = functionIt->value.GetObject();
            if (functionObj.FindMember("arguments") == functionObj.MemberEnd()) {
                // Add "arguments": "{}"
                rapidjson::Value argumentsKey("arguments", allocator);
                rapidjson::Value argumentsValue;
                argumentsValue.SetString("{}", allocator);
                functionIt->value.GetObject().AddMember(argumentsKey, argumentsValue, allocator);
            }
        }
    }
    return absl::OkStatus();
}

absl::Status OpenAIApiHandler::parseTools() {
    auto toolChoiceIt = doc.FindMember(TOOL_CHOICE_FIELD);
    ToolChoiceMode toolChoice = ToolChoiceMode::Auto;
    std::optional<std::string> toolChoiceFunctionName;
    if (toolChoiceIt != doc.MemberEnd() && !toolChoiceIt->value.IsNull()) {
        if (toolChoiceIt->value.IsString()) {
            const std::string mode = toolChoiceIt->value.GetString();
            if (mode == TOOL_CHOICE_NONE) {
                toolChoice = ToolChoiceMode::None;
            } else if (mode == TOOL_CHOICE_AUTO) {
                toolChoice = ToolChoiceMode::Auto;
            } else if (mode == TOOL_CHOICE_REQUIRED) {
                toolChoice = ToolChoiceMode::Required;
            } else {
                return absl::InvalidArgumentError("tool_choice should be either 'none' or 'auto' or 'required'");
            }
        } else if (toolChoiceIt->value.IsObject()) {
            toolChoice = ToolChoiceMode::NamedFunction;
            auto toolChoiceObj = toolChoiceIt->value.GetObject();
            auto toolChoiceFunctionIt = toolChoiceObj.FindMember("function");
            if (toolChoiceFunctionIt != toolChoiceObj.MemberEnd() && toolChoiceFunctionIt->value.IsObject()) {
                auto nameIt = toolChoiceFunctionIt->value.GetObject().FindMember("name");
                if (nameIt != toolChoiceFunctionIt->value.GetObject().MemberEnd() && nameIt->value.IsString()) {
                    toolChoiceFunctionName = nameIt->value.GetString();
                } else {
                    return absl::InvalidArgumentError("tool_choice.function.name is not a valid string");
                }
            } else {
                auto typeIt = toolChoiceObj.FindMember("type");
                auto nameIt = toolChoiceObj.FindMember("name");
                if (typeIt != toolChoiceObj.MemberEnd() && typeIt->value.IsString() && std::string(typeIt->value.GetString()) == "function") {
                    if (nameIt == toolChoiceObj.MemberEnd() || !nameIt->value.IsString()) {
                        return absl::InvalidArgumentError("tool_choice.name is not a valid string");
                    }
                    toolChoiceFunctionName = nameIt->value.GetString();
                } else {
                    return absl::InvalidArgumentError("tool_choice.function is not a valid JSON object");
                }
            }
        } else {
            return absl::InvalidArgumentError("tool_choice is not a valid JSON object or string");
        }
    }
    if (toolChoice == ToolChoiceMode::NamedFunction && (!toolChoiceFunctionName.has_value() || toolChoiceFunctionName->empty())) {
        return absl::InvalidArgumentError("tool_choice function name must not be empty");
    }
    if (toolChoice == ToolChoiceMode::None) {
        // remove tools from the request
        doc.RemoveMember("tools");
    }
    auto it = doc.FindMember("tools");
    if (it != doc.MemberEnd() && !it->value.IsNull()) {
        if (!it->value.IsArray())
            return absl::InvalidArgumentError("Tools are not an array");
        for (size_t i = 0; i < it->value.GetArray().Size();) {
            auto& obj = it->value.GetArray()[i];
            if (!obj.IsObject())
                return absl::InvalidArgumentError("Tool is not a JSON object");
            rapidjson::Value* parametersValue = nullptr;
            std::string functionName;

            auto functionIt = obj.FindMember("function");
            if (functionIt != obj.MemberEnd()) {
                if (!functionIt->value.IsObject()) {
                    return absl::InvalidArgumentError("Function is not a valid JSON object");
                }
                auto& functionObj = functionIt->value;
                auto nameIt = functionObj.GetObject().FindMember("name");
                if (nameIt == functionObj.GetObject().MemberEnd() || !nameIt->value.IsString()) {
                    return absl::InvalidArgumentError("Function object does not contain a valid name field");
                }
                functionName = nameIt->value.GetString();
                auto parametersIt = functionObj.GetObject().FindMember("parameters");
                if (parametersIt != functionObj.GetObject().MemberEnd()) {
                    parametersValue = &parametersIt->value;
                }
            } else {
                auto typeIt = obj.FindMember("type");
                if (typeIt == obj.MemberEnd() || !typeIt->value.IsString()) {
                    return absl::InvalidArgumentError("Tool type is missing or invalid");
                }
                if (std::string(typeIt->value.GetString()) != "function") {
                    return absl::InvalidArgumentError("Only function tools are supported");
                }

                auto nameIt = obj.FindMember("name");
                if (nameIt == obj.MemberEnd() || !nameIt->value.IsString()) {
                    return absl::InvalidArgumentError("Function object does not contain a valid name field");
                }
                functionName = nameIt->value.GetString();

                auto parametersIt = obj.FindMember("parameters");
                if (parametersIt != obj.MemberEnd()) {
                    parametersValue = &parametersIt->value;
                }
            }

            if (toolChoice == ToolChoiceMode::NamedFunction && toolChoiceFunctionName.value() != functionName) {
                it->value.Erase(&obj);
                continue;
            }

            i++;
            // For functions without parameters, create an empty parameters object, so that the schema is always present
            if (parametersValue == nullptr) {
                auto& allocator = doc.GetAllocator();
                rapidjson::Value parameters(rapidjson::kObjectType);
                parameters.AddMember("type", "object", allocator);
                parameters.AddMember("properties", rapidjson::Value(rapidjson::kObjectType), allocator);
                parameters.AddMember("additionalProperties", false, allocator);
                auto& owner = functionIt != obj.MemberEnd() ? functionIt->value : obj;
                owner.AddMember("parameters", parameters, allocator);
                parametersValue = &owner["parameters"];
            }

            if (!parametersValue->IsObject()) {
                return absl::InvalidArgumentError("Function parameters are not a valid JSON object");
            }
            // Dump parameters object to string since this is the schema format expected by GenAI
            // Keep the rapidjson::Value pointer as well to avoid re-parsing in outputParsers
            rapidjson::StringBuffer buffer;
            rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
            parametersValue->Accept(writer);
            std::string parametersStr = buffer.GetString();
            ToolSchemaWrapper schemaReprs{parametersValue, std::move(parametersStr)};
            request.toolNameSchemaMap[functionName] = std::move(schemaReprs);
        }
    }

    if (toolChoice == ToolChoiceMode::NamedFunction && request.toolNameSchemaMap.empty()) {
        return absl::InvalidArgumentError("tool_choice function name does not match any provided tool");
    }
    if (toolChoice == ToolChoiceMode::Required && request.toolNameSchemaMap.empty()) {
        return absl::InvalidArgumentError("tool_choice 'required' requires at least one tool");
    }
    if (it == doc.MemberEnd() || it->value.IsNull()) {
        toolChoice = ToolChoiceMode::None;
    }

    request.toolChoice = toolChoice;
    request.toolChoiceFunctionName = std::move(toolChoiceFunctionName);
    return absl::OkStatus();
}

absl::Status OpenAIApiHandler::parseRequest(std::optional<uint32_t> maxTokensLimit, uint32_t bestOfLimit, std::optional<uint32_t> maxModelLength,
    std::optional<std::string> allowedLocalMediaPath, std::optional<std::vector<std::string>> allowedMediaDomains,
    std::optional<uint32_t> videoMaxFrames) {
    this->videoMaxFrames = videoMaxFrames;
    return parseRequestImpl(maxTokensLimit, bestOfLimit, maxModelLength, allowedLocalMediaPath, allowedMediaDomains);
}

void OpenAIApiHandler::initOutputParser(const ModelGenerationContext& generationContext, std::string contentParserName) {
    if (toolParserName.empty() && reasoningParserName.empty() && contentParserName.empty())
        return;
    outputParser = std::make_shared<OutputParser>(tokenizer, toolParserName, reasoningParserName,
        request.toolNameSchemaMap, generationContext, std::move(contentParserName));
}

absl::StatusOr<std::optional<ov::genai::JsonContainer>> OpenAIApiHandler::parseToolsToJsonContainer() {
    auto it = doc.FindMember("tools");
    if (it == doc.MemberEnd() || it->value.IsNull()) {
        return std::nullopt;
    }
    try {
        return rapidJsonValueToJsonContainer(it->value);
    } catch (const std::exception& e) {
        SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Direct tools conversion to JsonContainer failed: {}. Falling back to JSON string conversion.", e.what());
        try {
            rapidjson::StringBuffer toolsBuffer;
            rapidjson::Writer<rapidjson::StringBuffer> toolsWriter(toolsBuffer);
            it->value.Accept(toolsWriter);
            return ov::genai::JsonContainer::from_json_string(toolsBuffer.GetString());
        } catch (const std::exception& fallbackEx) {
            SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Fallback tools conversion failed: {}", fallbackEx.what());
            return absl::InvalidArgumentError(absl::StrCat("Invalid tools payload: ", fallbackEx.what()));
        }
    }
}

absl::StatusOr<std::optional<ov::genai::JsonContainer>> OpenAIApiHandler::parseChatTemplateKwargsToJsonContainer() {
    auto it = doc.FindMember("chat_template_kwargs");
    if (it == doc.MemberEnd() || it->value.IsNull()) {
        return std::nullopt;
    }
    if (!it->value.IsObject()) {
        return absl::InvalidArgumentError("chat_template_kwargs must be an object");
    }
    try {
        return rapidJsonValueToJsonContainer(it->value);
    } catch (const std::exception& e) {
        SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Direct chat_template_kwargs conversion to JsonContainer failed: {}. Falling back to JSON string conversion.", e.what());
        try {
            rapidjson::StringBuffer buffer;
            rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
            it->value.Accept(writer);
            return ov::genai::JsonContainer::from_json_string(buffer.GetString());
        } catch (const std::exception& fallbackEx) {
            SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Fallback chat_template_kwargs conversion failed: {}", fallbackEx.what());
            return absl::InvalidArgumentError(absl::StrCat("Invalid chat_template_kwargs payload: ", fallbackEx.what()));
        }
    }
}

const bool OpenAIApiHandler::areToolsAvailable() const {
    return !request.toolNameSchemaMap.empty();
}

const OpenAIRequest& OpenAIApiHandler::getRequest() const {
    return request;
}

ov::genai::ChatHistory& OpenAIApiHandler::getChatHistory() {
    return request.chatHistory;
}

absl::StatusOr<CompletionOrConversationRequest> OpenAITextGenerationHandler::extractRequest() {
    if (endpoint == Endpoint::COMPLETIONS) {
        return CompletionOrConversationRequest{CompletionRequest{request.prompt.value_or(""), request.toCompletionOptions()}};
    }
    auto toolsResult = parseToolsToJsonContainer();
    if (!toolsResult.ok()) {
        return toolsResult.status();
    }
    if (toolsResult.value().has_value()) {
        request.chatHistory.set_tools(toolsResult.value().value());
    }
    auto kwargsResult = parseChatTemplateKwargsToJsonContainer();
    if (!kwargsResult.ok()) {
        return kwargsResult.status();
    }
    if (kwargsResult.value().has_value()) {
        request.chatHistory.set_extra_context(kwargsResult.value().value());
    }
    return CompletionOrConversationRequest{ConversationRequest{std::move(request.chatHistory), request.toConversationOptions()}};
}

std::optional<uint32_t> OpenAIApiHandler::getMaxTokens() const {
    return request.maxTokens;
}

std::optional<std::string> OpenAIApiHandler::getResponseFormat() const {
    return request.responseFormat;
}

std::optional<std::string> OpenAIApiHandler::getPrompt() const { return request.prompt; }
std::optional<int> OpenAIApiHandler::getNumReturnSequences() const { return request.numReturnSequences; }
StreamOptions OpenAIApiHandler::getStreamOptions() const { return request.streamOptions; }

bool OpenAIApiHandler::isStream() const { return request.stream; }
Endpoint OpenAIApiHandler::getEndpoint() const { return endpoint; }
std::string OpenAIApiHandler::getModel() const { return request.model; }
std::string OpenAIApiHandler::getToolChoice() const {
    switch (request.toolChoice) {
    case ToolChoiceMode::None:
        return TOOL_CHOICE_NONE;
    case ToolChoiceMode::Auto:
        return TOOL_CHOICE_AUTO;
    case ToolChoiceMode::Required:
        return TOOL_CHOICE_REQUIRED;
    case ToolChoiceMode::NamedFunction:
        return request.toolChoiceFunctionName.value();
    }
    return TOOL_CHOICE_AUTO;
}
const std::shared_ptr<OutputParser>& OpenAIApiHandler::getOutputParser() const { return outputParser; }

void OpenAIApiHandler::setPromptTokensUsage(size_t promptTokens) {
    usage.promptTokens = promptTokens;
}

void OpenAIApiHandler::setCompletionTokensUsage(size_t completionTokens) {
    usage.completionTokens = completionTokens;
}

void OpenAIApiHandler::setCachedPromptTokensUsage(size_t cachedPromptTokens) {
    usage.cachedPromptTokens = cachedPromptTokens;
}

void OpenAIApiHandler::incrementProcessedTokens(size_t numTokens) {
    usage.completionTokens += numTokens;
}

std::string OpenAIApiHandler::serializeUnaryResponse(const CompletionResponse& response) {
    return serializeUnaryResponse(response.choices, response.finishReasons, response.logprobs);
}

std::string OpenAIApiHandler::serializeUnaryResponse(const ConversationResponse& response) {
    return serializeUnaryResponse(response.choices, response.finishReasons, response.logprobs);
}

std::string OpenAIApiHandler::serializeUnaryResponse(
    const std::vector<std::vector<Delta>>& allDeltas,
    const std::vector<ov::genai::GenerationFinishReason>& finishReasons) {
    return serializeUnaryResponse(allDeltas, finishReasons, {});
}

ParsedOutput OpenAIApiHandler::parsedOutputFromDeltas(const std::vector<Delta>& deltas) {
    ParsedOutput output;
    std::vector<ToolCall> toolCalls;
    for (const Delta& d : deltas) {
        std::visit(overloaded{
                       [&](const ContentDelta& x) { output.content += x.text; },
                       [&](const ReasoningDelta& x) { output.reasoning += x.text; },
                       [&](const ToolCallDelta& x) {
                           const auto idx = static_cast<size_t>(x.index);
                           if (idx >= toolCalls.size())
                               toolCalls.resize(idx + 1);
                           ToolCall& tc = toolCalls[idx];
                           if (x.id)
                               tc.id = *x.id;
                           if (x.name)
                               tc.name = *x.name;
                           tc.arguments += x.arguments;
                       },
                       [&](const FinishDelta&) {},
                       [&](const AudioDelta&) {},
                   },
            d);
    }
    output.toolCalls = std::move(toolCalls);
    return output;
}

// --- Free functions ---

void updateUsage(CompletionUsageStatistics& usage, const std::vector<int64_t>& generatedIds, bool echoPrompt) {
    OVMS_PROFILE_FUNCTION();
    usage.completionTokens += generatedIds.size();
    if (echoPrompt)
        usage.completionTokens -= usage.promptTokens;
}

std::optional<std::string> mapFinishReason(ov::genai::GenerationFinishReason finishReason, bool hasToolCalls) {
    // GenerationFinishReason::TOOL_CALLS is not available in GenAI yet.
    // Use feature detection based on presence of tool calls as a workaround until GenAI exposes TOOL_CALLS.
    if (hasToolCalls && finishReason == ov::genai::GenerationFinishReason::STOP) {
        return "tool_calls";
    }
    switch (finishReason) {
    case ov::genai::GenerationFinishReason::STOP:
        return "stop";
    case ov::genai::GenerationFinishReason::LENGTH:
        return "length";
    default:
        return std::nullopt;
    }
}

std::string convertOpenAIResponseFormatToStructuralTagStringFormat(const rapidjson::Value& openAIFormat) {
    // Build the new object: {"type": "structural_tag", "format": <openAIFormat>}
    // If response_format has {"json_schema": {"schema": {...}}}, flatten it to {"json_schema": {...}}
    rapidjson::Document flatFormatDoc;
    flatFormatDoc.CopyFrom(openAIFormat, flatFormatDoc.GetAllocator());

    if (flatFormatDoc.HasMember("json_schema") && flatFormatDoc["json_schema"].IsObject()) {
        auto& jsonSchema = flatFormatDoc["json_schema"];
        if (jsonSchema.HasMember("schema") && jsonSchema["schema"].IsObject()) {
            // Move all members from "schema" to "json_schema"
            rapidjson::Value schemaObjCopy;
            schemaObjCopy.CopyFrom(jsonSchema["schema"], flatFormatDoc.GetAllocator());  // Make a copy as we will modify jsonSchema
            for (auto itr = schemaObjCopy.MemberBegin(); itr != schemaObjCopy.MemberEnd(); ++itr) {
                rapidjson::Value key;
                key.CopyFrom(itr->name, flatFormatDoc.GetAllocator());
                rapidjson::Value value;
                value.CopyFrom(itr->value, flatFormatDoc.GetAllocator());
                jsonSchema.AddMember(key, value, flatFormatDoc.GetAllocator());
            }
            // Remove the "schema" member
            jsonSchema.RemoveMember("schema");
        }
    }

    // Serialize the flattened response_format object
    rapidjson::StringBuffer formatBuffer;
    rapidjson::Writer<rapidjson::StringBuffer> formatWriter(formatBuffer);
    flatFormatDoc.Accept(formatWriter);

    // Build the new object: {"type": "structural_tag", "format": <flattened>}
    rapidjson::StringBuffer buffer;
    rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
    writer.StartObject();
    writer.Key("type");
    writer.String("structural_tag");
    writer.Key("format");
    writer.RawValue(formatBuffer.GetString(), formatBuffer.GetSize(), rapidjson::kObjectType);
    writer.EndObject();
    return buffer.GetString();
}

absl::Status OpenAIApiHandler::parseCommonPart(std::optional<uint32_t> maxTokensLimit, uint32_t bestOfLimit, std::optional<uint32_t> maxModelLength) {
    OVMS_PROFILE_FUNCTION();
    // stream: bool; optional
    if (!doc.IsObject())
        return absl::InvalidArgumentError("Received json is not an object");
    auto it = doc.FindMember("stream");
    if (it != doc.MemberEnd() && !it->value.IsNull()) {
        if (!it->value.IsBool())
            return absl::InvalidArgumentError("Stream is not bool");
        request.stream = it->value.GetBool();
    }

    it = doc.FindMember("stream_options");
    if (it != doc.MemberEnd() && !it->value.IsNull()) {
        if (!request.stream)
            return absl::InvalidArgumentError("stream_options provided, but stream not set to true");
        if (!it->value.IsObject())
            return absl::InvalidArgumentError("stream_options is not an object");
        auto streamOptionsObj = it->value.GetObject();

        size_t streamOptionsFound = 0;
        it = streamOptionsObj.FindMember("include_usage");
        if (it != streamOptionsObj.MemberEnd()) {
            if (!it->value.IsBool())
                return absl::InvalidArgumentError("stream_options.include_usage is not a boolean");
            request.streamOptions.includeUsage = it->value.GetBool();
            streamOptionsFound++;
        }

        if (streamOptionsObj.MemberCount() > streamOptionsFound) {
            return absl::InvalidArgumentError("Found unexpected stream options. Properties accepted in stream_options: include_usage");
        }
    }

    const auto serviceTierIt = doc.FindMember("service_tier");
    if (serviceTierIt != doc.MemberEnd() && !serviceTierIt->value.IsNull()) {
        if (endpoint != Endpoint::CHAT_COMPLETIONS && endpoint != Endpoint::RESPONSES)
            return absl::InvalidArgumentError("service_tier is supported only for chat/completions and responses");
        if (!serviceTierIt->value.IsString())
            return absl::InvalidArgumentError("service_tier is not a string");
        const std::string serviceTier = serviceTierIt->value.GetString();
        if (serviceTier == "normal" || serviceTier == "default" || serviceTier == "auto") {
            request.serviceTier = OpenAIServiceTier::NORMAL;
        } else if (serviceTier == "fast" || serviceTier == "priority") {
            request.serviceTier = OpenAIServiceTier::FAST;
        } else {
            return absl::InvalidArgumentError("service_tier must be one of: normal, fast");
        }
    }

    const auto promptCacheOptionsIt = doc.FindMember("prompt_cache_options");
    if (promptCacheOptionsIt != doc.MemberEnd() && !promptCacheOptionsIt->value.IsNull()) {
        if (endpoint != Endpoint::CHAT_COMPLETIONS && endpoint != Endpoint::RESPONSES) {
            return absl::InvalidArgumentError("prompt_cache_options is supported only for chat/completions and responses");
        }
        if (!promptCacheOptionsIt->value.IsObject()) {
            return absl::InvalidArgumentError("prompt_cache_options is not an object");
        }

        PromptCacheOptions options;
        const auto modeIt = promptCacheOptionsIt->value.FindMember("mode");

        const auto ttlIt = promptCacheOptionsIt->value.FindMember("ttl");
        if (ttlIt != promptCacheOptionsIt->value.MemberEnd() && !ttlIt->value.IsNull()) {
            if (ttlIt->value.IsUint64() && ttlIt->value.GetUint64() == 0) {
                options.ttl = std::chrono::milliseconds(0);
            } else if (!ttlIt->value.IsString()) {
                return absl::InvalidArgumentError("prompt_cache_options.ttl must be zero or a duration string");
            } else {
                options.ttl = parsePromptCacheTtl(ttlIt->value.GetString());
                if (!options.ttl.has_value()) {
                    return absl::InvalidArgumentError("prompt_cache_options.ttl must be a non-negative duration such as 0, 0ms, 30m, 1h, 45s, or 500ms");
                }
            }
        }

        const auto sessionIt = promptCacheOptionsIt->value.FindMember("session");
        if (sessionIt != promptCacheOptionsIt->value.MemberEnd() && !sessionIt->value.IsNull()) {
            if (!sessionIt->value.IsString()) {
                return absl::InvalidArgumentError("prompt_cache_options.session must be a string");
            }
            options.session.assign(sessionIt->value.GetString(), sessionIt->value.GetStringLength());
        }

        const auto priorityIt = promptCacheOptionsIt->value.FindMember("priority");
        if (priorityIt != promptCacheOptionsIt->value.MemberEnd() && !priorityIt->value.IsNull()) {
            if (!priorityIt->value.IsInt64()) {
                return absl::InvalidArgumentError("prompt_cache_options.priority must be a signed 64-bit integer");
            }
            options.priority = priorityIt->value.GetInt64();
        }

        if (promptCacheOptionsIt->value.MemberCount() != static_cast<rapidjson::SizeType>(
                                                             (modeIt != promptCacheOptionsIt->value.MemberEnd() ? 1 : 0) +
                                                             (ttlIt != promptCacheOptionsIt->value.MemberEnd() ? 1 : 0) +
                                                             (sessionIt != promptCacheOptionsIt->value.MemberEnd() ? 1 : 0) +
                                                             (priorityIt != promptCacheOptionsIt->value.MemberEnd() ? 1 : 0))) {
            return absl::InvalidArgumentError("prompt_cache_options supports only: mode, ttl, session, priority");
        }
        request.promptCacheOptions = options;
    }

    const auto executionPlanIt = doc.FindMember("execution_plan");
    if (executionPlanIt != doc.MemberEnd() && !executionPlanIt->value.IsNull()) {
        if (endpoint != Endpoint::CHAT_COMPLETIONS) {
            return absl::InvalidArgumentError("execution_plan is supported only for chat/completions");
        }
        if (!executionPlanIt->value.IsObject()) {
            return absl::InvalidArgumentError("execution_plan must be an object");
        }
        const auto& plan = executionPlanIt->value;
        const auto planIdIt = plan.FindMember("plan_id");
        if (planIdIt == plan.MemberEnd() || !planIdIt->value.IsString() || planIdIt->value.GetStringLength() == 0) {
            return absl::InvalidArgumentError("execution_plan.plan_id must be a non-empty string");
        }
        ExecutionPlan executionPlan;
        executionPlan.planId.assign(planIdIt->value.GetString(), planIdIt->value.GetStringLength());
        const auto hintsIt = plan.FindMember("placement_hints");
        if (hintsIt == plan.MemberEnd() || !hintsIt->value.IsArray() || hintsIt->value.Size() != 1 || !hintsIt->value[0].IsObject()) {
            return absl::InvalidArgumentError("execution_plan.placement_hints must contain exactly one object");
        }
        const auto& hint = hintsIt->value[0];
        const auto actionIt = hint.FindMember("action");
        if (actionIt == hint.MemberEnd() || !actionIt->value.IsString()) {
            return absl::InvalidArgumentError("execution_plan placement hint action must be pin, retain, or evict");
        }
        const std::string_view action(actionIt->value.GetString(), actionIt->value.GetStringLength());
        if (action == "pin") {
            executionPlan.action = ExecutionPlanAction::PIN;
        } else if (action == "retain") {
            executionPlan.action = ExecutionPlanAction::RETAIN;
        } else if (action == "evict") {
            executionPlan.action = ExecutionPlanAction::EVICT;
        } else {
            return absl::InvalidArgumentError("execution_plan placement hint action must be pin, retain, or evict");
        }
        const auto priorityIt = hint.FindMember("priority");
        if (priorityIt == hint.MemberEnd() || !priorityIt->value.IsInt64()) {
            return absl::InvalidArgumentError("execution_plan placement hint priority must be a signed 64-bit integer");
        }
        const int64_t priority = priorityIt->value.GetInt64();
        if (executionPlan.action != ExecutionPlanAction::EVICT &&
            (priority > std::numeric_limits<int64_t>::max() / 10 || priority < std::numeric_limits<int64_t>::min() / 10)) {
            return absl::InvalidArgumentError("execution_plan placement hint priority is out of range");
        }
        const auto ttlIt = hint.FindMember("ttl_ms");
        if ((executionPlan.action != ExecutionPlanAction::EVICT && ttlIt == hint.MemberEnd()) ||
            (ttlIt != hint.MemberEnd() && (!ttlIt->value.IsInt64() || ttlIt->value.GetInt64() < 0))) {
            return absl::InvalidArgumentError("execution_plan placement hint ttl_ms must be a non-negative integer and is required for pin and retain");
        }
        PromptCacheOptions options;
        options.session = executionPlan.planId;
        options.priority = executionPlan.action == ExecutionPlanAction::EVICT ? -1 : priority * 10;
        if (executionPlan.action != ExecutionPlanAction::EVICT) {
            options.ttl = std::chrono::milliseconds(ttlIt->value.GetInt64());
        }
        if (request.promptCacheOptions.has_value()) {
            const auto& existing = *request.promptCacheOptions;
            const auto& explicitOptions = promptCacheOptionsIt->value;
            const auto explicitPriority = explicitOptions.FindMember("priority");
            if ((!existing.session.empty() && existing.session != options.session) ||
                (existing.ttl.has_value() && existing.ttl != options.ttl) ||
                (explicitPriority != explicitOptions.MemberEnd() && !explicitPriority->value.IsNull() && existing.priority != options.priority)) {
                return absl::InvalidArgumentError("execution_plan conflicts with prompt_cache_options");
            }
        }
        request.promptCacheOptions = std::move(options);
        request.executionPlan = std::move(executionPlan);
    }

    // model: string; required
    it = doc.FindMember("model");
    if (it != doc.MemberEnd()) {
        if (!it->value.IsString())
            return absl::InvalidArgumentError("model is not a string");
        request.model = it->value.GetString();
    } else {
        return absl::InvalidArgumentError("model missing in request");
    }

    // ignore_eos: bool; optional - defaults to false
    // Extension, unsupported by OpenAI API, however supported by vLLM and CB lib
    it = doc.FindMember("ignore_eos");
    if (it != doc.MemberEnd() && !it->value.IsNull()) {
        if (!it->value.IsBool())
            return absl::InvalidArgumentError("ignore_eos accepts values true or false");
        request.ignoreEOS = it->value.GetBool();
    }

    // max_tokens: uint; optional
    // Common part checked here, specific parts are checked in parseCompletionsPart and parseChatCompletionsPart
    // TODO: Deprecated - this will need to be removed in the future
    // Not applicable for RESPONSES endpoint which uses max_output_tokens instead
    if (endpoint != Endpoint::RESPONSES) {
        it = doc.FindMember("max_tokens");
        if (it != doc.MemberEnd() && !it->value.IsNull()) {
            if (!it->value.IsUint()) {
                if (it->value.IsUint64())
                    return absl::InvalidArgumentError("max_tokens value can't be greater than 4294967295");
                return absl::InvalidArgumentError("max_tokens is not an unsigned integer");
            }
            if (maxTokensLimit.has_value() && it->value.GetUint() > maxTokensLimit.value())
                return absl::InvalidArgumentError(absl::StrCat("max_tokens exceeds limit provided in graph config: ", maxTokensLimit.value()));
            request.maxTokens = it->value.GetUint();
        } else {
            if (maxTokensLimit.has_value()) {
                request.maxTokens = maxTokensLimit.value();
            }
        }
    } else {
        if (maxTokensLimit.has_value()) {
            request.maxTokens = maxTokensLimit.value();
        }
    }

    // frequency_penalty: float; optional - defaults to 0
    it = doc.FindMember("frequency_penalty");
    if (it != doc.MemberEnd() && !it->value.IsNull()) {
        if (!it->value.IsDouble() && !it->value.IsInt())
            return absl::InvalidArgumentError("frequency_penalty is not a valid number");
        request.frequencyPenalty = it->value.GetDouble();
        if (request.frequencyPenalty < -2.0f || request.frequencyPenalty > 2.0f)
            return absl::InvalidArgumentError("frequency_penalty out of range(-2.0, 2.0)");
    }

    // presence_penalty: float; optional - defaults to 0
    it = doc.FindMember("presence_penalty");
    if (it != doc.MemberEnd() && !it->value.IsNull()) {
        if (!it->value.IsDouble() && !it->value.IsInt())
            return absl::InvalidArgumentError("presence_penalty is not a valid number");
        request.presencePenalty = it->value.GetDouble();
        if (request.presencePenalty < -2.0f || request.presencePenalty > 2.0f)
            return absl::InvalidArgumentError("presence_penalty out of range(-2.0, 2.0)");
    }

    // repetition_penalty: float; optional - defaults to 1.0
    // Extension, unsupported by OpenAI API, however supported by vLLM and CB lib
    it = doc.FindMember("repetition_penalty");
    if (it != doc.MemberEnd() && !it->value.IsNull()) {
        if (!it->value.IsDouble() && !it->value.IsInt())
            return absl::InvalidArgumentError("repetition_penalty is not a valid number");
        request.repetitionPenalty = it->value.GetDouble();
    }

    // length_penalty: float; optional - defaults to 1.0
    // Extension, unsupported by OpenAI API however supported by vLLM and CB lib
    it = doc.FindMember("length_penalty");
    if (it != doc.MemberEnd() && !it->value.IsNull()) {
        if (!it->value.IsDouble() && !it->value.IsInt())
            return absl::InvalidArgumentError("length_penalty is not a valid number");
        request.lengthPenalty = it->value.GetDouble();
    }

    // temperature: float; optional - defaults to 1.0
    it = doc.FindMember("temperature");
    if (it != doc.MemberEnd() && !it->value.IsNull()) {
        if (!it->value.IsDouble() && !it->value.IsInt())
            return absl::InvalidArgumentError("temperature is not a valid number");
        request.temperature = it->value.GetDouble();
        if (request.temperature < 0.0f || request.temperature > 2.0f)
            return absl::InvalidArgumentError("temperature out of range(0.0, 2.0)");
    }

    // top_p: float; optional - defaults to 1
    it = doc.FindMember("top_p");
    if (it != doc.MemberEnd() && !it->value.IsNull()) {
        if (!it->value.IsDouble() && !it->value.IsInt())
            return absl::InvalidArgumentError("top_p is not a valid number");
        request.topP = it->value.GetDouble();
        if (request.topP < 0.0f || request.topP > 1.0f)
            return absl::InvalidArgumentError("top_p out of range(0.0, 1.0)");
    }

    // min_p: float; optional - defaults to 0 (disabled)
    // Extension, unsupported by OpenAI API, however supported by vLLM and GenAI
    it = doc.FindMember("min_p");
    if (it != doc.MemberEnd() && !it->value.IsNull()) {
        if (!it->value.IsDouble() && !it->value.IsInt())
            return absl::InvalidArgumentError("min_p is not a valid number");
        const float minPValue = static_cast<float>(it->value.GetDouble());
        if (minPValue < 0.0f || minPValue >= 1.0f)
            return absl::InvalidArgumentError("min_p out of range [0.0, 1.0)");
        request.minP = minPValue;
    }

    // top_k: int; optional - when multinomial sampling is active, defaults to 40 if not set. Pass -1 to consider all tokens.
    // Extension, unsupported by OpenAI API, however supported by vLLM and GenAI
    it = doc.FindMember("top_k");
    if (it != doc.MemberEnd() && !it->value.IsNull()) {
        if (!it->value.IsInt())
            return absl::InvalidArgumentError("top_k is not an integer");
        const int topKValue = it->value.GetInt();
        if (topKValue < -1 || topKValue == 0)
            return absl::InvalidArgumentError("top_k must be -1 (all tokens) or a positive integer");
        request.topK = topKValue;
    }

    // seed: uint32; optional - omit to use a random seed
    it = doc.FindMember("seed");
    if (it != doc.MemberEnd() && !it->value.IsNull()) {
        if (!it->value.IsInt() && !it->value.IsUint() && !it->value.IsInt64() && !it->value.IsUint64())
            return absl::InvalidArgumentError("seed is not an integer");
        if (it->value.IsUint64()) {
            const uint64_t raw = it->value.GetUint64();
            if (raw > std::numeric_limits<uint32_t>::max())
                return absl::InvalidArgumentError("seed out of range [0, 4294967295]");
            request.seed = static_cast<uint32_t>(raw);
        } else if (it->value.IsUint()) {
            request.seed = it->value.GetUint();
        } else {
            const int64_t raw = it->value.GetInt64();
            if (raw < 0 || raw > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()))
                return absl::InvalidArgumentError("seed out of range [0, 4294967295]");
            request.seed = static_cast<uint32_t>(raw);
        }
    }

    // stop: string or array; optional - defaults to null (not set)
    it = doc.FindMember("stop");
    if (it != doc.MemberEnd() && !it->value.IsNull()) {
        if (it->value.IsString()) {
            request.stop = std::set<std::string>{it->value.GetString()};
        } else if (it->value.IsArray()) {
            auto stopArray = it->value.GetArray();
            if (stopArray.Size() > DEFAULT_MAX_STOP_WORDS) {
                std::stringstream ss;
                ss << "stop array must have no more than " << DEFAULT_MAX_STOP_WORDS << " strings";
                return absl::InvalidArgumentError(ss.str());
            }
            if (!stopArray.Empty()) {
                request.stop = std::set<std::string>{};
                for (size_t i = 0; i < stopArray.Size(); i++) {
                    const auto& element = stopArray[i];
                    if (!element.IsString())
                        return absl::InvalidArgumentError("stop array contains non string element");
                    request.stop->insert(element.GetString());
                }
            }
        } else {
            return absl::InvalidArgumentError("stop is not a string or array of strings");
        }
    }

    // include_stop_str_in_output: bool; optional - defaults to false
    // Extension, unsupported by OpenAI API, however supported by vLLM and CB lib

    // If stream is true, then include stop string in output by default
    if (request.stream) {
        request.includeStopStrInOutput = true;
    }

    it = doc.FindMember("include_stop_str_in_output");
    if (it != doc.MemberEnd() && !it->value.IsNull()) {
        if (!it->value.IsBool())
            return absl::InvalidArgumentError("include_stop_str_in_output accepts values true or false");
        if (!it->value.GetBool() && request.stream)
            return absl::InvalidArgumentError("include_stop_str_in_output cannot be set to false if streaming is used");
        request.includeStopStrInOutput = it->value.GetBool();
    }

    // best_of: int; optional - defaults to 1
    // Extension, unsupported by OpenAI API, however supported by vLLM, supported in CB lib by mapping to group_size param
    // Not supported for RESPONSES streaming - output_index is hardcoded to 0
    it = doc.FindMember("best_of");
    if (it != doc.MemberEnd() && !it->value.IsNull()) {
        if (!it->value.IsUint())
            return absl::InvalidArgumentError("best_of is not an unsigned integer");
        if (it->value.GetUint() == 0)
            return absl::InvalidArgumentError("best_of value should be greater than 0");
        if (it->value.GetUint() > bestOfLimit)
            return absl::InvalidArgumentError(absl::StrCat("best_of exceeds limit provided in graph config: ", bestOfLimit));
        if (request.stream)
            return absl::InvalidArgumentError("best_of cannot be used in streaming mode");
        request.bestOf = it->value.GetUint();
    }

    // n: int; optional - defaults to 1
    // Supported by OpenAI API and vLLM, supported in CB lib by mapping to num_return_sequences param
    // Not supported for RESPONSES streaming - output_index is hardcoded to 0
    it = doc.FindMember("n");
    if (it != doc.MemberEnd() && !it->value.IsNull()) {
        if (!it->value.IsUint())
            return absl::InvalidArgumentError("n is not an unsigned integer");
        if (it->value.GetUint() == 0)
            return absl::InvalidArgumentError("n value should be greater than 0");
        if (endpoint == Endpoint::RESPONSES && request.stream && it->value.GetUint() > 1)
            return absl::InvalidArgumentError("n greater than 1 is not supported for Responses API streaming");
        size_t bestOf = request.bestOf.has_value() ? request.bestOf.value() : 1;  // 1 is default best_of value
        if (bestOf < it->value.GetUint()) {
            return absl::InvalidArgumentError("n value cannot be greater than best_of");
        }
        request.numReturnSequences = it->value.GetUint();
    }

    // Assisted decoding specific parameters

    auto numAssistantTokensIt = doc.FindMember("num_assistant_tokens");
    auto assistantConfidenceThresholdIt = doc.FindMember("assistant_confidence_threshold");
    auto maxNgramSizeIt = doc.FindMember("max_ngram_size");
    auto branchingFactorIt = doc.FindMember("branching_factor");
    auto treeDepthIt = doc.FindMember("tree_depth");

    bool numAssistantTokensItHasValue = (numAssistantTokensIt != doc.MemberEnd() && !numAssistantTokensIt->value.IsNull());
    bool assistantConfidenceThresholdItHasValue = (assistantConfidenceThresholdIt != doc.MemberEnd() && !assistantConfidenceThresholdIt->value.IsNull());
    bool maxNgramSizeItHasValue = (maxNgramSizeIt != doc.MemberEnd() && !maxNgramSizeIt->value.IsNull());
    bool branchingFactorItHasValue = (branchingFactorIt != doc.MemberEnd() && !branchingFactorIt->value.IsNull());
    bool treeDepthItHasValue = (treeDepthIt != doc.MemberEnd() && !treeDepthIt->value.IsNull());

    if (numAssistantTokensItHasValue) {
        if (!numAssistantTokensIt->value.IsUint())
            return absl::InvalidArgumentError("num_assistant_tokens is not an unsigned integer");
        request.numAssistantTokens = numAssistantTokensIt->value.GetUint();
    }
    if (assistantConfidenceThresholdItHasValue) {
        if (!assistantConfidenceThresholdIt->value.IsNumber())
            return absl::InvalidArgumentError("assistant_confidence_threshold is not a number");
        request.assistantConfidenceThreshold = assistantConfidenceThresholdIt->value.GetDouble();
    }
    if (maxNgramSizeItHasValue) {
        if (!maxNgramSizeIt->value.IsUint())
            return absl::InvalidArgumentError("max_ngram_size is not an unsigned integer");
        request.maxNgramSize = maxNgramSizeIt->value.GetUint();
    }
    if (branchingFactorItHasValue) {
        if (!branchingFactorIt->value.IsUint())
            return absl::InvalidArgumentError("branching_factor is not an unsigned integer");
        request.branchingFactor = branchingFactorIt->value.GetUint();
    }
    if (treeDepthItHasValue) {
        if (!treeDepthIt->value.IsUint())
            return absl::InvalidArgumentError("tree_depth is not an unsigned integer");
        request.treeDepth = treeDepthIt->value.GetUint();
    }

    it = doc.FindMember("skip_special_tokens");
    if (it != doc.MemberEnd() && !it->value.IsNull()) {
        if (!it->value.IsBool())
            return absl::InvalidArgumentError("skip_special_tokens is not a bool");
        request.skipSpecialTokens = it->value.GetBool();
    }

    request.maxModelLength = maxModelLength;

    // modalities: array of strings; optional — controls output modalities
    it = doc.FindMember("modalities");
    if (it != doc.MemberEnd() && !it->value.IsNull()) {
        if (!it->value.IsArray())
            return absl::InvalidArgumentError("modalities is not an array");
        bool hasText = false;
        bool hasAudio = false;
        for (const auto& mod : it->value.GetArray()) {
            if (!mod.IsString())
                return absl::InvalidArgumentError("modalities array must contain strings");
            const std::string modality = mod.GetString();
            if (modality == "audio") {
                hasAudio = true;
            } else if (modality == "text") {
                hasText = true;
            }
        }
        request.audioOutputRequested = hasAudio;
        // When "modalities" field is explicitly provided and "text" is absent, suppress text in response
        if (!hasText && hasAudio) {
            request.textOutputRequested = false;
        }
    }

    // audio: object; optional — required when modalities includes "audio"
    it = doc.FindMember("audio");
    if (it != doc.MemberEnd() && !it->value.IsNull()) {
        if (!it->value.IsObject())
            return absl::InvalidArgumentError("audio is not an object");
        auto audioObj = it->value.GetObject();
        auto voiceIt = audioObj.FindMember("voice");
        if (voiceIt != audioObj.MemberEnd() && voiceIt->value.IsString()) {
            request.audioVoice = voiceIt->value.GetString();
        }
        auto formatIt = audioObj.FindMember("format");
        if (formatIt != audioObj.MemberEnd() && formatIt->value.IsString()) {
            std::string fmt = formatIt->value.GetString();
            if (fmt == "wav") {
                request.audioFormat = OpenAIRequest::AudioFormat::WAV;
            } else if (fmt == "pcm16") {
                request.audioFormat = OpenAIRequest::AudioFormat::PCM16;
            } else {
                return absl::InvalidArgumentError("audio.format must be \"wav\" or \"pcm16\"");
            }
        }
    }

    // chunk_frames: integer; optional — number of codec frames per streaming audio chunk
    // This is not OpenAI standard, but we allow it since it is configurable in OpenVINO GenAI
    it = doc.FindMember("chunk_frames");
    if (it != doc.MemberEnd() && !it->value.IsNull()) {
        if (!it->value.IsUint())
            return absl::InvalidArgumentError("chunk_frames must be a positive integer");
        request.audioChunkFrames = it->value.GetUint();
        if (request.audioChunkFrames < 1) {
            return absl::InvalidArgumentError("chunk_frames must be >= 1");
        }
    }

    // TODO: logit_bias
    // TODO: top_logprobs
    // TODO: response_format
    // TODO: tools
    // TODO: tool_choice
    // TODO: user
    // TODO: function_call (deprecated)
    // TODO: functions (deprecated)
    return absl::OkStatus();
}

}  // namespace ovms
