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

#include "openai_responses.hpp"

#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <set>
#include <string>
#include <string_view>
#include <string.h>
#include <utility>
#include <vector>

#include <openvino/genai/llm_pipeline.hpp>
#include <openvino/genai/visual_language/pipeline.hpp>

#include "../../logging.hpp"
#include "../../profiler.hpp"
#include "src/port/rapidjson_stringbuffer.hpp"
#include "src/port/rapidjson_writer.hpp"
#pragma warning(push)
#pragma warning(disable : 6001 4324 6385 6386)
#include "absl/strings/str_cat.h"
#pragma warning(pop)

using namespace rapidjson;

namespace ovms {

static constexpr const char* OUTPUT_ITEM_ID = "msg-0";
static constexpr const char* REASONING_ITEM_ID = "rs-0";

rapidjson::Document buildResponsesTextFormat(const rapidjson::Document& doc) {
    rapidjson::Document formatDoc;
    formatDoc.SetObject();
    auto& alloc = formatDoc.GetAllocator();

    auto textIt = doc.FindMember("text");
    if (textIt != doc.MemberEnd() && textIt->value.IsObject()) {
        auto formatIt = textIt->value.GetObject().FindMember("format");
        if (formatIt != textIt->value.GetObject().MemberEnd() && formatIt->value.IsObject()) {
            formatDoc.CopyFrom(formatIt->value, alloc);
            return formatDoc;
        }
    }

    auto responseFormatIt = doc.FindMember("response_format");
    if (responseFormatIt != doc.MemberEnd() && responseFormatIt->value.IsObject()) {
        const auto& responseFormat = responseFormatIt->value.GetObject();
        auto typeIt = responseFormat.FindMember("type");
        if (typeIt != responseFormat.MemberEnd() && typeIt->value.IsString()) {
            const std::string responseFormatType = typeIt->value.GetString();
            if (responseFormatType == "json_schema") {
                formatDoc.AddMember("type", rapidjson::Value("json_schema", alloc), alloc);
                auto jsonSchemaIt = responseFormat.FindMember("json_schema");
                if (jsonSchemaIt != responseFormat.MemberEnd() && jsonSchemaIt->value.IsObject()) {
                    for (auto it = jsonSchemaIt->value.MemberBegin(); it != jsonSchemaIt->value.MemberEnd(); ++it) {
                        rapidjson::Value key(it->name, alloc);
                        rapidjson::Value value(it->value, alloc);
                        formatDoc.AddMember(key, value, alloc);
                    }
                    return formatDoc;
                }
            }
        }
        formatDoc.CopyFrom(responseFormatIt->value, alloc);
        return formatDoc;
    }

    formatDoc.AddMember("type", rapidjson::Value("text", alloc), alloc);
    return formatDoc;
}

absl::Status injectResponseFormatFromResponsesTextFormat(rapidjson::Document& doc) {
    auto responseFormatIt = doc.FindMember("response_format");
    const bool responseFormatProvided =
        responseFormatIt != doc.MemberEnd() && !responseFormatIt->value.IsNull();

    auto textIt = doc.FindMember("text");
    if (textIt == doc.MemberEnd() || textIt->value.IsNull()) {
        return absl::OkStatus();
    }
    if (!textIt->value.IsObject()) {
        return absl::InvalidArgumentError("text is not an object");
    }
    const auto textObj = textIt->value.GetObject();
    auto formatIt = textObj.FindMember("format");
    if (formatIt == textObj.MemberEnd() || formatIt->value.IsNull()) {
        return absl::OkStatus();
    }
    if (!formatIt->value.IsObject()) {
        return absl::InvalidArgumentError("text.format is not an object");
    }
    if (responseFormatProvided) {
        return absl::InvalidArgumentError("Provide only one of response_format or text.format");
    }

    const auto formatObj = formatIt->value.GetObject();
    auto typeIt = formatObj.FindMember("type");
    if (typeIt == formatObj.MemberEnd() || !typeIt->value.IsString()) {
        return absl::InvalidArgumentError("text.format.type is not a valid string");
    }

    const std::string formatType = typeIt->value.GetString();
    if (formatType == "text") {
        return absl::OkStatus();
    }

    rapidjson::Value normalizedFormat(rapidjson::kObjectType);
    auto& allocator = doc.GetAllocator();

    if (formatType == "json_schema" && !formatObj.HasMember("json_schema")) {
        normalizedFormat.AddMember("type", rapidjson::Value("json_schema", allocator), allocator);
        rapidjson::Value jsonSchema(rapidjson::kObjectType);
        for (auto it = formatObj.MemberBegin(); it != formatObj.MemberEnd(); ++it) {
            if (!it->name.IsString() || std::string(it->name.GetString()) == "type") {
                continue;
            }
            rapidjson::Value key(it->name, allocator);
            rapidjson::Value value(it->value, allocator);
            jsonSchema.AddMember(key, value, allocator);
        }
        normalizedFormat.AddMember("json_schema", jsonSchema, allocator);
    } else {
        normalizedFormat.CopyFrom(formatIt->value, allocator);
    }

    if (responseFormatIt != doc.MemberEnd()) {
        responseFormatIt->value.CopyFrom(normalizedFormat, allocator);
    } else {
        rapidjson::Value key("response_format", allocator);
        doc.AddMember(key, normalizedFormat, allocator);
    }
    return absl::OkStatus();
}

static std::string joinServerSideEvents(const std::vector<std::string>& events) {
    if (events.empty()) {
        return "";
    }
    std::stringstream ss;
    ss << events.front();
    for (size_t i = 1; i < events.size(); ++i) {
        ss << "\n\ndata: " << events[i];
    }
    return ss.str();
}

// Convert the Responses API tools array (flat function format) into the chat/completions
// nested format ({type:"function", function:{name, description, parameters, ...}}) in place
// on the request document. The chat template (e.g. gpt-oss) and the chat/completions tools
// schema both expect the nested shape; doing this once up front lets every downstream
// consumer (chat history path, parseToolsToJsonContainer)
// share the same representation. Tools already in nested form, or non-function tools, are
// left untouched.
static void convertResponsesToolsInPlace(rapidjson::Value& toolsArray, rapidjson::Document::AllocatorType& alloc) {
    if (!toolsArray.IsArray()) {
        return;
    }
    for (auto& tool : toolsArray.GetArray()) {
        if (!tool.IsObject()) {
            continue;
        }
        if (tool.FindMember("function") != tool.MemberEnd()) {
            continue;  // Already in nested chat/completions format.
        }
        auto typeIt = tool.FindMember("type");
        const std::string toolType = (typeIt != tool.MemberEnd() && typeIt->value.IsString())
                                         ? typeIt->value.GetString()
                                         : "";
        if (toolType != "function") {
            continue;  // Preserve non-function tools as-is.
        }
        rapidjson::Value funcObj(rapidjson::kObjectType);
        for (auto memberIt = tool.MemberBegin(); memberIt != tool.MemberEnd();) {
            if (!memberIt->name.IsString()) {
                ++memberIt;
                continue;
            }
            const std::string fieldName = memberIt->name.GetString();
            if (fieldName == "type") {
                ++memberIt;
                continue;
            }
            if (fieldName == "response") {
                memberIt = tool.EraseMember(memberIt);
                continue;
            }
            rapidjson::Value keyCopy(memberIt->name, alloc);
            rapidjson::Value valCopy(memberIt->value, alloc);
            funcObj.AddMember(keyCopy, valCopy, alloc);
            memberIt = tool.EraseMember(memberIt);
        }
        tool.AddMember("function", funcObj, alloc);
    }
}

// Pull the reasoning text out of a Responses API "reasoning" item.
// Prefers the newer content[].text shape over the legacy summary[].text shape.
static std::string extractReasoningText(const rapidjson::Value::ConstObject& itemObj) {
    auto contentIt = itemObj.FindMember("content");
    if (contentIt != itemObj.MemberEnd() && contentIt->value.IsArray()) {
        for (const auto& ci : contentIt->value.GetArray()) {
            if (!ci.IsObject())
                continue;
            auto textIt = ci.GetObject().FindMember("text");
            if (textIt != ci.GetObject().MemberEnd() && textIt->value.IsString()) {
                return textIt->value.GetString();
            }
        }
    }
    auto summaryIt = itemObj.FindMember("summary");
    if (summaryIt != itemObj.MemberEnd() && summaryIt->value.IsArray()) {
        for (const auto& si : summaryIt->value.GetArray()) {
            if (!si.IsObject())
                continue;
            auto textIt = si.GetObject().FindMember("text");
            if (textIt != si.GetObject().MemberEnd() && textIt->value.IsString()) {
                return textIt->value.GetString();
            }
        }
    }
    return "";
}

// Read the three string fields (id, name, arguments) out of a function_call item.
//
// The Responses API function_call item carries both "id" (the *item* id, e.g.
// "fc_...") and "call_id" (the *call* identifier, e.g. "call_...", referenced
// by function_call_output.call_id and by tool messages' tool_call_id). We
// prefer "call_id" so the chat/completions-shaped assistant.tool_calls[].id
// matches the subsequent tool message's tool_call_id, and fall back to "id"
// only when "call_id" is absent.
struct FunctionCallFields {
    std::string id;
    std::string name;
    std::string arguments;
};
static FunctionCallFields readFunctionCallFields(const rapidjson::Value& item) {
    FunctionCallFields out;
    auto fcObj = item.GetObject();
    auto callIdIt = fcObj.FindMember("call_id");
    if (callIdIt != fcObj.MemberEnd() && callIdIt->value.IsString()) {
        out.id = callIdIt->value.GetString();
    } else {
        auto idIt = fcObj.FindMember("id");
        if (idIt != fcObj.MemberEnd() && idIt->value.IsString())
            out.id = idIt->value.GetString();
    }
    auto nameIt = fcObj.FindMember("name");
    if (nameIt != fcObj.MemberEnd() && nameIt->value.IsString())
        out.name = nameIt->value.GetString();
    auto argsIt = fcObj.FindMember("arguments");
    if (argsIt != fcObj.MemberEnd() && argsIt->value.IsString())
        out.arguments = argsIt->value.GetString();
    return out;
}

// Reject function_call items that would translate to a syntactically valid but
// semantically broken assistant.tool_calls entry (missing identifier, name, or
// arguments). The call_id/id mismatch is also what breaks tool_call_id linkage
// with subsequent tool messages, so surfacing it here as 400 is better than
// passing through and producing a malformed prompt.
static absl::Status validateFunctionCallItem(const rapidjson::Value& item) {
    const FunctionCallFields fields = readFunctionCallFields(item);
    if (fields.id.empty())
        return absl::InvalidArgumentError("function_call item is missing required call_id (or id) field");
    if (fields.name.empty())
        return absl::InvalidArgumentError("function_call item is missing required name field");
    auto argsIt = item.GetObject().FindMember("arguments");
    if (argsIt == item.GetObject().MemberEnd() || !argsIt->value.IsString())
        return absl::InvalidArgumentError("function_call item is missing required arguments field");
    return absl::OkStatus();
}

// Build a chat/completions tool_calls[] array into outArr using the given
// allocator. Shared by ChatHistorySink so the two paths
// cannot drift on id/call_id handling or field layout.
static void buildToolCallsArray(const std::vector<const rapidjson::Value*>& toolCalls,
    rapidjson::Value& outArr, rapidjson::Document::AllocatorType& alloc) {
    for (const auto* fc : toolCalls) {
        const FunctionCallFields fields = readFunctionCallFields(*fc);
        rapidjson::Value funcObj(rapidjson::kObjectType);
        funcObj.AddMember("name", rapidjson::Value(fields.name.c_str(), alloc), alloc);
        funcObj.AddMember("arguments", rapidjson::Value(fields.arguments.c_str(), alloc), alloc);
        rapidjson::Value tcObj(rapidjson::kObjectType);
        tcObj.AddMember("id", rapidjson::Value(fields.id.c_str(), alloc), alloc);
        tcObj.AddMember("type", rapidjson::Value("function", alloc), alloc);
        tcObj.AddMember("function", funcObj, alloc);
        outArr.PushBack(tcObj, alloc);
    }
}

// Classification of a Responses API input item used to dispatch to per-type
// handlers in the builders below.
enum class ResponsesInputItemKind {
    REASONING,
    FUNCTION_CALL,
    FUNCTION_CALL_OUTPUT,
    ROLE_ITEM,
    MISSING_ROLE,
};

static absl::StatusOr<ResponsesInputItemKind> classifyInputItem(const rapidjson::Value& item) {
    if (!item.IsObject()) {
        return absl::InvalidArgumentError("input array items must be objects");
    }
    auto itemObj = item.GetObject();
    auto itemTypeIt = itemObj.FindMember("type");
    const std::string itemType = (itemTypeIt != itemObj.MemberEnd() && itemTypeIt->value.IsString())
                                     ? itemTypeIt->value.GetString()
                                     : "";
    if (itemType == "reasoning")
        return ResponsesInputItemKind::REASONING;
    if (itemType == "function_call")
        return ResponsesInputItemKind::FUNCTION_CALL;
    if (itemType == "function_call_output")
        return ResponsesInputItemKind::FUNCTION_CALL_OUTPUT;
    auto roleIt = itemObj.FindMember("role");
    if (roleIt == itemObj.MemberEnd() || !roleIt->value.IsString())
        return ResponsesInputItemKind::MISSING_ROLE;
    return ResponsesInputItemKind::ROLE_ITEM;
}

// Builds chat/completions-shaped messages from a Responses API input array.
//
// Reasoning items are buffered and attached as `reasoning_content` on the next
// assistant message (matching the gpt-oss template's expected field).
//
// Pending function_call items are merged into the next assistant message as a
// chat/completions-shaped tool_calls[] array. Without this, the assistant turn
// would have no tool_calls field, the chat template would treat it as a final
// answer, and a subsequent tool message would fail (e.g. gpt-oss raises
// "Message has tool role, but there was no previous assistant message with a
// tool call!").
//
// Reasoning that is not followed by an assistant or function_call item is
// emitted as a standalone assistant turn with empty content and the buffered
// reasoning attached as `reasoning_content`. This preserves the model's
// chain-of-thought across turns even when the prior turn produced no visible
// output.
//
// The algorithm is sink-agnostic; concrete output (ov::genai::ChatHistory vs a
// rapidjson messages array) is provided by the Sink template parameter, which
// must implement:
//   absl::Status extractContent(itemObj, index, std::string& outText);
//   absl::Status extractToolOutput(itemObj, std::string& outText);
//   void emitToolMessage(callId, output);
//   void emitMessage(role, contentText, reasoning);  // reasoning empty -> skip
//   void emitAssistantWithToolCalls(contentText, reasoning, toolCalls);
//   void attachToolCallsToLastMessage(toolCalls);
//   void emitStandaloneReasoning(reasoning);  // assistant turn carrying only reasoning_content
//   absl::Status onMissingRole(itemObj);
template <typename Sink>
class ResponsesInputBuilder {
public:
    explicit ResponsesInputBuilder(Sink& sink) :
        sink(sink) {}

    absl::Status build(const rapidjson::Value& inputArray) {
        if (!inputArray.IsArray()) {
            return absl::InvalidArgumentError("input is not an array");
        }
        for (rapidjson::SizeType i = 0; i < inputArray.GetArray().Size(); ++i) {
            const auto& item = inputArray.GetArray()[i];
            auto kind = classifyInputItem(item);
            if (!kind.ok())
                return kind.status();
            absl::Status status;
            switch (kind.value()) {
            case ResponsesInputItemKind::REASONING:
                assistantMessageOpen = false;
                status = onReasoningItem(item.GetObject());
                break;
            case ResponsesInputItemKind::FUNCTION_CALL:
                status = validateFunctionCallItem(item);
                if (status.ok())
                    pendingFunctionCalls.push_back(&item);
                break;
            case ResponsesInputItemKind::FUNCTION_CALL_OUTPUT:
                status = onFunctionCallOutputItem(item.GetObject());
                break;
            case ResponsesInputItemKind::ROLE_ITEM:
                status = onRoleItem(item.GetObject(), i);
                break;
            case ResponsesInputItemKind::MISSING_ROLE:
                status = sink.onMissingRole(item.GetObject());
                break;
            }
            if (!status.ok())
                return status;
        }
        // Flush any trailing buffered function_calls (e.g. input ends with a
        // function_call item that has no corresponding output yet).
        flushPendingTurn();
        return absl::OkStatus();
    }

private:
    absl::Status onReasoningItem(const rapidjson::Value::ConstObject& itemObj) {
        std::string text = extractReasoningText(itemObj);
        if (!text.empty()) {
            if (!pendingReasoningContent.empty())
                pendingReasoningContent += "\n";
            pendingReasoningContent += text;
        }
        return absl::OkStatus();
    }

    absl::Status onFunctionCallOutputItem(const rapidjson::Value::ConstObject& itemObj) {
        flushPendingTurn();
        std::string callId;
        auto callIdIt = itemObj.FindMember("call_id");
        if (callIdIt != itemObj.MemberEnd() && callIdIt->value.IsString())
            callId = callIdIt->value.GetString();
        std::string output;
        auto status = sink.extractToolOutput(itemObj, output);
        if (!status.ok())
            return status;
        sink.emitToolMessage(callId, output);
        return absl::OkStatus();
    }

    absl::Status onRoleItem(const rapidjson::Value::ConstObject& itemObj, rapidjson::SizeType index) {
        const std::string role = itemObj.FindMember("role")->value.GetString();
        // Non-assistant items must not absorb pending tool_calls; flush first.
        // (flushPendingFunctionCalls also emits any standalone reasoning content
        // as a standalone assistant turn.)
        //
        // Flushing BEFORE extractContent is intentional: it makes
        // chatHistory.size() equal the index this item's message will land at.
        if (role != "assistant") {
            flushPendingTurn();
        }

        std::string contentText;
        auto status = sink.extractContent(itemObj, index, contentText);
        if (!status.ok())
            return status;

        // Assistant role with buffered function_calls: merge into one message
        // (so the tool_calls field rides on the same assistant turn).
        if (role == "assistant" && !pendingFunctionCalls.empty()) {
            flushPendingFunctionCalls(contentText);
            assistantMessageOpen = true;
            return absl::OkStatus();
        }

        std::string reasoning;
        if (role == "assistant" && !pendingReasoningContent.empty()) {
            reasoning = std::move(pendingReasoningContent);
            pendingReasoningContent.clear();
        }
        sink.emitMessage(role, contentText, reasoning);
        assistantMessageOpen = (role == "assistant");
        return absl::OkStatus();
    }

    void flushPendingTurn() {
        if (assistantMessageOpen && !pendingFunctionCalls.empty() && pendingReasoningContent.empty()) {
            sink.attachToolCallsToLastMessage(pendingFunctionCalls);
            pendingFunctionCalls.clear();
        } else {
            flushPendingFunctionCalls("");
        }
        assistantMessageOpen = false;
    }

    void flushPendingFunctionCalls(const std::string& assistantText) {
        if (pendingFunctionCalls.empty()) {
            // No tool calls, but possibly buffered reasoning to flush as a
            // standalone assistant turn carrying reasoning_content alongside
            // an empty string `content` (templates that gate on
            // `message.content` then see an empty body and skip the content
            // branch, while templates that gate on `message.reasoning_content`
            // still pick up the buffered text).
            if (!pendingReasoningContent.empty()) {
                std::string reasoning = std::move(pendingReasoningContent);
                pendingReasoningContent.clear();
                sink.emitStandaloneReasoning(reasoning);
            }
            return;
        }
        std::string reasoning = std::move(pendingReasoningContent);
        pendingReasoningContent.clear();
        sink.emitAssistantWithToolCalls(assistantText, reasoning, pendingFunctionCalls);
        pendingFunctionCalls.clear();
    }

    Sink& sink;
    std::vector<const rapidjson::Value*> pendingFunctionCalls;
    std::string pendingReasoningContent;
    bool assistantMessageOpen = false;
};

// Sink that appends to ov::genai::ChatHistory (used when Python is disabled
// or as the fallback C++ chat-history path). Owns a scratch rapidjson document
// whose allocator backs tool_calls Values and pending content arrays until they
// are deep-copied into a JsonContainer.
class ChatHistorySink {
public:
    ChatHistorySink(ov::genai::ChatHistory& chatHistory, std::optional<uint32_t> videoMaxFrames) :
        chatHistory(chatHistory),
        videoMaxFrames(videoMaxFrames) {
        scratchDoc.SetObject();
        currentContentArray.SetArray();
    }

    absl::Status extractContent(const rapidjson::Value::ConstObject& itemObj,
        rapidjson::SizeType /*index*/, std::string& outText) {
        outText.clear();
        hasCurrentContentArray = false;
        currentContentArray.SetArray();
        auto contentIt = itemObj.FindMember("content");
        if (contentIt == itemObj.MemberEnd())
            return absl::InvalidArgumentError("input item is missing required content field");
        if (contentIt->value.IsString()) {
            outText = contentIt->value.GetString();
            return absl::OkStatus();
        }
        if (!contentIt->value.IsArray())
            return absl::InvalidArgumentError("input item content must be a string or array");
        if (contentIt->value.Empty())
            return absl::InvalidArgumentError("input item content array must not be empty");
        // Build a content array in chat/completions format for downstream processors:
        //   input_text/output_text → {"type":"text","text":"..."}
        //   input_image            → {"type":"image_url","image_url":{"url":"..."}}
        //   input_video            → {"type":"video_url","video_url":{"url":"..." | ["..."]}}
        for (const auto& contentItem : contentIt->value.GetArray()) {
            if (!contentItem.IsObject())
                return absl::InvalidArgumentError("input content items must be objects");
            auto contentObj = contentItem.GetObject();
            auto typeIt = contentObj.FindMember("type");
            if (typeIt == contentObj.MemberEnd() || !typeIt->value.IsString())
                return absl::InvalidArgumentError("input content item type is missing or invalid");
            const std::string type = typeIt->value.GetString();
            if (type == "input_text" || type == "output_text") {
                auto textIt = contentObj.FindMember("text");
                if (textIt == contentObj.MemberEnd() || !textIt->value.IsString())
                    return absl::InvalidArgumentError(absl::StrCat(type, " requires a valid text field"));
                rapidjson::Value textEntry(rapidjson::kObjectType);
                textEntry.AddMember("type", rapidjson::Value("text", scratchDoc.GetAllocator()), scratchDoc.GetAllocator());
                textEntry.AddMember("text", rapidjson::Value(textIt->value.GetString(), scratchDoc.GetAllocator()), scratchDoc.GetAllocator());
                currentContentArray.PushBack(textEntry, scratchDoc.GetAllocator());
            } else if (type == "input_image") {
                auto status = buildImageEntry(contentObj);
                if (!status.ok())
                    return status;
            } else if (type == "input_audio") {
                auto status = buildAudioEntry(contentObj);
                if (!status.ok())
                    return status;
            } else if (type == "input_video") {
                auto status = buildVideoEntry(contentObj);
                if (!status.ok())
                    return status;
            } else {
                return absl::InvalidArgumentError(absl::StrCat("unsupported input content item type: ", type));
            }
        }
        // Preserve content array for downstream processors
        // (ImageDecodingProcessor for VLM, TextContentNormalizationProcessor for LM).
        hasCurrentContentArray = true;
        return absl::OkStatus();
    }

    // Extract the `output` field of a function_call_output item into either a
    // plain string or a text-typed content array preserved in currentContentArray.
    // The text-typed array is left for TextContentNormalizationProcessor to flatten,
    // matching how extractContent handles user/system input content arrays.
    absl::Status extractToolOutput(const rapidjson::Value::ConstObject& itemObj,
        std::string& outText) {
        outText.clear();
        hasCurrentContentArray = false;
        currentContentArray.SetArray();
        auto outputIt = itemObj.FindMember("output");
        if (outputIt == itemObj.MemberEnd())
            return absl::InvalidArgumentError("function_call_output item is missing required output field");
        if (outputIt->value.IsString()) {
            outText = outputIt->value.GetString();
            return absl::OkStatus();
        }
        if (!outputIt->value.IsArray())
            return absl::InvalidArgumentError("function_call_output.output must be a string or array");
        for (const auto& contentItem : outputIt->value.GetArray()) {
            if (!contentItem.IsObject())
                return absl::InvalidArgumentError("function_call_output.output items must be objects");
            auto contentObj = contentItem.GetObject();
            auto typeIt = contentObj.FindMember("type");
            if (typeIt == contentObj.MemberEnd() || !typeIt->value.IsString())
                return absl::InvalidArgumentError("function_call_output.output item type is missing or invalid");
            const std::string type = typeIt->value.GetString();
            if (type != "input_text" && type != "output_text")
                return absl::InvalidArgumentError(absl::StrCat("unsupported function_call_output.output item type: ", type));
            auto textIt = contentObj.FindMember("text");
            if (textIt == contentObj.MemberEnd() || !textIt->value.IsString())
                return absl::InvalidArgumentError(absl::StrCat(type, " requires a valid text field"));
            rapidjson::Value textEntry(rapidjson::kObjectType);
            textEntry.AddMember("type", rapidjson::Value("text", scratchDoc.GetAllocator()), scratchDoc.GetAllocator());
            textEntry.AddMember("text", rapidjson::Value(textIt->value.GetString(), scratchDoc.GetAllocator()), scratchDoc.GetAllocator());
            currentContentArray.PushBack(textEntry, scratchDoc.GetAllocator());
        }
        hasCurrentContentArray = true;
        return absl::OkStatus();
    }

    void emitToolMessage(const std::string& callId, const std::string& output) {
        chatHistory.push_back({});
        chatHistory.last()["role"] = "tool";
        if (!callId.empty())
            chatHistory.last()["tool_call_id"] = callId;
        setLastMessageContent(output);
    }

    void emitMessage(const std::string& role, const std::string& contentText, const std::string& reasoning) {
        chatHistory.push_back({});
        chatHistory.last()["role"] = role;
        setLastMessageContent(contentText);
        if (!reasoning.empty())
            chatHistory.last()["reasoning_content"] = reasoning;
    }

    void emitAssistantWithToolCalls(const std::string& contentText, const std::string& reasoning,
        const std::vector<const rapidjson::Value*>& toolCalls) {
        chatHistory.push_back({});
        chatHistory.last()["role"] = "assistant";
        setLastMessageContent(contentText);
        if (!reasoning.empty())
            chatHistory.last()["reasoning_content"] = reasoning;
        auto& alloc = scratchDoc.GetAllocator();
        rapidjson::Value toolCallsArray(rapidjson::kArrayType);
        buildToolCallsArray(toolCalls, toolCallsArray, alloc);
        // rapidJsonValueToJsonContainer deep-copies, so scratchDoc can be reused.
        chatHistory.last()["tool_calls"] = rapidJsonValueToJsonContainer(toolCallsArray);
    }

    void attachToolCallsToLastMessage(const std::vector<const rapidjson::Value*>& toolCalls) {
        auto& alloc = scratchDoc.GetAllocator();
        rapidjson::Value toolCallsArray(rapidjson::kArrayType);
        buildToolCallsArray(toolCalls, toolCallsArray, alloc);
        auto newToolCalls = rapidJsonValueToJsonContainer(toolCallsArray);
        auto message = chatHistory.last();
        if (!message.contains("tool_calls")) {
            message["tool_calls"] = newToolCalls;
            return;
        }
        auto existingToolCalls = message["tool_calls"];
        for (size_t i = 0; i < newToolCalls.size(); ++i)
            existingToolCalls.push_back(newToolCalls[i]);
    }

    // Emit an assistant turn that carries only reasoning_content (no
    // tool_calls). Used when reasoning is not followed by an assistant or
    // function_call item. content is set to an empty string so chat templates
    // that access message.content unconditionally do not raise UndefinedError.
    void emitStandaloneReasoning(const std::string& reasoning) {
        chatHistory.push_back({});
        chatHistory.last()["role"] = "assistant";
        chatHistory.last()["content"] = "";
        chatHistory.last()["reasoning_content"] = reasoning;
    }

    absl::Status onMissingRole(const rapidjson::Value::ConstObject&) {
        return absl::InvalidArgumentError("input item role is missing or invalid");
    }

private:
    void setLastMessageContent(const std::string& contentText) {
        if (hasCurrentContentArray) {
            chatHistory.last()["content"] = rapidJsonValueToJsonContainer(currentContentArray);
            hasCurrentContentArray = false;
            return;
        }
        chatHistory.last()["content"] = contentText;
    }

    // Append a {"type":"image_url","image_url":{"url":"..."}} entry to
    // currentContentArray. Actual image decoding is deferred to
    // ImageDecodingProcessor; the URL is preserved so it can locate the image later.
    absl::Status buildImageEntry(const rapidjson::Value::ConstObject& contentObj) {
        auto imageUrlIt = contentObj.FindMember("image_url");
        if (imageUrlIt == contentObj.MemberEnd())
            return absl::InvalidArgumentError("input_image requires image_url field");

        std::string imageUrl;
        if (imageUrlIt->value.IsString()) {
            imageUrl = imageUrlIt->value.GetString();
        } else if (imageUrlIt->value.IsObject()) {
            auto imageUrlObj = imageUrlIt->value.GetObject();
            auto urlIt = imageUrlObj.FindMember("url");
            if (urlIt == imageUrlObj.MemberEnd() || !urlIt->value.IsString())
                return absl::InvalidArgumentError("input_image.image_url.url is missing or invalid");
            imageUrl = urlIt->value.GetString();
        } else {
            return absl::InvalidArgumentError("input_image.image_url must be a string or object");
        }

        rapidjson::Value imageUrlObj(rapidjson::kObjectType);
        imageUrlObj.AddMember("url", rapidjson::Value(imageUrl.c_str(), scratchDoc.GetAllocator()), scratchDoc.GetAllocator());
        rapidjson::Value entry(rapidjson::kObjectType);
        entry.AddMember("type", rapidjson::Value("image_url", scratchDoc.GetAllocator()), scratchDoc.GetAllocator());
        entry.AddMember("image_url", imageUrlObj, scratchDoc.GetAllocator());
        currentContentArray.PushBack(entry, scratchDoc.GetAllocator());
        return absl::OkStatus();
    }

    // Append an input_audio entry to currentContentArray for handler extraction.
    absl::Status buildAudioEntry(const rapidjson::Value::ConstObject& contentObj) {
        auto inputAudioIt = contentObj.FindMember("input_audio");
        if (inputAudioIt == contentObj.MemberEnd() || !inputAudioIt->value.IsObject())
            return absl::InvalidArgumentError("input_audio requires input_audio object field");

        auto audioObj = inputAudioIt->value.GetObject();
        auto dataIt = audioObj.FindMember("data");
        if (dataIt == audioObj.MemberEnd() || !dataIt->value.IsString())
            return absl::InvalidArgumentError("input_audio.data is missing or invalid");

        std::string format = "wav";
        auto formatIt = audioObj.FindMember("format");
        if (formatIt != audioObj.MemberEnd() && formatIt->value.IsString())
            format = formatIt->value.GetString();

        rapidjson::Value audioDataObj(rapidjson::kObjectType);
        audioDataObj.AddMember("data", rapidjson::Value(dataIt->value.GetString(), scratchDoc.GetAllocator()), scratchDoc.GetAllocator());
        audioDataObj.AddMember("format", rapidjson::Value(format.c_str(), scratchDoc.GetAllocator()), scratchDoc.GetAllocator());
        rapidjson::Value entry(rapidjson::kObjectType);
        entry.AddMember("type", rapidjson::Value("input_audio", scratchDoc.GetAllocator()), scratchDoc.GetAllocator());
        entry.AddMember("input_audio", audioDataObj, scratchDoc.GetAllocator());
        currentContentArray.PushBack(entry, scratchDoc.GetAllocator());
        return absl::OkStatus();
    }

    // OVMS extension (no video type in OpenAI Responses). Appends a chat-style
    // video_url entry so VideoFramesProcessor handles both endpoints identically.
    absl::Status buildVideoEntry(const rapidjson::Value::ConstObject& contentObj) {
        auto videoUrlIt = contentObj.FindMember("video_url");
        if (videoUrlIt == contentObj.MemberEnd())
            return absl::InvalidArgumentError("input_video requires video_url field");

        const rapidjson::Value* url = &videoUrlIt->value;
        if (url->IsObject()) {
            auto urlIt = url->GetObject().FindMember("url");
            if (urlIt == url->GetObject().MemberEnd())
                return absl::InvalidArgumentError("input_video.video_url.url is missing");
            url = &urlIt->value;
        }
        if (url->IsString()) {
            if (url->GetStringLength() == 0)
                return absl::InvalidArgumentError("input_video.video_url string cannot be empty");
        } else if (url->IsArray()) {
            const auto frames = url->GetArray();
            if (frames.Size() == 0)
                return absl::InvalidArgumentError("input_video.video_url array cannot be empty");
            if (videoMaxFrames.has_value() && frames.Size() > videoMaxFrames.value())
                return absl::InvalidArgumentError(absl::StrCat("input_video.video_url array exceeds the allowed maximum of ", videoMaxFrames.value(), " frames"));
            for (const auto& frame : frames) {
                if (!frame.IsString())
                    return absl::InvalidArgumentError("input_video.video_url array must contain only strings");
            }
        } else {
            return absl::InvalidArgumentError("input_video.video_url must be a string, an array of strings or an object with url field");
        }

        auto& alloc = scratchDoc.GetAllocator();
        rapidjson::Value videoUrlObj(rapidjson::kObjectType);
        videoUrlObj.AddMember("url", rapidjson::Value(*url, alloc), alloc);
        rapidjson::Value entry(rapidjson::kObjectType);
        entry.AddMember("type", rapidjson::Value("video_url", alloc), alloc);
        entry.AddMember("video_url", videoUrlObj, alloc);
        currentContentArray.PushBack(entry, alloc);
        return absl::OkStatus();
    }

    ov::genai::ChatHistory& chatHistory;
    std::optional<uint32_t> videoMaxFrames;
    rapidjson::Document scratchDoc;
    rapidjson::Value currentContentArray{rapidjson::kArrayType};
    bool hasCurrentContentArray = false;
};

// --- Request parsing ---

absl::Status OpenAIResponsesHandler::parseRequestImpl(std::optional<uint32_t> maxTokensLimit, uint32_t bestOfLimit, std::optional<uint32_t> maxModelLength,
    std::optional<std::string> allowedLocalMediaPath, std::optional<std::vector<std::string>> allowedMediaDomains) {
    absl::Status status = parseCommonPart(maxTokensLimit, bestOfLimit, maxModelLength);
    if (status != absl::OkStatus())
        return status;
    status = parseResponsesPart(maxTokensLimit, allowedLocalMediaPath, allowedMediaDomains);
    return status;
}

absl::Status OpenAIResponsesHandler::parseInput(std::optional<std::string> allowedLocalMediaPath, std::optional<std::vector<std::string>> allowedMediaDomains) {
    auto inputIt = doc.FindMember("input");
    if (inputIt == doc.MemberEnd()) {
        return absl::InvalidArgumentError("input missing in request");
    }

    if (inputIt->value.IsString()) {
        request.prompt = inputIt->value.GetString();
        if (request.prompt.value().empty()) {
            return absl::InvalidArgumentError("input cannot be empty");
        }

        request.chatHistory.push_back({});
        request.chatHistory.last()["role"] = "user";
        request.chatHistory.last()["content"] = request.prompt.value();
    } else if (inputIt->value.IsArray()) {
        if (inputIt->value.GetArray().Size() == 0) {
            return absl::InvalidArgumentError("input array must not be empty");
        }
        ChatHistorySink sink(request.chatHistory, this->videoMaxFrames);
        ResponsesInputBuilder<ChatHistorySink> builder(sink);
        auto status = builder.build(inputIt->value);
        if (!status.ok()) {
            return status;
        }
    } else {
        return absl::InvalidArgumentError("input is not a string or array");
    }

    SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Parsed responses input directly to chat history without mutating request JSON");
    return absl::OkStatus();
}

absl::Status OpenAIResponsesHandler::parseResponsesPart(std::optional<uint32_t> maxTokensLimit, std::optional<std::string> allowedLocalMediaPath, std::optional<std::vector<std::string>> allowedMediaDomains) {
    // Reject stream_options — usage is always included in response.completed event
    if (doc.FindMember("stream_options") != doc.MemberEnd()) {
        return absl::InvalidArgumentError("stream_options is not supported in Responses API.");
    }

    // input: string; required
    auto it = doc.FindMember("input");
    if (it == doc.MemberEnd()) {
        return absl::InvalidArgumentError("input missing in request");
    }

    // Convert tools array (Responses-flat -> chat/completions-nested) once, in place,
    // before any consumer reads it. parseInput and parseToolsToJsonContainer both rely on the nested shape.
    auto toolsIt = doc.FindMember("tools");
    if (toolsIt != doc.MemberEnd() && toolsIt->value.IsArray()) {
        convertResponsesToolsInPlace(toolsIt->value, doc.GetAllocator());
    }

    auto messagesStatus = parseInput(allowedLocalMediaPath, allowedMediaDomains);
    if (!messagesStatus.ok()) {
        return messagesStatus;
    }

    // reasoning: object; optional
    // OpenAI Responses API reasoning parameter.
    it = doc.FindMember("reasoning");
    if (it != doc.MemberEnd() && !it->value.IsNull()) {
        if (!it->value.IsObject()) {
            return absl::InvalidArgumentError("reasoning is not an object");
        }
        const auto& reasoningObj = it->value;
        auto effortIt = reasoningObj.FindMember("effort");
        if (effortIt != reasoningObj.MemberEnd() && !effortIt->value.IsNull()) {
            if (!effortIt->value.IsString()) {
                return absl::InvalidArgumentError("reasoning.effort is not a string");
            }
            const std::string effort = effortIt->value.GetString();
            auto status = applyReasoningEffort(effort);
            if (!status.ok()) {
                return status;
            }
        }
        // summary field is accepted but ignored
    }

    auto thinkingStatus = parseThinkingFromChatTemplateKwargs();
    if (!thinkingStatus.ok()) {
        return thinkingStatus;
    }

    // logprobs is an OVMS extension; OpenAI requests it through include.
    it = doc.FindMember("logprobs");
    if (it != doc.MemberEnd() && !it->value.IsNull()) {
        if (!it->value.IsBool())
            return absl::InvalidArgumentError("logprobs accepts values true or false");
        request.logprobschat = it->value.GetBool();
    }
    it = doc.FindMember("include");
    if (it != doc.MemberEnd() && !it->value.IsNull()) {
        if (!it->value.IsArray())
            return absl::InvalidArgumentError("include must be an array");
        // Other include values are ignored.
        for (const auto& item : it->value.GetArray()) {
            if (item.IsString() && std::string_view(item.GetString(), item.GetStringLength()) == "message.output_text.logprobs")
                request.logprobschat = true;
        }
    }

    auto toolsStatus = parseTools();
    if (!toolsStatus.ok()) {
        return toolsStatus;
    }

    // max_output_tokens: uint; optional
    // OpenAI Responses API uses this field for output token limit.
    it = doc.FindMember("max_output_tokens");
    if (it != doc.MemberEnd() && !it->value.IsNull()) {
        if (!it->value.IsUint()) {
            if (it->value.IsUint64())
                return absl::InvalidArgumentError("max_output_tokens value can't be greater than 4294967295");
            return absl::InvalidArgumentError("max_output_tokens is not an unsigned integer");
        }
        if (maxTokensLimit.has_value() && it->value.GetUint() > maxTokensLimit.value())
            return absl::InvalidArgumentError(absl::StrCat("max_output_tokens exceeds limit provided in graph config: ", maxTokensLimit.value()));
        request.maxTokens = it->value.GetUint();
    }

    // specific part of max_output_tokens validation
    if (request.maxTokens == 0) {
        return absl::InvalidArgumentError("max_output_tokens value should be greater than 0");
    }

    auto textFormatStatus = injectResponseFormatFromResponsesTextFormat(doc);
    if (!textFormatStatus.ok()) {
        return textFormatStatus;
    }

    return parseResponseFormat();
}

// --- Serialization helpers ---

void OpenAIResponsesHandler::serializeToolChoice(Writer<StringBuffer>& writer) const {
    writer.String("tool_choice");
    if (request.toolChoice != ToolChoiceMode::NamedFunction) {
        writer.String(getToolChoice().c_str());
    } else {
        writer.StartObject();
        writer.String("type");
        writer.String("function");
        writer.String("name");
        writer.String(request.toolChoiceFunctionName.value().c_str());
        writer.EndObject();
    }
}

void OpenAIResponsesHandler::serializeTools(Writer<StringBuffer>& writer) const {
    writer.String("tools");
    writer.StartArray();
    for (const auto& [toolName, toolSchemaWrapper] : request.toolNameSchemaMap) {
        writer.StartObject();
        writer.String("type");
        writer.String("function");
        writer.String("name");
        writer.String(toolName.c_str());
        writer.String("parameters");
        writer.RawValue(toolSchemaWrapper.stringRepr.c_str(), toolSchemaWrapper.stringRepr.size(), rapidjson::kObjectType);
        writer.EndObject();
    }
    writer.EndArray();
}

void OpenAIResponsesHandler::serializeCommonResponseParameters(Writer<StringBuffer>& writer, const std::string& responseId, int64_t createdAt,
    const std::string& status,
    const std::optional<std::string>& incompleteReason, const std::optional<std::string>& errorMessage, ResponsesErrorCode errorCode) const {
    writer.StartObject();
    writer.String("id");
    writer.String(responseId.c_str());
    writer.String("object");
    writer.String("response");
    writer.String("created_at");
    writer.Int64(createdAt);
    if (status == "completed") {
        const auto completedAt = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        writer.String("completed_at");
        writer.Int64(completedAt);
    }
    if (incompleteReason.has_value()) {
        writer.String("incomplete_details");
        writer.StartObject();
        writer.String("reason");
        writer.String(incompleteReason.value().c_str());
        writer.EndObject();
    }
    writer.String("error");
    if (errorMessage.has_value()) {
        writer.StartObject();
        writer.String("code");
        writer.String(responsesErrorCodeToString(errorCode));
        writer.String("message");
        writer.String(errorMessage.value().c_str());
        writer.EndObject();
    } else {
        writer.Null();
    }
    writer.String("model");
    writer.String(request.model.c_str());
    writer.String("status");
    writer.String(status.c_str());

    writer.String("parallel_tool_calls");
    writer.Bool(true);
    // TODO: previous_response_id not supported
    writer.String("store");
    writer.Bool(true);
    // TODO: temperature are only included when explicitly provided in the request, but should be always in the response
    if (request.temperature.has_value()) {
        writer.String("temperature");
        writer.Double(static_cast<double>(request.temperature.value()));
    }

    rapidjson::Document textFormat = buildResponsesTextFormat(doc);
    writer.String("text");
    writer.StartObject();
    writer.String("format");
    textFormat.Accept(writer);
    writer.EndObject();
    serializeToolChoice(writer);
    serializeTools(writer);
    // TODO: top_p are only included when explicitly provided in the request, but should be always in the response
    if (request.topP.has_value()) {
        writer.String("top_p");
        writer.Double(static_cast<double>(request.topP.value()));
    }
    if (request.minP.has_value()) {
        writer.String("min_p");
        writer.Double(static_cast<double>(request.minP.value()));
    }
    writer.String("truncation");
    writer.String("disabled");
    // TODO: user not supported
    writer.String("metadata");
    writer.StartObject();
    writer.EndObject();

    if (request.maxTokens.has_value()) {
        writer.String("max_output_tokens");
        writer.Uint64(static_cast<uint64_t>(request.maxTokens.value()));
    }
}

void OpenAIResponsesHandler::serializeResponseObject(Writer<StringBuffer>& writer, const std::string& responseId, int64_t createdAt,
    const std::string& status, const std::string& fullOutputText, bool includeUsage, const std::optional<Document>& serializedLogprobs,
    const std::optional<std::string>& incompleteReason, const std::optional<std::string>& errorMessage, ResponsesErrorCode errorCode) {
    serializeCommonResponseParameters(writer, responseId, createdAt, status, incompleteReason, errorMessage, errorCode);

    writer.String("output");
    writer.StartArray();
    // Include reasoning output item if reasoning was produced during streaming
    if (!responsesState.reasoningText.empty()) {
        writer.StartObject();
        writer.String("id");
        writer.String(REASONING_ITEM_ID);
        writer.String("type");
        writer.String("reasoning");
        writer.String("summary");
        writer.StartArray();
        writer.StartObject();
        writer.String("type");
        writer.String("summary_text");
        writer.String("text");
        writer.String(responsesState.reasoningText.c_str());
        writer.EndObject();
        writer.EndArray();
        writer.EndObject();
    }
    // Skip the message output item when no text was produced (e.g. the model
    // emitted only tool_calls). Mirrors vllm responses_parser.py: emitting an
    // empty message item makes clients (the OpenAI SDK, BFCL, etc.) echo it
    // back verbatim into the next request's input[], polluting the chat
    // history with stale empty assistant turns. Also matches the in_progress
    // / created snapshot shape, where output[] is empty before any tokens.
    auto writeMessageItem = [&]() {
        if (fullOutputText.empty())
            return;
        writer.StartObject();
        writer.String("id");
        writer.String(OUTPUT_ITEM_ID);
        writer.String("type");
        writer.String("message");
        writer.String("role");
        writer.String("assistant");
        writer.String("status");
        writer.String(status.c_str());
        writer.String("content");
        writer.StartArray();
        serializeTextPart(writer, fullOutputText, request.logprobschat ? &responsesState.logprobs : nullptr, serializedLogprobs);
        writer.EndArray();
        writer.EndObject();
    };
    bool messageWritten = false;
    // Include function_call output items if tool calls were produced during streaming
    for (size_t i = 0; i < responsesState.toolCalls.size(); ++i) {
        const auto& toolCall = responsesState.toolCalls[i];
        if (!messageWritten && responsesState.messageOutputIndex.has_value() &&
            *responsesState.messageOutputIndex < responsesState.toolCallOutputIndex(i)) {
            writeMessageItem();
            messageWritten = true;
        }
        writer.StartObject();
        writer.String("id");
        writer.String(toolCall.id.c_str());
        writer.String("type");
        writer.String("function_call");
        writer.String("status");
        writer.String(status.c_str());
        writer.String("call_id");
        writer.String(toolCall.id.c_str());
        writer.String("name");
        writer.String(toolCall.name.c_str());
        writer.String("arguments");
        writer.String(toolCall.arguments.c_str());
        writer.EndObject();
    }
    if (!messageWritten)
        writeMessageItem();
    writer.EndArray();

    if (includeUsage) {
        writer.String("usage");
        writer.StartObject();
        writer.String("input_tokens");
        writer.Uint64(static_cast<uint64_t>(usage.promptTokens));
        writer.String("input_tokens_details");
        writer.StartObject();
        writer.String("cached_tokens");
        writer.Uint64(static_cast<uint64_t>(usage.cachedPromptTokens));
        writer.EndObject();
        writer.String("output_tokens");
        writer.Uint64(static_cast<uint64_t>(usage.completionTokens));
        // TODO: output_tokens_details.reasoning_tokens not supported
        writer.String("total_tokens");
        writer.Uint64(static_cast<uint64_t>(usage.calculateTotalTokens()));
        writer.EndObject();
    }

    writer.EndObject();
}

void OpenAIResponsesHandler::serializeOutputItem(Writer<StringBuffer>& writer, const std::string& outputItemId,
    const std::string& text, const std::string& status, const std::optional<Document>& serializedLogprobs) {
    writer.StartObject();
    writer.String("id");
    writer.String(outputItemId.c_str());
    writer.String("type");
    writer.String("message");
    writer.String("role");
    writer.String("assistant");
    writer.String("status");
    writer.String(status.c_str());
    writer.String("content");
    writer.StartArray();
    if (status != "in_progress") {
        serializeTextPart(writer, text, request.logprobschat ? &responsesState.logprobs : nullptr, serializedLogprobs);
    }
    writer.EndArray();
    writer.EndObject();
}

Document OpenAIResponsesHandler::serializeTokenLogprobs(const std::vector<TokenLogprob>& logprobs) {
    Document result(kArrayType);
    auto& allocator = result.GetAllocator();
    for (const auto& entry : logprobs) {
        const std::string token = tokenizer.decode(std::vector<int64_t>{entry.tokenId},
            ov::genai::skip_special_tokens(false));
        Value item(kObjectType);
        item.AddMember("token", Value(token.data(), static_cast<SizeType>(token.size()), allocator), allocator);
        item.AddMember("logprob", serializeLogprobValue(entry.logprob), allocator);
        if (!entry.bytes.has_value() && token.find("\xef\xbf\xbd") != std::string::npos) {
            item.AddMember("bytes", Value(kNullType), allocator);
        } else {
            Value bytes(kArrayType);
            const std::string& tokenBytes = entry.bytes.has_value() ? *entry.bytes : token;
            for (const unsigned char byte : tokenBytes)
                bytes.PushBack(static_cast<unsigned>(byte), allocator);
            item.AddMember("bytes", bytes, allocator);
        }
        item.AddMember("top_logprobs", Value(kArrayType), allocator);
        result.PushBack(item, allocator);
    }
    return result;
}

void OpenAIResponsesHandler::writeLogprobs(Writer<StringBuffer>& writer, const std::vector<TokenLogprob>& logprobs, const std::optional<Document>& serializedLogprobs) {
    if (serializedLogprobs) {
        serializedLogprobs->Accept(writer);
        return;
    }
    serializeTokenLogprobs(logprobs).Accept(writer);
}

void OpenAIResponsesHandler::serializeTextPart(Writer<StringBuffer>& writer, const std::string& text, const std::vector<TokenLogprob>* logprobs, const std::optional<Document>& serializedLogprobs) {
    writer.StartObject();
    writer.String("type");
    writer.String("output_text");
    writer.String("text");
    writer.String(text.c_str());
    writer.String("annotations");
    writer.StartArray();
    writer.EndArray();
    if (logprobs) {
        writer.String("logprobs");
        writeLogprobs(writer, *logprobs, serializedLogprobs);
    }
    writer.EndObject();
}

std::string OpenAIResponsesHandler::serializeUnaryResponseImpl(const std::vector<ParsedOutput>& parsedOutputs,
    ov::genai::GenerationFinishReason finishReason,
    const std::vector<std::vector<TokenLogprob>>& logprobs) {
    const std::optional<Document> noSerializedLogprobs;
    const bool isIncomplete = (finishReason == ov::genai::GenerationFinishReason::LENGTH);
    const std::string responseStatus = isIncomplete ? "incomplete" : "completed";
    const auto createdAt = std::chrono::duration_cast<std::chrono::seconds>(created.time_since_epoch()).count();
    const std::string responseId = "resp-" + std::to_string(createdAt);
    std::optional<std::string> incompleteReason = isIncomplete ? std::optional<std::string>("max_tokens") : std::nullopt;

    StringBuffer buffer;
    Writer<StringBuffer> writer(buffer);

    serializeCommonResponseParameters(writer, responseId, createdAt, responseStatus, incompleteReason);

    writer.String("output");
    writer.StartArray();
    int outputIndex = 0;
    for (const auto& parsedOutput : parsedOutputs) {
        // Emit reasoning output item if reasoning is available
        if (!parsedOutput.reasoning.empty()) {
            const std::string reasoningId = "rs-" + std::to_string(outputIndex);
            writer.StartObject();
            writer.String("id");
            writer.String(reasoningId.c_str());
            writer.String("type");
            writer.String("reasoning");
            writer.String("summary");
            writer.StartArray();
            writer.StartObject();
            writer.String("type");
            writer.String("summary_text");
            writer.String("text");
            writer.String(parsedOutput.reasoning.c_str());
            writer.EndObject();
            writer.EndArray();
            writer.EndObject();
        }

        if (!parsedOutput.toolCalls.empty()) {
            // Emit function_call output items for each tool call
            for (const auto& toolCall : parsedOutput.toolCalls) {
                writer.StartObject();
                writer.String("id");
                writer.String(toolCall.id.c_str());
                writer.String("type");
                writer.String("function_call");
                writer.String("status");
                writer.String(responseStatus.c_str());
                writer.String("call_id");
                writer.String(toolCall.id.c_str());
                writer.String("name");
                writer.String(toolCall.name.c_str());
                writer.String("arguments");
                writer.String(toolCall.arguments.c_str());
                writer.EndObject();
            }
        }

        // Emit message output item only when text was produced. See the
        // matching guard in serializeResponseObject for rationale (avoids
        // round-tripping empty assistant turns through the Responses API
        // input[] on the next request).
        if (!parsedOutput.content.empty()) {
            const std::string outputId = "msg-" + std::to_string(outputIndex);

            writer.StartObject();
            writer.String("id");
            writer.String(outputId.c_str());
            writer.String("type");
            writer.String("message");
            writer.String("role");
            writer.String("assistant");
            writer.String("status");
            writer.String(responseStatus.c_str());
            writer.String("content");
            writer.StartArray();
            const auto* choiceLogprobs = static_cast<size_t>(outputIndex) < logprobs.size() ? &logprobs[outputIndex] : nullptr;
            serializeTextPart(writer, parsedOutput.content, choiceLogprobs, noSerializedLogprobs);
            writer.EndArray();
            writer.EndObject();
        }

        outputIndex++;
    }
    writer.EndArray();

    writer.String("usage");
    writer.StartObject();
    writer.String("input_tokens");
    writer.Uint64(static_cast<uint64_t>(usage.promptTokens));
    writer.String("input_tokens_details");
    writer.StartObject();
    writer.String("cached_tokens");
    writer.Uint64(static_cast<uint64_t>(usage.cachedPromptTokens));
    writer.EndObject();
    writer.String("output_tokens");
    writer.Uint64(static_cast<uint64_t>(usage.completionTokens));
    // TODO: output_tokens_details.reasoning_tokens not supported
    writer.String("total_tokens");
    writer.Uint64(static_cast<uint64_t>(usage.calculateTotalTokens()));
    writer.EndObject();

    writer.EndObject();

    return buffer.GetString();
}

// --- Unary response serialization ---

std::string OpenAIResponsesHandler::serializeUnaryResponse(
    const std::vector<Delta>& deltas,
    ov::genai::GenerationFinishReason finishReason) {
    OVMS_PROFILE_FUNCTION();
    ParsedOutput parsedOutput = parsedOutputFromDeltas(deltas);
    return serializeUnaryResponseImpl({std::move(parsedOutput)}, finishReason, {});
}

std::string OpenAIResponsesHandler::serializeUnaryResponse(
    const std::vector<std::vector<Delta>>& allDeltas,
    const std::vector<ov::genai::GenerationFinishReason>& finishReasons,
    const std::vector<UnaryChoiceLogprobs>& logprobData) {
    OVMS_PROFILE_FUNCTION();
    std::vector<ParsedOutput> parsedOutputs;
    std::vector<std::vector<TokenLogprob>> logprobs;
    parsedOutputs.reserve(allDeltas.size());
    for (size_t i = 0; i < allDeltas.size(); ++i) {
        parsedOutputs.push_back(parsedOutputFromDeltas(allDeltas[i]));
        if (request.logprobschat && i < logprobData.size())
            logprobs.push_back(toTokenLogprobs(logprobData[i]));
    }
    const ov::genai::GenerationFinishReason finishReason = [&]() {
        for (const auto& fr : finishReasons) {
            if (fr == ov::genai::GenerationFinishReason::LENGTH) {
                return fr;
            }
        }
        return finishReasons.empty() ? ov::genai::GenerationFinishReason::STOP : finishReasons[0];
    }();
    return serializeUnaryResponseImpl(parsedOutputs, finishReason, logprobs);
}

// --- Streaming event building blocks ---

void OpenAIResponsesHandler::writeEventHeader(Writer<StringBuffer>& writer, const char* eventType) {
    writer.StartObject();
    writer.String("type");
    writer.String(eventType);
    writer.String("sequence_number");
    writer.Uint64(responsesState.sequenceNumber++);
}

void OpenAIResponsesHandler::writeContentLocation(Writer<StringBuffer>& writer, const std::string& itemId, uint64_t outputIndex) {
    writer.String("output_index");
    writer.Uint64(outputIndex);
    writer.String("content_index");
    writer.Uint64(0);
    writer.String("item_id");
    writer.String(itemId.c_str());
}

void OpenAIResponsesHandler::writeReasoningLocation(Writer<StringBuffer>& writer, const std::string& itemId) {
    writer.String("output_index");
    writer.Uint64(0);
    writer.String("summary_index");
    writer.Uint64(0);
    writer.String("item_id");
    writer.String(itemId.c_str());
}

// --- Individual streaming event serializers ---

std::string OpenAIResponsesHandler::serializeOutputItemAddedEvent(const std::string& outputItemId, uint64_t outputIndex) {
    StringBuffer buffer;
    Writer<StringBuffer> writer(buffer);
    const std::optional<Document> noSerializedLogprobs;
    writeEventHeader(writer, "response.output_item.added");
    writer.String("output_index");
    writer.Uint64(outputIndex);
    writer.String("item");
    serializeOutputItem(writer, outputItemId, "", "in_progress", noSerializedLogprobs);
    writer.EndObject();
    return buffer.GetString();
}

std::string OpenAIResponsesHandler::serializeContentPartAddedEvent(const std::string& outputItemId, uint64_t outputIndex) {
    StringBuffer buffer;
    Writer<StringBuffer> writer(buffer);
    const std::optional<Document> noSerializedLogprobs;
    writeEventHeader(writer, "response.content_part.added");
    writeContentLocation(writer, outputItemId, outputIndex);
    writer.String("part");
    serializeTextPart(writer, "", nullptr, noSerializedLogprobs);
    writer.EndObject();
    return buffer.GetString();
}

std::string OpenAIResponsesHandler::serializeOutputTextDeltaEvent(const std::string& outputItemId, const ContentDelta& delta, uint64_t outputIndex) {
    StringBuffer buffer;
    Writer<StringBuffer> writer(buffer);
    const std::optional<Document> noSerializedLogprobs;
    writeEventHeader(writer, "response.output_text.delta");
    writeContentLocation(writer, outputItemId, outputIndex);
    writer.String("delta");
    writer.String(delta.text.c_str());
    if (request.logprobschat) {
        writer.String("logprobs");
        writeLogprobs(writer, delta.logprobs, noSerializedLogprobs);
    }
    writer.EndObject();
    return buffer.GetString();
}

std::string OpenAIResponsesHandler::serializeOutputTextDoneEvent(const std::string& outputItemId, uint64_t outputIndex, const std::optional<Document>& serializedLogprobs) {
    StringBuffer buffer;
    Writer<StringBuffer> writer(buffer);
    writeEventHeader(writer, "response.output_text.done");
    writeContentLocation(writer, outputItemId, outputIndex);
    writer.String("text");
    writer.String(responsesState.outputText.c_str());
    if (request.logprobschat) {
        writer.String("logprobs");
        writeLogprobs(writer, responsesState.logprobs, serializedLogprobs);
    }
    writer.EndObject();
    return buffer.GetString();
}

std::string OpenAIResponsesHandler::serializeContentPartDoneEvent(const std::string& outputItemId, uint64_t outputIndex, const std::optional<Document>& serializedLogprobs) {
    StringBuffer buffer;
    Writer<StringBuffer> writer(buffer);
    writeEventHeader(writer, "response.content_part.done");
    writeContentLocation(writer, outputItemId, outputIndex);
    writer.String("part");
    serializeTextPart(writer, responsesState.outputText, request.logprobschat ? &responsesState.logprobs : nullptr, serializedLogprobs);
    writer.EndObject();
    return buffer.GetString();
}

std::string OpenAIResponsesHandler::serializeOutputItemDoneEvent(const std::string& outputItemId, ov::genai::GenerationFinishReason finishReason, uint64_t outputIndex, const std::optional<Document>& serializedLogprobs) {
    const std::string itemStatus = (finishReason == ov::genai::GenerationFinishReason::LENGTH) ? "incomplete" : "completed";
    StringBuffer buffer;
    Writer<StringBuffer> writer(buffer);
    writeEventHeader(writer, "response.output_item.done");
    writer.String("output_index");
    writer.Uint64(outputIndex);
    writer.String("item");
    serializeOutputItem(writer, outputItemId, responsesState.outputText, itemStatus, serializedLogprobs);
    writer.EndObject();
    return buffer.GetString();
}

std::string OpenAIResponsesHandler::serializeCompletedEvent(const std::string& responseId, int64_t createdAt, ov::genai::GenerationFinishReason finishReason, const std::optional<Document>& serializedLogprobs) {
    const bool isIncomplete = (finishReason == ov::genai::GenerationFinishReason::LENGTH);
    const std::string responseStatus = isIncomplete ? "incomplete" : "completed";
    const char* eventType = isIncomplete ? "response.incomplete" : "response.completed";
    std::optional<std::string> incompleteReason = isIncomplete ? std::optional<std::string>("max_tokens") : std::nullopt;
    StringBuffer buffer;
    Writer<StringBuffer> writer(buffer);
    writeEventHeader(writer, eventType);
    writer.String("response");
    serializeResponseObject(writer, responseId, createdAt, responseStatus, responsesState.outputText, true, serializedLogprobs, incompleteReason);
    writer.EndObject();
    return buffer.GetString();
}

std::string OpenAIResponsesHandler::serializeFailedEventBody(const std::string& responseId, int64_t createdAt, const std::string& errorMessage, ResponsesErrorCode errorCode) {
    StringBuffer buffer;
    Writer<StringBuffer> writer(buffer);
    const std::optional<Document> noSerializedLogprobs;
    writeEventHeader(writer, "response.failed");
    writer.String("response");
    serializeResponseObject(writer, responseId, createdAt, "failed", responsesState.outputText, false, noSerializedLogprobs,
        std::nullopt, errorMessage, errorCode);
    writer.EndObject();
    return buffer.GetString();
}

// --- Reasoning streaming event serializers ---

std::string OpenAIResponsesHandler::serializeReasoningOutputItemAddedEvent(const std::string& reasoningItemId) {
    StringBuffer buffer;
    Writer<StringBuffer> writer(buffer);
    writeEventHeader(writer, "response.output_item.added");
    writer.String("output_index");
    writer.Uint64(0);
    writer.String("item");
    writer.StartObject();
    writer.String("id");
    writer.String(reasoningItemId.c_str());
    writer.String("type");
    writer.String("reasoning");
    writer.String("summary");
    writer.StartArray();
    writer.EndArray();
    writer.EndObject();
    writer.EndObject();
    return buffer.GetString();
}

std::string OpenAIResponsesHandler::serializeReasoningSummaryPartAddedEvent(const std::string& reasoningItemId) {
    StringBuffer buffer;
    Writer<StringBuffer> writer(buffer);
    writeEventHeader(writer, "response.reasoning_summary_part.added");
    writeReasoningLocation(writer, reasoningItemId);
    writer.String("part");
    writer.StartObject();
    writer.String("type");
    writer.String("summary_text");
    writer.String("text");
    writer.String("");
    writer.EndObject();
    writer.EndObject();
    return buffer.GetString();
}

std::string OpenAIResponsesHandler::serializeReasoningSummaryTextDeltaEvent(const std::string& reasoningItemId, const std::string& delta) {
    StringBuffer buffer;
    Writer<StringBuffer> writer(buffer);
    writeEventHeader(writer, "response.reasoning_summary_text.delta");
    writeReasoningLocation(writer, reasoningItemId);
    writer.String("delta");
    writer.String(delta.c_str());
    writer.EndObject();
    return buffer.GetString();
}

std::string OpenAIResponsesHandler::serializeReasoningSummaryTextDoneEvent(const std::string& reasoningItemId) {
    StringBuffer buffer;
    Writer<StringBuffer> writer(buffer);
    writeEventHeader(writer, "response.reasoning_summary_text.done");
    writeReasoningLocation(writer, reasoningItemId);
    writer.String("text");
    writer.String(responsesState.reasoningText.c_str());
    writer.EndObject();
    return buffer.GetString();
}

std::string OpenAIResponsesHandler::serializeReasoningSummaryPartDoneEvent(const std::string& reasoningItemId) {
    StringBuffer buffer;
    Writer<StringBuffer> writer(buffer);
    writeEventHeader(writer, "response.reasoning_summary_part.done");
    writeReasoningLocation(writer, reasoningItemId);
    writer.String("part");
    writer.StartObject();
    writer.String("type");
    writer.String("summary_text");
    writer.String("text");
    writer.String(responsesState.reasoningText.c_str());
    writer.EndObject();
    writer.EndObject();
    return buffer.GetString();
}

std::string OpenAIResponsesHandler::serializeReasoningOutputItemDoneEvent(const std::string& reasoningItemId) {
    StringBuffer buffer;
    Writer<StringBuffer> writer(buffer);
    writeEventHeader(writer, "response.output_item.done");
    writer.String("output_index");
    writer.Uint64(0);
    writer.String("item");
    writer.StartObject();
    writer.String("id");
    writer.String(reasoningItemId.c_str());
    writer.String("type");
    writer.String("reasoning");
    writer.String("summary");
    writer.StartArray();
    writer.StartObject();
    writer.String("type");
    writer.String("summary_text");
    writer.String("text");
    writer.String(responsesState.reasoningText.c_str());
    writer.EndObject();
    writer.EndArray();
    writer.EndObject();
    writer.EndObject();
    return buffer.GetString();
}

// --- Function call streaming event serializers ---

std::string OpenAIResponsesHandler::serializeFunctionCallOutputItemAddedEvent(const ToolCall& toolCall, uint64_t outputIndex) {
    StringBuffer buffer;
    Writer<StringBuffer> writer(buffer);
    writeEventHeader(writer, "response.output_item.added");
    writer.String("output_index");
    writer.Uint64(outputIndex);
    writer.String("item");
    writer.StartObject();
    writer.String("id");
    writer.String(toolCall.id.c_str());
    writer.String("type");
    writer.String("function_call");
    writer.String("status");
    writer.String("in_progress");
    writer.String("call_id");
    writer.String(toolCall.id.c_str());
    writer.String("name");
    writer.String(toolCall.name.c_str());
    writer.String("arguments");
    writer.String("");
    writer.EndObject();
    writer.EndObject();
    return buffer.GetString();
}

std::string OpenAIResponsesHandler::serializeFunctionCallArgumentsDeltaEvent(const std::string& callId, const std::string& delta, uint64_t outputIndex) {
    StringBuffer buffer;
    Writer<StringBuffer> writer(buffer);
    writeEventHeader(writer, "response.function_call_arguments.delta");
    writer.String("item_id");
    writer.String(callId.c_str());
    writer.String("output_index");
    writer.Uint64(outputIndex);
    writer.String("call_id");
    writer.String(callId.c_str());
    writer.String("delta");
    writer.String(delta.c_str());
    writer.EndObject();
    return buffer.GetString();
}

std::string OpenAIResponsesHandler::serializeFunctionCallArgumentsDoneEvent(const ToolCall& toolCall, uint64_t outputIndex) {
    StringBuffer buffer;
    Writer<StringBuffer> writer(buffer);
    writeEventHeader(writer, "response.function_call_arguments.done");
    writer.String("item_id");
    writer.String(toolCall.id.c_str());
    writer.String("output_index");
    writer.Uint64(outputIndex);
    writer.String("call_id");
    writer.String(toolCall.id.c_str());
    writer.String("arguments");
    writer.String(toolCall.arguments.c_str());
    writer.EndObject();
    return buffer.GetString();
}

std::string OpenAIResponsesHandler::serializeFunctionCallOutputItemDoneEvent(const ToolCall& toolCall, ov::genai::GenerationFinishReason finishReason, uint64_t outputIndex) {
    const std::string itemStatus = (finishReason == ov::genai::GenerationFinishReason::LENGTH) ? "incomplete" : "completed";
    StringBuffer buffer;
    Writer<StringBuffer> writer(buffer);
    writeEventHeader(writer, "response.output_item.done");
    writer.String("output_index");
    writer.Uint64(outputIndex);
    writer.String("item");
    writer.StartObject();
    writer.String("id");
    writer.String(toolCall.id.c_str());
    writer.String("type");
    writer.String("function_call");
    writer.String("status");
    writer.String(itemStatus.c_str());
    writer.String("call_id");
    writer.String(toolCall.id.c_str());
    writer.String("name");
    writer.String(toolCall.name.c_str());
    writer.String("arguments");
    writer.String(toolCall.arguments.c_str());
    writer.EndObject();
    writer.EndObject();
    return buffer.GetString();
}

// --- Audio streaming event serializers ---

std::string OpenAIResponsesHandler::serializeAudioDeltaEvent(const std::string& audioB64) {
    StringBuffer buffer;
    Writer<StringBuffer> writer(buffer);
    writeEventHeader(writer, "response.audio.delta");
    writer.String("delta");
    writer.String(audioB64.c_str());
    writer.EndObject();
    return buffer.GetString();
}

// --- Per-delta-type event composition for serializeStreamingChunk ---

void OpenAIResponsesHandler::appendAudioDeltaEvents(const AudioDelta& d, std::vector<std::string>& events) {
    events.emplace_back(serializeAudioDeltaEvent(d.base64));
}

void OpenAIResponsesHandler::appendReasoningDeltaEvents(const ReasoningDelta& d, std::vector<std::string>& events, const std::string& reasoningItemId) {
    if (!responsesState.reasoningInitialized) {
        events.emplace_back(serializeReasoningOutputItemAddedEvent(reasoningItemId));
        events.emplace_back(serializeReasoningSummaryPartAddedEvent(reasoningItemId));
        responsesState.reasoningInitialized = true;
    }
    responsesState.reasoningText += d.text;
    events.emplace_back(serializeReasoningSummaryTextDeltaEvent(reasoningItemId, d.text));
}

void OpenAIResponsesHandler::appendContentDeltaEvents(const ContentDelta& d, std::vector<std::string>& events, const std::string& outputItemId, const std::string& reasoningItemId) {
    // Text-less deltas only carry logprobs of tokens adding no text (e.g. a final special token);
    // they belong to an already started message.
    if (d.text.empty() && (d.logprobs.empty() || !responsesState.messageInitialized)) {
        return;
    }
    if (responsesState.reasoningInitialized && !responsesState.reasoningCompleted) {
        events.emplace_back(serializeReasoningSummaryTextDoneEvent(reasoningItemId));
        events.emplace_back(serializeReasoningSummaryPartDoneEvent(reasoningItemId));
        events.emplace_back(serializeReasoningOutputItemDoneEvent(reasoningItemId));
        responsesState.reasoningCompleted = true;
    }
    const uint64_t msgIdx = responsesState.messageOutputIndex.value_or(responsesState.nextOutputIndex());
    if (!responsesState.messageInitialized) {
        responsesState.messageOutputIndex = msgIdx;
        events.emplace_back(serializeOutputItemAddedEvent(outputItemId, msgIdx));
        events.emplace_back(serializeContentPartAddedEvent(outputItemId, msgIdx));
        responsesState.messageInitialized = true;
    }
    responsesState.outputText += d.text;
    if (request.logprobschat)
        responsesState.logprobs.insert(responsesState.logprobs.end(), d.logprobs.begin(), d.logprobs.end());
    events.emplace_back(serializeOutputTextDeltaEvent(outputItemId, d, msgIdx));
}

void OpenAIResponsesHandler::appendToolCallDeltaEvents(const ToolCallDelta& d, std::vector<std::string>& events, const std::string& reasoningItemId) {
    if (responsesState.reasoningInitialized && !responsesState.reasoningCompleted) {
        events.emplace_back(serializeReasoningSummaryTextDoneEvent(reasoningItemId));
        events.emplace_back(serializeReasoningSummaryPartDoneEvent(reasoningItemId));
        events.emplace_back(serializeReasoningOutputItemDoneEvent(reasoningItemId));
        responsesState.reasoningCompleted = true;
    }
    if (d.name) {
        while (static_cast<int>(responsesState.toolCalls.size()) <= d.index) {
            responsesState.toolCalls.push_back(ToolCall{});
            responsesState.toolCallOutputIndices.push_back(responsesState.nextOutputIndex());
        }
    }
    const uint64_t tcOutputIdx = responsesState.toolCallOutputIndex(static_cast<size_t>(d.index));
    if (d.name) {
        responsesState.toolCalls[d.index].id = d.id ? *d.id : "";
        responsesState.toolCalls[d.index].name = *d.name;
        responsesState.toolCalls[d.index].arguments = "";
        events.emplace_back(serializeFunctionCallOutputItemAddedEvent(responsesState.toolCalls[d.index], tcOutputIdx));
    }
    if (!d.arguments.empty() && static_cast<int>(responsesState.toolCalls.size()) > d.index) {
        responsesState.toolCalls[d.index].arguments += d.arguments;
        events.emplace_back(serializeFunctionCallArgumentsDeltaEvent(responsesState.toolCalls[d.index].id, d.arguments, tcOutputIdx));
    }
}

// --- Top-level streaming methods ---

std::string OpenAIResponsesHandler::serializeStreamingCreatedEvent() {
    if (responsesState.createdSent) {
        return "";
    }
    responsesState.createdSent = true;
    const auto createdAt = std::chrono::duration_cast<std::chrono::seconds>(created.time_since_epoch()).count();
    const std::string responseId = "resp-" + std::to_string(createdAt);
    StringBuffer buffer;
    Writer<StringBuffer> writer(buffer);
    const std::optional<Document> noSerializedLogprobs;
    writeEventHeader(writer, "response.created");
    writer.String("response");
    serializeResponseObject(writer, responseId, createdAt, "in_progress", "", false, noSerializedLogprobs);
    writer.EndObject();
    return buffer.GetString();
}

std::string OpenAIResponsesHandler::serializeStreamingInProgressEvent() {
    if (responsesState.inProgressSent) {
        return "";
    }
    responsesState.inProgressSent = true;
    const auto createdAt = std::chrono::duration_cast<std::chrono::seconds>(created.time_since_epoch()).count();
    const std::string responseId = "resp-" + std::to_string(createdAt);
    StringBuffer buffer;
    Writer<StringBuffer> writer(buffer);
    const std::optional<Document> noSerializedLogprobs;
    writeEventHeader(writer, "response.in_progress");
    writer.String("response");
    serializeResponseObject(writer, responseId, createdAt, "in_progress", "", false, noSerializedLogprobs);
    writer.EndObject();
    return buffer.GetString();
}

std::string OpenAIResponsesHandler::serializeStreamingChunk(Delta delta, ov::genai::GenerationFinishReason finishReason) {
    OVMS_PROFILE_FUNCTION();
    const auto createdAt = std::chrono::duration_cast<std::chrono::seconds>(created.time_since_epoch()).count();
    const std::string responseId = "resp-" + std::to_string(createdAt);
    const std::string outputItemId = OUTPUT_ITEM_ID;
    const std::string reasoningItemId = REASONING_ITEM_ID;

    std::vector<std::string> events;
    // Fallback: emit any lifecycle events not yet sent (methods are idempotent)
    std::string createdEvent = serializeStreamingCreatedEvent();
    if (!createdEvent.empty()) {
        events.emplace_back(std::move(createdEvent));
    }
    std::string inProgressEvent = serializeStreamingInProgressEvent();
    if (!inProgressEvent.empty()) {
        events.emplace_back(std::move(inProgressEvent));
    }

    std::visit(overloaded{
                   [&](const AudioDelta& d) { appendAudioDeltaEvents(d, events); },
                   [&](const ReasoningDelta& d) { appendReasoningDeltaEvents(d, events, reasoningItemId); },
                   [&](const ContentDelta& d) { appendContentDeltaEvents(d, events, outputItemId, reasoningItemId); },
                   [&](const ToolCallDelta& d) { appendToolCallDeltaEvents(d, events, reasoningItemId); },
                   [&](const FinishDelta&) {},
               },
        delta);

    if (finishReason != ov::genai::GenerationFinishReason::NONE) {
        std::optional<Document> serializedLogprobs;
        if (responsesState.messageInitialized && request.logprobschat) {
            serializedLogprobs.emplace(serializeTokenLogprobs(responsesState.logprobs));
        }
        // Close any open reasoning that wasn't closed by content transition
        if (responsesState.reasoningInitialized && !responsesState.reasoningCompleted) {
            events.emplace_back(serializeReasoningSummaryTextDoneEvent(reasoningItemId));
            events.emplace_back(serializeReasoningSummaryPartDoneEvent(reasoningItemId));
            events.emplace_back(serializeReasoningOutputItemDoneEvent(reasoningItemId));
            responsesState.reasoningCompleted = true;
        }
        // Emit done events for any streaming tool calls
        if (!responsesState.toolCalls.empty()) {
            for (size_t i = 0; i < responsesState.toolCalls.size(); ++i) {
                const uint64_t tcOutputIdx = responsesState.toolCallOutputIndex(i);
                events.emplace_back(serializeFunctionCallArgumentsDoneEvent(responsesState.toolCalls[i], tcOutputIdx));
                events.emplace_back(serializeFunctionCallOutputItemDoneEvent(responsesState.toolCalls[i], finishReason, tcOutputIdx));
            }
        }
        if (responsesState.messageInitialized) {
            const uint64_t msgIdx = responsesState.messageOutputIndex.value();
            events.emplace_back(serializeOutputTextDoneEvent(outputItemId, msgIdx, serializedLogprobs));
            events.emplace_back(serializeContentPartDoneEvent(outputItemId, msgIdx, serializedLogprobs));
            events.emplace_back(serializeOutputItemDoneEvent(outputItemId, finishReason, msgIdx, serializedLogprobs));
        }
        events.emplace_back(serializeCompletedEvent(responseId, createdAt, finishReason, serializedLogprobs));
    }

    return joinServerSideEvents(events);
}

std::string OpenAIResponsesHandler::serializeFailedEvent(const std::string& errorMessage, ResponsesErrorCode errorCode) {
    const auto createdAt = std::chrono::duration_cast<std::chrono::seconds>(created.time_since_epoch()).count();
    const std::string responseId = "resp-" + std::to_string(createdAt);

    std::vector<std::string> events;
    // Emit any lifecycle events not yet sent (methods are idempotent)
    std::string createdEvent = serializeStreamingCreatedEvent();
    if (!createdEvent.empty()) {
        events.emplace_back(std::move(createdEvent));
    }
    std::string inProgressEvent = serializeStreamingInProgressEvent();
    if (!inProgressEvent.empty()) {
        events.emplace_back(std::move(inProgressEvent));
    }

    events.emplace_back(serializeFailedEventBody(responseId, createdAt, errorMessage, errorCode));

    return joinServerSideEvents(events);
}

std::string OpenAIResponsesHandler::serializeStreamingUsageChunk() {
    return "";
}

std::string OpenAIResponsesHandler::serializeStreamingHandshakeChunk() {
    return "";
}

}  // namespace ovms
