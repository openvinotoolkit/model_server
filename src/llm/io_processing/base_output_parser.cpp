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

#include <openvino/genai/tokenizer.hpp>
#include <algorithm>
#include <string>
#include <optional>
#include <vector>

#include "base_output_parser.hpp"
#include "utils.hpp"

namespace ovms {

bool isSingleSpecialToken(ov::genai::Tokenizer& tokenizer, const std::string& tag) {
    if (tag.empty()) {
        return false;
    }
    const auto ids = tokenizer.encode(tag, ov::genai::add_special_tokens(false)).input_ids;
    if (ids.get_size() != 1) {
        return false;
    }
    return tokenizer.decode(std::vector<int64_t>{ids.data<int64_t>()[0]}, ov::genai::skip_special_tokens(true)).empty();
}

bool hasSingleSpecialTokenTags(ov::genai::Tokenizer& tokenizer, const OutputParsingConfig& config) {
    for (const auto* tags : {&config.startTags, &config.endTags}) {
        for (const auto& tag : *tags) {
            if (isSingleSpecialToken(tokenizer, tag)) {
                return true;
            }
        }
    }
    return false;
}

OutputParsingConfig withDetectedSpecialTokens(OutputParsingConfig config, std::optional<bool> tagsAreSpecialTokens) {
     if (!tagsAreSpecialTokens.value_or(false) || (config.needsSpecialTokens && config.defaultDecodingWithSpecialTokens)) {
        return config;
    }
    config.needsSpecialTokens = true;
    for (const auto& tag : config.startTags) {
        if (std::find(config.tokenIdStartTags.begin(), config.tokenIdStartTags.end(), tag) == config.tokenIdStartTags.end()) {
            config.tokenIdStartTags.push_back(tag);
        }
    }
    return config;
}

ParametersTypeMap_t parseToolSchema(const rapidjson::Value& schema) {
    // Map each declared parameter name to its ParameterType from the tool's JSON schema.
    ParametersTypeMap_t result;
    if (!schema.IsObject()) {
        return result;
    }
    if (!schema.HasMember("properties") || !schema["properties"].IsObject()) {
        return result;
    }
    const rapidjson::Value& properties = schema["properties"];
    for (auto it = properties.MemberBegin(); it != properties.MemberEnd(); ++it) {
        if (!it->value.IsObject()) {
            continue;
        }
        if (!it->value.HasMember("type") || !it->value["type"].IsString()) {
            continue;
        }
        std::string paramName = it->name.GetString();
        std::string typeStr = it->value["type"].GetString();
        ParameterType type = ParameterType::UNKNOWN;
        if (typeStr == "string") {
            type = ParameterType::STRING;
        } else if (typeStr == "number" || typeStr == "integer") {
            type = ParameterType::NUMBER;
        } else if (typeStr == "boolean") {
            type = ParameterType::BOOLEAN;
        } else if (typeStr == "array") {
            type = ParameterType::ARRAY;
        } else if (typeStr == "object") {
            type = ParameterType::OBJECT;
        }
        result.emplace(paramName, type);
    }
    return result;
}

ToolsParameterTypeMap_t createToolsParametersTypesMap(const ToolsSchemas_t& toolsSchemas) {
    ToolsParameterTypeMap_t toolsParametersTypes;
    for (const auto& [toolName, toolSchemaWrapper] : toolsSchemas) {
        toolsParametersTypes.emplace(toolName, parseToolSchema(*toolSchemaWrapper.rapidjsonRepr));
    }
    return toolsParametersTypes;
}

std::string BaseOutputParser::buildParsingConfigStringRepresentation() const {
    std::string result = "StartTags: [";
    for (const auto& tag : parsingConfig.startTags) {
        result += tag + ", ";
    }
    result += "], EndTags: [";
    for (const auto& tag : parsingConfig.endTags) {
        result += tag + ", ";
    }
    result += "], UnknownPhaseStartTags: [";
    for (const auto& tag : parsingConfig.unknownPhaseStartTags) {
        result += tag + ", ";
    }
    result += "], PromptContinuationStartTags: [";
    for (const auto& tag : parsingConfig.promptContinuationStartTags) {
        result += tag + ", ";
    }
    result += "], ContentTagsToErase: [";
    for (const auto& tag : parsingConfig.stringsToErase) {
        result += tag + ", ";
    }
    result += "]";

    // Additionally include the resolved start token IDs and their corresponding tags in the string representation
    result += ", ResolvedStartTokenToTag: {";
    for (const auto& [tokenId, tag] : resolvedStartTokenToTag) {
        result += std::to_string(tokenId) + ": " + tag + ", ";
    }
    result += "}";

    result += ", ImplicitStart: " + std::string(implicitStart ? "true" : "false");
    result += ", NeedsSpecialTokens: " + std::string(parsingConfig.needsSpecialTokens ? "true" : "false");
    return result;
}

}  // namespace ovms
