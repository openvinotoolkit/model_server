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

#include "generation_config_builder.hpp"

#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "src/port/rapidjson_document.hpp"
#include "src/utils/rapidjson_utils.hpp"

namespace ovms {

namespace {

using SOC = ov::genai::StructuredOutputConfig;

const std::string TOOL_CALL_START_TAG = "<|tool_call_start|>";
const std::string TOOL_CALL_END_TAG = "<|tool_call_end|>";
const std::string SEPARATOR = ", ";

struct Argument {
    std::string name;
    std::string valueSchema;
    bool required;
};

// Names are emitted directly, so they cannot contain characters the LFM2 parser splits on.
bool isEncodableName(const std::string& name) {
    return !name.empty() && name.find_first_of("=,()[]{}\"' \t\r\n") == std::string::npos;
}

bool startsWith(const std::string& text, const std::string& prefix) {
    return text.compare(0, prefix.size(), prefix) == 0;
}

// Local references resolve against the whole parameters schema; after splitting, only those into copied root definitions keep their target.
// Only schema locations are visited, so literal data such as const or enum values is never mistaken for a reference.
bool hasLocalReferenceOutsideDefinitions(const rapidjson::Value& schema) {
    static const std::unordered_set<std::string> subschemaKeywords{
        "items", "additionalItems", "additionalProperties", "not", "if", "then", "else", "contains", "propertyNames", "unevaluatedItems", "unevaluatedProperties"};
    static const std::unordered_set<std::string> subschemaListKeywords{"allOf", "anyOf", "oneOf", "prefixItems", "items"};
    static const std::unordered_set<std::string> subschemaMapKeywords{"properties", "patternProperties", "dependentSchemas", "$defs", "definitions"};
    if (!schema.IsObject()) {
        return false;
    }
    for (const auto& member : schema.GetObject()) {
        const std::string keyword = member.name.GetString();
        const rapidjson::Value& value = member.value;
        if (keyword == "$ref" && value.IsString()) {
            const std::string reference = value.GetString();
            if (startsWith(reference, "#") && !startsWith(reference, "#/$defs/") && !startsWith(reference, "#/definitions/")) {
                return true;
            }
        }
        if (subschemaKeywords.count(keyword) > 0 && hasLocalReferenceOutsideDefinitions(value)) {
            return true;
        }
        if (value.IsArray() && subschemaListKeywords.count(keyword) > 0) {
            for (const auto& subschema : value.GetArray()) {
                if (hasLocalReferenceOutsideDefinitions(subschema)) {
                    return true;
                }
            }
        }
        if (value.IsObject() && subschemaMapKeywords.count(keyword) > 0) {
            for (const auto& entry : value.GetObject()) {
                if (hasLocalReferenceOutsideDefinitions(entry.value)) {
                    return true;
                }
            }
        }
    }
    return false;
}

std::vector<Argument> getArguments(const std::string& toolName, const std::string& parametersSchema) {
    static const std::unordered_set<std::string> supportedKeywords{
        "type", "properties", "required", "additionalProperties", "title", "description", "$schema", "$id", "$defs", "definitions"};
    const std::string context = " in parameters of tool: " + toolName;
    rapidjson::Document schema;
    schema.Parse(parametersSchema.c_str());
    if (schema.HasParseError() || !schema.IsObject()) {
        throw std::invalid_argument("LFM2 tool guidance requires an object schema" + context);
    }
    for (const auto& member : schema.GetObject()) {
        if (supportedKeywords.count(member.name.GetString()) == 0) {
            throw std::invalid_argument("LFM2 tool guidance does not support the \"" + std::string(member.name.GetString()) + "\" keyword" + context);
        }
    }
    if (schema.HasMember("type") && !(schema["type"].IsString() && std::string(schema["type"].GetString()) == "object")) {
        throw std::invalid_argument("LFM2 tool guidance requires type \"object\"" + context);
    }
    for (const char* definitionsKeyword : {"$defs", "definitions"}) {
        if (schema.HasMember(definitionsKeyword) && schema[definitionsKeyword].IsObject()) {
            for (const auto& definition : schema[definitionsKeyword].GetObject()) {
                if (hasLocalReferenceOutsideDefinitions(definition.value)) {
                    throw std::invalid_argument("LFM2 tool guidance cannot preserve local references in \"" + std::string(definitionsKeyword) + "\"" + context);
                }
            }
        }
    }
    std::unordered_set<std::string> requiredNames;
    if (schema.HasMember("required")) {
        if (!schema["required"].IsArray()) {
            throw std::invalid_argument("LFM2 tool guidance requires \"required\" to be an array" + context);
        }
        for (const auto& name : schema["required"].GetArray()) {
            if (!name.IsString()) {
                throw std::invalid_argument("LFM2 tool guidance requires \"required\" to list names" + context);
            }
            requiredNames.insert(name.GetString());
        }
    }
    std::vector<Argument> arguments;
    if (schema.HasMember("properties")) {
        if (!schema["properties"].IsObject()) {
            throw std::invalid_argument("LFM2 tool guidance requires \"properties\" to be an object" + context);
        }
        auto& allocator = schema.GetAllocator();
        for (auto& property : schema["properties"].GetObject()) {
            const std::string name = property.name.GetString();
            if (!isEncodableName(name)) {
                throw std::invalid_argument("LFM2 tool guidance cannot encode argument name \"" + name + "\"" + context);
            }
            const bool required = requiredNames.erase(name) > 0;
            if (property.value.IsFalse()) {
                if (required) {
                    throw std::invalid_argument("LFM2 tool guidance cannot satisfy required argument \"" + name + "\"" + context);
                }
                continue;
            }
            if (!property.value.IsObject() && !property.value.IsTrue()) {
                throw std::invalid_argument("LFM2 tool guidance requires a schema for argument \"" + name + "\"" + context);
            }
            if (property.value.IsObject()) {
                const bool declaresOwnReferenceRoot = property.value.HasMember("$defs") || property.value.HasMember("definitions") || property.value.HasMember("$id");
                if (declaresOwnReferenceRoot || hasLocalReferenceOutsideDefinitions(property.value)) {
                    throw std::invalid_argument("LFM2 tool guidance cannot preserve local references of argument \"" + name + "\"" + context);
                }
                for (const char* definitionsKeyword : {"$defs", "definitions"}) {
                    if (schema.HasMember(definitionsKeyword)) {
                        property.value.AddMember(rapidjson::Value(definitionsKeyword, allocator), rapidjson::Value(schema[definitionsKeyword], allocator), allocator);
                    }
                }
            }
            arguments.push_back({name, valueToString(property.value), required});
        }
    }
    if (!requiredNames.empty()) {
        throw std::invalid_argument("LFM2 tool guidance requires a property schema for required argument \"" + *requiredNames.begin() + "\"" + context);
    }
    return arguments;
}

// XGrammar rejects empty const_string and regex formats, so an empty match needs EBNF.
SOC::StructuralTag emptyMatch() {
    return SOC::EBNF(R"(root ::= "")");
}

SOC::StructuralTag argumentEntry(const Argument& argument, bool followsAnotherArgument) {
    return std::make_shared<SOC::Concat>(
        SOC::ConstString((followsAnotherArgument ? SEPARATOR : "") + argument.name + "="),
        SOC::JSONSchema(argument.valueSchema));
}

// A value grammar is the json_schema rule constraining one argument's value (the part after "name=").
// Bounds grammar size: every optional argument before the first required one repeats the rest of the argument list,
// so a tool with no required arguments can have at most 44 (44 * 45 / 2 = 990 value grammars).
constexpr size_t MAX_ARGUMENT_VALUE_GRAMMARS_PER_TOOL = 1024;

// Arguments follow declared order; each optional argument before the first required one may start the call.
SOC::StructuralTag argumentList(const std::string& toolName, const std::vector<Argument>& arguments) {
    size_t firstRequired = 0;
    while (firstRequired < arguments.size() && !arguments[firstRequired].required) {
        ++firstRequired;
    }
    size_t valueGrammars = 0;
    for (size_t first = 0; first <= firstRequired && first < arguments.size(); ++first) {
        valueGrammars += arguments.size() - first;
    }
    if (valueGrammars > MAX_ARGUMENT_VALUE_GRAMMARS_PER_TOOL) {
        throw std::invalid_argument("LFM2 tool guidance cannot guide tool \"" + toolName + "\": too many optional arguments before the first required one");
    }
    const SOC::StructuralTag empty = emptyMatch();
    std::vector<SOC::StructuralTag> followingEntries;
    followingEntries.reserve(arguments.size());
    for (const auto& argument : arguments) {
        SOC::StructuralTag entry = argumentEntry(argument, true);
        followingEntries.push_back(argument.required ? entry : SOC::StructuralTag(std::make_shared<SOC::Union>(entry, empty)));
    }
    const auto listStartingAt = [&](size_t first) {
        std::vector<SOC::StructuralTag> elements{argumentEntry(arguments[first], false)};
        elements.insert(elements.end(), followingEntries.begin() + first + 1, followingEntries.end());
        return elements.size() == 1 ? elements.front() : SOC::StructuralTag(std::make_shared<SOC::Concat>(elements));
    };
    SOC::StructuralTag list = firstRequired == arguments.size() ? empty : listStartingAt(firstRequired);
    for (size_t first = firstRequired; first-- > 0;) {
        list = std::make_shared<SOC::Union>(listStartingAt(first), list);
    }
    return list;
}

}  // namespace

void Lfm2GenerationConfigBuilder::applyToolGuidance(const PreparedToolInputs& requestOptions, const ModelGenerationContext& generationContext) {
    auto calls = std::make_shared<SOC::TagsWithSeparator>();
    calls->separator = SEPARATOR;
    calls->at_least_one = true;
    calls->stop_after_first = requiresNamedToolCall(requestOptions);
    for (const auto& [name, schema] : requestOptions.schemas) {
        if (!isEncodableName(name)) {
            throw std::invalid_argument("LFM2 tool guidance cannot encode tool name \"" + name + "\"");
        }
        calls->tags.emplace_back(name + "(", argumentList(name, getArguments(name, schema)), ")");
    }
    auto tags = std::make_shared<SOC::TriggeredTags>();
    tags->triggers.push_back(TOOL_CALL_START_TAG);
    tags->tags.emplace_back(TOOL_CALL_START_TAG + "[", calls, "]" + TOOL_CALL_END_TAG);
    setToolGrammar(requestOptions, tags, generationContext);
}

}  // namespace ovms
