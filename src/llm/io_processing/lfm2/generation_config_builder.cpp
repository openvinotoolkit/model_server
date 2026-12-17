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
#include "src/port/rapidjson_stringbuffer.hpp"
#include "src/port/rapidjson_writer.hpp"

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
void validateName(const std::string& name, const std::string& kind) {
    if (name.empty() || name.find_first_of("=,()[]{}\"' \t\r\n") != std::string::npos) {
        throw std::invalid_argument("LFM2 tool guidance cannot encode " + kind + " name: \"" + name + "\"");
    }
}

std::string serialize(const rapidjson::Value& value) {
    rapidjson::StringBuffer buffer;
    rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
    value.Accept(writer);
    return buffer.GetString();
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
            validateName(name, "argument");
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
            // Each value is constrained separately, so local $ref targets must travel with it.
            for (const char* definitionsKeyword : {"$defs", "definitions"}) {
                if (property.value.IsObject() && schema.HasMember(definitionsKeyword) && !property.value.HasMember(definitionsKeyword)) {
                    property.value.AddMember(rapidjson::Value(definitionsKeyword, allocator), rapidjson::Value(schema[definitionsKeyword], allocator), allocator);
                }
            }
            arguments.push_back({name, serialize(property.value), required});
        }
    }
    if (!requiredNames.empty()) {
        throw std::invalid_argument("LFM2 tool guidance requires a property schema for required argument \"" + *requiredNames.begin() + "\"" + context);
    }
    return arguments;
}

SOC::StructuralTag nothing() {
    return SOC::EBNF(R"(root ::= "")");
}

SOC::StructuralTag argumentEntry(const Argument& argument, bool followsAnotherArgument) {
    return std::make_shared<SOC::Concat>(
        SOC::ConstString((followsAnotherArgument ? SEPARATOR : "") + argument.name + "="),
        SOC::JSONSchema(argument.valueSchema));
}

// Arguments follow declared order; optional ones before the first emitted argument add alternatives.
SOC::StructuralTag argumentList(const std::vector<Argument>& arguments, size_t firstEmitted) {
    if (firstEmitted == arguments.size()) {
        return nothing();
    }
    std::vector<SOC::StructuralTag> elements{argumentEntry(arguments[firstEmitted], false)};
    for (size_t index = firstEmitted + 1; index < arguments.size(); ++index) {
        SOC::StructuralTag entry = argumentEntry(arguments[index], true);
        elements.push_back(arguments[index].required ? entry : SOC::StructuralTag(std::make_shared<SOC::Union>(entry, nothing())));
    }
    SOC::StructuralTag list = elements.size() == 1 ? elements.front() : SOC::StructuralTag(std::make_shared<SOC::Concat>(elements));
    if (arguments[firstEmitted].required) {
        return list;
    }
    return std::make_shared<SOC::Union>(list, argumentList(arguments, firstEmitted + 1));
}

}  // namespace

void Lfm2GenerationConfigBuilder::applyToolGuidance(const PreparedToolInputs& requestOptions, const ModelGenerationContext& generationContext) {
    auto calls = std::make_shared<SOC::TagsWithSeparator>();
    calls->separator = SEPARATOR;
    calls->at_least_one = true;
    calls->stop_after_first = requiresNamedToolCall(requestOptions);
    for (const auto& [name, schema] : requestOptions.schemas) {
        validateName(name, "tool");
        calls->tags.emplace_back(name + "(", argumentList(getArguments(name, schema), 0), ")");
    }
    auto tags = std::make_shared<SOC::TriggeredTags>();
    tags->triggers.push_back(TOOL_CALL_START_TAG);
    tags->tags.emplace_back(TOOL_CALL_START_TAG + "[", calls, "]" + TOOL_CALL_END_TAG);
    setToolGrammar(requestOptions, tags, generationContext);
}

}  // namespace ovms
