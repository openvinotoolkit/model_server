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
#include <gtest/gtest.h>

#include "src/llm/io_processing/generation_config_builder.hpp"
#include "src/test/llm/generation_config_builders/tool_guidance_test_cases.hpp"

using namespace ovms;
using namespace ovms::test;

TEST(ToolGuidancePolicyTest, ExplicitChoicesRequireGuidanceBuilder) {
    const std::vector<ToolGuidanceInput> inputs{
        {ToolChoiceMode::Required, ServerGuidance::Disabled, PromptState::NotApplicable,
            {{"weather", weatherAndForecastArgumentsSchema}}, {}},
        {ToolChoiceMode::NamedFunction, ServerGuidance::Disabled, PromptState::NotApplicable,
            {{"weather", weatherAndForecastArgumentsSchema}}, "weather"},
    };
    for (const auto& input : inputs) {
        const OpenAIRequest request = makeToolGuidanceRequest(input);
        GenerationConfigBuilder configBuilder{{}, "lfm2", false, DecodingMethod::STANDARD};
        ov::genai::Tokenizer tokenizer;

        EXPECT_THROW(configBuilder.build(request, {}, "", tokenizer), ToolGuidanceRequestError);
    }
}

TEST(ToolGuidancePolicyTest, AutomaticChoiceWithoutGuidanceBuilderContinuesUnconstrained) {
    const ToolGuidanceInput input{ToolChoiceMode::Auto, ServerGuidance::Enabled, PromptState::NotApplicable,
        {{"weather", weatherAndForecastArgumentsSchema}}, {}};
    const OpenAIRequest request = makeToolGuidanceRequest(input);
    GenerationConfigBuilder configBuilder{{}, "lfm2", true, DecodingMethod::STANDARD};
    ov::genai::Tokenizer tokenizer;

    EXPECT_NO_THROW(configBuilder.build(request, {}, "", tokenizer));
    EXPECT_FALSE(configBuilder.getConfig().structured_output_config.has_value());
}

TEST(ToolGuidancePolicyTest, NoneDisablesGuidanceDespiteServerFlag) {
    const ToolGuidanceInput input{ToolChoiceMode::None, ServerGuidance::Enabled, PromptState::NotApplicable,
        {{"weather", weatherAndForecastArgumentsSchema}}, {}};
    const OpenAIRequest request = makeToolGuidanceRequest(input);
    GenerationConfigBuilder configBuilder{{}, "mistral", true, DecodingMethod::STANDARD};
    ov::genai::Tokenizer tokenizer;

    EXPECT_NO_THROW(configBuilder.build(request, {}, "", tokenizer));
    EXPECT_FALSE(configBuilder.getConfig().structured_output_config.has_value());
}

TEST(ToolGuidancePolicyTest, RejectsActiveGuidanceWithResponseFormat) {
    const ToolGuidanceInput input{ToolChoiceMode::Auto, ServerGuidance::Enabled, PromptState::NotApplicable,
        {{"weather", weatherAndForecastArgumentsSchema}}, {}};
    OpenAIRequest request = makeToolGuidanceRequest(input);
    request.responseFormat = "{}";
    GenerationConfigBuilder configBuilder{{}, "mistral", true, DecodingMethod::STANDARD};
    ov::genai::Tokenizer tokenizer;

    EXPECT_THROW(configBuilder.build(request, {}, "", tokenizer), ToolGuidanceRequestError);
}
