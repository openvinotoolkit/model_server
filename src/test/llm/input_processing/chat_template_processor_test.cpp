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

// Unit tests for ChatTemplateProcessor covering two orthogonal concerns:
//
//   1. Native tokenizer path            — useMinja=true, no Python required.
//      Uses GenAI's built-in minja (tokenizer.apply_chat_template).
//
//   2. Runtime PyJinja path             — useMinja=false with a prepared
//      runtime chat template. Loads libovmspython at test setup and drives
//      the same tokenizer/template through standard Python Jinja2.
//
// Each tokenizer-based group uses a different fixture:
//   - mzeglars/dummy-cyclic-gpt2-ov: a model WITH a chat template (positive tests).
//   - OpenVINO/bge-reranker-base-int8-ov: a model WITHOUT a chat template (negative
//                             test for the "Failed to apply chat template" path).
//
// Error path NOT covered here:
//   "Final prompt after applying chat template is empty"
//   — This safety net requires a model whose chat_template unconditionally
//     renders to an empty string, which is not present in our test fixtures.

#include <memory>
#include <string>
#include <iostream>
#include <fstream>

#include <gtest/gtest.h>
#include <openvino/genai/tokenizer.hpp>

#include "../../../llm/io_processing/input_processors/chat_template_processor.hpp"
#include "processor_test_utils.hpp"
#include "../../../llm/runtime_chat_template_runtime_loader.hpp"
#include "../../platform_utils.hpp"

namespace ovms {
namespace {

// Dummy model injects this default system turn when the first
// message role is not 'system' (from tokenizer_config.json chat_template).
constexpr const char* LLM_DEFAULT_SYSTEM = "<|im_start|>system\\n"
                                           "You are Dummy, a helpful AI assistant that explains what OpenVINO is to users.<|im_end|>\n";

static InputProcessorTestState makeChatRequest(ov::genai::ChatHistory history) {
    InputProcessorTestState req;
    req.request.input = std::move(history);
    return req;
}

// ---------------------------------------------------------------------------
// Fixture: mzeglars/dummy-cyclic-gpt2-ov (model WITH a chat template)
// ---------------------------------------------------------------------------

static std::unique_ptr<ov::genai::Tokenizer> sharedTokenizer;

class ChatTemplateProcessorTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        const std::string modelPath = getGenericFullPathForSrcTest(
            "/ovms/src/test/llm_testing/mzeglars/dummy-cyclic-gpt2-ov");
        sharedTokenizer = std::make_unique<ov::genai::Tokenizer>(modelPath);
        std::ifstream templateFile(modelPath + "/chat_template.jinja");
        ASSERT_TRUE(templateFile.is_open()) << "Failed to open chat_template.jinja in " << modelPath;
        const std::string chatTemplate{
            std::istreambuf_iterator<char>(templateFile), std::istreambuf_iterator<char>()};
        sharedTokenizer->set_chat_template(chatTemplate);
    }

    static void TearDownTestSuite() {
        sharedTokenizer.reset();
    }
};

// ---------------------------------------------------------------------------
// Positive tests
// ---------------------------------------------------------------------------

// The template injects a default system message when the first role is 'user',
// and appends the generation-prompt suffix ("<|im_start|>assistant\n").
TEST_F(ChatTemplateProcessorTest, TextMessage_DefaultSystemInjected_GenerationPromptAppended) {
    ov::genai::ChatHistory history;
    history.push_back({{"role", "user"}, {"content", "What is OpenVINO?"}});

    InputProcessorTestState req = makeChatRequest(std::move(history));
    ChatTemplateProcessor processor(*sharedTokenizer);
    const auto status = processor.process(req.request, req.pipelineInput);

    ASSERT_TRUE(status.ok()) << status.message();

    const std::string expected =
        std::string(LLM_DEFAULT_SYSTEM) +
        "User: What is OpenVINO?"
        "Assistant: ";
    EXPECT_EQ(req.pipelineInput.promptText, expected);
}

// An explicit 'system' message must suppress the template's default system
// injection and appear verbatim as the first turn.
TEST_F(ChatTemplateProcessorTest, ExplicitSystemMessage_SuppressesDefaultSystemInjection) {
    ov::genai::ChatHistory history;
    history.push_back({{"role", "system"}, {"content", "You are a custom assistant."}});
    history.push_back({{"role", "user"}, {"content", "Hello."}});

    InputProcessorTestState req = makeChatRequest(std::move(history));
    ChatTemplateProcessor processor(*sharedTokenizer);
    const auto status = processor.process(req.request, req.pipelineInput);

    ASSERT_TRUE(status.ok()) << status.message();

    const std::string expected =
        std::string(LLM_DEFAULT_SYSTEM) +
        "System: You are a custom assistant.\n"
        "User: Hello."
        "Assistant: ";
    EXPECT_EQ(req.pipelineInput.promptText, expected);
    EXPECT_EQ(req.pipelineInput.promptText.find("SmolLM"), std::string::npos)
        << "Default system injection must be absent when an explicit system message is provided";
}

// Every turn in a multi-turn conversation must appear in promptText in order.
TEST_F(ChatTemplateProcessorTest, MultiTurnConversation_AllTurnsRendered) {
    ov::genai::ChatHistory history;
    history.push_back({{"role", "system"}, {"content", "Be concise."}});
    history.push_back({{"role", "user"}, {"content", "First question."}});
    history.push_back({{"role", "assistant"}, {"content", "First answer."}});
    history.push_back({{"role", "user"}, {"content", "Second question."}});

    InputProcessorTestState req = makeChatRequest(std::move(history));
    ChatTemplateProcessor processor(*sharedTokenizer);
    const auto status = processor.process(req.request, req.pipelineInput);

    ASSERT_TRUE(status.ok()) << status.message();

    const std::string expected =
        std::string(LLM_DEFAULT_SYSTEM) +
        "System: Be concise.\n"
        "User: First question."
        "Assistant: First answer.\n"
        "User: Second question."
        "Assistant: ";
    EXPECT_EQ(req.pipelineInput.promptText, expected);
}

// add_generation_prompt=false (read out of chat_template_kwargs) must omit the
// trailing generation-prompt suffix while otherwise rendering normally.
TEST_F(ChatTemplateProcessorTest, AddGenerationPromptFalse_OmitsGenerationPromptSuffix) {
    ov::genai::ChatHistory history;
    history.push_back({{"role", "user"}, {"content", "What is OpenVINO?"}});
    history.set_extra_context(ov::genai::JsonContainer::from_json_string(R"({"add_generation_prompt": false})"));

    InputProcessorTestState req = makeChatRequest(std::move(history));
    ChatTemplateProcessor processor(*sharedTokenizer);
    const auto status = processor.process(req.request, req.pipelineInput);

    ASSERT_TRUE(status.ok()) << status.message();

    const std::string expected =
        std::string(LLM_DEFAULT_SYSTEM) +
        "User: What is OpenVINO?";
    EXPECT_EQ(req.pipelineInput.promptText, expected);
    EXPECT_EQ(req.pipelineInput.promptText.find("Assistant: "), std::string::npos)
        << "add_generation_prompt=false must omit the trailing generation prompt";
}

// A non-boolean add_generation_prompt must be rejected with a clear error
// instead of throwing an unhandled JsonContainer type-mismatch exception.
TEST_F(ChatTemplateProcessorTest, AddGenerationPromptNonBoolean_ReturnsInvalidArgument) {
    ov::genai::ChatHistory history;
    history.push_back({{"role", "user"}, {"content", "Hi."}});
    history.set_extra_context(ov::genai::JsonContainer::from_json_string(R"({"add_generation_prompt": "yes"})"));

    InputProcessorTestState req = makeChatRequest(std::move(history));
    ChatTemplateProcessor processor(*sharedTokenizer);
    const auto status = processor.process(req.request, req.pipelineInput);

    ASSERT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_NE(status.message().find("add_generation_prompt"), std::string::npos) << status.message();
}

// The processor must populate req.pipelineInput.promptText and leave the ChatHistory
// variant in req.request.input intact (it does not replace the input variant).
TEST_F(ChatTemplateProcessorTest, PromptTextPopulated_ChatHistoryVariantPreserved) {
    ov::genai::ChatHistory history;
    history.push_back({{"role", "user"}, {"content", "Hi."}});

    InputProcessorTestState req = makeChatRequest(std::move(history));
    ChatTemplateProcessor processor(*sharedTokenizer);
    const auto status = processor.process(req.request, req.pipelineInput);

    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_FALSE(req.pipelineInput.promptText.empty());
    EXPECT_TRUE(std::holds_alternative<ov::genai::ChatHistory>(req.request.input));
}

// A message with empty string content must still produce a non-empty prompt —
// the dummy model template wraps every turn with start/end tokens regardless of
// content length, so an empty content string does not trigger the empty-prompt
// safety net in ChatTemplateProcessor.
TEST_F(ChatTemplateProcessorTest, EmptyStringContent_TemplateStillProducesOutput) {
    ov::genai::ChatHistory history;
    history.push_back({{"role", "user"}, {"content", ""}});

    InputProcessorTestState req = makeChatRequest(std::move(history));
    ChatTemplateProcessor processor(*sharedTokenizer);
    const auto status = processor.process(req.request, req.pipelineInput);

    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_FALSE(req.pipelineInput.promptText.empty());
}

// ---------------------------------------------------------------------------
// Negative test — model WITHOUT a chat template
// (OpenVINO/bge-reranker-base-int8-ov has no chat_template specified anywhere)
// ChatTemplateProcessor must catch that exception and return kInvalidArgument.
// ---------------------------------------------------------------------------

TEST(ChatTemplateProcessorNoChatTemplateTest, TokenizerWithoutChatTemplate_ReturnsError) {
    const std::string path = getGenericFullPathForSrcTest(
        "/ovms/src/test/llm_testing/OpenVINO/bge-reranker-base-int8-ov");
    ov::genai::Tokenizer tokenizer(path);

    ov::genai::ChatHistory history;
    history.push_back({{"role", "user"}, {"content", "Hello."}});

    InputProcessorTestState req = makeChatRequest(std::move(history));
    ChatTemplateProcessor processor(tokenizer);
    const auto status = processor.process(req.request, req.pipelineInput);

    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(status.message(),
        "Failed to apply chat template. The model either does not have chat template or has an invalid one.");
    EXPECT_TRUE(req.pipelineInput.promptText.empty());
}

// ---------------------------------------------------------------------------
// Fixture: a custom template rendered through the Python Jinja runtime.
//
// ---------------------------------------------------------------------------

static std::unique_ptr<ov::genai::Tokenizer> pyJinjaTokenizer;
static std::unique_ptr<PreparedChatTemplateRuntime> sharedPreparedChatTemplateRuntime;

class ChatTemplateProcessorPyJinjaTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        const std::string modelsPath = getGenericFullPathForSrcTest(
            "/ovms/src/test/dummy/1");
        pyJinjaTokenizer = std::make_unique<ov::genai::Tokenizer>();
        sharedPreparedChatTemplateRuntime = std::make_unique<PreparedChatTemplateRuntime>();
        const std::string chatTemplate =
            "{% for message in messages %}[{{ message.role }}]{{ message.content }}{% endfor %}"
            "{% if add_generation_prompt %}[assistant]{% endif %}";
        std::string errorMessage;
        ASSERT_TRUE(sharedPreparedChatTemplateRuntime->prepare(modelsPath, chatTemplate, "", "", errorMessage))
            << errorMessage;
    }

    static void TearDownTestSuite() {
        sharedPreparedChatTemplateRuntime.reset();
        pyJinjaTokenizer.reset();
    }
};

TEST_F(ChatTemplateProcessorPyJinjaTest, TextMessage_CustomTemplate_GenerationPromptAppended) {
    ov::genai::ChatHistory history;
    history.push_back({{"role", "user"}, {"content", "What is OpenVINO?"}});

    InputProcessorTestState req = makeChatRequest(std::move(history));
    ChatTemplateProcessor processor(*pyJinjaTokenizer, sharedPreparedChatTemplateRuntime.get());
    const auto status = processor.process(req.request, req.pipelineInput);

    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_NE(req.pipelineInput.promptText.find("[user]"), std::string::npos) << req.pipelineInput.promptText;
    EXPECT_NE(req.pipelineInput.promptText.find("What is OpenVINO?"), std::string::npos) << req.pipelineInput.promptText;
    EXPECT_NE(req.pipelineInput.promptText.find("[assistant]"), std::string::npos)
        << "Trailing generation prompt expected in: " << req.pipelineInput.promptText;
}

TEST_F(ChatTemplateProcessorPyJinjaTest, ExplicitSystemMessage_SuppressesDefaultSystemInjection) {
    ov::genai::ChatHistory history;
    history.push_back({{"role", "system"}, {"content", "You are a custom assistant."}});
    history.push_back({{"role", "user"}, {"content", "Hello."}});

    InputProcessorTestState req = makeChatRequest(std::move(history));
    ChatTemplateProcessor processor(*pyJinjaTokenizer, sharedPreparedChatTemplateRuntime.get());
    const auto status = processor.process(req.request, req.pipelineInput);

    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_NE(req.pipelineInput.promptText.find("You are a custom assistant."), std::string::npos) << req.pipelineInput.promptText;
    EXPECT_EQ(req.pipelineInput.promptText.find("SmolLM"), std::string::npos)
        << "Default system injection must be absent when an explicit system message is provided: "
        << req.pipelineInput.promptText;
}

TEST_F(ChatTemplateProcessorPyJinjaTest, MultiTurnConversation_AllTurnsRendered) {
    ov::genai::ChatHistory history;
    history.push_back({{"role", "system"}, {"content", "Be concise."}});
    history.push_back({{"role", "user"}, {"content", "First question."}});
    history.push_back({{"role", "assistant"}, {"content", "First answer."}});
    history.push_back({{"role", "user"}, {"content", "Second question."}});

    InputProcessorTestState req = makeChatRequest(std::move(history));
    ChatTemplateProcessor processor(*pyJinjaTokenizer, sharedPreparedChatTemplateRuntime.get());
    const auto status = processor.process(req.request, req.pipelineInput);

    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_NE(req.pipelineInput.promptText.find("Be concise."), std::string::npos) << req.pipelineInput.promptText;
    EXPECT_NE(req.pipelineInput.promptText.find("First question."), std::string::npos) << req.pipelineInput.promptText;
    EXPECT_NE(req.pipelineInput.promptText.find("First answer."), std::string::npos) << req.pipelineInput.promptText;
    EXPECT_NE(req.pipelineInput.promptText.find("Second question."), std::string::npos) << req.pipelineInput.promptText;

    // Turn order must be preserved.
    const auto firstQ = req.pipelineInput.promptText.find("First question.");
    const auto firstA = req.pipelineInput.promptText.find("First answer.");
    const auto secondQ = req.pipelineInput.promptText.find("Second question.");
    EXPECT_LT(firstQ, firstA) << req.pipelineInput.promptText;
    EXPECT_LT(firstA, secondQ) << req.pipelineInput.promptText;
}

TEST_F(ChatTemplateProcessorPyJinjaTest, AddGenerationPromptFalse_OmitsGenerationPromptSuffix) {
    ov::genai::ChatHistory history;
    history.push_back({{"role", "user"}, {"content", "What is OpenVINO?"}});
    history.set_extra_context(ov::genai::JsonContainer::from_json_string(R"({"add_generation_prompt": false})"));

    InputProcessorTestState req = makeChatRequest(std::move(history));
    ChatTemplateProcessor processor(*pyJinjaTokenizer, sharedPreparedChatTemplateRuntime.get());
    const auto status = processor.process(req.request, req.pipelineInput);

    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_NE(req.pipelineInput.promptText.find("What is OpenVINO?"), std::string::npos) << req.pipelineInput.promptText;
    EXPECT_EQ(req.pipelineInput.promptText.find("[assistant]"), std::string::npos)
        << "add_generation_prompt=false must omit the trailing generation prompt: " << req.pipelineInput.promptText;
}

TEST_F(ChatTemplateProcessorPyJinjaTest, EmptyStringContent_TemplateStillProducesOutput) {
    ov::genai::ChatHistory history;
    history.push_back({{"role", "user"}, {"content", ""}});

    InputProcessorTestState req = makeChatRequest(std::move(history));
    ChatTemplateProcessor processor(*pyJinjaTokenizer, sharedPreparedChatTemplateRuntime.get());
    const auto status = processor.process(req.request, req.pipelineInput);

    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_FALSE(req.pipelineInput.promptText.empty());
}

}  // namespace
}  // namespace ovms
