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
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "../../audio/audio_utils.hpp"
#include "../../audio/text_to_speech/t2s_servable.hpp"
#include "../../http_rest_api_handler.hpp"
#include "../../server.hpp"
#include "../test_http_utils.hpp"
#include "../test_utils.hpp"
#include "../platform_utils.hpp"
#include "../constructor_enabled_model_manager.hpp"

using namespace ovms;
using namespace ovms::audio_utils;

namespace {

uint16_t readLe16(const char* ptr) {
    return static_cast<uint16_t>(static_cast<unsigned char>(ptr[0])) |
           (static_cast<uint16_t>(static_cast<unsigned char>(ptr[1])) << 8);
}

void expectPcm16Wav(const std::string& response) {
    ASSERT_GE(response.size(), 44u);
    EXPECT_EQ(readLe16(response.data() + 20), 1);
    EXPECT_EQ(readLe16(response.data() + 34), 16);
}

}  // namespace

class Text2SpeechHttpTest : public V3HttpTest {
protected:
    std::string modelName = "text2speech";
    std::string endpoint = "/v1/audio/speech";
    static std::unique_ptr<std::thread> t;

public:
    static void SetUpTestSuite() {
        std::string port = "9173";
        std::string configPath = getGenericFullPathForSrcTest("/ovms/src/test/audio/config_tts.json");
        SetUpSuite(port, configPath, t);
    }

    void SetUp() {
        V3HttpTest::SetUp();
        ASSERT_EQ(handler->parseRequestComponents(comp, "POST", endpoint, headers), ovms::StatusCode::OK);
    }

    static void TearDownTestSuite() {
        TearDownSuite(t);
    }
};
std::unique_ptr<std::thread> Text2SpeechHttpTest::t;

TEST_F(Text2SpeechHttpTest, simplePositive) {
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "input": "The quick brown fox jumped over the lazy dog.",
            "voice": "af_alloy"
        }
    )";
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    EXPECT_EQ(responseComponents.contentType, ContentType::CUSTOM);
    EXPECT_EQ(responseComponents.customContentType, "audio/wav");
    expectPcm16Wav(response);
    EXPECT_NO_THROW({
        auto wav = readWav(response);
    });
}

TEST_F(Text2SpeechHttpTest, explicitWavResponseFormat) {
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "input": "The quick brown fox jumped over the lazy dog.",
            "voice": "af_alloy",
            "response_format": "wav"
        }
    )";
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    EXPECT_EQ(responseComponents.contentType, ContentType::CUSTOM);
    EXPECT_EQ(responseComponents.customContentType, "audio/wav");
    expectPcm16Wav(response);
    EXPECT_NO_THROW({
        auto wav = readWav(response);
    });
}

TEST_F(Text2SpeechHttpTest, explicitPcmResponseFormat) {
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "input": "The quick brown fox jumped over the lazy dog.",
            "voice": "af_alloy",
            "response_format": "pcm"
        }
    )";
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    EXPECT_EQ(responseComponents.contentType, ContentType::CUSTOM);
    EXPECT_EQ(responseComponents.customContentType, "application/octet-stream");
    EXPECT_FALSE(isWavBuffer(response));
    EXPECT_FALSE(response.empty());
    EXPECT_EQ(response.size() % sizeof(int16_t), 0u);
}

TEST_F(Text2SpeechHttpTest, v3EndpointSupportsPcmResponseFormat) {
    const std::string v3Endpoint = "/v3/audio/speech";
    ASSERT_EQ(handler->parseRequestComponents(comp, "POST", v3Endpoint, headers), ovms::StatusCode::OK);
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "input": "The quick brown fox jumped over the lazy dog.",
            "voice": "af_alloy",
            "response_format": "pcm"
        }
    )";
    ASSERT_EQ(
        handler->dispatchToProcessor(v3Endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    EXPECT_EQ(responseComponents.contentType, ContentType::CUSTOM);
    EXPECT_EQ(responseComponents.customContentType, "application/octet-stream");
    EXPECT_FALSE(isWavBuffer(response));
    EXPECT_FALSE(response.empty());
    EXPECT_EQ(response.size() % sizeof(int16_t), 0u);
}

TEST_F(Text2SpeechHttpTest, unsupportedResponseFormatRejected) {
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "input": "The quick brown fox jumped over the lazy dog.",
            "voice": "af_alloy",
            "response_format": "mp3"
        }
    )";
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_F(Text2SpeechHttpTest, inputTypeInvalidValueRejected) {
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "input": "The quick brown fox.",
            "voice": "af_alloy",
            "input_type": "ipa"
        }
    )";
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_F(Text2SpeechHttpTest, inputTypeNotStringRejected) {
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "input": "The quick brown fox.",
            "voice": "af_alloy",
            "input_type": 1
        }
    )";
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_F(Text2SpeechHttpTest, inputTypeTextAccepted) {
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "input": "The quick brown fox jumped over the lazy dog.",
            "voice": "af_alloy",
            "input_type": "text"
        }
    )";
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    expectPcm16Wav(response);
}

// Needs a GenAI build that carries Kokoro input_type (patches/ov/kokoro_phoneme_input): with stock GenAI the key is
// ignored and zh/ja are rejected with "Unsupported Kokoro language". Phonemes are already in the Kokoro alphabet.
TEST_F(Text2SpeechHttpTest, zhPhonemesAccepted) {
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "input": "həlˈoʊ wɜˈld.",
            "voice": "af_alloy",
            "language": "zh",
            "input_type": "phonemes"
        }
    )";
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    expectPcm16Wav(response);
}

TEST_F(Text2SpeechHttpTest, zhWithoutPhonemesRejected) {
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "input": "hello world",
            "voice": "af_alloy",
            "language": "zh"
        }
    )";
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_F(Text2SpeechHttpTest, jaPhonemesAccepted) {
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "input": "koɴniʨiwa, sekai.",
            "voice": "af_alloy",
            "language": "ja",
            "input_type": "phonemes"
        }
    )";
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    expectPcm16Wav(response);
}

TEST_F(Text2SpeechHttpTest, jaWithoutPhonemesRejected) {
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "input": "hello world",
            "voice": "af_alloy",
            "language": "ja"
        }
    )";
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

// The whole suite shares one servable, so pin the per-request switch explicitly:
// en -> zh(phonemes) -> ja(phonemes) -> en -> zh(text, still rejected) -> ja(text, still rejected) -> zh(phonemes).
// Guards leaked G2P state: KokoroTTSImpl keeps m_g2p, the language variant and the phonemes flag across generate() calls.
TEST_F(Text2SpeechHttpTest, languageSwitchesBetweenRequests) {
    const std::string enBody = R"({"model":")" + modelName + R"(","input":"The quick brown fox jumped over the lazy dog.","voice":"af_alloy"})";
    const std::string zhPhonemesBody = R"({"model":")" + modelName + R"(","input":"həlˈoʊ wɜˈld.","voice":"af_alloy","language":"zh","input_type":"phonemes"})";
    const std::string jaPhonemesBody = R"({"model":")" + modelName + R"(","input":"koɴniʨiwa, sekai.","voice":"af_alloy","language":"ja","input_type":"phonemes"})";
    const std::string zhTextBody = R"({"model":")" + modelName + R"(","input":"hello world","voice":"af_alloy","language":"zh"})";
    const std::string jaTextBody = R"({"model":")" + modelName + R"(","input":"hello world","voice":"af_alloy","language":"ja"})";
    auto post = [this](const std::string& body) {
        response.clear();
        return handler->dispatchToProcessor(endpoint, body, &response, comp, responseComponents, writer, multiPartParser);
    };

    ASSERT_EQ(post(enBody), ovms::StatusCode::OK);
    expectPcm16Wav(response);

    ASSERT_EQ(post(zhPhonemesBody), ovms::StatusCode::OK);  // switch en -> zh
    expectPcm16Wav(response);

    ASSERT_EQ(post(jaPhonemesBody), ovms::StatusCode::OK);  // switch zh -> ja
    expectPcm16Wav(response);

    ASSERT_EQ(post(enBody), ovms::StatusCode::OK);  // switch back ja -> en
    expectPcm16Wav(response);

    // zh and ja with raw text must still be rejected: no leftover identity/phonemes G2P from the requests above
    ASSERT_EQ(post(zhTextBody), ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
    ASSERT_EQ(post(jaTextBody), ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);

    ASSERT_EQ(post(zhPhonemesBody), ovms::StatusCode::OK);  // and the servable is still usable
    expectPcm16Wav(response);
}

TEST_F(Text2SpeechHttpTest, emptyInput) {
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "input": "",
            "voice": "af_alloy"
        }
    )";
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    EXPECT_NO_THROW({
        auto wav = readWav(response);
    });
}

TEST_F(Text2SpeechHttpTest, noInput) {
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"("
        }
    )";
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_F(Text2SpeechHttpTest, positiveWithVoice) {
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "input": "The quick brown fox jumped over the lazy dog.",
            "voice": "af_alloy"
        }
    )";
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    EXPECT_NO_THROW({
        auto wav = readWav(response);
    });
}

TEST_F(Text2SpeechHttpTest, nonExistingVoiceRequested) {
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "input": "The quick brown fox jumped over the lazy dog.",
            "voice": "speaker_non_exist"
        }
    )";
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_F(Text2SpeechHttpTest, instructionsMustBeString) {
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "input": "The quick brown fox jumped over the lazy dog.",
            "voice": "af_alloy",
            "instructions": 123
        }
    )";
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST(Text2SpeechServableTest, LoadsBuiltinQwenCustomVoiceSpeakers) {
    const auto aliases = TtsServable::loadBuiltinSpeakerAliases(getGenericFullPathForSrcTest("/ovms/src/test/models_config_json/qwen3_tts_customvoice_runtime/config.json"));

    EXPECT_THAT(aliases, testing::Contains(testing::Pair("ryan", "ryan")));
    EXPECT_THAT(aliases, testing::Contains(testing::Pair("serena", "serena")));
}

TEST_F(Text2SpeechHttpTest, speedBelowDefaultMinRejected) {
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "input": "hello world",
            "voice": "af_alloy",
            "speed": 0.1
        }
    )";
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_F(Text2SpeechHttpTest, speedAboveDefaultMaxRejected) {
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "input": "hello world",
            "voice": "af_alloy",
            "speed": 5.0
        }
    )";
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_F(Text2SpeechHttpTest, speedAtDefaultLowerBoundAccepted) {
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "input": "hello world",
            "voice": "af_alloy",
            "speed": 0.25
        }
    )";
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
}

TEST_F(Text2SpeechHttpTest, speedAtDefaultUpperBoundAccepted) {
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "input": "hello world",
            "voice": "af_alloy",
            "speed": 4.0
        }
    )";
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
}

class Text2SpeechHttpCustomBoundsTest : public V3HttpTest {
protected:
    std::string modelName = "text2speech";
    std::string endpoint = "/v1/audio/speech";
    static std::unique_ptr<std::thread> t;

public:
    static void SetUpTestSuite() {
        std::string port = "9174";
        std::string configPath = getGenericFullPathForSrcTest("/ovms/src/test/audio/config_tts_custom_speed_bounds.json");
        SetUpSuite(port, configPath, t);
    }

    void SetUp() {
        V3HttpTest::SetUp();
        ASSERT_EQ(handler->parseRequestComponents(comp, "POST", endpoint, headers), ovms::StatusCode::OK);
    }

    static void TearDownTestSuite() {
        TearDownSuite(t);
    }
};
std::unique_ptr<std::thread> Text2SpeechHttpCustomBoundsTest::t;

TEST_F(Text2SpeechHttpCustomBoundsTest, speedBelowCustomMinRejected) {
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "input": "hello world",
            "voice": "af_alloy",
            "speed": 0.25
        }
    )";
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_F(Text2SpeechHttpCustomBoundsTest, speedAtCustomLowerBoundAccepted) {
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "input": "hello world",
            "voice": "af_alloy",
            "speed": 0.5
        }
    )";
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
}

// The model of this suite ships generation_config.json with {"input_type": "phonemes"}, which GenAI loads as the
// pipeline default. OVMS forwards input_type only when the request sets it, so an omitted or null input_type must keep
// that default, while an explicit value overrides it. zh accepts phonemes only, so the status tells which one was used.
class Text2SpeechHttpPhonemesDefaultTest : public V3HttpTest {
protected:
    std::string modelName = "text2speech";
    std::string endpoint = "/v1/audio/speech";
    static std::unique_ptr<std::thread> t;

    std::string zhPhonemesRequest(const std::string& inputTypeField) {
        return R"({"model":")" + modelName + R"(","input":"həlˈoʊ wɜˈld.","voice":"af_alloy","language":"zh")" + inputTypeField + "}";
    }

public:
    static void SetUpTestSuite() {
        std::string port = "9177";
        std::string configPath = getGenericFullPathForSrcTest("/ovms/src/test/audio/config_tts_phonemes_default.json");
        SetUpSuite(port, configPath, t);
    }

    void SetUp() {
        V3HttpTest::SetUp();
        ASSERT_EQ(handler->parseRequestComponents(comp, "POST", endpoint, headers), ovms::StatusCode::OK);
    }

    static void TearDownTestSuite() {
        TearDownSuite(t);
    }
};
std::unique_ptr<std::thread> Text2SpeechHttpPhonemesDefaultTest::t;

TEST_F(Text2SpeechHttpPhonemesDefaultTest, inputTypeOmittedUsesPipelineDefault) {
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, zhPhonemesRequest(""), &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    expectPcm16Wav(response);
}

TEST_F(Text2SpeechHttpPhonemesDefaultTest, inputTypeNullUsesPipelineDefault) {
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, zhPhonemesRequest(R"(,"input_type":null)"), &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    expectPcm16Wav(response);
}

TEST_F(Text2SpeechHttpPhonemesDefaultTest, explicitTextOverridesPipelineDefault) {
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, zhPhonemesRequest(R"(,"input_type":"text")"), &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_F(Text2SpeechHttpPhonemesDefaultTest, explicitPhonemesAccepted) {
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, zhPhonemesRequest(R"(,"input_type":"phonemes")"), &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    expectPcm16Wav(response);
}

class Text2SpeechConfigTest : public ::testing::Test {};

namespace {
ovms::Status validateText2SpeechGraphConfig(ConstructorEnabledModelManager& manager, std::string testPbtxt) {
    adjustConfigForTargetPlatform(testPbtxt);
    ovms::MediapipeGraphConfig mgc{"mediaDummy", "", ""};
    DummyMediapipeGraphDefinition mediapipeDummy("mediaDummy", mgc, testPbtxt, nullptr);
    mediapipeDummy.inputConfig = testPbtxt;
    return mediapipeDummy.validate(manager);
}
}  // namespace

TEST_F(Text2SpeechConfigTest, NodeNameMissing) {
    ConstructorEnabledModelManager manager;
    std::string testPbtxt = R"(
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"

    node {
    input_side_packet: "TTS_NODE_RESOURCES:t2s_servable"
    calculator: "T2sCalculator"
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        node_options: {
        [type.googleapis.com / mediapipe.T2sCalculatorOptions]: {
            models_path: "/ovms/src/test/llm_testing/OpenVINO/Kokoro-82M-int8-ov"
            target_device: "CPU"
        }
        }
    }
    )";

    ASSERT_EQ(validateText2SpeechGraphConfig(manager, testPbtxt), StatusCode::LLM_NODE_MISSING_NAME);
}

TEST_F(Text2SpeechConfigTest, SidePacketMissing) {
    ConstructorEnabledModelManager manager;
    std::string testPbtxt = R"(
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"

    node {
    name: "ttsNode1"
    calculator: "T2sCalculator"
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        node_options: {
        [type.googleapis.com / mediapipe.T2sCalculatorOptions]: {
            models_path: "/ovms/src/test/llm_testing/OpenVINO/Kokoro-82M-int8-ov"
            target_device: "CPU"
        }
        }
    }
    )";

    ASSERT_EQ(validateText2SpeechGraphConfig(manager, testPbtxt), StatusCode::MEDIAPIPE_GRAPH_INITIALIZATION_ERROR);
}

TEST_F(Text2SpeechConfigTest, MissingModelsPath) {
    ConstructorEnabledModelManager manager;
    std::string testPbtxt = R"(
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"

    node {
    name: "ttsNode1"
    input_side_packet: "TTS_NODE_RESOURCES:t2s_servable"
    calculator: "T2sCalculator"
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        node_options: {
        [type.googleapis.com / mediapipe.T2sCalculatorOptions]: {
            target_device: "CPU"
        }
        }
    }
    )";

    ASSERT_EQ(validateText2SpeechGraphConfig(manager, testPbtxt), StatusCode::MEDIAPIPE_GRAPH_CONFIG_FILE_INVALID);
}

TEST_F(Text2SpeechConfigTest, InvalidPluginConfig) {
    ConstructorEnabledModelManager manager;
    std::string testPbtxt = R"(
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"

    node {
    name: "ttsNode1"
    input_side_packet: "TTS_NODE_RESOURCES:t2s_servable"
    calculator: "T2sCalculator"
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        node_options: {
        [type.googleapis.com / mediapipe.T2sCalculatorOptions]: {
            models_path: "/ovms/src/test/llm_testing/OpenVINO/Kokoro-82M-int8-ov"
            plugin_config: 'INVALID',
            target_device: "CPU"
        }
        }
    }
    )";

    ASSERT_EQ(validateText2SpeechGraphConfig(manager, testPbtxt), StatusCode::MEDIAPIPE_GRAPH_CONFIG_FILE_INVALID);
}

TEST_F(Text2SpeechConfigTest, MissingVoicesInGraphUsesModelVoicesDir) {
    ConstructorEnabledModelManager manager;
    std::string testPbtxt = R"(
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"

    node {
    name: "ttsNode1"
    input_side_packet: "TTS_NODE_RESOURCES:t2s_servable"
    calculator: "T2sCalculator"
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        node_options: {
        [type.googleapis.com / mediapipe.T2sCalculatorOptions]: {
            models_path: "/ovms/src/test/llm_testing/OpenVINO/Kokoro-82M-int8-ov"
            plugin_config: '{"NUM_STREAMS": "1" }',
            target_device: "CPU"
        }
        }
    }
    )";

    ASSERT_EQ(validateText2SpeechGraphConfig(manager, testPbtxt), StatusCode::OK);
}

TEST_F(Text2SpeechConfigTest, NonExistingVoicePath) {
    ConstructorEnabledModelManager manager;
    std::string testPbtxt = R"(
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"

    node {
    name: "ttsNode1"
    input_side_packet: "TTS_NODE_RESOURCES:t2s_servable"
    calculator: "T2sCalculator"
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        node_options: {
        [type.googleapis.com / mediapipe.T2sCalculatorOptions]: {
            models_path: "/ovms/src/test/llm_testing/OpenVINO/Kokoro-82M-int8-ov"
            plugin_config: '{"NUM_STREAMS": "1" }',
            target_device: "CPU"
            voices: [
            {
                name: "speaker1",
                path: "/ovms/src/test/audio/non_existing.bin",
            }
        ]
        }
        }
    }
    )";

    ASSERT_EQ(validateText2SpeechGraphConfig(manager, testPbtxt), StatusCode::MEDIAPIPE_GRAPH_CONFIG_FILE_INVALID);
}

TEST_F(Text2SpeechConfigTest, VoiceMissingPath) {
    ConstructorEnabledModelManager manager;
    std::string testPbtxt = R"(
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"

    node {
    name: "ttsNode1"
    input_side_packet: "TTS_NODE_RESOURCES:t2s_servable"
    calculator: "T2sCalculator"
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        node_options: {
        [type.googleapis.com / mediapipe.T2sCalculatorOptions]: {
            models_path: "/ovms/src/test/llm_testing/OpenVINO/Kokoro-82M-int8-ov"
            plugin_config: '{"NUM_STREAMS": "1" }',
            target_device: "CPU"
            voices: [
            {
                name: "speaker1"
            }
        ]
        }
        }
    }
    )";

    ASSERT_EQ(validateText2SpeechGraphConfig(manager, testPbtxt), StatusCode::MEDIAPIPE_GRAPH_CONFIG_FILE_INVALID);
}

TEST_F(Text2SpeechConfigTest, CustomSpeedBoundsConfigured) {
    ConstructorEnabledModelManager manager;
    std::string testPbtxt = R"(
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"

    node {
    name: "ttsNode1"
    input_side_packet: "TTS_NODE_RESOURCES:t2s_servable"
    calculator: "T2sCalculator"
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        node_options: {
        [type.googleapis.com / mediapipe.T2sCalculatorOptions]: {
            models_path: "/ovms/src/test/llm_testing/OpenVINO/Kokoro-82M-int8-ov"
            plugin_config: '{"NUM_STREAMS": "1" }',
            target_device: "CPU"
            speed_min: 0.5
            speed_max: 2.0
        }
        }
    }
    )";

    ASSERT_EQ(validateText2SpeechGraphConfig(manager, testPbtxt), StatusCode::OK);
}

TEST_F(Text2SpeechConfigTest, InvertedSpeedBoundsRejected) {
    ConstructorEnabledModelManager manager;
    std::string testPbtxt = R"(
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"

    node {
    name: "ttsNode1"
    input_side_packet: "TTS_NODE_RESOURCES:t2s_servable"
    calculator: "T2sCalculator"
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        node_options: {
        [type.googleapis.com / mediapipe.T2sCalculatorOptions]: {
            models_path: "/ovms/src/test/llm_testing/OpenVINO/Kokoro-82M-int8-ov"
            plugin_config: '{"NUM_STREAMS": "1" }',
            target_device: "CPU"
            speed_min: 2.0
            speed_max: 0.5
        }
        }
    }
    )";

    ASSERT_EQ(validateText2SpeechGraphConfig(manager, testPbtxt), StatusCode::MEDIAPIPE_GRAPH_CONFIG_FILE_INVALID);
}

TEST_F(Text2SpeechConfigTest, EqualSpeedBoundsAccepted) {
    // speed_min == speed_max is a valid (single-value) range.
    ConstructorEnabledModelManager manager;
    std::string testPbtxt = R"(
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"

    node {
    name: "ttsNode1"
    input_side_packet: "TTS_NODE_RESOURCES:t2s_servable"
    calculator: "T2sCalculator"
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        node_options: {
        [type.googleapis.com / mediapipe.T2sCalculatorOptions]: {
            models_path: "/ovms/src/test/llm_testing/OpenVINO/Kokoro-82M-int8-ov"
            plugin_config: '{"NUM_STREAMS": "1" }',
            target_device: "CPU"
            speed_min: 1.0
            speed_max: 1.0
        }
        }
    }
    )";

    ASSERT_EQ(validateText2SpeechGraphConfig(manager, testPbtxt), StatusCode::OK);
}

TEST_F(Text2SpeechConfigTest, VoiceInvalidFile) {
    ConstructorEnabledModelManager manager;
    std::string testPbtxt = R"(
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"

    node {
    name: "ttsNode1"
    input_side_packet: "TTS_NODE_RESOURCES:t2s_servable"
    calculator: "T2sCalculator"
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        node_options: {
        [type.googleapis.com / mediapipe.T2sCalculatorOptions]: {
            models_path: "/ovms/src/test/llm_testing/OpenVINO/Kokoro-82M-int8-ov"
            plugin_config: '{"NUM_STREAMS": "1" }',
            target_device: "CPU"
            voices: [
            {
                name: "speaker1",
                path: "/ovms/src/test/audio/invalid_speaker.bin",
            }
        ]
        }
        }
    }
    )";

    ASSERT_EQ(validateText2SpeechGraphConfig(manager, testPbtxt), StatusCode::MEDIAPIPE_GRAPH_CONFIG_FILE_INVALID);
}
