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
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "test_with_temp_dir.hpp"
#include "light_test_utils.hpp"
#include "../capi_frontend/server_settings.hpp"
#include "../graph_export/graph_export.hpp"
#include "src/filesystem/filesystem.hpp"
#include "src/status.hpp"
#include "../version.hpp"

const std::string expectedOneSettingPluginGraphContents = R"(
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
    node: {
    name: "LLMExecutor"
    calculator: "HttpLLMCalculator"
    input_stream: "LOOPBACK:loopback"
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    input_side_packet: "LLM_NODE_RESOURCES:llm"
    input_side_packet: "LLM_NODE_EXECUTION_CONTEXTS:llm_ctx"
    output_stream: "LOOPBACK:loopback"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
    input_stream_info: {
        tag_index: 'LOOPBACK:0',
        back_edge: true
    }
    node_options: {
        [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
            max_num_seqs:256,
            models_path: "./",
            plugin_config: '{"KV_CACHE_PRECISION":"u8"}',
            enable_prefix_caching: true,
            cache_size: 10,
        }
    }
    input_stream_handler {
        input_stream_handler: "SyncSetInputStreamHandler",
        options {
        [mediapipe.SyncSetInputStreamHandlerOptions.ext] {
            sync_set {
            tag_index: "LOOPBACK:0"
            }
        }
        }
    }
    }
)";

const std::string expectedFullPluginGraphContents = R"(
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
    node: {
    name: "LLMExecutor"
    calculator: "HttpLLMCalculator"
    input_stream: "LOOPBACK:loopback"
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    input_side_packet: "LLM_NODE_RESOURCES:llm"
    input_side_packet: "LLM_NODE_EXECUTION_CONTEXTS:llm_ctx"
    output_stream: "LOOPBACK:loopback"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
    input_stream_info: {
        tag_index: 'LOOPBACK:0',
        back_edge: true
    }
    node_options: {
        [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
            max_num_seqs:256,
            models_path: "./",
            plugin_config: '{"KV_CACHE_PRECISION":"u8","MAX_PROMPT_LEN":123,"MODEL_DISTRIBUTION_POLICY":"PIPELINE_PARALLEL"}',
            enable_prefix_caching: true,
            cache_size: 10,
        }
    }
    input_stream_handler {
        input_stream_handler: "SyncSetInputStreamHandler",
        options {
        [mediapipe.SyncSetInputStreamHandlerOptions.ext] {
            sync_set {
            tag_index: "LOOPBACK:0"
            }
        }
        }
    }
    }
)";

const std::string expectedGraphContentsWithResponseParser = R"(
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
    node: {
    name: "LLMExecutor"
    calculator: "HttpLLMCalculator"
    input_stream: "LOOPBACK:loopback"
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    input_side_packet: "LLM_NODE_RESOURCES:llm"
    input_side_packet: "LLM_NODE_EXECUTION_CONTEXTS:llm_ctx"
    output_stream: "LOOPBACK:loopback"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
    input_stream_info: {
        tag_index: 'LOOPBACK:0',
        back_edge: true
    }
    node_options: {
        [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
            max_num_seqs:256,
            models_path: "./",
            enable_prefix_caching: true,
            cache_size: 10,
            reasoning_parser: "REASONING_PARSER",
            tool_parser: "TOOL_PARSER",
            enable_tool_guided_generation: true,
        }
    }
    input_stream_handler {
        input_stream_handler: "SyncSetInputStreamHandler",
        options {
        [mediapipe.SyncSetInputStreamHandlerOptions.ext] {
            sync_set {
            tag_index: "LOOPBACK:0"
            }
        }
        }
    }
    }
)";

const std::string expectedDefaultGraphContents = R"(
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
    node: {
    name: "LLMExecutor"
    calculator: "HttpLLMCalculator"
    input_stream: "LOOPBACK:loopback"
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    input_side_packet: "LLM_NODE_RESOURCES:llm"
    input_side_packet: "LLM_NODE_EXECUTION_CONTEXTS:llm_ctx"
    output_stream: "LOOPBACK:loopback"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
    input_stream_info: {
        tag_index: 'LOOPBACK:0',
        back_edge: true
    }
    node_options: {
        [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
            max_num_seqs:256,
            models_path: "./",
            enable_prefix_caching: true,
            cache_size: 10,
        }
    }
    input_stream_handler {
        input_stream_handler: "SyncSetInputStreamHandler",
        options {
        [mediapipe.SyncSetInputStreamHandlerOptions.ext] {
            sync_set {
            tag_index: "LOOPBACK:0"
            }
        }
        }
    }
    }
)";

const std::string expectedDraftAndFuseGraphContents = R"(
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
    node: {
    name: "LLMExecutor"
    calculator: "HttpLLMCalculator"
    input_stream: "LOOPBACK:loopback"
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    input_side_packet: "LLM_NODE_RESOURCES:llm"
    input_side_packet: "LLM_NODE_EXECUTION_CONTEXTS:llm_ctx"
    output_stream: "LOOPBACK:loopback"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
    input_stream_info: {
        tag_index: 'LOOPBACK:0',
        back_edge: true
    }
    node_options: {
        [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
            max_num_seqs:256,
            models_path: "./",
            enable_prefix_caching: true,
            cache_size: 10,
            dynamic_split_fuse: false,
            # Speculative decoding configuration
            draft_models_path: "-ovms-src-test-llm_testing-mzeglars-dummy-cyclic-gpt2-ov",
        }
    }
    input_stream_handler {
        input_stream_handler: "SyncSetInputStreamHandler",
        options {
        [mediapipe.SyncSetInputStreamHandlerOptions.ext] {
            sync_set {
            tag_index: "LOOPBACK:0"
            }
        }
        }
    }
    }
)";

const std::string expectedGGUFGraphContents = R"(
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
    node: {
    name: "LLMExecutor"
    calculator: "HttpLLMCalculator"
    input_stream: "LOOPBACK:loopback"
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    input_side_packet: "LLM_NODE_RESOURCES:llm"
    input_side_packet: "LLM_NODE_EXECUTION_CONTEXTS:llm_ctx"
    output_stream: "LOOPBACK:loopback"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
    input_stream_info: {
        tag_index: 'LOOPBACK:0',
        back_edge: true
    }
    node_options: {
        [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
            max_num_seqs:256,
            models_path: "./PRETTY_GOOD_GGUF_MODEL.gguf",
            enable_prefix_caching: true,
            cache_size: 10,
        }
    }
    input_stream_handler {
        input_stream_handler: "SyncSetInputStreamHandler",
        options {
        [mediapipe.SyncSetInputStreamHandlerOptions.ext] {
            sync_set {
            tag_index: "LOOPBACK:0"
            }
        }
        }
    }
    }
)";

const std::string expectedGGUFGraphContents2 = R"(
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
    node: {
    name: "LLMExecutor"
    calculator: "HttpLLMCalculator"
    input_stream: "LOOPBACK:loopback"
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    input_side_packet: "LLM_NODE_RESOURCES:llm"
    input_side_packet: "LLM_NODE_EXECUTION_CONTEXTS:llm_ctx"
    output_stream: "LOOPBACK:loopback"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
    input_stream_info: {
        tag_index: 'LOOPBACK:0',
        back_edge: true
    }
    node_options: {
        [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
            max_num_seqs:256,
            models_path: "./PRETTY_GOOD_GGUF_MODEL_Q8-00001-of-20000.gguf",
            enable_prefix_caching: true,
            cache_size: 10,
        }
    }
    input_stream_handler {
        input_stream_handler: "SyncSetInputStreamHandler",
        options {
        [mediapipe.SyncSetInputStreamHandlerOptions.ext] {
            sync_set {
            tag_index: "LOOPBACK:0"
            }
        }
        }
    }
    }
)";

const std::string expectedRerankGraphContentsNonDefault = R"(
input_stream: "REQUEST_PAYLOAD:input"
output_stream: "RESPONSE_PAYLOAD:output"
node {
    name: "RerankExecutor"
    calculator: "RerankCalculatorOV"
    input_side_packet: "RERANK_NODE_RESOURCES:rerank_servable"
    input_stream: "REQUEST_PAYLOAD:input"
    output_stream: "RESPONSE_PAYLOAD:output"
    node_options: {
        [type.googleapis.com / mediapipe.RerankCalculatorOVOptions]: {
            models_path: "/some/path",
            max_allowed_chunks: 18,
            target_device: "GPU",
            plugin_config: '{"NUM_STREAMS":"2"}',
        }
    }
}
)";

const std::string expectedRerankGraphContentsDefault = R"(
input_stream: "REQUEST_PAYLOAD:input"
output_stream: "RESPONSE_PAYLOAD:output"
node {
    name: "RerankExecutor"
    calculator: "RerankCalculatorOV"
    input_side_packet: "RERANK_NODE_RESOURCES:rerank_servable"
    input_stream: "REQUEST_PAYLOAD:input"
    output_stream: "RESPONSE_PAYLOAD:output"
    node_options: {
        [type.googleapis.com / mediapipe.RerankCalculatorOVOptions]: {
            models_path: "./",
            max_allowed_chunks: 10000,
            plugin_config: '{"NUM_STREAMS":"1"}',
        }
    }
}
)";

const std::string expectedEmbeddingsGraphContents = R"(
input_stream: "REQUEST_PAYLOAD:input"
output_stream: "RESPONSE_PAYLOAD:output"
node {
    name: "EmbeddingsExecutor"
    calculator: "EmbeddingsCalculatorOV"
    input_side_packet: "EMBEDDINGS_NODE_RESOURCES:embeddings_servable"
    input_stream: "REQUEST_PAYLOAD:input"
    output_stream: "RESPONSE_PAYLOAD:output"
    node_options: {
        [type.googleapis.com / mediapipe.EmbeddingsCalculatorOVOptions]: {
            models_path: "/model1/path",
            normalize_embeddings: false,
            truncate: true,
            pooling: LAST,
            max_length: 512,
            max_batch_size: 32,
            target_device: "GPU",
            plugin_config: '{"NUM_STREAMS":"2"}',
        }
    }
}
)";

const std::string expectedEmbeddingsGraphContentsDefault = R"(
input_stream: "REQUEST_PAYLOAD:input"
output_stream: "RESPONSE_PAYLOAD:output"
node {
    name: "EmbeddingsExecutor"
    calculator: "EmbeddingsCalculatorOV"
    input_side_packet: "EMBEDDINGS_NODE_RESOURCES:embeddings_servable"
    input_stream: "REQUEST_PAYLOAD:input"
    output_stream: "RESPONSE_PAYLOAD:output"
    node_options: {
        [type.googleapis.com / mediapipe.EmbeddingsCalculatorOVOptions]: {
            models_path: "./",
            normalize_embeddings: true,
            truncate: false,
            plugin_config: '{"NUM_STREAMS":"1"}',
        }
    }
}
)";

const std::string expectedTextToSpeechGraphContents = R"(
input_stream: "HTTP_REQUEST_PAYLOAD:input"
output_stream: "HTTP_RESPONSE_PAYLOAD:output"
node {
    name: "T2sExecutor"
    calculator: "T2sCalculator"
    input_side_packet: "TTS_NODE_RESOURCES:t2s_servable"
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
    node_options: {
        [type.googleapis.com / mediapipe.T2sCalculatorOptions]: {
            models_path: "/model1/path"
            target_device: "GPU"
            plugin_config: '{"NUM_STREAMS":"2"}'
            }
    }
}
)";

const std::string expectedTextToSpeechGraphContentsDefault = R"(
input_stream: "HTTP_REQUEST_PAYLOAD:input"
output_stream: "HTTP_RESPONSE_PAYLOAD:output"
node {
    name: "T2sExecutor"
    calculator: "T2sCalculator"
    input_side_packet: "TTS_NODE_RESOURCES:t2s_servable"
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
    node_options: {
        [type.googleapis.com / mediapipe.T2sCalculatorOptions]: {
            models_path: "./"
            }
    }
}
)";

const std::string expectedTextToSpeechGraphContentsKokoro = R"(
input_stream: "HTTP_REQUEST_PAYLOAD:input"
output_stream: "HTTP_RESPONSE_PAYLOAD:output"
node {
    name: "T2sExecutor"
    calculator: "T2sCalculator"
    input_side_packet: "TTS_NODE_RESOURCES:t2s_servable"
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
    node_options: {
        [type.googleapis.com / mediapipe.T2sCalculatorOptions]: {
            models_path: "./"
            }
    }
}
)";

const std::string expectedSpeechToTextGraphContents = R"(
input_stream: "HTTP_REQUEST_PAYLOAD:input"
output_stream: "HTTP_RESPONSE_PAYLOAD:output"
node {
    name: "S2tExecutor"
    calculator: "S2tCalculator"
    input_side_packet: "STT_NODE_RESOURCES:s2t_servable"
    input_stream: "LOOPBACK:loopback"
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "LOOPBACK:loopback"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
    input_stream_info: {
        tag_index: 'LOOPBACK:0',
        back_edge: true
    }
    node_options: {
        [type.googleapis.com / mediapipe.S2tCalculatorOptions]: {
            models_path: "/model1/path"
            target_device: "GPU"
            plugin_config: '{"NUM_STREAMS":"2"}'
        }
    }
    input_stream_handler {
        input_stream_handler: "SyncSetInputStreamHandler",
        options {
            [mediapipe.SyncSetInputStreamHandlerOptions.ext] {
                sync_set {
                    tag_index: "LOOPBACK:0"
                }
            }
        }
    }
}
)";

const std::string expectedSpeechToTextGraphContentsDefault = R"(
input_stream: "HTTP_REQUEST_PAYLOAD:input"
output_stream: "HTTP_RESPONSE_PAYLOAD:output"
node {
    name: "S2tExecutor"
    calculator: "S2tCalculator"
    input_side_packet: "STT_NODE_RESOURCES:s2t_servable"
    input_stream: "LOOPBACK:loopback"
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "LOOPBACK:loopback"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
    input_stream_info: {
        tag_index: 'LOOPBACK:0',
        back_edge: true
    }
    node_options: {
        [type.googleapis.com / mediapipe.S2tCalculatorOptions]: {
            models_path: "./"
            }
    }
    input_stream_handler {
        input_stream_handler: "SyncSetInputStreamHandler",
        options {
            [mediapipe.SyncSetInputStreamHandlerOptions.ext] {
                sync_set {
                    tag_index: "LOOPBACK:0"
                }
            }
        }
    }
}
)";

const std::string expectedImageGenerationGraphContents = R"(
input_stream: "HTTP_REQUEST_PAYLOAD:input"
output_stream: "HTTP_RESPONSE_PAYLOAD:output"

node: {
  name: "ImageGenExecutor"
  calculator: "ImageGenCalculator"
  input_stream: "HTTP_REQUEST_PAYLOAD:input"
  input_side_packet: "IMAGE_GEN_NODE_RESOURCES:pipes"
  output_stream: "HTTP_RESPONSE_PAYLOAD:output"
  node_options: {
      [type.googleapis.com / mediapipe.ImageGenCalculatorOptions]: {
          models_path: "./"
          device: "GPU"
          plugin_config: '{"NUM_STREAMS":"14","CACHE_DIR":"/cache"}'
          max_resolution: "3000x4000"
          default_resolution: "300x400"
          max_num_images_per_prompt: 7
          default_num_inference_steps: 2
          max_num_inference_steps: 3
      }
  }
}

)";

const std::string expectedImageGenerationGraphContentsDefault = R"(
input_stream: "HTTP_REQUEST_PAYLOAD:input"
output_stream: "HTTP_RESPONSE_PAYLOAD:output"

node: {
  name: "ImageGenExecutor"
  calculator: "ImageGenCalculator"
  input_stream: "HTTP_REQUEST_PAYLOAD:input"
  input_side_packet: "IMAGE_GEN_NODE_RESOURCES:pipes"
  output_stream: "HTTP_RESPONSE_PAYLOAD:output"
  node_options: {
      [type.googleapis.com / mediapipe.ImageGenCalculatorOptions]: {
          models_path: "./"
      }
  }
}

)";

class GraphCreationTest : public TestWithTempDir {
protected:
    void TearDown() {
        TestWithTempDir::TearDown();
    }

    std::string getExpectedGraphQueueSizeDirective(const ovms::HFSettingsImpl& hfSettings) const {
        (void)hfSettings;
        return "AUTO";
    }

    std::string createGraphAndReadContents(const ovms::HFSettingsImpl& hfSettings) {
        std::string graphPath = ovms::FileSystem::appendSlash(this->directoryPath) + "graph.pbtxt";
        std::unique_ptr<ovms::GraphExport> graphExporter = std::make_unique<ovms::GraphExport>();
        auto status = graphExporter->createServableConfig(this->directoryPath, hfSettings);
        if (status != ovms::StatusCode::OK) {
            ADD_FAILURE() << status.string();
            return "";
        }
        return GetFileContents(graphPath);
    }

    void assertGraphQueueHeader(const std::string& graphContents, const ovms::HFSettingsImpl& hfSettings) {
        const std::string queueLinePrefix = "# OVMS_GRAPH_QUEUE_MAX_SIZE: ";
        auto firstLineEnd = graphContents.find("\n");
        ASSERT_NE(firstLineEnd, std::string::npos) << graphContents;
        auto queueLineStart = firstLineEnd + 1;
        auto queueLineEnd = graphContents.find("\n", queueLineStart);
        ASSERT_NE(queueLineEnd, std::string::npos) << graphContents;

        std::string actualQueueLine = graphContents.substr(queueLineStart, queueLineEnd - queueLineStart);
        ASSERT_EQ(0, actualQueueLine.rfind(queueLinePrefix, 0)) << graphContents;
        std::string expectedQueueLine = queueLinePrefix + getExpectedGraphQueueSizeDirective(hfSettings);
        ASSERT_EQ(expectedQueueLine, actualQueueLine) << graphContents;
    }

    void assertCreatedGraphEquals(const ovms::HFSettingsImpl& hfSettings, const std::string& expectedGraphContents, bool assertVersion = false) {
        std::string graphContents = createGraphAndReadContents(hfSettings);
        if (assertVersion) {
            ASSERT_EQ(0, graphContents.find(getVersionString())) << graphContents;
        }
        assertGraphQueueHeader(graphContents, hfSettings);
        ASSERT_EQ(expectedGraphContents, removeGeneratedGraphHeaders(graphContents)) << graphContents;
    }

    std::string getVersionString() {
        std::stringstream expected;
        expected << "# File created with: " << PROJECT_NAME << " " << ovms::getProjectVersion() << std::endl;
        return expected.str();
    }
};

TEST_F(GraphCreationTest, positiveDefaultWithVersionString) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_GENERATION_GRAPH;
    assertCreatedGraphEquals(hfSettings, expectedDefaultGraphContents, true);
}

TEST_F(GraphCreationTest, positiveRerankWithVersionString) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.exportSettings.pluginConfig.numStreams = 1;
    hfSettings.task = ovms::RERANK_GRAPH;
    ovms::RerankGraphSettingsImpl rerankGraphSettings;
    hfSettings.graphSettings = std::move(rerankGraphSettings);
    assertCreatedGraphEquals(hfSettings, expectedRerankGraphContentsDefault, true);
}

TEST_F(GraphCreationTest, positiveEmbeddingsWithVersionString) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.exportSettings.pluginConfig.numStreams = 1;
    hfSettings.task = ovms::EMBEDDINGS_GRAPH;
    ovms::EmbeddingsGraphSettingsImpl embeddingsGraphSettings;
    hfSettings.graphSettings = std::move(embeddingsGraphSettings);
    assertCreatedGraphEquals(hfSettings, expectedEmbeddingsGraphContentsDefault, true);
}

TEST_F(GraphCreationTest, positiveTextToSpeechWithVersionString) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_TO_SPEECH_GRAPH;
    ovms::TextToSpeechGraphSettingsImpl textToSpeechGraphSettings;
    hfSettings.graphSettings = std::move(textToSpeechGraphSettings);
    assertCreatedGraphEquals(hfSettings, expectedTextToSpeechGraphContentsDefault, true);
}

TEST_F(GraphCreationTest, positiveSTTWithVersionString) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::SPEECH_TO_TEXT_GRAPH;
    ovms::SpeechToTextGraphSettingsImpl speechToTextGraphSettings;
    hfSettings.graphSettings = std::move(speechToTextGraphSettings);
    assertCreatedGraphEquals(hfSettings, expectedSpeechToTextGraphContentsDefault, true);
}

TEST_F(GraphCreationTest, positiveImageGenWithVersionString) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::IMAGE_GENERATION_GRAPH;
    ovms::ImageGenerationGraphSettingsImpl imageGenerationGraphSettings;
    hfSettings.graphSettings = std::move(imageGenerationGraphSettings);
    assertCreatedGraphEquals(hfSettings, expectedImageGenerationGraphContentsDefault, true);
}

TEST_F(GraphCreationTest, positiveDefault) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_GENERATION_GRAPH;
    assertCreatedGraphEquals(hfSettings, expectedDefaultGraphContents);
}

TEST_F(GraphCreationTest, positiveDraftAndFuse) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_GENERATION_GRAPH;
    ovms::TextGenGraphSettingsImpl graphSettings;
    graphSettings.draftModelDirName = "/ovms/src/test/llm_testing/mzeglars/dummy-cyclic-gpt2-ov";
    graphSettings.dynamicSplitFuse = "false";

    hfSettings.graphSettings = std::move(graphSettings);
    assertCreatedGraphEquals(hfSettings, expectedDraftAndFuseGraphContents);
}

TEST_F(GraphCreationTest, draftModelPathWithWindowsSeparators) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_GENERATION_GRAPH;
    ovms::TextGenGraphSettingsImpl graphSettings;
    graphSettings.draftModelPath = R"(D:\Work\test\draft)";
    hfSettings.graphSettings = std::move(graphSettings);

    const std::string graphContents = createGraphAndReadContents(hfSettings);
#ifdef _WIN32
    EXPECT_NE(graphContents.find(R"(draft_models_path: "D:/Work/test/draft")"), std::string::npos);
#else
    EXPECT_NE(graphContents.find(R"(draft_models_path: "D:\\Work\\test\\draft")"), std::string::npos);
#endif
}

TEST_F(GraphCreationTest, draftSourceModelWithWindowsSeparators) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_GENERATION_GRAPH;
    ovms::TextGenGraphSettingsImpl graphSettings;
    graphSettings.draftModelDirName = R"(D:\Work\test\draft)";
    hfSettings.graphSettings = std::move(graphSettings);

    const std::string graphContents = createGraphAndReadContents(hfSettings);
    EXPECT_NE(graphContents.find(R"(draft_models_path: "D--Work-test-draft")"), std::string::npos);
    EXPECT_EQ(ovms::GraphExport::getDraftModelDirectoryName(R"(D:\Work\test\draft)"), "D--Work-test-draft");
}

const std::string expectedDraftEagle3GraphContents = R"(
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
    node: {
    name: "LLMExecutor"
    calculator: "HttpLLMCalculator"
    input_stream: "LOOPBACK:loopback"
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    input_side_packet: "LLM_NODE_RESOURCES:llm"
    input_side_packet: "LLM_NODE_EXECUTION_CONTEXTS:llm_ctx"
    output_stream: "LOOPBACK:loopback"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
    input_stream_info: {
        tag_index: 'LOOPBACK:0',
        back_edge: true
    }
    node_options: {
        [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
            max_num_seqs:256,
            models_path: "./",
            enable_prefix_caching: true,
            cache_size: 10,
            # Speculative decoding configuration
            draft_models_path: "-ovms-src-test-llm_testing-mzeglars-dummy-cyclic-gpt2-ov",
            draft_eagle3_mode: true,
        }
    }
    input_stream_handler {
        input_stream_handler: "SyncSetInputStreamHandler",
        options {
        [mediapipe.SyncSetInputStreamHandlerOptions.ext] {
            sync_set {
            tag_index: "LOOPBACK:0"
            }
        }
        }
    }
    }
)";

TEST_F(GraphCreationTest, positiveDraftEagle3Mode) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_GENERATION_GRAPH;
    ovms::TextGenGraphSettingsImpl graphSettings;
    graphSettings.draftModelDirName = "/ovms/src/test/llm_testing/mzeglars/dummy-cyclic-gpt2-ov";
    graphSettings.draftEagle3Mode = true;
    hfSettings.graphSettings = std::move(graphSettings);
    assertCreatedGraphEquals(hfSettings, expectedDraftEagle3GraphContents);
}

TEST_F(GraphCreationTest, positiveGGUF) {
    this->filesToPrintInCaseOfFailure.emplace_back("graph.pbtxt");
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_GENERATION_GRAPH;
    hfSettings.ggufFilename = "PRETTY_GOOD_GGUF_MODEL.gguf";
    assertCreatedGraphEquals(hfSettings, expectedGGUFGraphContents);
}

TEST_F(GraphCreationTest, WillOverwriteExistingGraphPbtxtGGUF) {
    this->filesToPrintInCaseOfFailure.emplace_back("graph.pbtxt");
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_GENERATION_GRAPH;
    hfSettings.ggufFilename = "PRETTY_GOOD_GGUF_MODEL.gguf";
    assertCreatedGraphEquals(hfSettings, expectedGGUFGraphContents);

    hfSettings.ggufFilename = "PRETTY_GOOD_GGUF_MODEL_Q8-00001-of-20000.gguf";
    assertCreatedGraphEquals(hfSettings, expectedGGUFGraphContents2);
}

TEST_F(GraphCreationTest, rerankPositiveNonDefault) {
    ovms::HFSettingsImpl hfSettings;
    auto& exportSettings = hfSettings.exportSettings;
    hfSettings.task = ovms::RERANK_GRAPH;
    ovms::RerankGraphSettingsImpl rerankGraphSettings;
    exportSettings.targetDevice = "GPU";
    exportSettings.modelName = "myModel";
    exportSettings.modelPath = "/some/path";
    exportSettings.pluginConfig.numStreams = 2;
    rerankGraphSettings.maxAllowedChunks = 18;
    hfSettings.graphSettings = std::move(rerankGraphSettings);

    assertCreatedGraphEquals(hfSettings, expectedRerankGraphContentsNonDefault);
}

TEST_F(GraphCreationTest, rerankPositiveDefault) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.exportSettings.pluginConfig.numStreams = 1;
    hfSettings.task = ovms::RERANK_GRAPH;
    ovms::RerankGraphSettingsImpl rerankGraphSettings;
    hfSettings.graphSettings = std::move(rerankGraphSettings);

    assertCreatedGraphEquals(hfSettings, expectedRerankGraphContentsDefault);
}

TEST_F(GraphCreationTest, rerankCreatedPbtxtInvalid) {
    ovms::HFSettingsImpl hfSettings;
    auto& exportSettings = hfSettings.exportSettings;
    hfSettings.task = ovms::RERANK_GRAPH;
    ovms::RerankGraphSettingsImpl rerankGraphSettings;
    exportSettings.targetDevice = "GPU";
    exportSettings.modelPath = "/model/path\"";
    exportSettings.pluginConfig.numStreams = 2;
    hfSettings.graphSettings = std::move(rerankGraphSettings);
    std::string graphPath = ovms::FileSystem::appendSlash(this->directoryPath) + "graph.pbtxt";
    std::unique_ptr<ovms::GraphExport> graphExporter = std::make_unique<ovms::GraphExport>();
    auto status = graphExporter->createServableConfig(this->directoryPath, hfSettings);
#if (MEDIAPIPE_DISABLE == 0)
    ASSERT_EQ(status, ovms::StatusCode::MEDIAPIPE_GRAPH_CONFIG_FILE_INVALID);
#else
    ASSERT_EQ(status, ovms::StatusCode::OK);
#endif
}

TEST_F(GraphCreationTest, embeddingsPositiveNonDefault) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::EMBEDDINGS_GRAPH;
    ovms::EmbeddingsGraphSettingsImpl embeddingsGraphSettings;
    hfSettings.exportSettings.targetDevice = "GPU";
    hfSettings.exportSettings.modelName = "myModel";
    hfSettings.exportSettings.modelPath = "/model1/path";
    hfSettings.exportSettings.pluginConfig.numStreams = 2;
    embeddingsGraphSettings.normalize = "false";
    embeddingsGraphSettings.truncate = "true";
    embeddingsGraphSettings.pooling = "LAST";
    embeddingsGraphSettings.maxLength = 512;
    embeddingsGraphSettings.maxBatchSize = 32;
    hfSettings.graphSettings = std::move(embeddingsGraphSettings);
    assertCreatedGraphEquals(hfSettings, expectedEmbeddingsGraphContents);
}

TEST_F(GraphCreationTest, embeddingsPositiveDefault) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::EMBEDDINGS_GRAPH;
    ovms::EmbeddingsGraphSettingsImpl embeddingsGraphSettings;
    hfSettings.graphSettings = std::move(embeddingsGraphSettings);
    hfSettings.exportSettings.pluginConfig.numStreams = 1;
    assertCreatedGraphEquals(hfSettings, expectedEmbeddingsGraphContentsDefault);
}

TEST_F(GraphCreationTest, embeddingsCreatedPbtxtInvalid) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::EMBEDDINGS_GRAPH;
    ovms::EmbeddingsGraphSettingsImpl embeddingsGraphSettings;
    hfSettings.exportSettings.targetDevice = "GPU";
    hfSettings.exportSettings.modelPath = "/model/path\"";
    hfSettings.exportSettings.pluginConfig.numStreams = 2;
    embeddingsGraphSettings.normalize = "true";
    embeddingsGraphSettings.pooling = "CLS";
    hfSettings.graphSettings = std::move(embeddingsGraphSettings);
    std::unique_ptr<ovms::GraphExport> graphExporter = std::make_unique<ovms::GraphExport>();
    auto status = graphExporter->createServableConfig(this->directoryPath, hfSettings);
#if (MEDIAPIPE_DISABLE == 0)
    ASSERT_EQ(status, ovms::StatusCode::MEDIAPIPE_GRAPH_CONFIG_FILE_INVALID);
#else
    ASSERT_EQ(status, ovms::StatusCode::OK);
#endif
}
TEST_F(GraphCreationTest, embeddingsDoubleSetNumStreams) {
    // by default for embeddings we set numStreams=1 in CLI
    // we should ignore double setting & check if equals the one from `--plugin_config`
    // if both `--num_streams` is used to change from 1 and `--plugin_config` is used with
    // num streams we trigger error
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::EMBEDDINGS_GRAPH;
    ovms::EmbeddingsGraphSettingsImpl embeddingsGraphSettings;
    hfSettings.exportSettings.targetDevice = "GPU";
    hfSettings.exportSettings.modelName = "myModel";
    hfSettings.exportSettings.pluginConfig.numStreams = 1;  // imitates default from CLI
    // note here we use int not string num_streams so this shows way to overwrite type
    hfSettings.exportSettings.pluginConfig.manualString = "{\"NUM_STREAMS\":1}";
    embeddingsGraphSettings.normalize = "true";
    embeddingsGraphSettings.pooling = "CLS";
    hfSettings.graphSettings = std::move(embeddingsGraphSettings);
    std::unique_ptr<ovms::GraphExport> graphExporter = std::make_unique<ovms::GraphExport>();
    auto status = graphExporter->createServableConfig(this->directoryPath, hfSettings);
    ASSERT_EQ(status, ovms::StatusCode::OK);
    hfSettings.exportSettings.pluginConfig.numStreams = 2;  // non-default value - it should fail
    status = graphExporter->createServableConfig(this->directoryPath, hfSettings);
    ASSERT_EQ(status, ovms::StatusCode::PLUGIN_CONFIG_CONFLICTING_PARAMETERS) << status.string();
}

TEST_F(GraphCreationTest, textToSpeechPositiveNonDefault) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_TO_SPEECH_GRAPH;
    ovms::TextToSpeechGraphSettingsImpl textToSpeechGraphSettings;
    hfSettings.exportSettings.targetDevice = "GPU";
    hfSettings.exportSettings.modelName = "myModel";
    hfSettings.exportSettings.modelPath = "/model1/path";
    hfSettings.exportSettings.pluginConfig.numStreams = 2;
    hfSettings.graphSettings = std::move(textToSpeechGraphSettings);
    assertCreatedGraphEquals(hfSettings, expectedTextToSpeechGraphContents);
}

TEST_F(GraphCreationTest, textToSpeechPositiveDefault) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_TO_SPEECH_GRAPH;
    ovms::TextToSpeechGraphSettingsImpl textToSpeechGraphSettings;
    hfSettings.graphSettings = std::move(textToSpeechGraphSettings);
    assertCreatedGraphEquals(hfSettings, expectedTextToSpeechGraphContentsDefault);
}

TEST_F(GraphCreationTest, textToSpeechPositiveKokoro) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_TO_SPEECH_GRAPH;
    hfSettings.exportSettings.modelName = "myModel";
    hfSettings.exportSettings.modelType = "kokoro";
    ovms::TextToSpeechGraphSettingsImpl textToSpeechGraphSettings;
    hfSettings.graphSettings = std::move(textToSpeechGraphSettings);
    std::string graphPath = ovms::FileSystem::appendSlash(this->directoryPath) + "graph.pbtxt";
    std::unique_ptr<ovms::GraphExport> graphExporter = std::make_unique<ovms::GraphExport>();
    auto status = graphExporter->createServableConfig(this->directoryPath, hfSettings);
    ASSERT_EQ(status, ovms::StatusCode::OK);

    std::string graphContents = GetFileContents(graphPath);
    ASSERT_EQ(expectedTextToSpeechGraphContentsKokoro, removeGeneratedGraphHeaders(graphContents)) << graphContents;
}

TEST_F(GraphCreationTest, textToSpeechCreatedPbtxtInvalid) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_TO_SPEECH_GRAPH;
    ovms::TextToSpeechGraphSettingsImpl textToSpeechGraphSettings;
    hfSettings.exportSettings.targetDevice = "GPU";
    hfSettings.exportSettings.modelPath = "/model/path\"";
    hfSettings.exportSettings.pluginConfig.numStreams = 2;
    hfSettings.graphSettings = std::move(textToSpeechGraphSettings);
    std::unique_ptr<ovms::GraphExport> graphExporter = std::make_unique<ovms::GraphExport>();
    auto status = graphExporter->createServableConfig(this->directoryPath, hfSettings);
#if (MEDIAPIPE_DISABLE == 0)
    ASSERT_EQ(status, ovms::StatusCode::MEDIAPIPE_GRAPH_CONFIG_FILE_INVALID);
#else
    ASSERT_EQ(status, ovms::StatusCode::OK);
#endif
}

TEST_F(GraphCreationTest, speechToTextPositiveNonDefault) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::SPEECH_TO_TEXT_GRAPH;
    ovms::SpeechToTextGraphSettingsImpl speechToTextGraphSettings;
    hfSettings.exportSettings.targetDevice = "GPU";
    hfSettings.exportSettings.modelName = "myModel";
    hfSettings.exportSettings.modelPath = "/model1/path";
    hfSettings.exportSettings.pluginConfig.numStreams = 2;
    hfSettings.graphSettings = std::move(speechToTextGraphSettings);
    assertCreatedGraphEquals(hfSettings, expectedSpeechToTextGraphContents);
}

TEST_F(GraphCreationTest, speechToTextPositiveDefault) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::SPEECH_TO_TEXT_GRAPH;
    ovms::SpeechToTextGraphSettingsImpl speechToTextGraphSettings;
    hfSettings.graphSettings = std::move(speechToTextGraphSettings);
    assertCreatedGraphEquals(hfSettings, expectedSpeechToTextGraphContentsDefault);
}

TEST_F(GraphCreationTest, speechToTextCreatedPbtxtInvalid) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::SPEECH_TO_TEXT_GRAPH;
    ovms::SpeechToTextGraphSettingsImpl speechToTextGraphSettings;
    hfSettings.exportSettings.targetDevice = "GPU";
    hfSettings.exportSettings.modelPath = "/model/path\"";
    hfSettings.exportSettings.pluginConfig.numStreams = 2;
    hfSettings.graphSettings = std::move(speechToTextGraphSettings);
    std::unique_ptr<ovms::GraphExport> graphExporter = std::make_unique<ovms::GraphExport>();
    auto status = graphExporter->createServableConfig(this->directoryPath, hfSettings);
#if (MEDIAPIPE_DISABLE == 0)
    ASSERT_EQ(status, ovms::StatusCode::MEDIAPIPE_GRAPH_CONFIG_FILE_INVALID);
#else
    ASSERT_EQ(status, ovms::StatusCode::OK);
#endif
}

TEST_F(GraphCreationTest, positivePluginConfigAll) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_GENERATION_GRAPH;
    ovms::TextGenGraphSettingsImpl graphSettings;
    hfSettings.exportSettings.pluginConfig.kvCachePrecision = "u8";
    hfSettings.exportSettings.pluginConfig.maxPromptLength = 123;
    hfSettings.exportSettings.pluginConfig.modelDistributionPolicy = "PIPELINE_PARALLEL";

    hfSettings.graphSettings = std::move(graphSettings);

    assertCreatedGraphEquals(hfSettings, expectedFullPluginGraphContents);
}

TEST_F(GraphCreationTest, positiveWithParsersAndToolGuidedGeneration) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_GENERATION_GRAPH;
    ovms::TextGenGraphSettingsImpl graphSettings;
    graphSettings.reasoningParser = "REASONING_PARSER";
    graphSettings.toolParser = "TOOL_PARSER";
    graphSettings.enableToolGuidedGeneration = "true";

    hfSettings.graphSettings = std::move(graphSettings);

    assertCreatedGraphEquals(hfSettings, expectedGraphContentsWithResponseParser);
}

TEST_F(GraphCreationTest, chatTemplateEngineIsEmittedOnlyWhenExplicit) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_GENERATION_GRAPH;
    hfSettings.graphSettings = ovms::TextGenGraphSettingsImpl{};

    EXPECT_EQ(createGraphAndReadContents(hfSettings).find("chat_template_engine:"), std::string::npos);

    std::get<ovms::TextGenGraphSettingsImpl>(hfSettings.graphSettings).chatTemplateEngine = "MINJA";
    EXPECT_NE(createGraphAndReadContents(hfSettings).find("chat_template_engine: MINJA"), std::string::npos);
}

TEST_F(GraphCreationTest, inputVisionIsEmittedOnlyWhenExplicit) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_GENERATION_GRAPH;
    hfSettings.graphSettings = ovms::TextGenGraphSettingsImpl{};

    EXPECT_EQ(createGraphAndReadContents(hfSettings).find("input_vision:"), std::string::npos);

    auto& graphSettings = std::get<ovms::TextGenGraphSettingsImpl>(hfSettings.graphSettings);
    graphSettings.inputVideoFps = 1.5F;
    graphSettings.inputVideoMaxFrames = 8;
    const std::string contents = createGraphAndReadContents(hfSettings);
    EXPECT_NE(contents.find("input_vision: {"), std::string::npos);
    EXPECT_NE(contents.find("video_fps: 1.5,"), std::string::npos);
    EXPECT_NE(contents.find("video_max_frames: 8,"), std::string::npos);
}

TEST_F(GraphCreationTest, cacheOffloadConfigIsEmittedOnlyWhenExplicit) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_GENERATION_GRAPH;
    hfSettings.graphSettings = ovms::TextGenGraphSettingsImpl{};

    EXPECT_EQ(createGraphAndReadContents(hfSettings).find("cache_offload_config:"), std::string::npos);

    auto& graphSettings = std::get<ovms::TextGenGraphSettingsImpl>(hfSettings.graphSettings);
    graphSettings.kvCacheOffloadSsdCapacityGb = 1.5;
    graphSettings.kvCacheOffloadDramCapacityGb = 0.25;
    graphSettings.kvCacheOffloadDir = "kv_cache";
    graphSettings.kvCacheOffloadReuseSsdCache = "false";
    graphSettings.kvCacheOffloadWritePolicy = "WRITE_THROUGH";
    const std::string contents = createGraphAndReadContents(hfSettings);
    EXPECT_NE(contents.find("cache_offload_config: {"), std::string::npos);
    EXPECT_NE(contents.find("ssd_cache_capacity_gb: 1.5,"), std::string::npos);
    EXPECT_NE(contents.find("dram_cache_capacity_gb: 0.25,"), std::string::npos);
    EXPECT_NE(contents.find("kv_cache_dir: \"kv_cache\","), std::string::npos);
    EXPECT_NE(contents.find("reuse_ssd_cache: false,"), std::string::npos);
    EXPECT_NE(contents.find("write_policy: WRITE_THROUGH,"), std::string::npos);
    EXPECT_EQ(contents.find("plugin_config: \""), std::string::npos);
}

TEST_F(GraphCreationTest, cacheOffloadConfigEmitsOnlyGivenFields) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_GENERATION_GRAPH;
    ovms::TextGenGraphSettingsImpl graphSettings;
    graphSettings.kvCacheOffloadSsdCapacityGb = 2;
    graphSettings.kvCacheOffloadDir = "/absolute/kv_cache";
    hfSettings.graphSettings = std::move(graphSettings);
    const std::string contents = createGraphAndReadContents(hfSettings);
    EXPECT_NE(contents.find("ssd_cache_capacity_gb: 2,"), std::string::npos);
    EXPECT_NE(contents.find("kv_cache_dir: \"/absolute/kv_cache\","), std::string::npos);
    EXPECT_EQ(contents.find("dram_cache_capacity_gb:"), std::string::npos);
    EXPECT_EQ(contents.find("reuse_ssd_cache:"), std::string::npos);
    EXPECT_EQ(contents.find("write_policy:"), std::string::npos);
    EXPECT_EQ(contents.find("plugin_config: \""), std::string::npos);
}

TEST_F(GraphCreationTest, cacheOffloadPluginConfigFromSeparateOptions) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_GENERATION_GRAPH;
    ovms::TextGenGraphSettingsImpl graphSettings;
    graphSettings.kvCacheOffloadSsdCapacityGb = 2;
    graphSettings.kvCacheOffloadDir = "kv_cache";
    graphSettings.kvCacheOffloadPluginPath = "/opt/plugins/libstore.so";
    graphSettings.kvCacheOffloadPluginProvider = "provider";
    graphSettings.kvCacheOffloadPluginTimeoutMs = 500;
    graphSettings.kvCacheOffloadPluginDebugLogPath = "plugin_logs";
    hfSettings.graphSettings = std::move(graphSettings);
    const std::string contents = createGraphAndReadContents(hfSettings);
    EXPECT_NE(contents.find(R"(plugin_config: "{\"library_path\":\"/opt/plugins/libstore.so\",\"provider_name\":\"provider\",\"timeout_ms\":500,\"debug_log_path\":\"plugin_logs\"}",)"), std::string::npos) << contents;
}

TEST_F(GraphCreationTest, cacheOffloadPluginConfigFromJsonMergedWithSeparateOptions) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_GENERATION_GRAPH;
    ovms::TextGenGraphSettingsImpl graphSettings;
    graphSettings.kvCacheOffloadSsdCapacityGb = 2;
    graphSettings.kvCacheOffloadDir = "kv_cache";
    graphSettings.kvCacheOffloadPluginConfig = R"({"library_path": "C:/plugins/store.dll", "properties": {"key": "value"}})";
    graphSettings.kvCacheOffloadPluginProvider = "provider";
    hfSettings.graphSettings = std::move(graphSettings);
    const std::string contents = createGraphAndReadContents(hfSettings);
    EXPECT_NE(contents.find(R"(plugin_config: "{\"library_path\":\"C:/plugins/store.dll\",\"properties\":{\"key\":\"value\"},\"provider_name\":\"provider\"}",)"), std::string::npos) << contents;
}

TEST_F(GraphCreationTest, cacheOffloadPluginConfigConflictingOptionRejected) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_GENERATION_GRAPH;
    ovms::TextGenGraphSettingsImpl graphSettings;
    graphSettings.kvCacheOffloadPluginConfig = R"({"library_path": "/opt/plugins/libstore.so"})";
    graphSettings.kvCacheOffloadPluginPath = "/opt/plugins/other.so";
    hfSettings.graphSettings = std::move(graphSettings);
    std::unique_ptr<ovms::GraphExport> graphExporter = std::make_unique<ovms::GraphExport>();
    auto status = graphExporter->createServableConfig(this->directoryPath, hfSettings);
    EXPECT_EQ(status, ovms::StatusCode::PLUGIN_CONFIG_CONFLICTING_PARAMETERS) << status.string();
}

TEST_F(GraphCreationTest, cacheOffloadPluginConfigNotJsonObjectRejected) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_GENERATION_GRAPH;
    ovms::TextGenGraphSettingsImpl graphSettings;
    graphSettings.kvCacheOffloadPluginConfig = "[1]";
    hfSettings.graphSettings = std::move(graphSettings);
    std::unique_ptr<ovms::GraphExport> graphExporter = std::make_unique<ovms::GraphExport>();
    auto status = graphExporter->createServableConfig(this->directoryPath, hfSettings);
    EXPECT_EQ(status, ovms::StatusCode::PLUGIN_CONFIG_WRONG_FORMAT) << status.string();
}

TEST_F(GraphCreationTest, positivePluginConfigOne) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_GENERATION_GRAPH;
    ovms::TextGenGraphSettingsImpl graphSettings;
    hfSettings.exportSettings.pluginConfig.kvCachePrecision = "u8";
    hfSettings.graphSettings = std::move(graphSettings);

    assertCreatedGraphEquals(hfSettings, expectedOneSettingPluginGraphContents);
}

TEST_F(GraphCreationTest, negativeCreateFileWrongDirectoryPaths) {
    ovms::HFSettingsImpl hfSettings;

    std::unique_ptr<ovms::GraphExport> graphExporter = std::make_unique<ovms::GraphExport>();
    auto status = graphExporter->createServableConfig("", hfSettings);
    ASSERT_EQ(status, ovms::StatusCode::PATH_INVALID);

    status = graphExporter->createServableConfig("/does/not/exist", hfSettings);
    ASSERT_EQ(status, ovms::StatusCode::PATH_INVALID);
}

TEST_F(GraphCreationTest, negativeGraphOptionsNotInitialized) {
    ovms::HFSettingsImpl hfSettings;

    hfSettings.task = ovms::RERANK_GRAPH;
    std::unique_ptr<ovms::GraphExport> graphExporter = std::make_unique<ovms::GraphExport>();
    auto status = graphExporter->createServableConfig(this->directoryPath, hfSettings);
    ASSERT_EQ(status, ovms::StatusCode::INTERNAL_ERROR);

    hfSettings.task = ovms::EMBEDDINGS_GRAPH;
    status = graphExporter->createServableConfig(this->directoryPath, hfSettings);
    ASSERT_EQ(status, ovms::StatusCode::INTERNAL_ERROR);

    hfSettings.task = ovms::TEXT_TO_SPEECH_GRAPH;
    status = graphExporter->createServableConfig(this->directoryPath, hfSettings);
    ASSERT_EQ(status, ovms::StatusCode::INTERNAL_ERROR);

    hfSettings.task = ovms::SPEECH_TO_TEXT_GRAPH;
    status = graphExporter->createServableConfig(this->directoryPath, hfSettings);
    ASSERT_EQ(status, ovms::StatusCode::INTERNAL_ERROR);

    hfSettings.task = ovms::IMAGE_GENERATION_GRAPH;
    status = graphExporter->createServableConfig(this->directoryPath, hfSettings);
    ASSERT_EQ(status, ovms::StatusCode::INTERNAL_ERROR);

    hfSettings.task = ovms::UNKNOWN_GRAPH;
    status = graphExporter->createServableConfig(this->directoryPath, hfSettings);
    ASSERT_EQ(status, ovms::StatusCode::INTERNAL_ERROR);

    // Default constructable variant
    hfSettings.task = ovms::TEXT_GENERATION_GRAPH;
    status = graphExporter->createServableConfig(this->directoryPath, hfSettings);
    ASSERT_EQ(status, ovms::StatusCode::OK) << status.string();
}

TEST_F(GraphCreationTest, negativeCreatedPbtxtInvalid) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_GENERATION_GRAPH;
    ovms::TextGenGraphSettingsImpl graphSettings;
    hfSettings.exportSettings.modelPath = "invalid\"";
    hfSettings.graphSettings = std::move(graphSettings);
    std::string graphPath = ovms::FileSystem::appendSlash(this->directoryPath) + "graph.pbtxt";
    std::string subconfigPath = ovms::FileSystem::appendSlash(this->directoryPath) + "subconfig.json";
    std::unique_ptr<ovms::GraphExport> graphExporter = std::make_unique<ovms::GraphExport>();
    auto status = graphExporter->createServableConfig(this->directoryPath, hfSettings);
#if (MEDIAPIPE_DISABLE == 0)
    ASSERT_EQ(status, ovms::StatusCode::MEDIAPIPE_GRAPH_CONFIG_FILE_INVALID);
#else
    ASSERT_EQ(status, ovms::StatusCode::OK);
#endif
}
TEST_F(GraphCreationTest, positiveTextGeneration) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_GENERATION_GRAPH;
    ovms::TextGenGraphSettingsImpl graphSettings;
    hfSettings.graphSettings = std::move(graphSettings);
    hfSettings.exportSettings.targetDevice = "NPU";
    hfSettings.exportSettings.pluginConfig.useNpuPrefixCaching = true;
    std::string graphContents = createGraphAndReadContents(hfSettings);
    assertGraphQueueHeader(graphContents, hfSettings);
}

TEST_F(GraphCreationTest, imageGenerationPositiveDefault) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::IMAGE_GENERATION_GRAPH;
    ovms::ImageGenerationGraphSettingsImpl imageGenerationGraphSettings;
    hfSettings.graphSettings = std::move(imageGenerationGraphSettings);
    assertCreatedGraphEquals(hfSettings, expectedImageGenerationGraphContentsDefault);
}

TEST_F(GraphCreationTest, imageGenerationPositiveFull) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::IMAGE_GENERATION_GRAPH;
    ovms::ImageGenerationGraphSettingsImpl imageGenerationGraphSettings;
    hfSettings.exportSettings.pluginConfig.numStreams = 14;
    hfSettings.exportSettings.pluginConfig.cacheDir = "/cache";
    hfSettings.exportSettings.targetDevice = "GPU";
    imageGenerationGraphSettings.defaultResolution = "300x400";
    imageGenerationGraphSettings.maxResolution = "3000x4000";
    imageGenerationGraphSettings.maxNumberImagesPerPrompt = 7;
    imageGenerationGraphSettings.defaultNumInferenceSteps = 2;
    imageGenerationGraphSettings.maxNumInferenceSteps = 3;
    hfSettings.graphSettings = std::move(imageGenerationGraphSettings);
    assertCreatedGraphEquals(hfSettings, expectedImageGenerationGraphContents);
}

#ifdef _WIN32
TEST_F(GraphCreationTest, windowsBackslashesInModelPathAreNormalized) {
    // On Windows, model_path may contain backslashes. The graph parser expects forward slashes,
    // so constructModelsPath must convert them. Verify the written pbtxt uses forward slashes.
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_GENERATION_GRAPH;
    ovms::TextGenGraphSettingsImpl graphSettings;
    hfSettings.exportSettings.modelPath = "c:\\models\\Qwen3-35B";
    hfSettings.graphSettings = std::move(graphSettings);
    std::string graphPath = ovms::FileSystem::appendSlash(this->directoryPath) + "graph.pbtxt";
    std::unique_ptr<ovms::GraphExport> graphExporter = std::make_unique<ovms::GraphExport>();
    auto status = graphExporter->createServableConfig(this->directoryPath, hfSettings);
    ASSERT_EQ(status, ovms::StatusCode::OK);

    std::string graphContents = GetFileContents(graphPath);
    EXPECT_NE(std::string::npos, graphContents.find("models_path: \"c:/models/Qwen3-35B\"")) << graphContents;
    EXPECT_EQ(std::string::npos, graphContents.find("models_path: \"c:\\models")) << "Backslashes must not appear in models_path";
}

TEST_F(GraphCreationTest, windowsBackslashesInGGUFModelPathAreNormalized) {
    // Same as above but for GGUF paths, where a filename is joined to the model path.
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_GENERATION_GRAPH;
    hfSettings.exportSettings.modelPath = "c:\\models\\Qwen3-35B";
    hfSettings.ggufFilename = "model.gguf";
    std::string graphPath = ovms::FileSystem::appendSlash(this->directoryPath) + "graph.pbtxt";
    std::unique_ptr<ovms::GraphExport> graphExporter = std::make_unique<ovms::GraphExport>();
    auto status = graphExporter->createServableConfig(this->directoryPath, hfSettings);
    ASSERT_EQ(status, ovms::StatusCode::OK);

    std::string graphContents = GetFileContents(graphPath);
    EXPECT_NE(std::string::npos, graphContents.find("models_path: \"c:/models/Qwen3-35B/model.gguf\"")) << graphContents;
    EXPECT_EQ(std::string::npos, graphContents.find("models_path: \"c:\\models")) << "Backslashes must not appear in models_path";
}

TEST_F(GraphCreationTest, windowsBackslashesInCacheDirAreNormalizedInPluginConfig) {
    ovms::ExportSettings exportSettings;
    exportSettings.pluginConfig.cacheDir = "c:\\models\\cache";

    auto res = ovms::GraphExport::createPluginString(exportSettings);
    ASSERT_TRUE(std::holds_alternative<std::optional<std::string>>(res));
    auto pluginConfig = std::get<std::optional<std::string>>(res);
    ASSERT_TRUE(pluginConfig.has_value());
    EXPECT_NE(std::string::npos, pluginConfig.value().find("\"CACHE_DIR\":\"c:/models/cache\""));
    EXPECT_EQ(std::string::npos, pluginConfig.value().find("\\\\")) << pluginConfig.value();
}
#endif  // _WIN32
TEST_F(GraphCreationTest, pluginConfigAsString) {
    ovms::ExportSettings exportSettings;

    auto& pluginConfig = exportSettings.pluginConfig;
    std::optional<std::string> stringPluginConfig;
    pluginConfig.kvCachePrecision = "u8";
    pluginConfig.maxPromptLength = 256;
    pluginConfig.modelDistributionPolicy = "TENSOR_PARALLEL";
    // note here we use int not string num_streams so this shows way to overwrite type
    pluginConfig.manualString = "{\"NUM_STREAMS\":4}";
    auto res = ovms::GraphExport::createPluginString(exportSettings);
    ASSERT_TRUE(std::holds_alternative<std::optional<std::string>>(res));
    ASSERT_EQ(std::get<std::optional<std::string>>(res).value(),
        "{\"NUM_STREAMS\":4,\"KV_CACHE_PRECISION\":\"u8\",\"MAX_PROMPT_LEN\":256,\"MODEL_DISTRIBUTION_POLICY\":\"TENSOR_PARALLEL\"}");
}

TEST_F(GraphCreationTest, offloadMoePluginConfig) {
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_GENERATION_GRAPH;
    auto& graphSettings = std::get<ovms::TextGenGraphSettingsImpl>(hfSettings.graphSettings);
    for (const std::string ratio : {"0", "40", "100"}) {
        graphSettings.offloadMoeRatio = ratio;
        const std::string graph = createGraphAndReadContents(hfSettings);
        EXPECT_NE(graph.find("offload_moe_ratio: \"" + ratio + "\""), std::string::npos);
        EXPECT_EQ(graph.find("WEIGHTS_PATH"), std::string::npos);
        EXPECT_EQ(graph.find("OFFLOAD_RATIO"), std::string::npos);
        EXPECT_EQ(graph.find(this->directoryPath), std::string::npos);
    }
    const std::string manualConfig = "{\"OFFLOAD_RATIO\":\"75\",\"WEIGHTS_PATH\":\"/custom.bin\"}";
    hfSettings.exportSettings.pluginConfig.manualString = manualConfig;
    EXPECT_NE(createGraphAndReadContents(hfSettings).find(manualConfig), std::string::npos);
}

TEST_F(GraphCreationTest, pluginConfigNegative) {
    using ovms::Status;
    ovms::PluginConfigSettingsImpl pluginConfig;
    ovms::ExportSettings exportSettings;
    std::optional<std::string> stringPluginConfig;
    pluginConfig.kvCachePrecision = "u8";
    pluginConfig.maxPromptLength = 256;
    pluginConfig.modelDistributionPolicy = "TENSOR_PARALLEL";
    pluginConfig.cacheDir = "/cache";

    exportSettings.pluginConfig = pluginConfig;
    exportSettings.pluginConfig.manualString = "{\"KV_CACHE_PRECISION\":\"fp16\"}";
    auto res = ovms::GraphExport::createPluginString(exportSettings);
    ASSERT_TRUE(std::holds_alternative<ovms::Status>(res));
    ASSERT_EQ(std::get<Status>(res), ovms::StatusCode::PLUGIN_CONFIG_CONFLICTING_PARAMETERS);

    exportSettings.pluginConfig.manualString = "{\"MAX_PROMPT_LEN\":512}";
    res = ovms::GraphExport::createPluginString(exportSettings);
    ASSERT_TRUE(std::holds_alternative<ovms::Status>(res));
    ASSERT_EQ(std::get<Status>(res), ovms::StatusCode::PLUGIN_CONFIG_CONFLICTING_PARAMETERS);

    exportSettings.pluginConfig.manualString = "{\"CACHE_DIR\":\"/cache\"}";
    res = ovms::GraphExport::createPluginString(exportSettings);
    ASSERT_TRUE(std::holds_alternative<ovms::Status>(res));
    ASSERT_EQ(std::get<Status>(res), ovms::StatusCode::PLUGIN_CONFIG_CONFLICTING_PARAMETERS);
    exportSettings.pluginConfig.manualString = "{\"MODEL_DISTRIBUTION_POLICY\":\"PIPELINE_PARALLEL\"}";
    res = ovms::GraphExport::createPluginString(exportSettings);
    ASSERT_TRUE(std::holds_alternative<ovms::Status>(res));
    ASSERT_EQ(std::get<Status>(res), ovms::StatusCode::PLUGIN_CONFIG_CONFLICTING_PARAMETERS);
}
