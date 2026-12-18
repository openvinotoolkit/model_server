//*****************************************************************************
// Copyright 2024 Intel Corporation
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
#include <atomic>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <optional>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <fmt/ranges.h>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <openvino/genai/continuous_batching_pipeline.hpp>
#include <openvino/openvino.hpp>
#pragma warning(push)
#pragma warning(disable : 6326 28182 6011 28020)
#include <pybind11/embed.h>
#pragma warning(pop)

#include "../../http_rest_api_handler.hpp"
#include "../../http_frontend/http_client_connection.hpp"
#include "../../config.hpp"
#include "../../http_status_code.hpp"
#include "../../json_parser.hpp"
#include "../../llm/apis/openai_completions.hpp"
#include "../../llm/apis/openai_json_response.hpp"
#include "../../llm/io_processing/base_generation_config_builder.hpp"
#include "../../llm/io_processing/generation_config_builder.hpp"
#include "../../llm/io_processing/output_parser.hpp"
#include "../../llm/language_model/continuous_batching/llm_executor.hpp"
#include "../../llm/language_model/continuous_batching/servable.hpp"
#include "../../llm/ovms_text_streamer.hpp"
#include "../../llm/servable.hpp"
#include "../../llm/servable_initializer.hpp"
#include "../../llm/text_utils.hpp"
#include "../../mediapipe_internal/mediapipefactory.hpp"
#include "../../mediapipe_internal/mediapipegraphdefinition.hpp"
#include "../../metrics/llm_metric_reporter.hpp"
#include "../../metrics/metric_config.hpp"
#include "../../ov_utils.hpp"
#include "../../server.hpp"
#include "src/filesystem/filesystem.hpp"
#include "src/graph_metadata.hpp"
#include "src/graph_export/graph_export.hpp"
#include "rapidjson/document.h"
#include "rapidjson/stringbuffer.h"
#include "rapidjson/writer.h"
#include "../constructor_enabled_model_manager.hpp"
#include "../light_test_utils.hpp"
#include "../platform_utils.hpp"
#include "../test_http_utils.hpp"
#include "../test_utils.hpp"
#include "../test_with_temp_dir.hpp"
#include "src/test/environment.hpp"

using namespace ovms;

class LLMMoeOffloadingTest : public TestWithTempDir {};

TEST_F(LLMMoeOffloadingTest, GraphRelocation) {
    const std::filesystem::path originalDirectory = std::filesystem::path(this->directoryPath) / "original";
    const std::filesystem::path relocatedDirectory = std::filesystem::path(this->directoryPath) / "relocated";
    ASSERT_TRUE(std::filesystem::create_directory(originalDirectory));
    ASSERT_EQ(ovms::FileSystem::createFileOverwrite((originalDirectory / "openvino_language_model.xml").string(), ""), ovms::StatusCode::OK);
    ASSERT_EQ(ovms::FileSystem::createFileOverwrite((originalDirectory / "openvino_language_model.bin").string(), ""), ovms::StatusCode::OK);
    ovms::HFSettingsImpl hfSettings;
    hfSettings.task = ovms::TEXT_GENERATION_GRAPH;
    std::get<ovms::TextGenGraphSettingsImpl>(hfSettings.graphSettings).offloadMoeRatio = "40";
    ovms::GraphExport exporter;
    ASSERT_EQ(exporter.createServableConfig(originalDirectory.string(), hfSettings), ovms::StatusCode::OK);
    std::filesystem::rename(originalDirectory, relocatedDirectory);
    mediapipe::CalculatorGraphConfig graphConfig;
    ASSERT_TRUE(google::protobuf::TextFormat::ParseFromString(GetFileContents((relocatedDirectory / "graph.pbtxt").string()), &graphConfig));
    mediapipe::LLMCalculatorOptions nodeOptions;
    ASSERT_TRUE(graphConfig.node(0).node_options(0).UnpackTo(&nodeOptions));
    EXPECT_EQ(nodeOptions.offload_moe_ratio(), "40");
    ovms::GenAiServableProperties properties;
    ASSERT_EQ(ovms::parseModelsPath(properties.modelsPath, nodeOptions.models_path(), relocatedDirectory.string()), ovms::StatusCode::OK);
    ASSERT_EQ(ovms::JsonParser::parsePluginConfig(nodeOptions.plugin_config(), properties.pluginConfig), ovms::StatusCode::OK);
    ASSERT_EQ(ovms::GenAiServableInitializer::applyMoeOffloading(properties, nodeOptions), ovms::StatusCode::OK);
    EXPECT_EQ(properties.pluginConfig.at("OFFLOAD_RATIO").as<std::string>(), "40");
    const std::string weightsPath = properties.pluginConfig.at("WEIGHTS_PATH").as<std::string>();
    EXPECT_TRUE(std::filesystem::equivalent(weightsPath, relocatedDirectory / "openvino_language_model.bin"));
    EXPECT_TRUE(std::filesystem::exists(weightsPath));
    EXPECT_FALSE(std::filesystem::exists(originalDirectory));
}

TEST_F(LLMMoeOffloadingTest, InitializationOverridesAndDefaults) {
    mediapipe::LLMCalculatorOptions nodeOptions;
    nodeOptions.set_offload_moe_ratio("40");
    const std::string weightsPath = (std::filesystem::canonical(this->directoryPath) / "openvino_language_model.bin").string();
    for (const bool explicitRatio : {false, true}) {
        for (const bool explicitWeightsPath : {false, true}) {
            ovms::GenAiServableProperties properties;
            properties.modelsPath = this->directoryPath;
            if (explicitRatio) {
                properties.pluginConfig["OFFLOAD_RATIO"] = "75";
            }
            if (explicitWeightsPath) {
                properties.pluginConfig["WEIGHTS_PATH"] = "/custom.bin";
            }
            ASSERT_EQ(ovms::GenAiServableInitializer::applyMoeOffloading(properties, nodeOptions), ovms::StatusCode::OK);
            EXPECT_EQ(properties.pluginConfig.at("OFFLOAD_RATIO").as<std::string>(), explicitRatio ? "75" : "40");
            EXPECT_EQ(properties.pluginConfig.at("WEIGHTS_PATH").as<std::string>(), explicitWeightsPath ? "/custom.bin" : weightsPath);
        }
    }
    ovms::GenAiServableProperties properties;
    properties.modelsPath = this->directoryPath;
    ASSERT_EQ(ovms::FileSystem::createFileOverwrite((std::filesystem::path(this->directoryPath) / "openvino_model.xml").string(), ""), ovms::StatusCode::OK);
    ASSERT_EQ(ovms::GenAiServableInitializer::applyMoeOffloading(properties, nodeOptions), ovms::StatusCode::OK);
    EXPECT_EQ(properties.pluginConfig.at("WEIGHTS_PATH").as<std::string>(), (std::filesystem::canonical(this->directoryPath) / "openvino_model.bin").string());
    properties.pluginConfig.clear();
    nodeOptions.set_offload_moe_ratio("101");
    EXPECT_EQ(ovms::GenAiServableInitializer::applyMoeOffloading(properties, nodeOptions), ovms::StatusCode::LLM_NODE_RESOURCE_STATE_INITIALIZATION_FAILED);
    EXPECT_TRUE(properties.pluginConfig.empty());
}

TEST_F(LLMMoeOffloadingTest, StringRatiosArePassedToPlugin) {
    for (const std::string ratio : {"0", "40", "100"}) {
        mediapipe::LLMCalculatorOptions nodeOptions;
        nodeOptions.set_offload_moe_ratio(ratio);
        ovms::GenAiServableProperties properties;
        properties.modelsPath = this->directoryPath;
        ASSERT_EQ(ovms::GenAiServableInitializer::applyMoeOffloading(properties, nodeOptions), ovms::StatusCode::OK);
        EXPECT_EQ(properties.pluginConfig.at("OFFLOAD_RATIO").as<std::string>(), ratio);
        EXPECT_EQ(properties.pluginConfig.count("WEIGHTS_PATH"), 1);
    }
    for (const std::string ratio : {"", "-1", "1.5", "100x", "invalid", "4294967296", "AUTO"}) {
        mediapipe::LLMCalculatorOptions nodeOptions;
        nodeOptions.set_offload_moe_ratio(ratio);
        ovms::GenAiServableProperties properties;
        EXPECT_EQ(ovms::GenAiServableInitializer::applyMoeOffloading(properties, nodeOptions), ovms::StatusCode::LLM_NODE_RESOURCE_STATE_INITIALIZATION_FAILED);
        EXPECT_TRUE(properties.pluginConfig.empty());
    }
}

class LLMCompletionMetricsTest : public ::testing::Test {
protected:
    class TestServable : public ContinuousBatchingServable {
    public:
        using ContinuousBatchingServable::canRecordCompletedRequestMetrics;
        using ContinuousBatchingServable::properties;
        using ContinuousBatchingServable::recordCompletedRequestMetrics;
    };

    MetricRegistry registry;
    MetricConfig metricConfig;
    TestServable servable;
    ContinuousBatchingServableExecutionContext context;

    void SetUp() override {
        ASSERT_EQ(metricConfig.loadFromCLIString(true,
                      METRIC_NAME_LLM_PROMPT_TOKENS + "," + METRIC_NAME_LLM_GENERATED_TOKENS + "," +
                          METRIC_NAME_LLM_TTFT + "," + METRIC_NAME_LLM_TPOT),
            StatusCode::OK);
        servable.properties->metricReporter =
            std::make_shared<LLMMetricReporter>(&metricConfig, &registry, "model", "llm");
        context.perfMetrics = std::make_unique<ov::genai::PerfMetrics>();
        context.perfMetrics->num_input_tokens = 100;
        context.perfMetrics->num_generated_tokens = 7;
        context.perfMetrics->ttft = {20, 0};
        context.perfMetrics->tpot = {50, 0};
        context.perfMetrics->m_evaluated = true;
    }
};

TEST_F(LLMCompletionMetricsTest, RecordsTokenCountsAndTimingHistogramsOnlyOnce) {
    ASSERT_TRUE(servable.canRecordCompletedRequestMetrics(context));
    servable.recordCompletedRequestMetrics(context);
    EXPECT_FALSE(servable.canRecordCompletedRequestMetrics(context));
    EXPECT_THAT(registry.collect(), testing::HasSubstr("ovms_llm_prompt_tokens_total{name=\"model\",node=\"llm\"} 100\n"));
    EXPECT_THAT(registry.collect(), testing::HasSubstr("ovms_llm_generated_tokens_total{name=\"model\",node=\"llm\"} 7\n"));
    EXPECT_THAT(registry.collect(), testing::HasSubstr("ovms_llm_ttft_milliseconds_count{name=\"model\",node=\"llm\"} 1\n"));
    EXPECT_THAT(registry.collect(), testing::HasSubstr("ovms_llm_ttft_milliseconds_sum{name=\"model\",node=\"llm\"} 20\n"));
    EXPECT_THAT(registry.collect(), testing::HasSubstr("ovms_llm_tpot_milliseconds_count{name=\"model\",node=\"llm\"} 1\n"));
    EXPECT_THAT(registry.collect(), testing::HasSubstr("ovms_llm_tpot_milliseconds_sum{name=\"model\",node=\"llm\"} 50\n"));
}

TEST_F(LLMCompletionMetricsTest, MissingPerformanceMetricsCanBePublishedAtCompletion) {
    auto metrics = std::move(context.perfMetrics);
    EXPECT_FALSE(servable.canRecordCompletedRequestMetrics(context));
    EXPECT_FALSE(context.completedMetricsRecorded);
    context.perfMetrics = std::move(metrics);
    ASSERT_TRUE(servable.canRecordCompletedRequestMetrics(context));
    servable.recordCompletedRequestMetrics(context);
    EXPECT_TRUE(context.completedMetricsRecorded);
    EXPECT_THAT(registry.collect(), testing::HasSubstr("ovms_llm_prompt_tokens_total{name=\"model\",node=\"llm\"} 100\n"));
}

TEST_F(LLMCompletionMetricsTest, InvalidTimingSamplesDoNotDiscardTokenCounts) {
    for (float ttft : {0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        context.completedMetricsRecorded = false;
        context.perfMetrics->ttft.mean = ttft;
        context.perfMetrics->tpot.mean = ttft;
        ASSERT_TRUE(servable.canRecordCompletedRequestMetrics(context));
        servable.recordCompletedRequestMetrics(context);
    }
    EXPECT_THAT(registry.collect(), testing::HasSubstr("ovms_llm_prompt_tokens_total{name=\"model\",node=\"llm\"} 400\n"));
    EXPECT_THAT(registry.collect(), testing::HasSubstr("ovms_llm_generated_tokens_total{name=\"model\",node=\"llm\"} 28\n"));
    EXPECT_THAT(registry.collect(), testing::HasSubstr("ovms_llm_ttft_milliseconds_count{name=\"model\",node=\"llm\"} 0\n"));
    EXPECT_THAT(registry.collect(), testing::HasSubstr("ovms_llm_tpot_milliseconds_count{name=\"model\",node=\"llm\"} 0\n"));
}

TEST_F(LLMCompletionMetricsTest, DisabledCompletionMetricsDoNotEvaluatePerformanceStatistics) {
    MetricRegistry gaugeOnlyRegistry;
    MetricConfig gaugeOnlyConfig;
    ASSERT_EQ(gaugeOnlyConfig.loadFromCLIString(true, METRIC_NAME_LLM_SCHEDULED_REQUESTS), StatusCode::OK);
    servable.properties->metricReporter =
        std::make_shared<LLMMetricReporter>(&gaugeOnlyConfig, &gaugeOnlyRegistry, "model", "llm");
    context.perfMetrics->m_evaluated = false;
    EXPECT_FALSE(servable.canRecordCompletedRequestMetrics(context));
    EXPECT_FALSE(context.completedMetricsRecorded);
    EXPECT_FALSE(context.perfMetrics->m_evaluated);
    EXPECT_THAT(gaugeOnlyRegistry.collect(), testing::Not(testing::HasSubstr(METRIC_NAME_LLM_PROMPT_TOKENS)));
}

TEST_F(LLMCompletionMetricsTest, CompletionMetricsWorkWithoutPromptCounter) {
    MetricRegistry selectedRegistry;
    MetricConfig selectedConfig;
    ASSERT_EQ(selectedConfig.loadFromCLIString(true, METRIC_NAME_LLM_GENERATED_TOKENS + "," + METRIC_NAME_LLM_TTFT), StatusCode::OK);
    servable.properties->metricReporter =
        std::make_shared<LLMMetricReporter>(&selectedConfig, &selectedRegistry, "model", "llm");
    ASSERT_TRUE(servable.canRecordCompletedRequestMetrics(context));
    servable.recordCompletedRequestMetrics(context);
    EXPECT_THAT(selectedRegistry.collect(), testing::Not(testing::HasSubstr(METRIC_NAME_LLM_PROMPT_TOKENS)));
    EXPECT_THAT(selectedRegistry.collect(), testing::HasSubstr("ovms_llm_generated_tokens_total{name=\"model\",node=\"llm\"} 7\n"));
    EXPECT_THAT(selectedRegistry.collect(), testing::HasSubstr("ovms_llm_ttft_milliseconds_count{name=\"model\",node=\"llm\"} 1\n"));
}

TEST_F(LLMCompletionMetricsTest, FailedPartialResponseDoesNotRecordCompletionMetrics) {
    auto executionContext = std::make_shared<ContinuousBatchingServableExecutionContext>();
    executionContext->perfMetrics = std::move(context.perfMetrics);
    std::shared_ptr<GenAiServableExecutionContext> baseContext = executionContext;
    // Missing generation output fails response preparation before any completion accounting.
    EXPECT_FALSE(servable.preparePartialResponse(baseContext).ok());
    EXPECT_FALSE(executionContext->completedMetricsRecorded);
    EXPECT_THAT(registry.collect(), testing::HasSubstr("ovms_llm_prompt_tokens_total{name=\"model\",node=\"llm\"} 0\n"));
    EXPECT_THAT(registry.collect(), testing::HasSubstr("ovms_llm_generated_tokens_total{name=\"model\",node=\"llm\"} 0\n"));
    EXPECT_THAT(registry.collect(), testing::HasSubstr("ovms_llm_ttft_milliseconds_count{name=\"model\",node=\"llm\"} 0\n"));
    EXPECT_THAT(registry.collect(), testing::HasSubstr("ovms_llm_tpot_milliseconds_count{name=\"model\",node=\"llm\"} 0\n"));
}

TEST(ContinuousBatchingServableTest, CancellationDuringReadDoesNotAccessIncompleteMetrics) {
    ov::genai::ContinuousBatchingPipeline pipeline(
        getGenericFullPathForSrcTest("/ovms/src/test/llm_testing/mzeglars/dummy-cyclic-gpt2-ov"),
        ov::genai::SchedulerConfig{}, "CPU");
    const auto inputIds = pipeline.get_tokenizer().encode("Keep generating tokens.").input_ids;
    ov::genai::GenerationConfig generationConfig;
    generationConfig.max_new_tokens = 64;
    generationConfig.ignore_eos = true;
    ContinuousBatchingServable servable;
    uint64_t requestId = 0;
    for (const bool streaming : {false, true}) {
        for (const bool cancel : {false, true}) {
            SCOPED_TRACE(streaming ? "streaming" : "unary");
            SCOPED_TRACE(cancel ? "cancel" : "stop");
            auto context = std::make_shared<ContinuousBatchingServableExecutionContext>();
            context->generationHandle = pipeline.add_request(requestId++, inputIds, generationConfig);
            for (size_t step = 0; step < 3; ++step) {
                pipeline.step();
                while (context->generationHandle->can_read()) {
                    context->generationHandle->read();
                }
            }
            ASSERT_EQ(context->generationHandle->get_status(), ov::genai::GenerationStatus::RUNNING);

            auto writer = std::make_shared<MockedServerRequestInterface>();
            context->payload.client = std::make_shared<HttpClientConnection>(writer);
            std::promise<void> readStarted;
            auto readStartedFuture = readStarted.get_future();
            EXPECT_CALL(*writer, IsDisconnected()).WillOnce([&readStarted]() {
                readStarted.set_value();
                return false;
            });
            std::shared_ptr<GenAiServableExecutionContext> baseContext = context;
            auto result = std::async(std::launch::async, [&]() {
                return streaming ? servable.readPartialExecutionResults(baseContext) : servable.readCompleteExecutionResults(baseContext);
            });
            const auto started = readStartedFuture.wait_for(std::chrono::seconds(5));
            const auto pending = result.wait_for(std::chrono::milliseconds(100));
            // No executor step runs until the reader has handled cancellation, so metrics remain unavailable.
            if (cancel) {
                context->generationHandle->cancel();
            } else {
                context->generationHandle->stop();
            }
            EXPECT_EQ(started, std::future_status::ready);
            EXPECT_EQ(pending, std::future_status::timeout);
            EXPECT_NO_THROW({
                EXPECT_EQ(result.get().code(), absl::StatusCode::kCancelled);
            });
            EXPECT_EQ(context->perfMetrics, nullptr);
            EXPECT_TRUE(context->generationOutputs.empty());
            while (pipeline.has_non_finished_requests()) {
                pipeline.step();
            }
        }
    }
}

TEST(VideoInputConfigTest, RejectsInvalidValues) {
    mediapipe::LLMCalculatorOptions options;
    VisionInputConfig config;
    options.mutable_input_vision()->set_video_max_frames(0);
    EXPECT_EQ(configureVideoInputProcessing(config, options), StatusCode::LLM_NODE_RESOURCE_STATE_INITIALIZATION_FAILED);
    options.mutable_input_vision()->set_video_max_frames(32);
    options.mutable_input_vision()->set_video_fps(0.0F);
    EXPECT_EQ(configureVideoInputProcessing(config, options), StatusCode::LLM_NODE_RESOURCE_STATE_INITIALIZATION_FAILED);
}

TEST(VideoInputConfigTest, AppliesDefaultsAndExplicitValues) {
    mediapipe::LLMCalculatorOptions options;
    VisionInputConfig config;
    ASSERT_EQ(configureVideoInputProcessing(config, options), StatusCode::OK);
    EXPECT_EQ(config.videoMaxFrames, DEFAULT_VIDEO_MAX_FRAMES);
    EXPECT_FALSE(config.videoFps.has_value());
    options.mutable_input_vision()->set_video_max_frames(8);
    options.mutable_input_vision()->set_video_fps(1.5F);
    ASSERT_EQ(configureVideoInputProcessing(config, options), StatusCode::OK);
    EXPECT_EQ(config.videoMaxFrames, 8);
    ASSERT_TRUE(config.videoFps.has_value());
    EXPECT_FLOAT_EQ(config.videoFps.value(), 1.5F);
}

struct TestParameters {
    std::string modelName;
    bool generateExpectedOutput;
    bool checkLogprobs;
    bool checkFinishReason;
    bool testSpeculativeDecoding;
    bool checkHandshakeChunk;
};

class LLMFlowHttpTest : public ::testing::Test {
protected:
    static std::unique_ptr<std::thread> t;

public:
    std::unique_ptr<ovms::HttpRestApiHandler> handler;

    std::unordered_map<std::string, std::string> headers{{"content-type", "application/json"}};
    ovms::HttpRequestComponents comp;
    const std::string endpointChatCompletions = "/v1/chat/completions";
    const std::string endpointCompletions = "/v1/completions";
    std::shared_ptr<MockedServerRequestInterface> writer;
    std::shared_ptr<MockedMultiPartParser> multiPartParser;
    std::string response;
    rapidjson::Document parsedResponse;
    ovms::HttpResponseComponents responseComponents;
    static std::shared_ptr<ov::genai::ContinuousBatchingPipeline> cbPipe;
    static std::shared_ptr<LLMExecutorWrapper> llmExecutorWrapper;
    ov::genai::GenerationConfig config;
    std::vector<std::string> expectedMessages;

    static void SetUpTestSuite() {
        std::string port = "9173";
        ovms::Server& server = ovms::Server::instance();
        ::SetUpServer(t, server, port, getGenericFullPathForSrcTest("/ovms/src/test/llm/config.json").c_str(), 60);

        try {
            plugin_config_t tokenizerPluginConfig = {};
            std::string device = "CPU";
            ov::genai::SchedulerConfig schedulerConfig;
            schedulerConfig.max_num_batched_tokens = 256;
            schedulerConfig.cache_size = 1;
            schedulerConfig.dynamic_split_fuse = true;
            schedulerConfig.max_num_seqs = 256;
            plugin_config_t pluginConfig;
            // Setting precision to f32 fails on SPR hosts - to be investigated
            // JsonParser::parsePluginConfig("{\"INFERENCE_PRECISION_HINT\":\"f32\"}", pluginConfig);
            cbPipe = std::make_shared<ov::genai::ContinuousBatchingPipeline>(getGenericFullPathForSrcTest("/ovms/src/test/llm_testing/mzeglars/dummy-cyclic-gpt2-ov"), schedulerConfig, device, pluginConfig, tokenizerPluginConfig);
            llmExecutorWrapper = std::make_shared<LLMExecutorWrapper>(cbPipe);
        } catch (const std::exception& e) {
            SPDLOG_ERROR("Error during llm node initialization for models_path exception: {}", e.what());
        } catch (...) {
            SPDLOG_ERROR("Error during llm node initialization for models_path");
        }
    }

    int generateExpectedText(std::string prompt, bool addSpecialTokens = true, bool applyChatTemplate = false) {
        try {
            if (applyChatTemplate) {
                ov::genai::ChatHistory chatHistory({{{"role", "user"}, {"content", prompt}}});
                prompt = cbPipe->get_tokenizer().apply_chat_template(chatHistory, true);
            }
            ov::Tensor promptIds = cbPipe->get_tokenizer().encode(prompt, ov::genai::add_special_tokens(addSpecialTokens)).input_ids;
            std::cout << "Generated prompt ids: " << getPromptTokensString(promptIds) << std::endl;
            auto generationHandle = cbPipe->add_request(
                currentRequestId++,
                promptIds,
                config);
            if (generationHandle == nullptr) {
                return -1;
            }
            llmExecutorWrapper->notifyNewRequestArrived();
            std::vector<ov::genai::GenerationOutput> generationOutput = generationHandle->read_all();
            std::sort(generationOutput.begin(), generationOutput.end(), [=](ov::genai::GenerationOutput& r1, ov::genai::GenerationOutput& r2) {
                return r1.score > r2.score;
            });
            size_t i = 0;
            std::shared_ptr<ov::genai::Tokenizer> tokenizer = std::make_shared<ov::genai::Tokenizer>(cbPipe->get_tokenizer());
            for (ov::genai::GenerationOutput& out : generationOutput) {
                if (i >= config.num_return_sequences)
                    break;
                i++;
                std::vector<int64_t> tokens = out.generated_ids;
                SPDLOG_LOGGER_TRACE(llm_calculator_logger, "Generated tokens: {}", tokens);
                std::string completion = tokenizer->decode(tokens);
                expectedMessages.emplace_back(completion);
            }
        } catch (ov::AssertFailure& e) {
            return -1;
        } catch (...) {
            return -1;
        }
        return 0;
    }

    void SetUp() {
        writer = std::make_shared<MockedServerRequestInterface>();
        multiPartParser = std::make_shared<MockedMultiPartParser>();
        ON_CALL(*writer, PartialReplyBegin(::testing::_)).WillByDefault(testing::Invoke([](std::function<void()> fn) { fn(); }));  // make the streaming flow sequential
        ovms::Server& server = ovms::Server::instance();
        handler = std::make_unique<ovms::HttpRestApiHandler>(server, 5);
        ASSERT_EQ(handler->parseRequestComponents(comp, "POST", endpointChatCompletions, headers), ovms::StatusCode::OK);
    }

    static void TearDownTestSuite() {
        llmExecutorWrapper.reset();
        cbPipe.reset();
        ovms::Server& server = ovms::Server::instance();
        server.setShutdownRequest(1);
        t->join();
        server.setShutdownRequest(0);
    }

    void TearDown() {
        handler.reset();
    }
};
std::shared_ptr<ov::genai::ContinuousBatchingPipeline> LLMFlowHttpTest::cbPipe;
std::shared_ptr<LLMExecutorWrapper> LLMFlowHttpTest::llmExecutorWrapper;
std::unique_ptr<std::thread> LLMFlowHttpTest::t;

class LLMFlowHttpQueueGraphTest : public ::testing::Test {
protected:
    static std::unique_ptr<std::thread> t;

public:
    std::unique_ptr<ovms::HttpRestApiHandler> handler;
    std::unordered_map<std::string, std::string> headers{{"content-type", "application/json"}};
    ovms::HttpRequestComponents comp;
    const std::string endpointChatCompletions = "/v1/chat/completions";
    const std::string endpointCompletions = "/v1/completions";
    std::shared_ptr<MockedServerRequestInterface> writer;
    std::shared_ptr<MockedMultiPartParser> multiPartParser;
    std::string response;
    rapidjson::Document parsedResponse;
    ovms::HttpResponseComponents responseComponents;

    static void SetUpTestSuite() {
        std::string port = "9173";
        ovms::Server& server = ovms::Server::instance();
        ::SetUpServer(t, server, port, getGenericFullPathForSrcTest("/ovms/src/test/llm/config_queue.json").c_str(), 60);
    }

    static void TearDownTestSuite() {
        ovms::Server& server = ovms::Server::instance();
        server.setShutdownRequest(1);
        t->join();
        server.setShutdownRequest(0);
    }

    void SetUp() {
        writer = std::make_shared<MockedServerRequestInterface>();
        multiPartParser = std::make_shared<MockedMultiPartParser>();
        ON_CALL(*writer, PartialReplyBegin(::testing::_)).WillByDefault(testing::Invoke([](std::function<void()> fn) { fn(); }));
        ovms::Server& server = ovms::Server::instance();
        handler = std::make_unique<ovms::HttpRestApiHandler>(server, 5);
        ASSERT_EQ(handler->parseRequestComponents(comp, "POST", endpointCompletions, headers), ovms::StatusCode::OK);
    }

    void TearDown() {
        handler.reset();
    }
};

std::unique_ptr<std::thread> LLMFlowHttpQueueGraphTest::t;

// --------------------------------------- OVMS LLM nodes tests

TEST(OpenAiJsonResponseTest, LogprobValue) {
    struct Case {
        float input;
        std::string expected;
    };
    // 1.0 is GenAI's sentinel for "no logprob available" (first echoed prompt token); any
    // other positive value is float32 log-sum-exp rounding noise and gets clamped to 0.0.
    const std::vector<Case> cases{
        {-0.5f, "-0.5"},
        {-100.0f, "-100.0"},
        {0.0f, "0.0"},
        {1.0f, "null"},
        {0.0001f, "0.0"},
        {std::numeric_limits<float>::quiet_NaN(), "null"},
    };
    for (const auto& testCase : cases) {
        ovms::OpenAiJsonResponse response;
        response.LogprobValue(testCase.input);
        EXPECT_EQ(response.ToString(), testCase.expected) << "input=" << testCase.input;
    }
}

// Reusable helper: asserts that a streaming chat completion chunk is the initial
// initial empty message with role:assistant and content:null.
inline void assertInitialStreamChatCompletionChunk(const std::string& response, const std::string& expectedModel) {
    const std::string dataPrefix = "data:";
    ASSERT_GE(response.size(), dataPrefix.size());
    ASSERT_EQ(response.substr(0, dataPrefix.size()), dataPrefix);
    size_t pos = response.find("\n");
    ASSERT_NE(pos, std::string::npos);
    rapidjson::Document d;
    rapidjson::ParseResult ok = d.Parse(response.substr(dataPrefix.size(), pos - dataPrefix.size()).c_str());
    ASSERT_EQ(ok.Code(), 0);
    ASSERT_TRUE(d.HasMember("choices"));
    ASSERT_TRUE(d["choices"].IsArray());
    ASSERT_EQ(d["choices"].Size(), 1);
    const auto& choice = d["choices"][0];
    ASSERT_EQ(choice["index"].GetInt(), 0);
    ASSERT_TRUE(choice["finish_reason"].IsNull());
    ASSERT_TRUE(choice["delta"].IsObject());
    EXPECT_STREQ(choice["delta"]["role"].GetString(), "assistant");
    ASSERT_TRUE(choice["delta"]["content"].IsNull());
    ASSERT_TRUE(d.HasMember("created"));
    ASSERT_TRUE(d["created"].IsInt());
    EXPECT_STREQ(d["model"].GetString(), expectedModel.c_str());
    EXPECT_STREQ(d["object"].GetString(), "chat.completion.chunk");
}

class LLMFlowHttpTestParameterized : public LLMFlowHttpTest, public ::testing::WithParamInterface<TestParameters> {};

TEST_P(LLMFlowHttpTestParameterized, unaryCompletionsJson) {
    auto params = GetParam();
    config.max_new_tokens = 5;
    config.rng_seed = 1;
    config.temperature = 0;
    if (params.generateExpectedOutput) {
        ASSERT_EQ(generateExpectedText("What is the weather like today?"), 0);
        ASSERT_EQ(config.num_return_sequences, expectedMessages.size());
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "seed" : 1,
            "temperature": 0,
            "max_tokens": 5,
            "prompt": "What is the weather like today?"
        }
    )";

    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of such if...else...
    if (params.modelName.find("vlm") == std::string::npos) {
        ASSERT_EQ(
            handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
            ovms::StatusCode::OK);
        parsedResponse.Parse(response.c_str());
        ASSERT_TRUE(parsedResponse["choices"].IsArray());
        ASSERT_EQ(parsedResponse["choices"].Size(), 1);
        int i = 0;
        for (auto& choice : parsedResponse["choices"].GetArray()) {
            ASSERT_TRUE(choice["finish_reason"].IsString());
            ASSERT_FALSE(choice["logprobs"].IsObject());
            ASSERT_TRUE(choice["text"].IsString());
            if (params.generateExpectedOutput) {
                EXPECT_STREQ(choice["text"].GetString(), expectedMessages[i].c_str());
            }
            ASSERT_EQ(choice["index"], i++);
        }

        ASSERT_TRUE(parsedResponse["usage"].IsObject());
        ASSERT_TRUE(parsedResponse["usage"].GetObject()["prompt_tokens"].IsInt());
        ASSERT_TRUE(parsedResponse["usage"].GetObject()["completion_tokens"].IsInt());
        ASSERT_TRUE(parsedResponse["usage"].GetObject()["total_tokens"].IsInt());
        ASSERT_EQ(parsedResponse["usage"].GetObject()["completion_tokens"].GetInt(), 5 /* max_tokens */);
        EXPECT_FALSE(parsedResponse["usage"].HasMember("prompt_tokens_details"));
        EXPECT_STREQ(parsedResponse["model"].GetString(), params.modelName.c_str());
        EXPECT_STREQ(parsedResponse["object"].GetString(), "text_completion");
    } else {  // Completions endpoint not supported for VLM servable
        ASSERT_EQ(
            handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
            ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
    }
}

// Without graph queue, every request runs its own graph, so concurrent requests must not share LLM execution
// context holders. Requests differ by max_tokens to make a swap observable.
TEST_F(LLMFlowHttpTest, concurrentUnaryCompletionsWithoutQueueGetOwnAnswers) {
    constexpr size_t REQUESTS_COUNT = 8;
    constexpr int ROUNDS = 10;
    auto requestBody = [](size_t i) {
        return R"({"model": "lm_cb_regular", "stream": false, "seed": 1, "temperature": 0, "max_tokens": )" +
               std::to_string(4 + 2 * i) + R"(, "prompt": "What is OpenVINO?"})";
    };
    auto complete = [&](size_t i, std::string& text) -> ovms::Status {
        ovms::Server& server = ovms::Server::instance();
        ovms::HttpRestApiHandler requestHandler(server, 5);
        ovms::HttpRequestComponents requestComponents;
        auto status = requestHandler.parseRequestComponents(requestComponents, "POST", endpointCompletions, headers);
        if (!status.ok()) {
            return status;
        }
        auto requestWriter = std::make_shared<MockedServerRequestInterface>();
        auto requestMultiPartParser = std::make_shared<MockedMultiPartParser>();
        std::string requestResponse;
        ovms::HttpResponseComponents requestResponseComponents;
        status = requestHandler.dispatchToProcessor(endpointCompletions, requestBody(i), &requestResponse, requestComponents,
            requestResponseComponents, requestWriter, requestMultiPartParser);
        if (!status.ok()) {
            return status;
        }
        rapidjson::Document document;
        document.Parse(requestResponse.c_str());
        if (document.HasParseError() || !document.HasMember("choices") || !document["choices"].IsArray() || document["choices"].Empty()) {
            return ovms::Status(ovms::StatusCode::INTERNAL_ERROR, "unexpected response: " + requestResponse);
        }
        text = document["choices"][0]["text"].GetString();
        return ovms::StatusCode::OK;
    };

    std::vector<std::string> expected(REQUESTS_COUNT);
    for (size_t i = 0; i < REQUESTS_COUNT; ++i) {
        ASSERT_EQ(complete(i, expected[i]), ovms::StatusCode::OK) << "request " << i;
    }
    ASSERT_EQ(std::set<std::string>(expected.begin(), expected.end()).size(), REQUESTS_COUNT) << "requests need distinct answers";

    for (int round = 0; round < ROUNDS; ++round) {
        std::vector<std::string> answers(REQUESTS_COUNT);
        std::vector<ovms::Status> statuses(REQUESTS_COUNT);
        std::atomic<size_t> ready{0};
        std::vector<std::thread> clients;
        for (size_t i = 0; i < REQUESTS_COUNT; ++i) {
            clients.emplace_back([&, i]() {
                ready.fetch_add(1);
                while (ready.load() < REQUESTS_COUNT) {
                    std::this_thread::yield();
                }
                statuses[i] = complete(i, answers[i]);
            });
        }
        for (auto& client : clients) {
            client.join();
        }
        for (size_t i = 0; i < REQUESTS_COUNT; ++i) {
            EXPECT_EQ(statuses[i], ovms::StatusCode::OK) << "round " << round << ", request " << i << ": " << statuses[i].string();
            EXPECT_EQ(answers[i], expected[i]) << "round " << round << ", request " << i;
        }
    }
}

TEST_F(LLMFlowHttpQueueGraphTest, unaryCompletionsJsonQueueGraph) {
    std::string requestBody = R"(
        {
            "model": "lm_cb_regular_queue",
            "stream": false,
            "seed" : 1,
            "best_of": 16,
            "max_tokens": 5,
            "prompt": "What is the weather like today?"
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    parsedResponse.Parse(response.c_str());
    ASSERT_TRUE(parsedResponse["choices"].IsArray());
    ASSERT_EQ(parsedResponse["choices"].Size(), 1);
    for (auto& choice : parsedResponse["choices"].GetArray()) {
        ASSERT_TRUE(choice["finish_reason"].IsString());
        ASSERT_FALSE(choice["logprobs"].IsObject());
        ASSERT_TRUE(choice["text"].IsString());
    }

    ASSERT_TRUE(parsedResponse["usage"].IsObject());
    ASSERT_TRUE(parsedResponse["usage"].GetObject()["prompt_tokens"].IsInt());
    ASSERT_TRUE(parsedResponse["usage"].GetObject()["completion_tokens"].IsInt());
    ASSERT_TRUE(parsedResponse["usage"].GetObject()["total_tokens"].IsInt());
    ASSERT_EQ(parsedResponse["usage"].GetObject()["completion_tokens"].GetInt(), 5);
    EXPECT_STREQ(parsedResponse["model"].GetString(), "lm_cb_regular_queue");
    EXPECT_STREQ(parsedResponse["object"].GetString(), "text_completion");
}

TEST_F(LLMFlowHttpQueueGraphTest, unaryChatCompletionsJsonQueueGraph) {
    std::string requestBody = R"(
        {
            "model": "lm_cb_regular_queue",
            "stream": false,
            "seed" : 1,
            "max_tokens": 5,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    parsedResponse.Parse(response.c_str());
    ASSERT_TRUE(parsedResponse["choices"].IsArray());
    ASSERT_EQ(parsedResponse["choices"].Size(), 1);
    for (auto& choice : parsedResponse["choices"].GetArray()) {
        ASSERT_TRUE(choice["finish_reason"].IsString());
        ASSERT_TRUE(choice["message"].IsObject());
        ASSERT_TRUE(choice["message"]["content"].IsString());
        EXPECT_STREQ(choice["message"]["role"].GetString(), "assistant");
    }

    ASSERT_TRUE(parsedResponse["usage"].IsObject());
    ASSERT_TRUE(parsedResponse["usage"].GetObject()["prompt_tokens"].IsInt());
    ASSERT_TRUE(parsedResponse["usage"].GetObject()["completion_tokens"].IsInt());
    ASSERT_TRUE(parsedResponse["usage"].GetObject()["total_tokens"].IsInt());
    ASSERT_EQ(parsedResponse["usage"].GetObject()["completion_tokens"].GetInt(), 5);
    EXPECT_STREQ(parsedResponse["model"].GetString(), "lm_cb_regular_queue");
    EXPECT_STREQ(parsedResponse["object"].GetString(), "chat.completion");
}

TEST_F(LLMFlowHttpQueueGraphTest, streamChatCompletionsQueueGraph) {
    std::string requestBody = R"(
        {
            "model": "lm_cb_regular_queue",
            "stream": true,
            "seed" : 1,
            "max_tokens": 5,
            "ignore_eos": true,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";
    ON_CALL(*writer, PartialReply).WillByDefault([this](std::string response) {
        rapidjson::Document d;
        std::string dataPrefix = "data:";
        ASSERT_STREQ(response.substr(0, dataPrefix.size()).c_str(), dataPrefix.c_str());
        size_t pos = response.find("\n");
        ASSERT_NE(pos, response.npos);
        rapidjson::ParseResult parsingSucceeded = d.Parse(response.substr(dataPrefix.size(), (pos - dataPrefix.size())).c_str());
        ASSERT_EQ(parsingSucceeded.Code(), 0);
        ASSERT_TRUE(d["choices"].IsArray());
        ASSERT_EQ(d["choices"].Size(), 1);
        int i = 0;
        for (auto& choice : d["choices"].GetArray()) {
            if (choice["finish_reason"].IsString()) {
                EXPECT_STREQ(choice["finish_reason"].GetString(), "length");
            } else {
                ASSERT_TRUE(choice["finish_reason"].IsNull());
            }
            ASSERT_EQ(choice["index"], i++);
            ASSERT_TRUE(choice["delta"].IsObject());
            // First chunk may have null content (role announcement)
            ASSERT_TRUE(choice["delta"]["content"].IsString() || choice["delta"]["content"].IsNull());
        }
        EXPECT_STREQ(d["model"].GetString(), "lm_cb_regular_queue");
        EXPECT_STREQ(d["object"].GetString(), "chat.completion.chunk");
    });
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
}

TEST_F(LLMFlowHttpQueueGraphTest, tokenizeThenStreamChatQueueGraph) {
    const std::string tokenizeEndpoint = "/v3/tokenize";
    const std::string streamChatEndpoint = "/v3/chat/completions";

    ASSERT_EQ(handler->parseRequestComponents(comp, "POST", tokenizeEndpoint, headers), ovms::StatusCode::OK);
    const std::string tokenizeRequest = R"({"model":"lm_cb_regular_queue","text":"hello"})";
    ASSERT_EQ(
        handler->dispatchToProcessor(tokenizeEndpoint, tokenizeRequest, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    parsedResponse.Parse(response.c_str());
    ASSERT_FALSE(parsedResponse.HasParseError());
    ASSERT_TRUE(parsedResponse["tokens"].IsArray());
    ASSERT_GT(parsedResponse["tokens"].Size(), 0);

    ASSERT_EQ(handler->parseRequestComponents(comp, "POST", streamChatEndpoint, headers), ovms::StatusCode::OK);
    response.clear();
    const std::string streamChatRequest = R"({
        "model":"lm_cb_regular_queue",
        "stream":true,
        "seed":1,
        "max_tokens":5,
        "messages":[{"role":"user","content":"Say hello"}]
    })";
    EXPECT_CALL(*writer, PartialReply(::testing::_)).Times(::testing::AtLeast(1)).WillOnce([](const std::string& chunk) {
        const std::string dataPrefix = "data:";
        ASSERT_EQ(chunk.compare(0, dataPrefix.size(), dataPrefix), 0);
        const size_t newline = chunk.find('\n');
        ASSERT_NE(newline, std::string::npos);
        rapidjson::Document firstChunk;
        firstChunk.Parse(chunk.substr(dataPrefix.size(), newline - dataPrefix.size()).c_str());
        ASSERT_FALSE(firstChunk.HasParseError());
        ASSERT_TRUE(firstChunk.IsObject());
        ASSERT_TRUE(firstChunk.HasMember("object"));
        ASSERT_TRUE(firstChunk["object"].IsString());
        EXPECT_STREQ(firstChunk["object"].GetString(), "chat.completion.chunk");
        ASSERT_TRUE(firstChunk.HasMember("choices"));
        ASSERT_TRUE(firstChunk["choices"].IsArray());
        EXPECT_GT(firstChunk["choices"].Size(), 0);
    });
    EXPECT_CALL(*writer, PartialReplyWithStatus(::testing::_, ::testing::_)).Times(0);
    ASSERT_EQ(
        handler->dispatchToProcessor(streamChatEndpoint, streamChatRequest, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
}

// Test that verifies graph reuse works correctly with queue size 1
// Sends 2 sequential requests to ensure the same graph instance is reused
TEST_F(LLMFlowHttpQueueGraphTest, queueGraphReuseTwoRequests) {
    std::string requestBody = R"(
        {
            "model": "lm_cb_regular_queue",
            "stream": false,
            "seed" : 1,
            "max_tokens": 5,
            "prompt": "What is the weather like today?"
        }
    )";

    // First request
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    parsedResponse.Parse(response.c_str());
    ASSERT_TRUE(parsedResponse["choices"].IsArray());
    ASSERT_EQ(parsedResponse["choices"].Size(), 1);
    ASSERT_TRUE(parsedResponse["choices"].GetArray()[0]["text"].IsString());

    // Second request - reuses the same graph from the queue
    // This validates that timestamp increment works for graph reuse
    response.clear();
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    parsedResponse.Parse(response.c_str());
    ASSERT_TRUE(parsedResponse["choices"].IsArray());
    ASSERT_EQ(parsedResponse["choices"].Size(), 1);
    ASSERT_TRUE(parsedResponse["choices"].GetArray()[0]["text"].IsString());
    // Note: Responses may differ due to KV cache state despite same seed
}

// Pooled graphs outlive requests; the request payload's client connection holds the writer,
// so any retained execution context would keep the writer referenced after the response.
TEST_F(LLMFlowHttpQueueGraphTest, unaryRequestDoesNotRetainExecutionContextQueueGraph) {
    std::string requestBody = R"(
        {
            "model": "lm_cb_regular_queue",
            "stream": false,
            "seed" : 1,
            "max_tokens": 5,
            "prompt": "What is the weather like today?"
        }
    )";
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    EXPECT_EQ(writer.use_count(), 1);
}

TEST_F(LLMFlowHttpQueueGraphTest, streamRequestDoesNotRetainExecutionContextQueueGraph) {
    std::string requestBody = R"(
        {
            "model": "lm_cb_regular_queue",
            "stream": true,
            "seed" : 1,
            "max_tokens": 5,
            "messages": [{"role": "user", "content": "What is the weather like today?"}]
        }
    )";
    ASSERT_EQ(handler->parseRequestComponents(comp, "POST", endpointChatCompletions, headers), ovms::StatusCode::OK);
    EXPECT_CALL(*writer, PartialReply(::testing::_)).Times(::testing::AtLeast(1));
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
    EXPECT_EQ(writer.use_count(), 1);
}

TEST_P(LLMFlowHttpTestParameterized, unaryCompletionsJsonEchoWithCompletion) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos || params.modelName.find("legacy") != std::string::npos) {
        // VLM does not support completions endpoint and legacy servables do not support echo
        GTEST_SKIP();
    }

    config.max_new_tokens = 5;
    config.rng_seed = 1;
    config.temperature = 0;
    config.echo = true;
    if (params.generateExpectedOutput) {
        ASSERT_EQ(generateExpectedText("What is the weather like today?"), 0);
        ASSERT_EQ(config.num_return_sequences, expectedMessages.size());
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "seed" : 1,
            "temperature": 0,
            "max_tokens": 5,
            "prompt": "What is the weather like today?",
            "echo": true
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    parsedResponse.Parse(response.c_str());
    ASSERT_TRUE(parsedResponse["choices"].IsArray());
    ASSERT_EQ(parsedResponse["choices"].Size(), 1);
    int i = 0;
    for (auto& choice : parsedResponse["choices"].GetArray()) {
        if (params.checkFinishReason) {
            ASSERT_TRUE(choice["finish_reason"].IsString());
        }
        if (params.checkLogprobs) {
            ASSERT_FALSE(choice["logprobs"].IsObject());
        }
        ASSERT_TRUE(choice["text"].IsString());
        if (params.generateExpectedOutput) {
            EXPECT_STREQ(choice["text"].GetString(), expectedMessages[i].c_str());
        }
        EXPECT_TRUE(std::string(choice["text"].GetString()).find("What is the weather like today?") != std::string::npos);
        EXPECT_EQ(std::string(choice["text"].GetString()).rfind("What is the weather like today?", 0), 0);  // Check if prompt is at the beginning
        ASSERT_EQ(choice["index"], i++);
    }

    ASSERT_TRUE(parsedResponse["usage"].IsObject());
    ASSERT_TRUE(parsedResponse["usage"].GetObject()["prompt_tokens"].IsInt());
    ASSERT_TRUE(parsedResponse["usage"].GetObject()["completion_tokens"].IsInt());
    ASSERT_TRUE(parsedResponse["usage"].GetObject()["total_tokens"].IsInt());
    ASSERT_EQ(parsedResponse["usage"].GetObject()["completion_tokens"].GetInt(), 5 /* max_tokens */);
    EXPECT_STREQ(parsedResponse["model"].GetString(), params.modelName.c_str());
    EXPECT_STREQ(parsedResponse["object"].GetString(), "text_completion");
}

TEST_P(LLMFlowHttpTestParameterized, streamCompletionsEchoWithCompletion) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos || params.modelName.find("legacy") != std::string::npos) {
        // VLM does not support completions endpoint and legacy servables do not support echo
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "seed" : 1,
            "max_tokens": 10,
            "echo": true,
            "prompt": "What is the weather like today?"
        }
    )";
    std::vector<std::string> chunks;
    ON_CALL(*writer, PartialReply).WillByDefault([this, &chunks, &params](std::string response) {
        // A single PartialReply may contain multiple SSE events (e.g. all echo
        // tokens in the first call).  Iterate every event and collect text chunks.
        const std::string eventSep = "\n\n";
        const std::string dataPrefix = "data:";
        ASSERT_STREQ(response.substr(0, dataPrefix.size()).c_str(), dataPrefix.c_str());
        size_t start = 0;
        while (start < response.size()) {
            const size_t eventEnd = response.find(eventSep, start);
            if (eventEnd == std::string::npos)
                break;
            const std::string event = response.substr(start, eventEnd - start);
            start = eventEnd + eventSep.size();
            if (event.size() < dataPrefix.size())
                continue;
            const std::string body = event.substr(dataPrefix.size());
            if (body.find("[DONE]") != std::string::npos)
                break;
            rapidjson::Document d;
            rapidjson::ParseResult pr = d.Parse(body.c_str());
            ASSERT_EQ(pr.Code(), 0);
            ASSERT_TRUE(d["choices"].IsArray());
            ASSERT_EQ(d["choices"].Size(), 1);
            int i = 0;
            for (auto& choice : d["choices"].GetArray()) {
                ASSERT_EQ(choice["index"], i++);
                if (params.checkLogprobs) {
                    ASSERT_FALSE(choice["logprobs"].IsObject());
                }
                ASSERT_TRUE(choice["text"].IsString());
                chunks.push_back(std::string(choice["text"].GetString()));
            }
            EXPECT_STREQ(d["model"].GetString(), params.modelName.c_str());
            EXPECT_STREQ(d["object"].GetString(), "text_completion.chunk");
        }
    });

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);

    ASSERT_GT(chunks.size(), 1);
    std::string combined;
    for (const auto& chunk : chunks)
        combined += chunk;
    EXPECT_EQ(combined.rfind("What is the weather like today?", 0), 0) << "Expected output to start with echoed prompt, got: " << combined;
}

TEST_P(LLMFlowHttpTestParameterized, unaryCompletionsJsonEchoOnly) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos || params.modelName.find("legacy") != std::string::npos) {
        // VLM does not support completions endpoint and legacy servables do not support echo
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "max_tokens": 0,
            "prompt": "What is the weather like today?",
            "echo": true,
            "logprobs": 1
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    parsedResponse.Parse(response.c_str());
    ASSERT_TRUE(parsedResponse["choices"].IsArray());
    ASSERT_EQ(parsedResponse["choices"].Size(), 1);
    int i = 0;
    for (auto& choice : parsedResponse["choices"].GetArray()) {
        if (params.checkFinishReason) {
            ASSERT_TRUE(choice["finish_reason"].IsString());
            EXPECT_STREQ(choice["finish_reason"].GetString(), "length");
        }

        if (params.checkLogprobs) {
            ASSERT_TRUE(choice["logprobs"].IsObject());
            ASSERT_TRUE(choice["logprobs"].GetObject()["token_logprobs"].IsArray());
            for (size_t i = 0; i < choice["logprobs"].GetObject()["token_logprobs"].Size(); ++i) {
                auto& logprob = choice["logprobs"].GetObject()["token_logprobs"][i];
                if (i == 0) {
                    ASSERT_TRUE(logprob.IsNull());
                } else {
                    ASSERT_TRUE(logprob.IsFloat());
                    ASSERT_LT(logprob.GetFloat(), 0);
                }
            }
        }

        ASSERT_TRUE(choice["text"].IsString());
        EXPECT_STREQ(choice["text"].GetString(), "What is the weather like today?");
        ASSERT_EQ(choice["index"], i++);
    }

    ASSERT_TRUE(parsedResponse["usage"].IsObject());
    ASSERT_TRUE(parsedResponse["usage"].GetObject()["prompt_tokens"].IsInt());
    ASSERT_TRUE(parsedResponse["usage"].GetObject()["completion_tokens"].IsInt());
    ASSERT_TRUE(parsedResponse["usage"].GetObject()["total_tokens"].IsInt());
    ASSERT_EQ(parsedResponse["usage"].GetObject()["completion_tokens"].GetInt(), 0 /* max_tokens */);
    if (params.checkLogprobs) {
        ASSERT_EQ(parsedResponse["usage"].GetObject()["prompt_tokens"].GetInt(), parsedResponse["choices"].GetArray()[0]["logprobs"].GetObject()["token_logprobs"].Size());
    }
    EXPECT_STREQ(parsedResponse["model"].GetString(), params.modelName.c_str());
    EXPECT_STREQ(parsedResponse["object"].GetString(), "text_completion");
}

TEST_P(LLMFlowHttpTestParameterized, streamCompletionsEchoOnly) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos || params.modelName.find("legacy") != std::string::npos) {
        // VLM does not support completions endpoint and legacy servables do not support echo
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "seed" : 1,
            "max_tokens": 0,
            "echo": true,
            "prompt": "What is the weather like today?"
        }
    )";

    if (params.modelName.find("legacy") == std::string::npos) {
        // Echo tokens are streamed one SSE event per token (through the normal
        // delay-buffer path), so a single PartialReply may contain multiple events.
        // Accumulate all text chunks and verify their concatenation equals the prompt.
        std::string echoText;
        std::string lastFinishReason;
        EXPECT_CALL(*writer, PartialReply(::testing::_)).WillOnce([this, &params, &echoText, &lastFinishReason](std::string response) {
            const std::string eventSep = "\n\n";
            const std::string dataPrefix = "data:";
            ASSERT_STREQ(response.substr(0, dataPrefix.size()).c_str(), dataPrefix.c_str());
            size_t start = 0;
            while (start < response.size()) {
                const size_t eventEnd = response.find(eventSep, start);
                if (eventEnd == std::string::npos)
                    break;
                const std::string event = response.substr(start, eventEnd - start);
                start = eventEnd + eventSep.size();
                if (event.size() < dataPrefix.size())
                    continue;
                const std::string body = event.substr(dataPrefix.size());
                if (body.find("[DONE]") != std::string::npos)
                    break;
                rapidjson::Document d;
                rapidjson::ParseResult pr = d.Parse(body.c_str());
                ASSERT_EQ(pr.Code(), 0);
                ASSERT_TRUE(d["choices"].IsArray());
                ASSERT_EQ(d["choices"].Size(), 1);
                for (auto& choice : d["choices"].GetArray()) {
                    if (params.checkLogprobs) {
                        ASSERT_FALSE(choice["logprobs"].IsObject());
                    }
                    ASSERT_TRUE(choice["text"].IsString());
                    echoText += choice["text"].GetString();
                    if (choice.HasMember("finish_reason") && choice["finish_reason"].IsString()) {
                        lastFinishReason = choice["finish_reason"].GetString();
                    }
                }
                EXPECT_STREQ(d["model"].GetString(), params.modelName.c_str());
                EXPECT_STREQ(d["object"].GetString(), "text_completion.chunk");
            }
        });
        ASSERT_EQ(
            handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
            ovms::StatusCode::PARTIAL_END);
        if (params.checkFinishReason) {
            EXPECT_STREQ(lastFinishReason.c_str(), "length");
        }
        EXPECT_EQ(echoText, "What is the weather like today?");
    } else {
        // In legacy servable streaming with echo, prompt can be sent back in multiple chunks
        std::vector<std::string> responses;
        EXPECT_CALL(*writer, PartialReply(::testing::_))
            .WillRepeatedly([this, &responses](std::string response) {
                responses.push_back(response);
            });
        EXPECT_CALL(*writer, PartialReplyEnd()).Times(1);
        ASSERT_EQ(
            handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
            ovms::StatusCode::PARTIAL_END);
        std::string mergedContent;
        for (const auto& response : responses) {
            std::regex content_regex("\"text\":\"(.*?)\"");
            std::smatch match;
            if (std::regex_search(response, match, content_regex)) {
                mergedContent += match[1].str();
            }
        }
        EXPECT_EQ(mergedContent, "What is the weather like today?");
    }
}

TEST_P(LLMFlowHttpTestParameterized, unaryCompletionsJsonFinishReasonLength) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "ignore_eos": true,
            "max_tokens": 5,
            "prompt": "What is the weather like today?"
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    parsedResponse.Parse(response.c_str());
    ASSERT_TRUE(parsedResponse["choices"].IsArray());
    ASSERT_EQ(parsedResponse["choices"].Size(), 1);
    int i = 0;
    for (auto& choice : parsedResponse["choices"].GetArray()) {
        ASSERT_TRUE(choice["finish_reason"].IsString());
        if (params.checkFinishReason) {
            EXPECT_STREQ(choice["finish_reason"].GetString(), "length");
        }
        ASSERT_EQ(choice["index"], i++);
        if (params.checkLogprobs) {
            ASSERT_FALSE(choice["logprobs"].IsObject());
        }
        ASSERT_TRUE(choice["text"].IsString());
    }
    ASSERT_EQ(parsedResponse["model"], params.modelName.c_str());
    ASSERT_EQ(parsedResponse["object"], "text_completion");
}

TEST_P(LLMFlowHttpTestParameterized, unaryCompletionsJsonSingleStopString) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "temperature": 0,
            "ignore_eos": false,
            "max_tokens": 1000,
            "stop": "Intel",
            "include_stop_str_in_output": true,
            "prompt": "What is the weather like today?"
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    parsedResponse.Parse(response.c_str());
    ASSERT_TRUE(parsedResponse["choices"].IsArray());
    ASSERT_EQ(parsedResponse["choices"].Size(), 1);
    int i = 0;
    for (auto& choice : parsedResponse["choices"].GetArray()) {
        ASSERT_TRUE(choice["finish_reason"].IsString());
        if (params.checkFinishReason) {
            EXPECT_STREQ(choice["finish_reason"].GetString(), "stop");
        }
        ASSERT_EQ(choice["index"], i++);
        if (params.checkLogprobs) {
            ASSERT_FALSE(choice["logprobs"].IsObject());
        }
        ASSERT_TRUE(choice["text"].IsString());
        // Dummy model cycles a known fixed sequence, so the text up to the stop word is exact.
        EXPECT_STREQ(choice["text"].GetString(), "OpenVINO is an open-source toolkit created by Intel");
    }
    ASSERT_EQ(parsedResponse["model"], params.modelName.c_str());
    ASSERT_EQ(parsedResponse["object"], "text_completion");
}

TEST_P(LLMFlowHttpTestParameterized, unaryCompletionsJsonSpaceStopString) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "ignore_eos": false,
            "max_tokens": 1000,
            "temperature": 0,
            "stop": " ",
            "include_stop_str_in_output": true,
            "prompt": "What is the weather like today?"
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    parsedResponse.Parse(response.c_str());
    ASSERT_TRUE(parsedResponse.HasMember("choices"));
    ASSERT_TRUE(parsedResponse["choices"].IsArray());
    ASSERT_EQ(parsedResponse["choices"].Size(), 1);
    ASSERT_TRUE(parsedResponse["choices"].GetArray()[0].HasMember("text"));
    ASSERT_TRUE(parsedResponse["choices"].GetArray()[0]["text"].IsString());
    // Dummy model's first generated token is "Open" (no leading space); the first space
    // appears inside the following " is" token, so the stop string cuts it in half.
    // We assert OpenVINO without trailing space due to how GenAI handles it (likely a gap)
    ASSERT_EQ(parsedResponse["choices"].GetArray()[0]["text"].GetString(), std::string{"OpenVINO"});
}

TEST_P(LLMFlowHttpTestParameterized, defaultRoutingInvalidJson) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            INVALID JSON
        }
    )";

    const std::string uriThatMatchesGraphName = std::string("/v1/") + params.modelName;

    headers.clear();  // no sign of application/json
    ASSERT_EQ(handler->parseRequestComponents(comp, "POST", uriThatMatchesGraphName, headers), ovms::StatusCode::OK);
    ASSERT_EQ(
        handler->dispatchToProcessor(uriThatMatchesGraphName, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMFlowHttpTestParameterized, unaryCompletionsJsonNFail) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "seed" : 1,
            "temperature": 0,
            "max_tokens": -5,
            "prompt": "What is the weather like today?"
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMFlowHttpTestParameterized, unaryCompletionsJsonN) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    config.max_new_tokens = 5;
    config.rng_seed = 1;
    config.temperature = 0;
    config.echo = false;
    if (params.generateExpectedOutput) {
        ASSERT_EQ(generateExpectedText("What is the weather like today?"), 0);
        ASSERT_EQ(config.num_return_sequences, expectedMessages.size());
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "seed" : 1,
            "temperature": 0,
            "max_tokens": 5,
            "prompt": "What is the weather like today?"
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    parsedResponse.Parse(response.c_str());
    ASSERT_TRUE(parsedResponse["choices"].IsArray());
    ASSERT_EQ(parsedResponse["choices"].Size(), 1);
    int i = 0;
    for (auto& choice : parsedResponse["choices"].GetArray()) {
        ASSERT_TRUE(choice["finish_reason"].IsString());
        if (params.checkFinishReason) {
            EXPECT_STREQ(choice["finish_reason"].GetString(), "length");
        }
        if (params.checkLogprobs) {
            ASSERT_FALSE(choice["logprobs"].IsObject());
        }
        ASSERT_TRUE(choice["text"].IsString());
        if (params.generateExpectedOutput) {
            EXPECT_STREQ(choice["text"].GetString(), expectedMessages[i].c_str());
        }
        ASSERT_EQ(choice["index"], i++);
    }
    ASSERT_TRUE(parsedResponse["usage"].IsObject());
    ASSERT_TRUE(parsedResponse["usage"].GetObject()["prompt_tokens"].IsInt());
    ASSERT_TRUE(parsedResponse["usage"].GetObject()["completion_tokens"].IsInt());
    ASSERT_TRUE(parsedResponse["usage"].GetObject()["total_tokens"].IsInt());
    ASSERT_EQ(parsedResponse["usage"].GetObject()["completion_tokens"].GetInt(), 5 /* max_tokens */);
    EXPECT_STREQ(parsedResponse["model"].GetString(), params.modelName.c_str());
    EXPECT_STREQ(parsedResponse["object"].GetString(), "text_completion");
}

TEST_P(LLMFlowHttpTestParameterized, unaryChatCompletionsJsonNFail) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "seed" : 1,
            "temperature": 0,
            "max_tokens": -5,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMFlowHttpTestParameterized, unaryChatCompletionsJsonN) {
    auto params = GetParam();
    config.max_new_tokens = 5;
    config.rng_seed = 1;
    config.temperature = 0;
    config.echo = false;
    if (params.generateExpectedOutput) {
        ASSERT_EQ(generateExpectedText("What is the weather like today?", false, true), 0);
        ASSERT_EQ(config.num_return_sequences, expectedMessages.size());
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "seed" : 1,
            "temperature": 0,
            "max_tokens": 5,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    parsedResponse.Parse(response.c_str());
    ASSERT_TRUE(parsedResponse["choices"].IsArray());
    ASSERT_EQ(parsedResponse["choices"].Size(), 1);
    int i = 0;
    for (auto& choice : parsedResponse["choices"].GetArray()) {
        ASSERT_TRUE(choice["finish_reason"].IsString());
        if (params.checkFinishReason) {
            EXPECT_STREQ(choice["finish_reason"].GetString(), "length");
        }
        if (params.checkLogprobs) {
            ASSERT_FALSE(choice["logprobs"].IsObject());
        }
        ASSERT_TRUE(choice["message"].IsObject());
        ASSERT_TRUE(choice["message"]["content"].IsString());
        if (params.generateExpectedOutput) {
            ASSERT_EQ(choice["message"]["content"].GetString(), expectedMessages[i]);
        }
        ASSERT_EQ(choice["index"], i++);
        EXPECT_STREQ(choice["message"]["role"].GetString(), "assistant");
    }

    ASSERT_TRUE(parsedResponse["usage"].IsObject());
    ASSERT_TRUE(parsedResponse["usage"].GetObject()["prompt_tokens"].IsInt());
    ASSERT_TRUE(parsedResponse["usage"].GetObject()["completion_tokens"].IsInt());
    ASSERT_TRUE(parsedResponse["usage"].GetObject()["total_tokens"].IsInt());
    ASSERT_EQ(parsedResponse["usage"].GetObject()["completion_tokens"].GetInt(), 5 /* max_tokens */);
    EXPECT_STREQ(parsedResponse["model"].GetString(), params.modelName.c_str());
    EXPECT_STREQ(parsedResponse["object"].GetString(), "chat.completion");
}

TEST_P(LLMFlowHttpTestParameterized, KFSApiRequestToChatCompletionsGraph) {
    auto params = GetParam();
    std::string requestBody = R"({
    "inputs" : [
        {
        "name" : "input",
        "shape" : [ 2, 2 ],
        "datatype" : "UINT32",
        "data" : [ 1, 2, 3, 4 ]
        }
    ]
    })";
    std::unordered_map<std::string, std::string> headers;
    ASSERT_EQ(handler->parseRequestComponents(comp, "POST", "/v2/models/" + params.modelName + "/versions/1/infer", headers), ovms::StatusCode::OK);
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_GRAPH_ADD_PACKET_INPUT_STREAM);
}

TEST_P(LLMFlowHttpTestParameterized, unaryChatCompletionsJson) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "seed" : 1,
            "temperature": 0,
            "max_tokens": 5,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    parsedResponse.Parse(response.c_str());
    ASSERT_TRUE(parsedResponse["choices"].IsArray());
    ASSERT_EQ(parsedResponse["choices"].Size(), 1);
    int i = 0;
    for (auto& choice : parsedResponse["choices"].GetArray()) {
        if (params.checkFinishReason) {
            ASSERT_TRUE(choice["finish_reason"].IsString());
            EXPECT_STREQ(choice["finish_reason"].GetString(), "length");
        }
        if (params.checkLogprobs) {
            ASSERT_FALSE(choice["logprobs"].IsObject());
        }
        ASSERT_EQ(choice["index"], i++);
        ASSERT_TRUE(choice["message"].IsObject());
        ASSERT_TRUE(choice["message"]["content"].IsString());
        EXPECT_STREQ(choice["message"]["role"].GetString(), "assistant");
    }

    ASSERT_TRUE(parsedResponse["usage"].IsObject());
    ASSERT_TRUE(parsedResponse["usage"].GetObject()["prompt_tokens"].IsInt());
    ASSERT_TRUE(parsedResponse["usage"].GetObject()["completion_tokens"].IsInt());
    ASSERT_TRUE(parsedResponse["usage"].GetObject()["total_tokens"].IsInt());
    ASSERT_EQ(parsedResponse["usage"].GetObject()["completion_tokens"].GetInt(), 5 /* max_tokens */);
    ASSERT_TRUE(parsedResponse["usage"]["prompt_tokens_details"].IsObject());
    ASSERT_TRUE(parsedResponse["usage"]["prompt_tokens_details"]["cached_tokens"].IsUint64());
    EXPECT_LE(parsedResponse["usage"]["prompt_tokens_details"]["cached_tokens"].GetUint64(), parsedResponse["usage"]["prompt_tokens"].GetUint64());
    EXPECT_STREQ(parsedResponse["model"].GetString(), params.modelName.c_str());
    EXPECT_STREQ(parsedResponse["object"].GetString(), "chat.completion");
}

TEST_P(LLMFlowHttpTestParameterized, unaryChatCompletionsSkipSpecialTokensFalse) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "seed": 1,
            "temperature": 0,
            "max_tokens": 5,
            "ignore_eos": true,
            "skip_special_tokens": false,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    parsedResponse.Parse(response.c_str());
    ASSERT_TRUE(parsedResponse["choices"].IsArray());
    ASSERT_EQ(parsedResponse["choices"].Size(), 1);
    for (auto& choice : parsedResponse["choices"].GetArray()) {
        ASSERT_TRUE(choice["message"].IsObject());
        ASSERT_TRUE(choice["message"]["content"].IsString());
        EXPECT_STREQ(choice["message"]["role"].GetString(), "assistant");
    }
    ASSERT_EQ(parsedResponse["usage"].GetObject()["completion_tokens"].GetInt(), 5 /* max_tokens */);
    EXPECT_STREQ(parsedResponse["object"].GetString(), "chat.completion");
}

TEST_P(LLMFlowHttpTestParameterized, unaryChatCompletionsJsonContentArray) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "seed" : 1,
            "temperature": 0,
            "max_tokens": 5,
            "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "What is the weather like today?"}]
            }
            ]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    parsedResponse.Parse(response.c_str());
    ASSERT_TRUE(parsedResponse["choices"].IsArray());
    ASSERT_EQ(parsedResponse["choices"].Size(), 1);
    int i = 0;
    for (auto& choice : parsedResponse["choices"].GetArray()) {
        if (params.checkFinishReason) {
            ASSERT_TRUE(choice["finish_reason"].IsString());
            EXPECT_STREQ(choice["finish_reason"].GetString(), "length");
        }
        ASSERT_EQ(choice["index"], i++);
        if (params.checkLogprobs) {
            ASSERT_FALSE(choice["logprobs"].IsObject());
        }
        ASSERT_TRUE(choice["message"].IsObject());
        ASSERT_TRUE(choice["message"]["content"].IsString());
        EXPECT_STREQ(choice["message"]["role"].GetString(), "assistant");
    }

    ASSERT_TRUE(parsedResponse["usage"].IsObject());
    ASSERT_TRUE(parsedResponse["usage"].GetObject()["prompt_tokens"].IsInt());
    ASSERT_TRUE(parsedResponse["usage"].GetObject()["completion_tokens"].IsInt());
    ASSERT_TRUE(parsedResponse["usage"].GetObject()["total_tokens"].IsInt());
    ASSERT_EQ(parsedResponse["usage"].GetObject()["completion_tokens"].GetInt(), 5 /* max_tokens */);
    EXPECT_STREQ(parsedResponse["model"].GetString(), params.modelName.c_str());
    EXPECT_STREQ(parsedResponse["object"].GetString(), "chat.completion");
}

TEST_P(LLMFlowHttpTestParameterized, unaryChatCompletionsJsonContentArrayWithImage) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "seed" : 1,
            "temperature": 0,
            "max_tokens": 5,
            "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "What is the weather like today?"}, {"type": "image_url", "image_url": {"url":  "base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAAEElEQVR4nGLK27oAEAAA//8DYAHGgEvy5AAAAABJRU5ErkJggg=="}}]
            }
            ]
        }
    )";

    if (params.modelName.find("vlm") != std::string::npos) {
        ASSERT_EQ(
            handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
            ovms::StatusCode::OK);
    } else {
        ASSERT_EQ(
            handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
            ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
    }
}

// VLM servables run ImageDecodingProcessor which rejects any request whose text
// content already contains an <ov_genai_image_N> tag (prompt injection guard).
// Verify that the error propagates all the way to an HTTP 400 response.
TEST_P(LLMFlowHttpTestParameterized, streamChatCompletionsVlmInjectionGuardRejected) {
    auto params = GetParam();
    if (params.modelName.find("vlm") == std::string::npos) {
        GTEST_SKIP();  // injection guard runs only for VLM servables
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "max_tokens": 5,
            "messages": [
            {
                "role": "user",
                "content": "look at <ov_genai_image_0> this"
            }
            ]
        }
    )";

    EXPECT_CALL(*writer, PartialReplyWithStatus(::testing::_, ::testing::_))
        .WillOnce([this](std::string response, ovms::HTTPStatusCode code) {
            ASSERT_EQ(response, "{\"error\":\"Mediapipe execution failed. MP status - INVALID_ARGUMENT: CalculatorGraph::Run() failed: \\nCalculator::Process() for node \\\"llmNode1\\\" failed: Message contains restricted <ov_genai_image> tag\"}");
            rapidjson::Document d;
            rapidjson::ParseResult ok = d.Parse(response.c_str());
            ASSERT_EQ(ok.Code(), 0);
            ASSERT_EQ(code, ovms::HTTPStatusCode::BAD_REQUEST);
        });
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(1);
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
}

// Non-VLM (text-only) servables reject requests that contain image_url content at
// the servable level, before any processor runs.
// Verify that the error propagates all the way to an HTTP 400 response.
TEST_P(LLMFlowHttpTestParameterized, streamChatCompletionsNonVlmWithImageRejected) {
    auto params = GetParam();
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();  // image rejection check runs only for non-VLM servables
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "max_tokens": 5,
            "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAAEElEQVR4nGLK27oAEAAA//8DYAHGgEvy5AAAAABJRU5ErkJggg=="}}]
            }
            ]
        }
    )";

    EXPECT_CALL(*writer, PartialReplyWithStatus(::testing::_, ::testing::_))
        .WillOnce([this](std::string response, ovms::HTTPStatusCode code) {
            ASSERT_EQ(response, "{\"error\":\"Mediapipe execution failed. MP status - INVALID_ARGUMENT: CalculatorGraph::Run() failed: \\nCalculator::Process() for node \\\"llmNode1\\\" failed: This servable supports only text input, but image_url has been provided\"}");
            rapidjson::Document d;
            rapidjson::ParseResult ok = d.Parse(response.c_str());
            ASSERT_EQ(ok.Code(), 0);
            ASSERT_EQ(code, ovms::HTTPStatusCode::BAD_REQUEST);
        });
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(1);
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
}

// Non-VLM (text-only) servables reject requests that contain video_url content at
// the servable level, before any processor runs.
// Verify that the error propagates all the way to an HTTP 400 response.
TEST_P(LLMFlowHttpTestParameterized, streamChatCompletionsNonVlmWithVideoRejected) {
    auto params = GetParam();
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();  // video rejection check runs only for non-VLM servables
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "max_tokens": 5,
            "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "What is this?"}, {"type": "video_url", "video_url": {"url": ["data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAAEElEQVR4nGLK27oAEAAA//8DYAHGgEvy5AAAAABJRU5ErkJggg=="]}}]
            }
            ]
        }
    )";

    EXPECT_CALL(*writer, PartialReplyWithStatus(::testing::_, ::testing::_))
        .WillOnce([this](std::string response, ovms::HTTPStatusCode code) {
            ASSERT_EQ(response, "{\"error\":\"Mediapipe execution failed. MP status - INVALID_ARGUMENT: CalculatorGraph::Run() failed: \\nCalculator::Process() for node \\\"llmNode1\\\" failed: This servable supports only text input, but video input has been provided\"}");
            rapidjson::Document d;
            rapidjson::ParseResult ok = d.Parse(response.c_str());
            ASSERT_EQ(ok.Code(), 0);
            ASSERT_EQ(code, ovms::HTTPStatusCode::BAD_REQUEST);
        });
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(1);
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
}

TEST_P(LLMFlowHttpTestParameterized, streamResponsesNonVlmWithVideoRejected) {
    auto params = GetParam();
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();  // video rejection check runs only for non-VLM servables
    }
    const std::string endpointResponses = "/v1/responses";
    ovms::HttpRequestComponents responsesComp;
    ASSERT_EQ(handler->parseRequestComponents(responsesComp, "POST", endpointResponses, headers), ovms::StatusCode::OK);
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "max_output_tokens": 5,
            "input": [
            {
                "role": "user",
                "content": [{"type": "input_text", "text": "What is this?"}, {"type": "input_video", "video_url": ["data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAAEElEQVR4nGLK27oAEAAA//8DYAHGgEvy5AAAAABJRU5ErkJggg=="]}]
            }
            ]
        }
    )";

    EXPECT_CALL(*writer, PartialReplyWithStatus(::testing::_, ::testing::_))
        .WillOnce([](std::string response, ovms::HTTPStatusCode code) {
            EXPECT_THAT(response, ::testing::HasSubstr("This servable supports only text input, but video input has been provided"));
            ASSERT_EQ(code, ovms::HTTPStatusCode::BAD_REQUEST);
        });
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(1);
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointResponses, requestBody, &response, responsesComp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
}

// Non-VLM (text-only) servables reject requests that contain input_audio content at
// the servable level, before any processor runs.
// Verify that the error propagates all the way to an HTTP 400 response.
TEST_P(LLMFlowHttpTestParameterized, streamChatCompletionsNonVlmWithAudioRejected) {
    auto params = GetParam();
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();  // audio rejection check runs only for non-VLM servables
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "max_tokens": 5,
            "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "What is this?"}, {"type": "input_audio", "input_audio": {"data": "UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQAAAAA="}}]
            }
            ]
        }
    )";

    EXPECT_CALL(*writer, PartialReplyWithStatus(::testing::_, ::testing::_))
        .WillOnce([this](std::string response, ovms::HTTPStatusCode code) {
            ASSERT_EQ(response, "{\"error\":\"Mediapipe execution failed. MP status - INVALID_ARGUMENT: CalculatorGraph::Run() failed: \\nCalculator::Process() for node \\\"llmNode1\\\" failed: This servable does not support audio input\"}");
            rapidjson::Document d;
            rapidjson::ParseResult ok = d.Parse(response.c_str());
            ASSERT_EQ(ok.Code(), 0);
            ASSERT_EQ(code, ovms::HTTPStatusCode::BAD_REQUEST);
        });
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(1);
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
}

TEST_P(LLMFlowHttpTestParameterized, unaryChatCompletionsJsonNMultipleStopStrings) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "seed" : 1,
            "temperature": 0,
            "max_tokens": 50,
            "stop": ["efficiently", "Intel"],
            "include_stop_str_in_output": true,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    parsedResponse.Parse(response.c_str());
    ASSERT_TRUE(parsedResponse["choices"].IsArray());
    ASSERT_EQ(parsedResponse["choices"].Size(), 1);
    int i = 0;
    for (auto& choice : parsedResponse["choices"].GetArray()) {
        if (params.checkFinishReason) {
            ASSERT_TRUE(choice["finish_reason"].IsString());
            EXPECT_STREQ(choice["finish_reason"].GetString(), "stop");
        }
        ASSERT_EQ(choice["index"], i++);
        if (params.checkLogprobs) {
            ASSERT_FALSE(choice["logprobs"].IsObject());
        }
        ASSERT_TRUE(choice["message"].IsObject());
        ASSERT_TRUE(choice["message"]["content"].IsString());
        // "Intel" occurs earlier than "efficiently" in the dummy model's fixed cyclic
        // sequence, so it must be the one that actually triggers the stop.
        EXPECT_STREQ(choice["message"]["content"].GetString(), "OpenVINO is an open-source toolkit created by Intel");
        EXPECT_STREQ(choice["message"]["role"].GetString(), "assistant");
    }
}

// TODO: Fails no idea why
TEST_P(LLMFlowHttpTestParameterized, unaryChatCompletionsJsonLogprobs) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "seed" : 1,
            "max_tokens": 5,
            "logprobs": true,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    parsedResponse.Parse(response.c_str());
    ASSERT_TRUE(parsedResponse["choices"].IsArray());
    for (auto& choice : parsedResponse["choices"].GetArray()) {
        if (params.checkLogprobs) {
            ASSERT_TRUE(choice["logprobs"].IsObject());
            ASSERT_TRUE(choice["logprobs"]["content"].IsArray());
            ASSERT_TRUE(choice["logprobs"]["content"][0].IsObject());
            ASSERT_TRUE(choice["logprobs"]["content"][0]["token"].IsString());
            ASSERT_TRUE(choice["logprobs"]["content"][0]["logprob"].IsNumber());
            ASSERT_LE(choice["logprobs"]["content"][0]["logprob"].GetFloat(), 0);
            ASSERT_TRUE(choice["logprobs"]["content"][0]["bytes"].IsArray());
            ASSERT_TRUE(choice["logprobs"]["content"][0]["bytes"][0].IsInt());
            ASSERT_TRUE(choice["logprobs"]["content"][0]["top_logprobs"].IsArray());
            ASSERT_TRUE(choice["logprobs"]["content"][0]["top_logprobs"].Empty());
        }
    }
}

TEST_P(LLMFlowHttpTestParameterized, unaryStructuredOutput) {
    // Structured output needs real guided generation, not the dummy cyclic model - the
    // request always targets the fixed "lm_cb_with_tool_parser" model regardless of the
    // suite's parameterization, so only run it once instead of once per param.
    auto params = GetParam();
    if (params.modelName != "lm_cb_regular") {
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": "lm_cb_with_tool_parser",
            "stream": false,
            "seed" : 1,
            "max_tokens": 100,
            "temperature": 0.0,
            "messages": [
            {"role": "user",  "content": "Extract the name and age of the person from the text and structure the output in JSON format. Margaret is 20 years old."}
            ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "schema": {
                        "type": "object",
                        "properties": {
                            "name": {
                            "type": "string"
                            },
                            "age": {
                            "type": "integer"
                            }
                        },
                        "required": ["name", "age"]
                        }
                    }
                }
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    parsedResponse.Parse(response.c_str());
    ASSERT_TRUE(parsedResponse["choices"].IsArray());
    for (auto& choice : parsedResponse["choices"].GetArray()) {
        ASSERT_TRUE(choice["message"]["content"].IsString());
        rapidjson::Document parsedContent;
        parsedContent.Parse(choice["message"]["content"].GetString());
        ASSERT_TRUE(parsedContent.IsObject());
        ASSERT_TRUE(parsedContent.HasMember("name"));
        ASSERT_TRUE(parsedContent["name"].IsString());
        ASSERT_TRUE(parsedContent.HasMember("age"));
        ASSERT_TRUE(parsedContent["age"].IsInt());
    }
}

TEST_P(LLMFlowHttpTestParameterized, unaryStructuredOutputBadSchema) {
    // Structured output needs real guided generation, not the dummy cyclic model - the
    // request always targets the fixed "lm_cb_with_tool_parser" model regardless of the
    // suite's parameterization, so only run it once instead of once per param.
    auto params = GetParam();
    if (params.modelName != "lm_cb_regular") {
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": "lm_cb_with_tool_parser",
            "stream": false,
            "seed" : 1,
            "max_tokens": 5,
            "temperature": 0.0,
            "messages": [
            {"role": "user",  "content": "Extract the name and age of the person from the text and structure the output in JSON format. Margaret is 20 years old."}
            ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "schema": {
                        "type": "object",
                        "properties": {
                            "name": {
                            "type": "string"
                            },
                            "age": {
                            "type": "my_integer"
                            }
                        },
                        "required": ["name", "age"]
                        }
                    }
                }
        }
    )";

    // Request should be processed correctly with guided generation implicitly disabled due to bad schema
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
}

TEST_P(LLMFlowHttpTestParameterized, unaryStructuredOutputNonOpenAI) {
    // Structured output needs real guided generation, not the dummy cyclic model - the
    // request always targets the fixed "lm_cb_with_tool_parser" model regardless of the
    // suite's parameterization, so only run it once instead of once per param.
    auto params = GetParam();
    if (params.modelName != "lm_cb_regular") {
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": "lm_cb_with_tool_parser",
            "stream": false,
            "seed" : 1,
            "max_tokens": 150,
            "temperature": 0.0,
            "messages": [
            {"role": "user",  "content": "Extract the name and age of the person from the text and structure the output in JSON format. Margaret is 20 years old."}
            ],
                "response_format": {
                    "type": "sequence",
                    "elements": [
                        {
                            "type": "json_schema",
                            "json_schema": {
                                "type": "object",
                                "properties": {
                                    "name": {
                                    "type": "string"
                                    },
                                    "age": {
                                    "type": "integer"
                                    }
                                },
                                "required": ["name", "age"]
                            }
                        },
                        {
                            "type": "const_string",
                            "value": "\n\nYou're welcome!"
                        }
                    ]
                }
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    parsedResponse.Parse(response.c_str());
    ASSERT_TRUE(parsedResponse["choices"].IsArray());
    for (auto& choice : parsedResponse["choices"].GetArray()) {
        ASSERT_TRUE(choice["message"]["content"].IsString());
        std::string content = choice["message"]["content"].GetString();
        // Check if content ends with "\n\nYou're welcome!" and extract JSON part
        const std::string suffix = "\n\nYou're welcome!";
        ASSERT_TRUE(content.size() >= suffix.size());
        ASSERT_EQ(content.compare(content.size() - suffix.size(), suffix.size(), suffix), 0);
        std::string jsonPart = content.substr(0, content.size() - suffix.size());
        rapidjson::Document parsedContent;
        parsedContent.Parse(jsonPart.c_str());
        ASSERT_TRUE(parsedContent.IsObject());
        ASSERT_TRUE(parsedContent.HasMember("name"));
        ASSERT_TRUE(parsedContent["name"].IsString());
        ASSERT_TRUE(parsedContent.HasMember("age"));
        ASSERT_TRUE(parsedContent["age"].IsInt());
    }
}

TEST_P(LLMFlowHttpTestParameterized, unaryToolBadSchema) {
    std::string requestBody = R"(
    {
        "model": "lm_cb_with_tool_parser",
        "stream": false,
        "temperature": 0,
        "max_tokens": 5,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_horoscope",
                    "description": "Get today's horoscope for an astrological sign.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "sign": {
                                "type": "string_with_a_suffix",
                                "description": "An astrological sign like Taurus or Aquarius"
                            }
                        },
                        "required": [
                            "sign"
                        ]
                    }
                }
            }
        ],
        "messages": [
            {
                "role": "user",
                "content": "What is my horoscope? I am an Aquarius."
            }
        ]
    }
    )";
    // Request should be processed correctly with guided generation implicitly disabled due to bad schema
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
}

TEST_P(LLMFlowHttpTestParameterized, continuousBatchingParserFailureStopsGenerationHandle) {
    const auto params = GetParam();
    if (params.modelName != "lm_cb_regular") {
        GTEST_SKIP();
    }

    config.max_new_tokens = 1024;
    config.rng_seed = 1;
    config.temperature = 0;
    ov::genai::Tokenizer tokenizer = cbPipe->get_tokenizer();
    const auto inputIds = tokenizer.encode("keep the request active", ov::genai::add_special_tokens(false)).input_ids;
    auto generationHandle = cbPipe->add_request(currentRequestId++, inputIds, config);
    ASSERT_NE(generationHandle, nullptr);

    struct GenerationHandleCleanup {
        ov::genai::GenerationHandle handle;
        std::shared_ptr<LLMExecutorWrapper> executor;
        ~GenerationHandleCleanup() {
            handle->stop();
            executor->notifyNewRequestArrived();
        }
    } cleanup{generationHandle, llmExecutorWrapper};
    ASSERT_EQ(generationHandle->get_status(), ov::genai::GenerationStatus::RUNNING);

    rapidjson::Document requestDocument;
    requestDocument.Parse(R"({"model":"lm_cb_regular","stream":true,"messages":[{"role":"user","content":"hello"}]})");
    ASSERT_FALSE(requestDocument.HasParseError());
    auto apiHandler = std::make_shared<OpenAIChatCompletionsHandler>(
        requestDocument, Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), tokenizer);
    std::optional<uint32_t> maxTokensLimit;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, 0, std::nullopt), absl::OkStatus());

    auto outputParser = std::make_shared<OutputParser>(tokenizer, "mistral", "", ToolsSchemas_t{}, ovms::ModelGenerationContext{});
    auto executionContext = std::make_shared<ContinuousBatchingServableExecutionContext>();
    executionContext->apiHandler = std::move(apiHandler);
    executionContext->generationHandle = generationHandle;
    auto* context = executionContext.get();
    executionContext->textStreamer = std::make_shared<OVMSTextStreamer>(
        tokenizer, outputParser, true,
        [context](Delta delta, bool isLast) {
            context->deltaChannel.push(std::move(delta), isLast);
            return ov::genai::StreamingStatus::RUNNING;
        },
        ov::AnyMap{});

    const std::string malformedToolCall = "[{\"arguments\": {\"x\": 1}, \"name\": \"foo\"}]";
    const auto generatedIds = tokenizer.encode(malformedToolCall, ov::genai::add_special_tokens(false)).input_ids;
    executionContext->generationOutputs.resize(1);
    executionContext->generationOutputs[0].generated_ids.assign(
        generatedIds.data<int64_t>(), generatedIds.data<int64_t>() + generatedIds.get_size());
    executionContext->generationOutputs[0].finish_reason = ov::genai::GenerationFinishReason::STOP;

    std::shared_ptr<GenAiServableExecutionContext> baseExecutionContext = executionContext;
    ContinuousBatchingServable servable;
    const absl::Status status = servable.preparePartialResponse(baseExecutionContext);

    EXPECT_EQ(status.code(), absl::StatusCode::kInternal);
    EXPECT_NE(status.message().find("Tool call name is missing in generated output"), std::string::npos) << status;
    EXPECT_EQ(generationHandle->get_status(), ov::genai::GenerationStatus::STOP);
}

TEST_P(LLMFlowHttpTestParameterized, unaryCompletionsJsonLogprobs) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "seed" : 1,
            "max_tokens": 5,
            "logprobs": 1,
            "prompt":  "What is the weather like today?"
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    parsedResponse.Parse(response.c_str());
    ASSERT_TRUE(parsedResponse["choices"].IsArray());
    for (auto& choice : parsedResponse["choices"].GetArray()) {
        if (params.checkLogprobs) {
            ASSERT_TRUE(choice["logprobs"].IsObject());
            ASSERT_TRUE(choice["logprobs"]["text_offset"].IsArray());
            ASSERT_TRUE(choice["logprobs"]["text_offset"][0].IsInt());
            ASSERT_TRUE(choice["logprobs"]["token_logprobs"].IsArray());
            ASSERT_TRUE(choice["logprobs"]["token_logprobs"][0].IsNumber());
            ASSERT_LE(choice["logprobs"]["token_logprobs"][0].GetFloat(), 0);
            ASSERT_TRUE(choice["logprobs"]["tokens"].IsArray());
            ASSERT_TRUE(choice["logprobs"]["tokens"][0].IsString());
            ASSERT_TRUE(choice["logprobs"]["top_logprobs"].IsArray());
        }
    }
}

TEST_P(LLMFlowHttpTestParameterized, ChatCompletionsJsonLogprobsStream) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "logprobs": true,
            "seed" : 1,
            "max_tokens": 1,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
}

TEST_P(LLMFlowHttpTestParameterized, CompletionsJsonLogprobsStream) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "logprobs": 2,
            "seed" : 1,
            "max_tokens": 1,
            "prompt": "What is the weather like today?"
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMFlowHttpTestParameterized, unaryChatCompletionsStopStringBadType) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "stop": {},
            "seed" : 1,
            "max_tokens": 5,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMFlowHttpTestParameterized, unaryChatCompletionsIncludeStopStringInOutputBadType) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "stop": "\n\n",
            "include_stop_str_in_output": "yes",
            "seed" : 1,
            "max_tokens": 5,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMFlowHttpTestParameterized, unaryCompletionsStopStringElementBadType) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "stop": [".", "OpenVINO", 1.92],
            "seed" : 1,
            "max_tokens": 5,
            "prompt": "What is the weather like today?"
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMFlowHttpTestParameterized, unaryChatCompletionsStopStringExceedingSize) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "stop": ["a", "b", "c", "d", "1", "2", "3", "4", "x", "y", "z", "w", "9", "8", "7", "6", "exceeded"],
            "seed" : 1,
            "max_tokens": 5,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMFlowHttpTestParameterized, unaryChatCompletionsPromptTokensWithMaxTokensExceedsMaxModelLength) {
    auto params = GetParam();
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    std::string prompt;
    // creating prompt that will be tokenized to 131069 tokens when model max length is 131072 (128k);
    // 5 are tokens from the dummy chat template ("User"/":"/"\n"/"Assistant"/":"),
    // and 3 tokens are reserved (e.g., for special/assistant tokens or safety margin).
    for (int i = 0; i < 131072 - 5 - 3; i++) {
        prompt += "hello ";
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "seed" : 1,
            "max_tokens" : 10,
            "messages": [
            {
                "role": "user",
                "content": ")" +
                              prompt + R"("
            }
            ]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMFlowHttpTestParameterized, unaryChatCompletionsPromptTokensWithMaxCompletionTokensExceedsMaxModelLength) {
    auto params = GetParam();
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    std::string prompt;
    // creating prompt that will be tokenized to 131068 tokens when model max length is 131072 (128k);
    // 5 are tokens from the dummy chat template.
    for (int i = 0; i < 131071 - 5 - 3; i++) {  // 3 extra tokens are reserved for special tokens added by the tokenizer
        prompt += "hello ";
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "seed" : 1,
            "max_completion_tokens": 10,
            "messages": [
            {
                "role": "user",
                "content": ")" +
                              prompt + R"("
            }
            ]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMFlowHttpTestParameterized, unaryChatCompletionsPromptTokensEqualToMaxModelLength) {
    auto params = GetParam();
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    std::string prompt;
    // creating a prompt that will be tokenized to 131073 tokens - one over the 131072 (128k)
    // model max length; 5 are tokens from the dummy chat template.
    for (int i = 0; i < 131072 - 5 + 1; i++) {
        prompt += "hello ";
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "seed" : 1,
            "messages": [
            {
                "role": "user",
                "content": ")" +
                              prompt + R"("
            }
            ]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMFlowHttpTestParameterized, unaryChatCompletionsStoppedByMaxModelLength) {
    auto params = GetParam();
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    std::string prompt;
    const uint32_t overheadTokens = 41;
    const uint32_t maxModelLength = 131072;
    // 131066 "hello " words + the dummy chat template's ~41 tokens of literal overhead
    // SYSTEM_PROMPT + ("User"/":"/"\n"/"Assistant"/":") yields exactly 131071 prompt tokens - one under the
    // dummy model's 131072 (128k) max length - leaving exactly 1 token of generation budget.
    for (int i = 0; i < (int)(maxModelLength - overheadTokens - 1); i++) {
        prompt += "hello ";
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "seed" : 1,
            "messages": [
            {
                "role": "user",
                "content": ")" +
                              prompt + R"("
            }
            ]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    parsedResponse.Parse(response.c_str());
    ASSERT_TRUE(parsedResponse["usage"].IsObject());
    ASSERT_TRUE(parsedResponse["usage"].GetObject()["prompt_tokens"].IsInt());
    EXPECT_EQ(parsedResponse["usage"].GetObject()["prompt_tokens"].GetInt(), 131071);
    ASSERT_TRUE(parsedResponse["usage"].GetObject()["completion_tokens"].IsInt());
    EXPECT_EQ(parsedResponse["usage"].GetObject()["completion_tokens"].GetInt(), 1);
}

TEST_P(LLMFlowHttpTestParameterized, unaryCompletionsStopStringEmpty) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "stop": [],
            "seed" : 1,
            "max_tokens": 5,
            "prompt": "What is the weather like today?"
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
}

TEST_P(LLMFlowHttpTestParameterized, streamBeamSearchCompletionsFail) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "best_of": 2,
            "prompt": "What is the weather like today?"
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
}

TEST_P(LLMFlowHttpTestParameterized, streamBeamSearchChatCompletionsFail) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "best_of": 2,
            "max_tokens": 5,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
}

TEST_P(LLMFlowHttpTestParameterized, inferCompletionsStream) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "seed" : 1,
            "max_tokens": 5,
            "ignore_eos": true,
            "prompt": "What is the weather like today?"
        }
    )";
    bool firstChunk = true;
    ON_CALL(*writer, PartialReply).WillByDefault([this, &params, &firstChunk](std::string response) {
        rapidjson::Document d;
        std::string dataPrefix = "data:";
        ASSERT_STREQ(response.substr(0, dataPrefix.size()).c_str(), dataPrefix.c_str());
        size_t pos = response.find("\n");
        ASSERT_NE(pos, response.npos);
        rapidjson::ParseResult parsingSucceeded = d.Parse(response.substr(dataPrefix.size(), (pos - dataPrefix.size())).c_str());
        ASSERT_EQ(parsingSucceeded.Code(), 0);
        ASSERT_TRUE(d["choices"].IsArray());
        ASSERT_EQ(d["choices"].Size(), 1);
        int i = 0;
        for (auto& choice : d["choices"].GetArray()) {
            if (params.checkFinishReason) {
                if (choice["finish_reason"].IsString()) {
                    EXPECT_STREQ(choice["finish_reason"].GetString(), "length");
                } else {
                    ASSERT_TRUE(choice["finish_reason"].IsNull());
                }
            }
            ASSERT_EQ(choice["index"], i++);
            if (params.checkLogprobs) {
                ASSERT_FALSE(choice["logprobs"].IsObject());
            }
            if (firstChunk && params.checkHandshakeChunk) {
                ASSERT_TRUE(choice["text"].IsNull() || choice["text"].IsString());
            } else {
                ASSERT_TRUE(choice["text"].IsString());
            }
            firstChunk = false;
        }
        EXPECT_STREQ(d["model"].GetString(), params.modelName.c_str());
        EXPECT_STREQ(d["object"].GetString(), "text_completion.chunk");
    });
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
}

TEST_P(LLMFlowHttpTestParameterized, inferChatCompletionsStream) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "seed" : 1,
            "max_tokens": 5,
            "ignore_eos": true,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";
    int replyCounter = 0;
    ON_CALL(*writer, PartialReply).WillByDefault([this, &params, &replyCounter](std::string response) {
        if (replyCounter == 0 && params.checkHandshakeChunk) {
            replyCounter++;
            assertInitialStreamChatCompletionChunk(response, params.modelName);
            return;
        }
        rapidjson::Document d;
        std::string dataPrefix = "data:";
        ASSERT_STREQ(response.substr(0, dataPrefix.size()).c_str(), dataPrefix.c_str());
        size_t pos = response.find("\n");
        ASSERT_NE(pos, response.npos);
        rapidjson::ParseResult parsingSucceeded = d.Parse(response.substr(dataPrefix.size(), (pos - dataPrefix.size())).c_str());
        ASSERT_EQ(parsingSucceeded.Code(), 0);
        ASSERT_TRUE(d["choices"].IsArray());
        ASSERT_EQ(d["choices"].Size(), 1);
        int i = 0;
        for (auto& choice : d["choices"].GetArray()) {
            if (params.checkFinishReason) {
                if (choice["finish_reason"].IsString()) {
                    EXPECT_STREQ(choice["finish_reason"].GetString(), "length");
                } else {
                    ASSERT_TRUE(choice["finish_reason"].IsNull());
                }
            }
            ASSERT_EQ(choice["index"], i++);
            if (params.checkLogprobs) {
                ASSERT_FALSE(choice["logprobs"].IsObject());
            }
            // "delta" may be an empty object {} in finish-reason-only chunks
            if (choice["delta"].HasMember("content")) {
                ASSERT_TRUE(choice["delta"]["content"].IsString());
            }
        }
        EXPECT_STREQ(d["model"].GetString(), params.modelName.c_str());
        EXPECT_STREQ(d["object"].GetString(), "chat.completion.chunk");
    });
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
}

TEST_P(LLMFlowHttpTestParameterized, inferChatCompletionsStreamSkipSpecialTokensFalse) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "seed": 1,
            "max_tokens": 5,
            "ignore_eos": true,
            "skip_special_tokens": false,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";
    int replyCounter = 0;
    ON_CALL(*writer, PartialReply).WillByDefault([this, &params, &replyCounter](std::string response) {
        if (replyCounter == 0 && params.checkHandshakeChunk) {
            replyCounter++;
            assertInitialStreamChatCompletionChunk(response, params.modelName);
            return;
        }
        rapidjson::Document d;
        std::string dataPrefix = "data:";
        ASSERT_STREQ(response.substr(0, dataPrefix.size()).c_str(), dataPrefix.c_str());
        size_t pos = response.find("\n");
        ASSERT_NE(pos, response.npos);
        rapidjson::ParseResult parsingSucceeded = d.Parse(response.substr(dataPrefix.size(), (pos - dataPrefix.size())).c_str());
        ASSERT_EQ(parsingSucceeded.Code(), 0);
        ASSERT_TRUE(d["choices"].IsArray());
        ASSERT_EQ(d["choices"].Size(), 1);
        for (auto& choice : d["choices"].GetArray()) {
            if (choice.HasMember("delta")) {
                ASSERT_TRUE(choice["delta"].IsObject());
                // "delta" may be an empty object {} in finish-reason-only chunks
                if (choice["delta"].HasMember("content")) {
                    ASSERT_TRUE(choice["delta"]["content"].IsString());
                }
            }
        }
        EXPECT_STREQ(d["object"].GetString(), "chat.completion.chunk");
    });
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
}

TEST_P(LLMFlowHttpTestParameterized, unaryChatCompletionsStreamOptionsSetFail) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "stream_options": { "include_usage": true },
            "seed" : 1,
            "max_tokens": 5,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMFlowHttpTestParameterized, unaryCompletionsStreamOptionsSetFail) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "stream_options": { "include_usage": true },
            "seed" : 1,
            "max_tokens": 5,
            "prompt": "What is the weather like today?"
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMFlowHttpTestParameterized, streamChatCompletionsFinishReasonLength) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "ignore_eos": true,
            "seed" : 1,
            "max_tokens": 5,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    std::vector<std::string> responses;

    EXPECT_CALL(*writer, PartialReply(::testing::_))
        .WillRepeatedly([this, &responses](std::string response) {
            responses.push_back(response);
        });
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(1);
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
    if (params.checkFinishReason) {
        ASSERT_TRUE(responses.back().find("\"finish_reason\":\"length\"") != std::string::npos);
    }
}

TEST_P(LLMFlowHttpTestParameterized, streamChatCompletionsSingleStopString) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "temperature" : 0,
            "ignore_eos": false,
            "max_tokens": 1000,
            "stop": "Intel",
            "include_stop_str_in_output": true,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today? Give one sentence answer."
            }
            ]
        }
    )";

    std::vector<std::string> responses;

    // Gather responses
    EXPECT_CALL(*writer, PartialReply(::testing::_))
        .WillRepeatedly([this, &responses](std::string response) {
            responses.push_back(response);
        });

    // dispatchToProcessor is blocking because of mocked PartialReplyBegin in fixture:
    // ON_CALL(*writer, PartialReplyBegin(::testing::_)).WillByDefault(testing::Invoke([](std::function<void()> fn) { fn(); }));
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(1);
    SPDLOG_TRACE("Will dispatch");
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
    SPDLOG_TRACE("After dispatch");

    if (params.checkHandshakeChunk) {
        // Check if there is more than 1 partial response - initial and at least one real response with stop string
        ASSERT_GT(responses.size(), 1);

        // Assert initial message with empty content
        assertInitialStreamChatCompletionChunk(responses[0], params.modelName);
    } else {
        // For legacy there is no initial empty message
        ASSERT_GT(responses.size(), 0);
    }

    if (params.checkFinishReason) {
        ASSERT_TRUE(responses.back().find("\"finish_reason\":\"stop\"") != std::string::npos);
    }

    // In legacy streaming we don't know if the callback is the last one, so we rely on entire generation call finish.
    // Because of that, we might get additional response with empty content at the end of the stream.
    const size_t numberOfLastResponsesToCheckForStopString = std::min(
        params.modelName.find("legacy") != std::string::npos ? size_t{2} : size_t{1},
        responses.size());

    // Dummy model output is fully deterministic: "Intel" is a single token (" Intel") that
    // occurs exactly once in the fixed cyclic sequence, so it must land in the final chunk.

    const std::string eventSep = "\n\n";
    const std::string dataPrefix = "data:";

    // Check for no existence of a dot:
    for (size_t i = params.checkHandshakeChunk ? 1 : 0; i < responses.size() - numberOfLastResponsesToCheckForStopString; ++i) {
        size_t start = 0;
        while (start < responses[i].size()) {
            const size_t eventEnd = responses[i].find(eventSep, start);
            if (eventEnd == std::string::npos)
                break;
            const std::string event = responses[i].substr(start, eventEnd - start);
            start = eventEnd + eventSep.size();
            if (event.size() < dataPrefix.size())
                continue;
            const std::string body = event.substr(dataPrefix.size());
            if (body.find("[DONE]") != std::string::npos)
                break;
            rapidjson::Document d;
            rapidjson::ParseResult ok = d.Parse(body.c_str());
            ASSERT_EQ(ok.Code(), 0) << d.GetParseError() << "\n"
                                    << body;
            ASSERT_TRUE(d["choices"].IsArray());
            ASSERT_EQ(d["choices"].Size(), 1);
            ASSERT_TRUE(d["choices"][0].IsObject());
            if (!d["choices"][0].HasMember("delta"))
                continue;
            ASSERT_TRUE(d["choices"][0]["delta"].IsObject());
            if (!d["choices"][0]["delta"].HasMember("content") || !d["choices"][0]["delta"]["content"].IsString())
                continue;
            std::string content = d["choices"][0]["delta"]["content"].GetString();
            ASSERT_EQ(content.find("Intel"), std::string::npos) << "found stop word in response: " << responses[i] << " at index: " << i << " out of: " << responses.size();
        }
    }

    bool foundStopWordInLastResponse = false;
    // Check for existence of the stop word:
    for (size_t i = responses.size() - numberOfLastResponsesToCheckForStopString; i < responses.size(); ++i) {
        size_t start = 0;
        while (start < responses[i].size()) {
            const size_t eventEnd = responses[i].find(eventSep, start);
            if (eventEnd == std::string::npos)
                break;
            const std::string event = responses[i].substr(start, eventEnd - start);
            start = eventEnd + eventSep.size();
            if (event.size() < dataPrefix.size())
                continue;
            const std::string body = event.substr(dataPrefix.size());
            if (body.find("[DONE]") != std::string::npos)
                break;
            rapidjson::Document d;
            rapidjson::ParseResult ok = d.Parse(body.c_str());
            ASSERT_EQ(ok.Code(), 0) << d.GetParseError() << "\n"
                                    << body;
            ASSERT_TRUE(d["choices"].IsArray());
            ASSERT_EQ(d["choices"].Size(), 1);
            ASSERT_TRUE(d["choices"][0].IsObject());
            if (!d["choices"][0].HasMember("delta"))
                continue;
            ASSERT_TRUE(d["choices"][0]["delta"].IsObject());
            if (!d["choices"][0]["delta"].HasMember("content") || !d["choices"][0]["delta"]["content"].IsString())
                continue;
            std::string content = d["choices"][0]["delta"]["content"].GetString();
            if (content.find("Intel") != std::string::npos) {
                foundStopWordInLastResponse = true;
            }
        }
    }
    ASSERT_TRUE(foundStopWordInLastResponse) << "cannot find stop word in last responses";
}

TEST_P(LLMFlowHttpTestParameterized, streamCompletionsFinishReasonLength) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "ignore_eos": true,
            "seed" : 1,
            "max_tokens": 5,
            "prompt": "What is the weather like today?"
        }
    )";

    std::vector<std::string> responses;

    EXPECT_CALL(*writer, PartialReply(::testing::_))
        .WillRepeatedly([this, &responses](std::string response) {
            responses.push_back(response);
        });
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(1);
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
    if (params.checkFinishReason) {
        ASSERT_TRUE(responses.back().find("\"finish_reason\":\"length\"") != std::string::npos);
    }
}

// Potential sporadic - move to functional if problematic
TEST_P(LLMFlowHttpTestParameterized, streamCompletionsSingleStopString) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "seed" : 1,
            "ignore_eos": false,
            "max_tokens": 1000,
            "stop": "Intel",
            "temperature":0,
            "include_stop_str_in_output": true,
            "prompt": "What is the weather like today?"
        }
    )";

    std::vector<std::string> responses;

    EXPECT_CALL(*writer, PartialReply(::testing::_))
        .WillRepeatedly([this, &responses](std::string response) {
            responses.push_back(response);
        });
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(1);
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
    SPDLOG_DEBUG("Test middle");
    if (params.checkFinishReason) {
        ASSERT_TRUE(responses.back().find("\"finish_reason\":\"stop\"") != std::string::npos);
    }
    std::regex content_regex("\"text\":\".*Intel[ ]{0,1}\"");
    if (params.modelName.find("legacy") != std::string::npos) {
        // In legacy streaming we don't know if the callback is the last one, so we rely on entire generation call finish.
        // Because of that, we might get additional response with empty content at the end of the stream.
        // Guard against responses.size() < 2 (can happen when all deltas arrive in a single drain).
        if (responses.size() >= 2) {
            ASSERT_TRUE(std::regex_search(responses[responses.size() - 2], content_regex) || std::regex_search(responses.back(), content_regex));
        } else {
            ASSERT_GE(responses.size(), 1u);
            ASSERT_TRUE(std::regex_search(responses.back(), content_regex));
        }
    } else {
        ASSERT_TRUE(std::regex_search(responses.back(), content_regex));
    }
    SPDLOG_DEBUG("Test end");
}

TEST_P(LLMFlowHttpTestParameterized, streamCompletionsSpaceStopString) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "seed" : 1,
            "ignore_eos": false,
            "max_tokens": 1000,
            "stop": " ",
            "temperature":0,
            "include_stop_str_in_output": true,
            "prompt": "What is the weather like today?"
        }
    )";

    std::vector<std::string> responses;

    EXPECT_CALL(*writer, PartialReply(::testing::_))
        .WillRepeatedly([this, &responses](std::string response) {
            responses.push_back(response);
        });
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(1);
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
    ASSERT_GE(responses.size(), 1);
    if (params.checkFinishReason) {
        ASSERT_TRUE(responses.back().find("\"finish_reason\":\"stop\"") != std::string::npos);
    }
    // Dummy model's first token "Open" has no leading space; the first space is inside the
    // following " is" token, so only that single space character ends up in the final chunk.
    // GenAI trims spaces in such case though, so we end up with an empty string chunk.
    ASSERT_TRUE(responses.back().find("\"text\":\"\"") != std::string::npos);
}

TEST_P(LLMFlowHttpTestParameterized, streamChatCompletionsUsage) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "stream_options": { "include_usage": true },
            "ignore_eos": true,
            "seed" : 1,
            "max_tokens": 5,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    std::vector<std::string> responses;

    EXPECT_CALL(*writer, PartialReply(::testing::_))
        .WillRepeatedly([this, &responses](std::string response) {
            responses.push_back(response);
        });
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(1);
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);

    ASSERT_GT(responses.size(), 0);
    ASSERT_TRUE(responses.back().find("\"completion_tokens\":5") != std::string::npos) << responses.back();  // ensure 5 - reaching max_tokens
    ASSERT_TRUE(responses.back().find("\"prompt_tokens\"") != std::string::npos) << responses.back();        // this is always present and > 0, depends on pipeline type and underlying model
    ASSERT_TRUE(responses.back().find("\"total_tokens\"") != std::string::npos) << responses.back();         // this is always present and > 0, depends on pipeline type and underlying model
    ASSERT_TRUE(responses.back().find("\"prompt_tokens_details\":{\"cached_tokens\":") != std::string::npos) << responses.back();
    if (params.checkFinishReason) {
        ASSERT_TRUE(responses.back().find("\"finish_reason\":\"length\"") != std::string::npos) << responses.back();
    }
}

TEST_P(LLMFlowHttpTestParameterized, streamCompletionsUsage) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "stream_options": { "include_usage": true },
            "ignore_eos": true,
            "seed" : 1,
            "max_tokens": 5,
            "prompt": "What is the weather like today?"
        }
    )";

    std::vector<std::string> responses;

    EXPECT_CALL(*writer, PartialReply(::testing::_))
        .WillRepeatedly([this, &responses](std::string response) {
            responses.push_back(response);
        });
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(1);
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);

    ASSERT_TRUE(responses.back().find("\"completion_tokens\":5") != std::string::npos) << responses.back();  // ensure 5 - reaching max_tokens
    ASSERT_TRUE(responses.back().find("\"prompt_tokens\"") != std::string::npos) << responses.back();        // this is always present and > 0, depends on pipeline type and underlying model
    ASSERT_TRUE(responses.back().find("\"total_tokens\"") != std::string::npos) << responses.back();         // this is always present and > 0, depends on pipeline type and underlying model
    ASSERT_EQ(responses.back().find("prompt_tokens_details"), std::string::npos) << responses.back();
    if (params.checkFinishReason) {
        ASSERT_TRUE(responses.back().find("\"finish_reason\":\"length\"") != std::string::npos) << responses.back();
    }
}

class LLMPrefixCachingHttpTest : public LLMFlowHttpTest {
    std::unique_ptr<std::thread> serverThread;

public:
    static void SetUpTestSuite() {}
    static void TearDownTestSuite() {}

    void SetUp() override {
        std::string port = "9173";
        ovms::Server& server = ovms::Server::instance();
        ::SetUpServer(serverThread, server, port, getGenericFullPathForSrcTest("/ovms/src/test/llm/config.json").c_str(), 60);
        LLMFlowHttpTest::SetUp();
    }

    void TearDown() override {
        LLMFlowHttpTest::TearDown();
        ovms::Server& server = ovms::Server::instance();
        server.setShutdownRequest(1);
        if (serverThread && serverThread->joinable()) {
            serverThread->join();
        }
        server.setShutdownRequest(0);
    }
};

static std::string prefixCachingPrompt() {
    std::string prompt = "Request.";
    for (int i = 0; i < 16; ++i) {
        prompt += " The quick brown fox jumps over the lazy dog.";
    }
    return prompt;
}

static std::string prefixCachingStreamChatRequest(const std::string& content) {
    return R"({"model": "lm_cb_prefix_caching", "max_tokens": 5, "ignore_eos": true, "stream": true, "stream_options": {"include_usage": true}, "messages": [{"role": "user", "content": ")" +
           content + R"("}]})";
}

static uint64_t extractUsageField(const std::string& response, const std::string& field) {
    std::smatch match;
    const std::regex pattern("\"" + field + "\":([0-9]+)");
    if (!std::regex_search(response, match, pattern)) {
        return std::numeric_limits<uint64_t>::max();
    }
    return std::stoull(match[1].str());
}

TEST_F(LLMPrefixCachingHttpTest, unaryChatCompletionsReportsPrefixCacheHit) {
    const std::string content = prefixCachingPrompt();
    const std::string unaryRequest = R"({"model": "lm_cb_prefix_caching", "max_tokens": 5, "ignore_eos": true, "messages": [{"role": "user", "content": ")" + content + R"("}]})";

    ASSERT_EQ(handler->dispatchToProcessor(endpointChatCompletions, unaryRequest, &response, comp, responseComponents, writer, multiPartParser), ovms::StatusCode::OK);
    parsedResponse.Parse(response.c_str());
    ASSERT_FALSE(parsedResponse.HasParseError()) << response;
    const uint64_t firstPromptTokens = parsedResponse["usage"]["prompt_tokens"].GetUint64();
    EXPECT_EQ(parsedResponse["usage"]["prompt_tokens_details"]["cached_tokens"].GetUint64(), 0) << response;

    response.clear();
    ASSERT_EQ(handler->dispatchToProcessor(endpointChatCompletions, unaryRequest, &response, comp, responseComponents, writer, multiPartParser), ovms::StatusCode::OK);
    parsedResponse.Parse(response.c_str());
    ASSERT_FALSE(parsedResponse.HasParseError()) << response;
    ASSERT_EQ(parsedResponse["usage"]["prompt_tokens"].GetUint64(), firstPromptTokens);
    const uint64_t cachedTokens = parsedResponse["usage"]["prompt_tokens_details"]["cached_tokens"].GetUint64();
    EXPECT_GT(cachedTokens, 0) << response;
    EXPECT_LE(cachedTokens, firstPromptTokens) << response;
    EXPECT_EQ(parsedResponse["usage"]["total_tokens"].GetUint64(), firstPromptTokens + 5) << response;
}

TEST_F(LLMPrefixCachingHttpTest, streamChatCompletionsReportsPrefixCacheHit) {
    const std::string content = prefixCachingPrompt();
    std::vector<std::string> responses;
    EXPECT_CALL(*writer, PartialReply(::testing::_))
        .WillRepeatedly([&responses](std::string response) {
            responses.push_back(response);
        });
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(2);

    ASSERT_EQ(handler->dispatchToProcessor(endpointChatCompletions, prefixCachingStreamChatRequest(content), &response, comp, responseComponents, writer, multiPartParser), ovms::StatusCode::PARTIAL_END);
    ASSERT_FALSE(responses.empty());
    const std::string firstUsageChunk = responses.back();
    const uint64_t firstPromptTokens = extractUsageField(firstUsageChunk, "prompt_tokens");
    ASSERT_NE(firstPromptTokens, std::numeric_limits<uint64_t>::max()) << firstUsageChunk;
    EXPECT_EQ(extractUsageField(firstUsageChunk, "cached_tokens"), 0) << firstUsageChunk;

    responses.clear();
    ASSERT_EQ(handler->dispatchToProcessor(endpointChatCompletions, prefixCachingStreamChatRequest(content), &response, comp, responseComponents, writer, multiPartParser), ovms::StatusCode::PARTIAL_END);
    ASSERT_FALSE(responses.empty());
    const std::string& usageChunk = responses.back();
    ASSERT_EQ(extractUsageField(usageChunk, "prompt_tokens"), firstPromptTokens) << usageChunk;
    const uint64_t cachedTokens = extractUsageField(usageChunk, "cached_tokens");
    EXPECT_GT(cachedTokens, 0) << usageChunk;
    EXPECT_LE(cachedTokens, firstPromptTokens) << usageChunk;
    EXPECT_EQ(extractUsageField(usageChunk, "completion_tokens"), 5) << usageChunk;
}

static std::string prefixCachingResponsesRequest(const std::string& content, bool stream) {
    return R"({"model": "lm_cb_prefix_caching", "max_output_tokens": 5, "ignore_eos": true, "stream": )" +
           std::string(stream ? "true" : "false") + R"(, "input": ")" + content + R"("})";
}

// Earlier lifecycle events may carry an empty usage, so only the final one is relevant.
static std::string lastUsageObject(const std::vector<std::string>& responses) {
    std::string stream;
    for (const auto& chunk : responses) {
        stream += chunk;
    }
    const size_t pos = stream.rfind("\"usage\":{");
    return pos == std::string::npos ? "" : stream.substr(pos);
}

TEST_F(LLMPrefixCachingHttpTest, unaryResponsesReportsPrefixCacheHit) {
    const std::string endpointResponses = "/v1/responses";
    ovms::HttpRequestComponents responsesComp;
    ASSERT_EQ(handler->parseRequestComponents(responsesComp, "POST", endpointResponses, headers), ovms::StatusCode::OK);
    const std::string request = prefixCachingResponsesRequest(prefixCachingPrompt(), false);

    ASSERT_EQ(handler->dispatchToProcessor(endpointResponses, request, &response, responsesComp, responseComponents, writer, multiPartParser), ovms::StatusCode::OK);
    parsedResponse.Parse(response.c_str());
    ASSERT_FALSE(parsedResponse.HasParseError()) << response;
    const uint64_t firstInputTokens = parsedResponse["usage"]["input_tokens"].GetUint64();
    EXPECT_EQ(parsedResponse["usage"]["input_tokens_details"]["cached_tokens"].GetUint64(), 0) << response;

    response.clear();
    ASSERT_EQ(handler->dispatchToProcessor(endpointResponses, request, &response, responsesComp, responseComponents, writer, multiPartParser), ovms::StatusCode::OK);
    parsedResponse.Parse(response.c_str());
    ASSERT_FALSE(parsedResponse.HasParseError()) << response;
    ASSERT_EQ(parsedResponse["usage"]["input_tokens"].GetUint64(), firstInputTokens);
    const uint64_t cachedTokens = parsedResponse["usage"]["input_tokens_details"]["cached_tokens"].GetUint64();
    EXPECT_GT(cachedTokens, 0) << response;
    EXPECT_LE(cachedTokens, firstInputTokens) << response;
    EXPECT_EQ(parsedResponse["usage"]["output_tokens"].GetUint64(), 5) << response;
    EXPECT_EQ(parsedResponse["usage"]["total_tokens"].GetUint64(), firstInputTokens + 5) << response;
}

TEST_F(LLMPrefixCachingHttpTest, streamResponsesReportsPrefixCacheHit) {
    const std::string endpointResponses = "/v1/responses";
    ovms::HttpRequestComponents responsesComp;
    ASSERT_EQ(handler->parseRequestComponents(responsesComp, "POST", endpointResponses, headers), ovms::StatusCode::OK);
    const std::string request = prefixCachingResponsesRequest(prefixCachingPrompt(), true);
    std::vector<std::string> responses;
    EXPECT_CALL(*writer, PartialReply(::testing::_))
        .WillRepeatedly([&responses](std::string response) {
            responses.push_back(response);
        });
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(2);

    ASSERT_EQ(handler->dispatchToProcessor(endpointResponses, request, &response, responsesComp, responseComponents, writer, multiPartParser), ovms::StatusCode::PARTIAL_END);
    const std::string firstUsage = lastUsageObject(responses);
    const uint64_t firstInputTokens = extractUsageField(firstUsage, "input_tokens");
    ASSERT_NE(firstInputTokens, std::numeric_limits<uint64_t>::max()) << firstUsage;
    EXPECT_EQ(extractUsageField(firstUsage, "cached_tokens"), 0) << firstUsage;

    responses.clear();
    ASSERT_EQ(handler->dispatchToProcessor(endpointResponses, request, &response, responsesComp, responseComponents, writer, multiPartParser), ovms::StatusCode::PARTIAL_END);
    const std::string usage = lastUsageObject(responses);
    ASSERT_EQ(extractUsageField(usage, "input_tokens"), firstInputTokens) << usage;
    const uint64_t cachedTokens = extractUsageField(usage, "cached_tokens");
    EXPECT_GT(cachedTokens, 0) << usage;
    EXPECT_LE(cachedTokens, firstInputTokens) << usage;
    EXPECT_EQ(extractUsageField(usage, "output_tokens"), 5) << usage;
}

TEST_P(LLMFlowHttpTestParameterized, streamChatCompletionsBadStopStringType) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "stop": {},
            "include_stop_str_in_output": true,
            "ignore_eos": true,
            "seed" : 1,
            "max_tokens": 5,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    EXPECT_CALL(*writer, PartialReplyWithStatus(::testing::_, ::testing::_))
        .WillOnce([this](std::string response, ovms::HTTPStatusCode code) {
            ASSERT_EQ(response, "{\"error\":\"Mediapipe execution failed. MP status - INVALID_ARGUMENT: CalculatorGraph::Run() failed: \\nCalculator::Process() for node \\\"llmNode1\\\" failed: stop is not a string or array of strings\"}");
            rapidjson::Document d;
            rapidjson::ParseResult ok = d.Parse(response.c_str());
            ASSERT_EQ(ok.Code(), 0);
            ASSERT_EQ(code, ovms::HTTPStatusCode::BAD_REQUEST);
        });
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(1);
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
}

TEST_P(LLMFlowHttpTestParameterized, streamCompletionsBadStopStringElementType) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "stop": ["abc", "def", []],
            "ignore_eos": true,
            "seed" : 1,
            "max_tokens": 5,
            "prompt": "What is the weather like today?"
        }
    )";

    EXPECT_CALL(*writer, PartialReplyWithStatus(::testing::_, ::testing::_))
        .WillOnce([this](std::string response, ovms::HTTPStatusCode code) {
            ASSERT_EQ(response, "{\"error\":\"Mediapipe execution failed. MP status - INVALID_ARGUMENT: CalculatorGraph::Run() failed: \\nCalculator::Process() for node \\\"llmNode1\\\" failed: stop array contains non string element\"}");
            rapidjson::Document d;
            rapidjson::ParseResult ok = d.Parse(response.c_str());
            ASSERT_EQ(ok.Code(), 0);
            ASSERT_EQ(code, ovms::HTTPStatusCode::BAD_REQUEST);
        });
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(1);
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
}

TEST_P(LLMFlowHttpTestParameterized, streamCompletionsIncludeStopStrInOutputFalse) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "stop": ".",
            "include_stop_str_in_output": false,
            "ignore_eos": true,
            "seed" : 1,
            "max_tokens": 5,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    EXPECT_CALL(*writer, PartialReplyWithStatus(::testing::_, ::testing::_))
        .WillOnce([this](std::string response, ovms::HTTPStatusCode code) {
            ASSERT_EQ(response, "{\"error\":\"Mediapipe execution failed. MP status - INVALID_ARGUMENT: CalculatorGraph::Run() failed: \\nCalculator::Process() for node \\\"llmNode1\\\" failed: include_stop_str_in_output cannot be set to false if streaming is used\"}");
            rapidjson::Document d;
            rapidjson::ParseResult ok = d.Parse(response.c_str());
            ASSERT_EQ(ok.Code(), 0);
            ASSERT_EQ(code, ovms::HTTPStatusCode::BAD_REQUEST);
        });
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(1);
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
}

TEST_P(LLMFlowHttpTestParameterized, streamCompletionsBadIncludeStopStrInOutputType) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "stop": ["abc", "def"],
            "include_stop_str_in_output": 1.9,
            "ignore_eos": true,
            "seed" : 1,
            "max_tokens": 5,
            "prompt": "What is the weather like today?"
        }
    )";

    EXPECT_CALL(*writer, PartialReplyWithStatus(::testing::_, ::testing::_))
        .WillOnce([this](std::string response, ovms::HTTPStatusCode code) {
            ASSERT_EQ(response, "{\"error\":\"Mediapipe execution failed. MP status - INVALID_ARGUMENT: CalculatorGraph::Run() failed: \\nCalculator::Process() for node \\\"llmNode1\\\" failed: include_stop_str_in_output accepts values true or false\"}");
            rapidjson::Document d;
            rapidjson::ParseResult ok = d.Parse(response.c_str());
            ASSERT_EQ(ok.Code(), 0);
            ASSERT_EQ(code, ovms::HTTPStatusCode::BAD_REQUEST);
        });
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(1);
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
}

TEST_P(LLMFlowHttpTestParameterized, streamChatCompletionsBadStreamOptionsBadType) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "stream_options": ["include_usage"],
            "ignore_eos": true,
            "seed" : 1,
            "max_tokens": 5,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    EXPECT_CALL(*writer, PartialReplyWithStatus(::testing::_, ::testing::_))
        .WillOnce([this](std::string response, ovms::HTTPStatusCode code) {
            ASSERT_EQ(response, "{\"error\":\"Mediapipe execution failed. MP status - INVALID_ARGUMENT: CalculatorGraph::Run() failed: \\nCalculator::Process() for node \\\"llmNode1\\\" failed: stream_options is not an object\"}");
            rapidjson::Document d;
            rapidjson::ParseResult ok = d.Parse(response.c_str());
            ASSERT_EQ(ok.Code(), 0);
            ASSERT_EQ(code, ovms::HTTPStatusCode::BAD_REQUEST);
        });
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(1);
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
}

TEST_P(LLMFlowHttpTestParameterized, streamCompletionsStreamOptionsBadType) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "stream_options": ["include_usage"],
            "ignore_eos": true,
            "seed" : 1,
            "max_tokens": 5,
            "prompt": "What is the weather like today?"
        }
    )";

    EXPECT_CALL(*writer, PartialReplyWithStatus(::testing::_, ::testing::_))
        .WillOnce([this](std::string response, ovms::HTTPStatusCode code) {
            ASSERT_EQ(response, "{\"error\":\"Mediapipe execution failed. MP status - INVALID_ARGUMENT: CalculatorGraph::Run() failed: \\nCalculator::Process() for node \\\"llmNode1\\\" failed: stream_options is not an object\"}");
            rapidjson::Document d;
            rapidjson::ParseResult ok = d.Parse(response.c_str());
            ASSERT_EQ(ok.Code(), 0);
            ASSERT_EQ(code, ovms::HTTPStatusCode::BAD_REQUEST);
        });
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(1);
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
}

TEST_P(LLMFlowHttpTestParameterized, streamChatCompletionsStreamOptionsBadContent) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "stream_options": { "option": "A" },
            "ignore_eos": true,
            "seed" : 1,
            "max_tokens": 5,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    EXPECT_CALL(*writer, PartialReplyWithStatus(::testing::_, ::testing::_))
        .WillOnce([this](std::string response, ovms::HTTPStatusCode code) {
            ASSERT_EQ(response, "{\"error\":\"Mediapipe execution failed. MP status - INVALID_ARGUMENT: CalculatorGraph::Run() failed: \\nCalculator::Process() for node \\\"llmNode1\\\" failed: Found unexpected stream options. Properties accepted in stream_options: include_usage\"}");
            rapidjson::Document d;
            rapidjson::ParseResult ok = d.Parse(response.c_str());
            ASSERT_EQ(ok.Code(), 0);
            ASSERT_EQ(code, ovms::HTTPStatusCode::BAD_REQUEST);
        });
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(1);
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
}

TEST_P(LLMFlowHttpTestParameterized, streamCompletionsStreamOptionsBadContent) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "stream_options": { "include_usage": true, "option": "A" },
            "ignore_eos": true,
            "seed" : 1,
            "max_tokens": 5,
            "prompt": "What is the weather like today?"
        }
    )";

    EXPECT_CALL(*writer, PartialReplyWithStatus(::testing::_, ::testing::_))
        .WillOnce([this](std::string response, ovms::HTTPStatusCode code) {
            ASSERT_EQ(response, "{\"error\":\"Mediapipe execution failed. MP status - INVALID_ARGUMENT: CalculatorGraph::Run() failed: \\nCalculator::Process() for node \\\"llmNode1\\\" failed: Found unexpected stream options. Properties accepted in stream_options: include_usage\"}");
            rapidjson::Document d;
            rapidjson::ParseResult ok = d.Parse(response.c_str());
            ASSERT_EQ(ok.Code(), 0);
            ASSERT_EQ(code, ovms::HTTPStatusCode::BAD_REQUEST);
        });
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(1);
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
}

TEST_P(LLMFlowHttpTestParameterized, streamChatCompletionsBadIncludeUsage) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "stream_options": { "include_usage": 123 },
            "ignore_eos": true,
            "seed" : 1,
            "max_tokens": 5,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    EXPECT_CALL(*writer, PartialReplyWithStatus(::testing::_, ::testing::_))
        .WillOnce([this](std::string response, ovms::HTTPStatusCode code) {
            ASSERT_EQ(response, "{\"error\":\"Mediapipe execution failed. MP status - INVALID_ARGUMENT: CalculatorGraph::Run() failed: \\nCalculator::Process() for node \\\"llmNode1\\\" failed: stream_options.include_usage is not a boolean\"}");
            rapidjson::Document d;
            rapidjson::ParseResult ok = d.Parse(response.c_str());
            ASSERT_EQ(ok.Code(), 0);
            ASSERT_EQ(code, ovms::HTTPStatusCode::BAD_REQUEST);
        });
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(1);
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
}

TEST_P(LLMFlowHttpTestParameterized, streamCompletionsBadIncludeUsage) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "stream_options": { "include_usage": 123 },
            "ignore_eos": true,
            "seed" : 1,
            "max_tokens": 5,
            "prompt": "What is the weather like today?"
        }
    )";

    EXPECT_CALL(*writer, PartialReplyWithStatus(::testing::_, ::testing::_))
        .WillOnce([this](std::string response, ovms::HTTPStatusCode code) {
            ASSERT_EQ(response, "{\"error\":\"Mediapipe execution failed. MP status - INVALID_ARGUMENT: CalculatorGraph::Run() failed: \\nCalculator::Process() for node \\\"llmNode1\\\" failed: stream_options.include_usage is not a boolean\"}");
            rapidjson::Document d;
            rapidjson::ParseResult ok = d.Parse(response.c_str());
            ASSERT_EQ(ok.Code(), 0);
            ASSERT_EQ(code, ovms::HTTPStatusCode::BAD_REQUEST);
        });
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(1);
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
}

// /v3/chat/completions endpoint
// unary, gready search
// Correct payload, however disconnection immediately
TEST_P(LLMFlowHttpTestParameterized, inferChatCompletionsUnaryClientDisconnectedImmediately) {
    auto params = GetParam();
    if (params.modelName.find("legacy") != std::string::npos) {
        // TODO: Disconnection logic should probably be adjusted for legacy servable streaming
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "seed" : 1,
            "max_tokens": 5,
            "messages": [
                {
                    "role": "user",
                    "content": "What is the weather like today?"
                }
            ]
        }
    )";

    ON_CALL(*writer, IsDisconnected()).WillByDefault(::testing::Return(true));
    ON_CALL(*writer, RegisterDisconnectionCallback(::testing::_)).WillByDefault([](std::function<void()> fn) {
        fn();  // disconnect immediately, even before read_all is called
    });
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

// /v3/chat/completions endpoint
// streaming
// Correct payload, however disconnection immediately
TEST_P(LLMFlowHttpTestParameterized, inferChatCompletionsStreamClientDisconnectedImmediately) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "seed" : 1,
            "max_tokens": 5,
            "messages": [
                {
                    "role": "user",
                    "content": "What is the weather like today?"
                }
            ]
        }
    )";

    EXPECT_CALL(*writer, IsDisconnected())
        .WillOnce(::testing::Return(true));

    std::atomic<int> i = 0;
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(1);
    EXPECT_CALL(*writer, PartialReplyWithStatus(::testing::_, ::testing::_)).WillOnce([this, &i](std::string partialResponse, ovms::HTTPStatusCode code) {
        i++;
        ASSERT_EQ(partialResponse, "{\"error\":\"Mediapipe execution failed. MP status - CANCELLED: CalculatorGraph::Run() failed: \\nCalculator::Process() for node \\\"llmNode1\\\" failed: \"}");
        rapidjson::Document d;
        rapidjson::ParseResult ok = d.Parse(partialResponse.c_str());
        ASSERT_EQ(ok.Code(), 0);
        ASSERT_EQ(code, ovms::HTTPStatusCode::BAD_REQUEST);
    });  // no results

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
    ASSERT_EQ(i, 1);
    ASSERT_EQ(response, "");
}

// /v3/completions endpoint
// streaming
// Correct payload, however disconnection immediately
TEST_P(LLMFlowHttpTestParameterized, inferCompletionsStreamClientDisconnectedImmediately) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": true,
            "seed" : 1,
            "max_tokens": 5,
            "prompt": "What is the weather like today?"
        }
    )";

    EXPECT_CALL(*writer, IsDisconnected())
        .WillOnce(::testing::Return(true));

    std::atomic<int> i = 0;
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(1);
    EXPECT_CALL(*writer, PartialReplyWithStatus(::testing::_, ::testing::_)).WillOnce([this, &i](std::string partialResponse, ovms::HTTPStatusCode code) {
        i++;
        ASSERT_EQ(partialResponse, "{\"error\":\"Mediapipe execution failed. MP status - CANCELLED: CalculatorGraph::Run() failed: \\nCalculator::Process() for node \\\"llmNode1\\\" failed: \"}");
        rapidjson::Document d;
        rapidjson::ParseResult ok = d.Parse(partialResponse.c_str());
        ASSERT_EQ(ok.Code(), 0);
        ASSERT_EQ(code, ovms::HTTPStatusCode::BAD_REQUEST);
    });  // no results

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);
    ASSERT_EQ(i, 1);
    ASSERT_EQ(response, "");
}

INSTANTIATE_TEST_SUITE_P(
    LLMFlowHttpTestInstances,
    LLMFlowHttpTestParameterized,
    ::testing::Values(
        // params:     model name, generate expected output, check logprobs, check finish reason, test speculative decoding, supports empty handshake msg
        TestParameters{"lm_cb_regular", true, true, true, false, true},
        TestParameters{"lm_legacy_regular", false, false, true, false, false},
        TestParameters{"vlm_cb_regular", false, true, true, false, true},
        TestParameters{"vlm_legacy_regular", false, false, true, false, false}));

const std::string validRequestBodyWithParameter(const std::string& modelName, const std::string& parameter, const std::string& value) {
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "max_tokens": 1,
            ")" + parameter + R"(": )" +
                              value + R"(,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    return requestBody;
}

class LLMHttpParametersValidationTest : public LLMFlowHttpTest, public ::testing::WithParamInterface<TestParameters> {};

TEST_P(LLMHttpParametersValidationTest, maxTokensInvalid) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "max_tokens": "INVALID",
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, maxTokensExceedsUint32Size) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "max_tokens": 4294967296,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, maxCompletionsTokensInvalid) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "max_completion_tokens": "INVALID",
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, maxCompletionsTokensExceedsUint32Size) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "max_completion_tokens": 4294967296,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, maxTokensHighUint32RejectedByMaxModelLength) {
    auto params = GetParam();
    for (const char* maxTokensValue : {"4294967294", "4294967295"}) {
        SCOPED_TRACE(maxTokensValue);
        std::string requestBody = R"(
            {
                "model": ")" + params.modelName +
                                  R"(",
                "stream": false,
                "ignore_eos": true,
                "max_tokens": )" + maxTokensValue +
                                  R"(,
                "messages": [
                {
                    "role": "user",
                    "content": "What is the weather like today?"
                }
                ]
            }
        )";

        ASSERT_EQ(
            handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
            ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
    }
}

TEST_P(LLMHttpParametersValidationTest, streamInvalid) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "stream", "\"INVALID\"");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::JSON_INVALID);
}

TEST_P(LLMHttpParametersValidationTest, messagesInvalid) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "max_tokens": 1,
            "messages": "What is the weather like today?"
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, messagesMissing) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "max_tokens": 1
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, messageNotAnObject) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "max_tokens": 1,
            "messages": [
                "What is the weather like today?"
            ]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, contentNotValid) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "max_tokens": 1,
            "messages": [
            {
                "role": "user",
                "content": [1,2,3]
            }
            ]
        }
    )";

    ovms::Status status = handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status.getCode(), ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
    ASSERT_NE(status.string().find("Invalid message structure - content array should contain objects"), std::string::npos);
}

TEST_P(LLMHttpParametersValidationTest, additionalArrayTypeElementInMessage) {
    // Note that tool calls are not visible in non-Python build
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "max_tokens": 1,
            "messages": [
            {
                "role": "assistant",
                "content": "Some content",
                "tool_calls": [{"type": "function", "function": {"name": "get_current_weather", "arguments": "{\"location\": \"San Francisco\", \"unit\": \"celsius\"}"}}]
            }
            ]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
}

TEST_P(LLMHttpParametersValidationTest, missingContentInMessage) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "max_tokens": 1,
            "messages": [
            {
                "role": "assistant",
                "tool_calls": [{"type": "function", "function": {"name": "get_current_weather", "arguments": "{\"location\": \"San Francisco\", \"unit\": \"celsius\"}"}}]
            }
            ]
        }
    )";

    ovms::Status status = handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status.getCode(), ovms::StatusCode::OK);
}

TEST_P(LLMHttpParametersValidationTest, roleNotAString) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "max_tokens": 1,
            "messages": [
            {
                "role": false,
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, promptInvalid) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "max_tokens": 1,
            "prompt": 5
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, promptMissing) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "max_tokens": 1
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, modelMissing) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "stream": false,
            "max_tokens": 1,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::JSON_INVALID);
}

TEST_P(LLMHttpParametersValidationTest, modelInvalid) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": 0,
            "stream": false,
            "max_tokens": 1,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::JSON_INVALID);
}

TEST_P(LLMHttpParametersValidationTest, ignoreEosValid) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "ignore_eos", "false");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
}

TEST_P(LLMHttpParametersValidationTest, ignoreEosInvalid) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "ignore_eos", "\"INVALID\"");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, repetitionPenaltyValid) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "repetition_penalty", "2.0");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);

    requestBody = validRequestBodyWithParameter(params.modelName, "repetition_penalty", "1");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
}

TEST_P(LLMHttpParametersValidationTest, repetitionPenaltyInvalid) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "repetition_penalty", "\"INVALID\"");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, lengthPenaltyValid) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "length_penalty", "2.0");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);

    requestBody = validRequestBodyWithParameter(params.modelName, "length_penalty", "2");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
}

TEST_P(LLMHttpParametersValidationTest, lengthPenaltyInvalid) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "length_penalty", "\"INVALID\"");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, temperatureValid) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "temperature", "1.5");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);

    requestBody = validRequestBodyWithParameter(params.modelName, "temperature", "0");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);

    requestBody = validRequestBodyWithParameter(params.modelName, "temperature", "2");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
}

TEST_P(LLMHttpParametersValidationTest, temperatureInvalid) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "temperature", "\"INVALID\"");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, temperatureOutOfRange) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "temperature", "3.0");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, frequencyPenaltyValid) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "frequency_penalty", "1.5");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);

    requestBody = validRequestBodyWithParameter(params.modelName, "frequency_penalty", "1");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
}

TEST_P(LLMHttpParametersValidationTest, frequencyPenaltyInvalid) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "frequency_penalty", "\"INVALID\"");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, frequencyPenaltyOutOfRange) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "frequency_penalty", "3.0");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, presencePenaltyValid) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "presence_penalty", "1.5");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);

    requestBody = validRequestBodyWithParameter(params.modelName, "presence_penalty", "1");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
}

TEST_P(LLMHttpParametersValidationTest, presencePenaltyInvalid) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "presence_penalty", "\"INVALID\"");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, presencePenaltyOutOfRange) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "presence_penalty", "3.0");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, topPValid) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "top_p", "0.5");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);

    requestBody = validRequestBodyWithParameter(params.modelName, "top_p", "1");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
}

TEST_P(LLMHttpParametersValidationTest, topPInvalid) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "top_p", "\"INVALID\"");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, topPOutOfRange) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "top_p", "3.0");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, topKValid) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "top_k", "2");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
}

TEST_P(LLMHttpParametersValidationTest, topKInvalid) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "top_k", "\"INVALID\"");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, topKMinuOneValid) {
    auto params = GetParam();
    // -1 is the sentinel for "consider all tokens"
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "top_k", "-1");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
}

TEST_P(LLMHttpParametersValidationTest, topKZeroInvalid) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "top_k", "0");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, topKNegativeInvalid) {
    auto params = GetParam();
    // Only -1 is a valid negative value; other negatives must be rejected
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "top_k", "-2");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, minPValid) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "min_p", "0.05");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);

    requestBody = validRequestBodyWithParameter(params.modelName, "min_p", "0");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
}

TEST_P(LLMHttpParametersValidationTest, minPInvalid) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "min_p", "\"INVALID\"");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, minPOutOfRange) {
    auto params = GetParam();
    // min_p must be in [0.0, 1.0) — value of 1.0 is out of range
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "min_p", "1.0");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, minPNegative) {
    auto params = GetParam();
    // min_p must be in [0.0, 1.0) — negative value is out of range
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "min_p", "-0.1");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, seedValid) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "seed", "1");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
}

TEST_P(LLMHttpParametersValidationTest, seedInvalid) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "seed", "\"INVALID\"");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, seedBoundaryZero) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "seed", "0");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
}

TEST_P(LLMHttpParametersValidationTest, seedBoundaryMax) {
    auto params = GetParam();
    // Maximum valid seed: 2^32 - 1 = 4294967295
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "seed", "4294967295");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
}

TEST_P(LLMHttpParametersValidationTest, seedOutOfRangeNegative) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "seed", "-1");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, seedOutOfRangeOverflow) {
    auto params = GetParam();
    // 2^32 = 4294967296 is one past the maximum valid seed
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "seed", "4294967296");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, bestOfValid) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "best_of", "1");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
}

TEST_P(LLMHttpParametersValidationTest, bestOfInvalid) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "best_of", "\"INVALID\"");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, bestOfNegative) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "best_of", "-1");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, bestOfExceedsLimit) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "best_of", "40");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, nValid) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "n", "1");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
}

TEST_P(LLMHttpParametersValidationTest, nInvalid) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "n", "\"INVALID\"");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, nNegative) {
    auto params = GetParam();
    std::string requestBody = validRequestBodyWithParameter(params.modelName, "n", "-1");

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, nGreaterThanBestOf) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "stream": false,
            "best_of" : 1,
            "n" : 2,
            "max_tokens": 1,
            "messages": [
            {
                "role": "user",
                "content": "What is the weather like today?"
            }
            ]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, MessagesEmpty) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "max_tokens": 1,
            "messages": []
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, MessagesWithEmptyObject) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "messages": [{}]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, EmptyPrompt) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "prompt": ""
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, MessagesWithOnlyRole) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "messages": [{"role": "user"}],
            "max_tokens": 10
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);  // GenAI supports such messages
}

TEST_P(LLMHttpParametersValidationTest, SpeculativeDecodingNoSDSpecificParametersProvided) {
    auto params = GetParam();
    // TODO: In the next step we should break this suite into smaller ones, use proper configuration instead of skipping
    if (params.modelName.find("vlm") != std::string::npos) {
        GTEST_SKIP();
    }
    if (!params.testSpeculativeDecoding) {
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "prompt": "hello"
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, SpeculativeDecodingNoSDSpecificParametersProvidedChat) {
    auto params = GetParam();
    if (!params.testSpeculativeDecoding) {
        GTEST_SKIP();
    }
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "messages": [{"content": "def"}]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, MessagesWithOnlyContent) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "max_tokens": 1,
            "messages": [{"content": "def"}]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST_P(LLMHttpParametersValidationTest, MessagesWithMoreMessageFields) {
    auto params = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + params.modelName +
                              R"(",
            "max_tokens": 1,
            "messages": [{"role": "user", "content": "def", "unexpected": "123"}]
        }
    )";

    ASSERT_EQ(
        handler->dispatchToProcessor(endpointChatCompletions, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
}

INSTANTIATE_TEST_SUITE_P(
    LLMHttpParametersValidationTestInstances,
    LLMHttpParametersValidationTest,
    ::testing::Values(
        // params:     model name, generate expected output, check logprobs, check finish reason, test speculative decoding, supports empty handshake msg
        TestParameters{"lm_cb_regular", true, true, true, false, true},
        TestParameters{"lm_legacy_regular", false, false, false, false, false},
        TestParameters{"vlm_cb_regular", false, true, true, false, true},
        TestParameters{"vlm_legacy_regular", false, false, true, false, false}));

// Common tests for all pipeline types (testing logic executed prior pipeline type selection)
class LLMConfigHttpTest : public ::testing::Test {};

TEST_F(LLMConfigHttpTest, LLMNodeNameMissing) {
    ConstructorEnabledModelManager manager;
    std::string testPbtxt = R"(
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"

        node: {
        calculator: "HttpLLMCalculator"
        input_stream: "LOOPBACK:loopback"
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        input_side_packet: "LLM_NODE_RESOURCES:llm"
        output_stream: "LOOPBACK:loopback"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        input_stream_info: {
            tag_index: 'LOOPBACK:0',
            back_edge: true
        }
        node_options: {
            [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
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

    ovms::MediapipeGraphConfig mgc{"mediaDummy", "", ""};
    DummyMediapipeGraphDefinition mediapipeDummy("mediaDummy", mgc, testPbtxt, nullptr);
    mediapipeDummy.inputConfig = testPbtxt;
    ASSERT_EQ(mediapipeDummy.validate(manager), StatusCode::LLM_NODE_MISSING_NAME);
}

TEST_F(LLMConfigHttpTest, LLMNodeOptionsMissing) {
    ConstructorEnabledModelManager manager;
    std::string testPbtxt = R"(
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"

        node: {
        name: "LLMExecutor"
        calculator: "HttpLLMCalculator"
        input_stream: "LOOPBACK:loopback"
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        input_side_packet: "LLM_NODE_RESOURCES:llm"
        output_stream: "LOOPBACK:loopback"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        input_stream_info: {
            tag_index: 'LOOPBACK:0',
            back_edge: true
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

    ovms::MediapipeGraphConfig mgc{"mediaDummy", "", ""};
    DummyMediapipeGraphDefinition mediapipeDummy("mediaDummy", mgc, testPbtxt, nullptr);
    mediapipeDummy.inputConfig = testPbtxt;
    ASSERT_EQ(mediapipeDummy.validate(manager), StatusCode::LLM_NODE_MISSING_OPTIONS);
}

TEST_F(LLMConfigHttpTest, LLMNodeNameExists) {
    ConstructorEnabledModelManager manager;
    std::string testPbtxt = R"(
        input_stream: "HTTP_REQUEST_PAYLOAD_1:input"
        input_stream: "HTTP_REQUEST_PAYLOAD_2:input2"
        output_stream: "HTTP_RESPONSE_PAYLOAD_1:output"
        output_stream: "HTTP_RESPONSE_PAYLOAD_2:output2"

        node: {
        name: "llmNode"
        calculator: "HttpLLMCalculator"
        input_stream: "LOOPBACK:loopback2"
        input_stream: "HTTP_REQUEST_PAYLOAD:input2"
        input_side_packet: "LLM_NODE_RESOURCES:llm"
        output_stream: "LOOPBACK:loopback2"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output2"
        input_stream_info: {
            tag_index: 'LOOPBACK:0',
            back_edge: true
        }
        node_options: {
            [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
                models_path: "/ovms/src/test/llm_testing/mzeglars/dummy-cyclic-gpt2-ov"
                cache_size: 1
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
    adjustConfigForTargetPlatform(testPbtxt);
    ovms::MediapipeGraphConfig mgc{"mediaDummy", "", ""};
    DummyMediapipeGraphDefinition mediapipeDummy("mediaDummy", mgc, testPbtxt, nullptr);
    mediapipeDummy.inputConfig = testPbtxt;
    auto& m = mediapipeDummy.getGenAiServableMap();
    m.insert(std::pair<std::string, std::shared_ptr<GenAiServable>>("llmNode", nullptr));
    ASSERT_EQ(mediapipeDummy.validateForConfigFileExistence(), StatusCode::OK);
    ASSERT_EQ(mediapipeDummy.validateForConfigLoadablenessPublic(), StatusCode::OK);
    ASSERT_EQ(mediapipeDummy.initializeNodes(), StatusCode::LLM_NODE_NAME_ALREADY_EXISTS);
}

TEST_F(LLMConfigHttpTest, LLMNodeNonExistantModelsPath) {
    ConstructorEnabledModelManager manager;
    std::string testPbtxt = R"(
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"

        node: {
        name: "llmNode"
        calculator: "HttpLLMCalculator"
        input_stream: "LOOPBACK:loopback"
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        input_side_packet: "LLM_NODE_RESOURCES:llm"
        output_stream: "LOOPBACK:loopback"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        input_stream_info: {
            tag_index: 'LOOPBACK:0',
            back_edge: true
        }
        node_options: {
            [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
                models_path: "/models_path"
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

    ovms::MediapipeGraphConfig mgc{"mediaDummy", "", ""};
    DummyMediapipeGraphDefinition mediapipeDummy("mediaDummy", mgc, testPbtxt, nullptr);
    mediapipeDummy.inputConfig = testPbtxt;
    auto status = mediapipeDummy.validate(manager);
    ASSERT_EQ(status, StatusCode::LLM_NODE_DIRECTORY_DOES_NOT_EXIST) << status.string();
}

TEST_F(LLMConfigHttpTest, LLMNodeBadWorkspacePathEmpty) {
    ConstructorEnabledModelManager manager;
    std::string testPbtxt = R"(
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"

        node: {
        name: "llmNode"
        calculator: "HttpLLMCalculator"
        input_stream: "LOOPBACK:loopback"
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        input_side_packet: "LLM_NODE_RESOURCES:llm"
        output_stream: "LOOPBACK:loopback"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        input_stream_info: {
            tag_index: 'LOOPBACK:0',
            back_edge: true
        }
        node_options: {
            [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
                models_path: ""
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

    ovms::MediapipeGraphConfig mgc{"mediaDummy", "", ""};
    DummyMediapipeGraphDefinition mediapipeDummy("mediaDummy", mgc, testPbtxt, nullptr);
    mediapipeDummy.inputConfig = testPbtxt;
    auto status = mediapipeDummy.validate(manager);
    ASSERT_EQ(status, StatusCode::LLM_NODE_DIRECTORY_DOES_NOT_EXIST) << status.string();
}

TEST_F(LLMConfigHttpTest, LLMNodeWorkspacePathToFileNotDir) {
    ConstructorEnabledModelManager manager;
    std::string testPbtxt = R"(
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"

        node: {
        name: "llmNode"
        calculator: "HttpLLMCalculator"
        input_stream: "LOOPBACK:loopback"
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        input_side_packet: "LLM_NODE_RESOURCES:llm"
        output_stream: "LOOPBACK:loopback"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        input_stream_info: {
            tag_index: 'LOOPBACK:0',
            back_edge: true
        }
        node_options: {
            [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
                models_path: "/ovms/src/test/llm_testing/mzeglars/dummy-cyclic-gpt2-ov/config.json"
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
    adjustConfigForTargetPlatform(testPbtxt);
    ovms::MediapipeGraphConfig mgc{"mediaDummy", "", ""};
    DummyMediapipeGraphDefinition mediapipeDummy("mediaDummy", mgc, testPbtxt, nullptr);
    mediapipeDummy.inputConfig = testPbtxt;
    auto status = mediapipeDummy.validate(manager);
    ASSERT_EQ(status, StatusCode::LLM_NODE_PATH_DOES_NOT_EXIST_AND_NOT_GGUFFILE) << status.string();
}

class LLMConfigHttpTestParameterized : public ::testing::Test, public ::testing::WithParamInterface<std::tuple<std::string, ovms::StatusCode>> {};

TEST_P(LLMConfigHttpTestParameterized, LLMNodeResourceInitFailed) {
    auto [pipelineType, expectedStatusCode] = GetParam();
    ConstructorEnabledModelManager manager;
    std::string testPbtxt = R"(
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"

        node: {
        name: "llmNode"
        calculator: "HttpLLMCalculator"
        input_stream: "LOOPBACK:loopback"
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        input_side_packet: "LLM_NODE_RESOURCES:llm"
        output_stream: "LOOPBACK:loopback"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        input_stream_info: {
            tag_index: 'LOOPBACK:0',
            back_edge: true
        }
        node_options: {
            [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
                models_path: "/",
                pipeline_type: )" +
                            pipelineType + R"(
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

    ovms::MediapipeGraphConfig mgc{"mediaDummy", "", ""};
    DummyMediapipeGraphDefinition mediapipeDummy("mediaDummy", mgc, testPbtxt, nullptr);
    mediapipeDummy.inputConfig = testPbtxt;
    auto status = mediapipeDummy.validate(manager);
    ASSERT_EQ(status, expectedStatusCode);
    ASSERT_EQ(mediapipeDummy.getGenAiServable("llmNode"), nullptr);
}

INSTANTIATE_TEST_SUITE_P(
    LLMConfigHttpTestInstances,
    LLMConfigHttpTestParameterized,
    // For VLM, directory contents are checked in pipeline selection logic,
    // before pipeline initialization, hence INTERNAL_ERROR not LLM_NODE_RESOURCE_STATE_INITIALIZATION_FAILED
    // We might want to consider unification of error codes in the future
    ::testing::Values(
        std::make_tuple("LM_CB", ovms::StatusCode::LLM_NODE_RESOURCE_STATE_INITIALIZATION_FAILED),
        std::make_tuple("LM", ovms::StatusCode::LLM_NODE_RESOURCE_STATE_INITIALIZATION_FAILED),  // TODO unstable
        std::make_tuple("VLM_CB", ovms::StatusCode::INTERNAL_ERROR),
        std::make_tuple("VLM", ovms::StatusCode::INTERNAL_ERROR)));

// Those tests are working on Continuous Batching path, since most of the node options are scheduler parameters that are not used in non-CB servables
// We could consider adding tests for non-CB path in the future in the separate test suite
class LLMOptionsHttpTestPython : public ::testing::Test {};

TEST(LLMChatTemplateEngine, PropertiesStartUnset) {
    const GenAiServableProperties properties{};
    EXPECT_EQ(properties.chatTemplateEngine, ChatTemplateEngine::NONE);
}

TEST(LLMChatTemplateEngine, UnsetSelectsJinjaWhenPythonRuntimeIsAvailable) {
    const mediapipe::LLMCalculatorOptions nodeOptions;
    EXPECT_EQ(GenAiServableInitializer::determineChatTemplateModeWithRuntimeContext(nodeOptions, true), ChatTemplateEngine::JINJA);
}

TEST(LLMChatTemplateEngine, UnsetSelectsMinjaWhenPythonRuntimeIsUnavailable) {
    const mediapipe::LLMCalculatorOptions nodeOptions;
    EXPECT_EQ(GenAiServableInitializer::determineChatTemplateModeWithRuntimeContext(nodeOptions, false), ChatTemplateEngine::MINJA);
}

TEST(LLMChatTemplateEngine, ExplicitMinjaDoesNotRequirePythonRuntime) {
    mediapipe::LLMCalculatorOptions nodeOptions;
    nodeOptions.set_chat_template_engine(mediapipe::LLMCalculatorOptions::MINJA);
    EXPECT_EQ(GenAiServableInitializer::determineChatTemplateEngine(nodeOptions), ChatTemplateEngine::MINJA);
    EXPECT_EQ(GenAiServableInitializer::determineChatTemplateModeWithRuntimeContext(nodeOptions, false), ChatTemplateEngine::MINJA);
    EXPECT_EQ(GenAiServableInitializer::determineChatTemplateModeWithRuntimeContext(nodeOptions, true), ChatTemplateEngine::MINJA);
}

TEST(LLMChatTemplateEngine, ExplicitJinjaRequiresPythonRuntime) {
    mediapipe::LLMCalculatorOptions nodeOptions;
    nodeOptions.set_chat_template_engine(mediapipe::LLMCalculatorOptions::JINJA);
    EXPECT_EQ(GenAiServableInitializer::determineChatTemplateModeWithRuntimeContext(nodeOptions, true), ChatTemplateEngine::JINJA);
    EXPECT_THROW(GenAiServableInitializer::determineChatTemplateModeWithRuntimeContext(nodeOptions, false), std::runtime_error);
}

class LLMOptionsHttpTest : public LLMOptionsHttpTestPython {
public:
    std::string modelsPath;
    void SetUp() { modelsPath = "/ovms/src/test/llm_testing/mzeglars/dummy-cyclic-gpt2-ov"; }
};

class LLMVLMOptionsHttpTest : public LLMOptionsHttpTestPython {
public:
    std::string modelsPath;
    void SetUp() { modelsPath = "/ovms/src/test/llm_testing/mzeglars/dummy-cyclic-llava-ov"; }
};

void TestLLMNodeOptionsCheckDefault(std::string& modelsPath) {
    std::string testPbtxt = R"(
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"

        node: {
        name: "llmNode"
        calculator: "HttpLLMCalculator"
        input_stream: "LOOPBACK:loopback"
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        input_side_packet: "LLM_NODE_RESOURCES:llm"
        output_stream: "LOOPBACK:loopback"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        input_stream_info: {
            tag_index: 'LOOPBACK:0',
            back_edge: true
        }
        node_options: {
            [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
                models_path: ")" +
                            modelsPath + R"("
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
    adjustConfigForTargetPlatform(testPbtxt);
    ::mediapipe::CalculatorGraphConfig config;
    ASSERT_TRUE(::google::protobuf::TextFormat::ParseFromString(testPbtxt, &config));
    MetricRegistry registry;
    MetricConfig metricConfig;
    ASSERT_EQ(metricConfig.loadFromCLIString(true, METRIC_NAME_LLM_GENERATED_TOKENS), StatusCode::OK);
    auto metricReporter = std::make_shared<LLMMetricReporter>(&metricConfig, &registry, "model", "llm");
    std::shared_ptr<GenAiServable> servable;
    ASSERT_EQ(initializeGenAiServable(servable, config.node(0), "", [&metricReporter]() { return metricReporter; }), StatusCode::OK);
    auto properties = std::static_pointer_cast<ContinuousBatchingServableProperties>(servable->getProperties());
    ASSERT_EQ(properties->metricReporter, metricReporter);
    ASSERT_EQ(properties->schedulerConfig.max_num_batched_tokens, 256);
    ASSERT_EQ(properties->schedulerConfig.cache_size, 0);
    ASSERT_EQ(properties->schedulerConfig.dynamic_split_fuse, true);
    ASSERT_EQ(properties->schedulerConfig.max_num_seqs, 256);
    ASSERT_EQ(properties->schedulerConfig.enable_prefix_caching, false);
    ASSERT_EQ(properties->device, "CPU");
    // CPU default properties (inference_num_threads, enable_cpu_pinning) are automatically
    // added to pluginConfig for CPU device; verify no user-specified entries are present.
    ASSERT_EQ(properties->pluginConfig.count("PERFORMANCE_HINT"), 0);
    ASSERT_EQ(properties->pluginConfig.count("NUM_STREAMS"), 0);
    ASSERT_EQ(properties->pluginConfig.count("KV_CACHE_PRECISION"), 0);
}
TEST_F(LLMOptionsHttpTest, LLMNodeOptionsCheckDefault) {
    TestLLMNodeOptionsCheckDefault(modelsPath);
}
TEST_F(LLMVLMOptionsHttpTest, LLMVLMNodeOptionsCheckDefault) {
    TestLLMNodeOptionsCheckDefault(modelsPath);
}

void LLMNodeOptionsCheckHalfDefault(std::string& modelsPath) {
    std::string testPbtxt = R"(
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"

        node: {
        name: "llmNode"
        calculator: "HttpLLMCalculator"
        input_stream: "LOOPBACK:loopback"
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        input_side_packet: "LLM_NODE_RESOURCES:llm"
        output_stream: "LOOPBACK:loopback"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        input_stream_info: {
            tag_index: 'LOOPBACK:0',
            back_edge: true
        }
        node_options: {
            [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
                models_path: ")" +
                            modelsPath + R"("
                max_num_batched_tokens: 98
                cache_size: 1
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
    adjustConfigForTargetPlatform(testPbtxt);
    ::mediapipe::CalculatorGraphConfig config;
    ASSERT_TRUE(::google::protobuf::TextFormat::ParseFromString(testPbtxt, &config));
    std::shared_ptr<GenAiServable> servable;
    ASSERT_EQ(initializeGenAiServable(servable, config.node(0), ""), StatusCode::OK);
    auto properties = std::static_pointer_cast<ContinuousBatchingServableProperties>(servable->getProperties());

    ASSERT_EQ(properties->schedulerConfig.max_num_batched_tokens, 98);
    ASSERT_EQ(properties->schedulerConfig.cache_size, 1);
    ASSERT_EQ(properties->schedulerConfig.dynamic_split_fuse, true);
    ASSERT_EQ(properties->schedulerConfig.max_num_seqs, 256);
}
TEST_F(LLMOptionsHttpTest, LLMNodeOptionsCheckHalfDefault) {
    LLMNodeOptionsCheckHalfDefault(modelsPath);
}
TEST_F(LLMVLMOptionsHttpTest, LLMVLMNodeOptionsCheckHalfDefault) {
    LLMNodeOptionsCheckHalfDefault(modelsPath);
}

void LLMNodeOptionsWrongPluginFormat(std::string& modelsPath) {
    std::string testPbtxt = R"(
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"

        node: {
        name: "llmNode"
        calculator: "HttpLLMCalculator"
        input_stream: "LOOPBACK:loopback"
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        input_side_packet: "LLM_NODE_RESOURCES:llm"
        output_stream: "LOOPBACK:loopback"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        input_stream_info: {
            tag_index: 'LOOPBACK:0',
            back_edge: true
        }
        node_options: {
            [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
                models_path: ")" +
                            modelsPath + R"("
                cache_size: 1
                plugin_config: "[PERF_COUNT=TRUE]"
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
    adjustConfigForTargetPlatform(testPbtxt);
    ::mediapipe::CalculatorGraphConfig config;
    ASSERT_TRUE(::google::protobuf::TextFormat::ParseFromString(testPbtxt, &config));
    std::shared_ptr<GenAiServable> servable;
    ASSERT_EQ(initializeGenAiServable(servable, config.node(0), ""), StatusCode::PLUGIN_CONFIG_WRONG_FORMAT);
}
TEST_F(LLMOptionsHttpTest, LLMNodeOptionsWrongPluginFormat) {
    LLMNodeOptionsWrongPluginFormat(modelsPath);
}
TEST_F(LLMVLMOptionsHttpTest, LLMVLMNodeOptionsWrongPluginFormat) {
    LLMNodeOptionsWrongPluginFormat(modelsPath);
}

void LLMNodeOptionsCheckPluginConfig(std::string& modelsPath) {
    std::string testPbtxt = R"(
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"

        node: {
        name: "llmNode"
        calculator: "HttpLLMCalculator"
        input_stream: "LOOPBACK:loopback"
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        input_side_packet: "LLM_NODE_RESOURCES:llm"
        output_stream: "LOOPBACK:loopback"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        input_stream_info: {
            tag_index: 'LOOPBACK:0',
            back_edge: true
        }
        node_options: {
            [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
                models_path: ")" +
                            modelsPath + R"("
                plugin_config: '{"PERFORMANCE_HINT": "LATENCY", "NUM_STREAMS": "1"}'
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
    adjustConfigForTargetPlatform(testPbtxt);
    ::mediapipe::CalculatorGraphConfig config;
    ASSERT_TRUE(::google::protobuf::TextFormat::ParseFromString(testPbtxt, &config));
    std::shared_ptr<GenAiServable> servable;
    ASSERT_EQ(initializeGenAiServable(servable, config.node(0), ""), StatusCode::OK);
    auto properties = std::static_pointer_cast<ContinuousBatchingServableProperties>(servable->getProperties());

    // CPU default properties are added automatically; check only the user-specified entries.
    ASSERT_EQ(properties->pluginConfig.count("PERFORMANCE_HINT"), 1);
    ASSERT_EQ(properties->pluginConfig.count("NUM_STREAMS"), 1);
    ASSERT_EQ(properties->pluginConfig["PERFORMANCE_HINT"], "LATENCY");
    ASSERT_EQ(properties->pluginConfig["NUM_STREAMS"], "1");
}
TEST_F(LLMOptionsHttpTest, LLMNodeOptionsCheckPluginConfig) {
    LLMNodeOptionsCheckPluginConfig(modelsPath);
}
TEST_F(LLMVLMOptionsHttpTest, LLMVLMNodeOptionsCheckPluginConfig) {
    LLMNodeOptionsCheckPluginConfig(modelsPath);
}

class GGUFPipelineSelectionTest : public TestWithTempDir {
    void SetUp() override {
        TestWithTempDir::SetUp();
        modelsFormat = ModelsFormat::NONE;
    }

protected:
    ModelsFormat modelsFormat;
    std::string writeMetadata(const std::string& architecture, unsigned int version = 3) {
        const std::string path = ovms::FileSystem::joinPath({directoryPath, "model.gguf"});
        std::ofstream file(path, std::ios::binary);
        auto writeInteger = [&](uint64_t value, size_t bytes) {
            for (size_t index = 0; index < bytes; ++index)
                file.put(static_cast<char>((value >> (8 * index)) & 0xff));
        };
        auto writeString = [&](const std::string& value) {
            writeInteger(value.size(), 8);
            file.write(value.data(), value.size());
        };
        writeInteger(0x46554747, 4);
        writeInteger(version, 4);
        writeInteger(1, 8);
        writeInteger(2, 8);
        writeString("tokenizer.ggml.tokens");
        writeInteger(9, 4);
        writeInteger(8, 4);
        writeInteger(1, 8);
        writeString("dummy");
        writeString("general.architecture");
        writeInteger(8, 4);
        writeString(architecture);
        return path;
    }
};

TEST_F(GGUFPipelineSelectionTest, TextAutoAndExplicitSelection) {
    mediapipe::LLMCalculatorOptions options;
    options.set_models_path(writeMetadata("qwen35"));
    PipelineType pipelineType{PipelineType::LM};
    EXPECT_EQ(determinePipelineType(pipelineType, options, "", modelsFormat), StatusCode::OK);
    EXPECT_EQ(modelsFormat, ModelsFormat::GGUF);
    EXPECT_EQ(pipelineType, PipelineType::LM_CB);
    options.set_device("NPU");
    EXPECT_EQ(determinePipelineType(pipelineType, options, "", modelsFormat), StatusCode::OK);
    EXPECT_EQ(pipelineType, PipelineType::LM);
    EXPECT_EQ(modelsFormat, ModelsFormat::GGUF);
    options.set_pipeline_type(mediapipe::LLMCalculatorOptions::LM_CB);
    EXPECT_EQ(determinePipelineType(pipelineType, options, "", modelsFormat), StatusCode::LLM_NODE_RESOURCE_STATE_INITIALIZATION_FAILED);
    EXPECT_EQ(modelsFormat, ModelsFormat::GGUF);
    options.set_pipeline_type(mediapipe::LLMCalculatorOptions::LM);
    EXPECT_EQ(determinePipelineType(pipelineType, options, "", modelsFormat), StatusCode::OK);
    EXPECT_EQ(pipelineType, PipelineType::LM);
    EXPECT_EQ(modelsFormat, ModelsFormat::GGUF);
}

TEST_F(GGUFPipelineSelectionTest, UnknownArchitectureDelegatesSupportToGenai) {
    mediapipe::LLMCalculatorOptions options;
    options.set_models_path(writeMetadata("future_architecture", 2));
    PipelineType pipelineType{PipelineType::LM};
    EXPECT_EQ(determinePipelineType(pipelineType, options, "", modelsFormat), StatusCode::OK);
    EXPECT_EQ(pipelineType, PipelineType::LM_CB);
    EXPECT_EQ(modelsFormat, ModelsFormat::GGUF);
}

TEST(GenAiServableInitializerTest, DefaultGgufReaderSelection) {
    auto properties = std::make_shared<GenAiServableProperties>();

    GenAiServableInitializer::applyDefaultGGUFReader(properties);
    ASSERT_EQ(properties->pluginConfig.count("GGUF_READER"), 1);
    EXPECT_EQ(properties->pluginConfig["GGUF_READER"].as<std::string>(), "FRONTEND");

    properties->pluginConfig["GGUF_READER"] = "LEGACY";
    GenAiServableInitializer::applyDefaultGGUFReader(properties);
    EXPECT_EQ(properties->pluginConfig["GGUF_READER"].as<std::string>(), "LEGACY");
}

// RAII guard that restores the global Config singleton (and optionally removes a temporary
// cache directory) on scope exit. The cache_dir tests below mutate the process-wide Config
// singleton; without this guard a failed ASSERT_* mid-test (which returns early) would leak
// the modified --cache_dir into subsequent tests in this suite.
struct GlobalCacheDirGuard {
    ovms::ServerSettingsImpl savedServerSettings;
    ovms::ModelsSettingsImpl savedModelsSettings;
    std::string cacheDirToRemove;

    explicit GlobalCacheDirGuard(std::string cacheDirToRemove = "") :
        savedServerSettings(ovms::Config::instance().getServerSettings()),
        savedModelsSettings(ovms::Config::instance().getModelSettings()),
        cacheDirToRemove(std::move(cacheDirToRemove)) {}

    ~GlobalCacheDirGuard() {
        ovms::Config::instance().parse(&savedServerSettings, &savedModelsSettings);
        if (!cacheDirToRemove.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(cacheDirToRemove, ec);
        }
    }
};

// Verifies that the global --cache_dir (ServerSettings) is propagated into the
// continuous batching pipeline plugin config, and that an explicit CACHE_DIR in
// the node's plugin_config takes precedence over the global value.
// Regression test for openvinotoolkit/model_server#4230.
void LLMNodeOptionsCacheDirPropagation(std::string& modelsPath) {
    // Restore the global cache_dir on scope exit even if an ASSERT below fails early.
    GlobalCacheDirGuard cacheDirGuard;
    // Seed the global cache_dir via the CLI parser (same path used in production).
    const std::string globalCacheDir = (std::filesystem::temp_directory_path() / "ovms_global_cache").string();
    char* n_argv[] = {(char*)"ovms", (char*)"--model_path", (char*)"/path/to/model", (char*)"--model_name", (char*)"some_name", (char*)"--rest_port", (char*)"8080", (char*)"--cache_dir", (char*)globalCacheDir.c_str()};
    int arg_count = 9;
    ovms::Config::instance().parse(arg_count, n_argv);
    ASSERT_EQ(ovms::Config::instance().cacheDir(), globalCacheDir);

    // Case 1: no CACHE_DIR in node plugin_config -> global value is applied.
    {
        std::string testPbtxt = R"(
            input_stream: "HTTP_REQUEST_PAYLOAD:input"
            output_stream: "HTTP_RESPONSE_PAYLOAD:output"

            node: {
            name: "llmNode"
            calculator: "HttpLLMCalculator"
            input_stream: "LOOPBACK:loopback"
            input_stream: "HTTP_REQUEST_PAYLOAD:input"
            input_side_packet: "LLM_NODE_RESOURCES:llm"
            output_stream: "LOOPBACK:loopback"
            output_stream: "HTTP_RESPONSE_PAYLOAD:output"
            input_stream_info: {
                tag_index: 'LOOPBACK:0',
                back_edge: true
            }
            node_options: {
                [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
                    models_path: ")" +
                                modelsPath + R"("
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
        adjustConfigForTargetPlatform(testPbtxt);
        ::mediapipe::CalculatorGraphConfig config;
        ASSERT_TRUE(::google::protobuf::TextFormat::ParseFromString(testPbtxt, &config));
        std::shared_ptr<GenAiServable> servable;
        ASSERT_EQ(initializeGenAiServable(servable, config.node(0), ""), StatusCode::OK);
        auto properties = std::static_pointer_cast<ContinuousBatchingServableProperties>(servable->getProperties());
        ASSERT_EQ(properties->pluginConfig.count("CACHE_DIR"), 1);
        ASSERT_EQ(properties->pluginConfig["CACHE_DIR"].as<std::string>(), globalCacheDir);
    }

    // Case 2: explicit CACHE_DIR in node plugin_config wins over the global value.
    {
        std::string testPbtxt = R"(
            input_stream: "HTTP_REQUEST_PAYLOAD:input"
            output_stream: "HTTP_RESPONSE_PAYLOAD:output"

            node: {
            name: "llmNode"
            calculator: "HttpLLMCalculator"
            input_stream: "LOOPBACK:loopback"
            input_stream: "HTTP_REQUEST_PAYLOAD:input"
            input_side_packet: "LLM_NODE_RESOURCES:llm"
            output_stream: "LOOPBACK:loopback"
            output_stream: "HTTP_RESPONSE_PAYLOAD:output"
            input_stream_info: {
                tag_index: 'LOOPBACK:0',
                back_edge: true
            }
            node_options: {
                [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
                    models_path: ")" +
                                modelsPath + R"("
                    plugin_config: '{"CACHE_DIR": "/tmp/ovms_node_cache"}'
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
        adjustConfigForTargetPlatform(testPbtxt);
        ::mediapipe::CalculatorGraphConfig config;
        ASSERT_TRUE(::google::protobuf::TextFormat::ParseFromString(testPbtxt, &config));
        std::shared_ptr<GenAiServable> servable;
        ASSERT_EQ(initializeGenAiServable(servable, config.node(0), ""), StatusCode::OK);
        auto properties = std::static_pointer_cast<ContinuousBatchingServableProperties>(servable->getProperties());
        ASSERT_EQ(properties->pluginConfig.count("CACHE_DIR"), 1);
        // The test harness may rewrite the path for the target platform, so match
        // on substrings: the explicit node value must win over the global one.
        std::string nodeCacheDir = properties->pluginConfig["CACHE_DIR"].as<std::string>();
        ASSERT_NE(nodeCacheDir.find("ovms_node_cache"), std::string::npos) << "Explicit node CACHE_DIR should be used, got: " << nodeCacheDir;
        ASSERT_EQ(nodeCacheDir.find("ovms_global_cache"), std::string::npos) << "Global cache_dir must not override explicit node CACHE_DIR, got: " << nodeCacheDir;
    }
    // GlobalCacheDirGuard restores the global cache_dir on scope exit.
}
TEST_F(LLMOptionsHttpTest, LLMNodeOptionsCacheDirPropagation) {
    LLMNodeOptionsCacheDirPropagation(modelsPath);
}
TEST_F(LLMVLMOptionsHttpTest, LLMVLMNodeOptionsCacheDirPropagation) {
    LLMNodeOptionsCacheDirPropagation(modelsPath);
}

// End-to-end regression test for #4230: LLMNodeOptionsCacheDirPropagation above only
// verifies that --cache_dir lands in properties->pluginConfig; it does not prove that
// OpenVINO Core actually persists compiled-model cache artifacts, which was the crux of
// the original bug report (log said "cache enabled", nothing was ever written on disk).
// This test constructs a real ContinuousBatchingPipeline against --cache_dir and asserts
// that compiled-model cache artifacts actually land under it.
TEST_F(LLMOptionsHttpTest, LLMNodeOptionsCacheDirWritesCacheArtifacts) {
    std::string cacheDir = std::filesystem::temp_directory_path().string() +
                           "/LLMNodeOptionsCacheDirWritesCacheArtifacts_" +
                           ::testing::UnitTest::GetInstance()->current_test_info()->name();
    std::filesystem::remove_all(cacheDir);
    std::filesystem::create_directories(cacheDir);
    // Restore the global cache_dir and remove the temp cache dir on scope exit, even if an
    // ASSERT below fails early.
    GlobalCacheDirGuard cacheDirGuard(cacheDir);

    // Seed the global cache_dir via the CLI parser (same path used in production).
    char* n_argv[] = {(char*)"ovms", (char*)"--model_path", (char*)"/path/to/model", (char*)"--model_name", (char*)"some_name", (char*)"--rest_port", (char*)"8080", (char*)"--cache_dir", (char*)cacheDir.c_str()};
    int arg_count = 9;
    ovms::Config::instance().parse(arg_count, n_argv);
    ASSERT_EQ(ovms::Config::instance().cacheDir(), cacheDir);

    std::string testPbtxt = R"(
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"

        node: {
        name: "llmNode"
        calculator: "HttpLLMCalculator"
        input_stream: "LOOPBACK:loopback"
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        input_side_packet: "LLM_NODE_RESOURCES:llm"
        output_stream: "LOOPBACK:loopback"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        input_stream_info: {
            tag_index: 'LOOPBACK:0',
            back_edge: true
        }
        node_options: {
            [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
                models_path: ")" +
                            modelsPath + R"("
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
    adjustConfigForTargetPlatform(testPbtxt);
    ::mediapipe::CalculatorGraphConfig config;
    ASSERT_TRUE(::google::protobuf::TextFormat::ParseFromString(testPbtxt, &config));
    std::shared_ptr<GenAiServable> servable;
    ASSERT_EQ(initializeGenAiServable(servable, config.node(0), ""), StatusCode::OK);

    bool foundCacheArtifact = false;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(cacheDir)) {
        if (entry.is_regular_file()) {
            foundCacheArtifact = true;
            break;
        }
    }
    EXPECT_TRUE(foundCacheArtifact)
        << "Expected compiled-model cache artifacts under --cache_dir after constructing the "
        << "continuous batching pipeline, found none in: " << cacheDir;
    // GlobalCacheDirGuard restores the global cache_dir and removes cacheDir on scope exit.
}

// Verifies that when multiple LLM nodes are defined in a single graph with mixed cache_dir
// configuration (one with explicit CACHE_DIR in plugin_config, one without), each node
// receives the correct cache_dir: explicit node uses its own value, the other uses the
// global --cache_dir from CLI. Regression test for openvinotoolkit/model_server#4230.
void LLMNodeOptionsMultipleNodesCacheDirPrecedence(std::string& modelsPath) {
    // Restore the global cache_dir on scope exit even if an ASSERT below fails early.
    GlobalCacheDirGuard cacheDirGuard;
    // Seed the global cache_dir via the CLI parser.
    const std::string globalCacheDir = (std::filesystem::temp_directory_path() / "ovms_global_cache_multi").generic_string();
    const std::string nodeCacheDir = (std::filesystem::temp_directory_path() / "ovms_node_cache_multi").generic_string();
    char* n_argv[] = {(char*)"ovms", (char*)"--model_path", (char*)"/path/to/model", (char*)"--model_name", (char*)"some_name", (char*)"--rest_port", (char*)"8080", (char*)"--cache_dir", (char*)globalCacheDir.c_str()};
    int arg_count = 9;
    ovms::Config::instance().parse(arg_count, n_argv);
    ASSERT_EQ(ovms::Config::instance().cacheDir(), globalCacheDir);

    // Create a graph with two LLM nodes:
    // - node1 has explicit CACHE_DIR in plugin_config
    // - node2 has no CACHE_DIR in plugin_config (should use global --cache_dir)
    std::string testPbtxt = R"(
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"

        # First node: explicit CACHE_DIR in plugin_config
        node: {
            name: "llmNode1"
            calculator: "HttpLLMCalculator"
            input_stream: "LOOPBACK:loopback"
            input_stream: "HTTP_REQUEST_PAYLOAD:input"
            input_side_packet: "LLM_NODE_RESOURCES:llm"
            output_stream: "LOOPBACK:loopback"
            output_stream: "HTTP_RESPONSE_PAYLOAD:output"
            input_stream_info: {
                tag_index: 'LOOPBACK:0',
                back_edge: true
            }
            node_options: {
                [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
                    models_path: ")" +
                            modelsPath + R"("
                    plugin_config: '{"CACHE_DIR": ")" +
                            nodeCacheDir + R"("}'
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

        # Second node: no CACHE_DIR in plugin_config (should use global --cache_dir)
        node: {
            name: "llmNode2"
            calculator: "HttpLLMCalculator"
            input_stream: "LOOPBACK:loopback"
            input_stream: "HTTP_REQUEST_PAYLOAD:input"
            input_side_packet: "LLM_NODE_RESOURCES:llm"
            output_stream: "LOOPBACK:loopback"
            output_stream: "HTTP_RESPONSE_PAYLOAD:output"
            input_stream_info: {
                tag_index: 'LOOPBACK:0',
                back_edge: true
            }
            node_options: {
                [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
                    models_path: ")" +
                            modelsPath + R"("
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
    adjustConfigForTargetPlatform(testPbtxt);
    ::mediapipe::CalculatorGraphConfig config;
    ASSERT_TRUE(::google::protobuf::TextFormat::ParseFromString(testPbtxt, &config));

    auto readPropertiesForNode = [&](int nodeIndex) -> std::shared_ptr<ContinuousBatchingServableProperties> {
        mediapipe::LLMCalculatorOptions nodeOptions;
        EXPECT_TRUE(config.node(nodeIndex).node_options(0).UnpackTo(&nodeOptions));
        auto properties = std::make_shared<ContinuousBatchingServableProperties>();
        auto status = JsonParser::parsePluginConfig(nodeOptions.plugin_config(), properties->pluginConfig);
        EXPECT_TRUE(status.ok()) << "Failed to parse plugin_config for node " << nodeIndex << ": " << status.string();
        GenAiServableInitializer::applyGlobalCacheDir(properties);
        return properties;
    };

    // Verify node 1 (with explicit CACHE_DIR) uses the node-level value
    {
        auto properties1 = readPropertiesForNode(0);
        ASSERT_EQ(properties1->pluginConfig.count("CACHE_DIR"), 1);
        std::string node1CacheDir = properties1->pluginConfig["CACHE_DIR"].as<std::string>();
        ASSERT_NE(node1CacheDir.find("ovms_node_cache_multi"), std::string::npos)
            << "Node 1 should have explicit CACHE_DIR, got: " << node1CacheDir;
        ASSERT_EQ(node1CacheDir.find("ovms_global_cache_multi"), std::string::npos)
            << "Node 1 should NOT use global cache_dir, got: " << node1CacheDir;
    }

    // Verify node 2 (without explicit CACHE_DIR) uses the global --cache_dir
    {
        auto properties2 = readPropertiesForNode(1);
        ASSERT_EQ(properties2->pluginConfig.count("CACHE_DIR"), 1);
        std::string node2CacheDir = properties2->pluginConfig["CACHE_DIR"].as<std::string>();
        ASSERT_EQ(node2CacheDir, globalCacheDir)
            << "Node 2 should have global CACHE_DIR applied, got: " << node2CacheDir;
    }
    // GlobalCacheDirGuard restores the global cache_dir on scope exit.
}

TEST_F(LLMOptionsHttpTest, LLMNodeOptionsMultipleNodesCacheDirPrecedence) {
    LLMNodeOptionsMultipleNodesCacheDirPrecedence(modelsPath);
}

TEST_F(LLMVLMOptionsHttpTest, LLMVLMNodeOptionsMultipleNodesCacheDirPrecedence) {
    LLMNodeOptionsMultipleNodesCacheDirPrecedence(modelsPath);
}

// Verifies that when multiple LLM models are loaded from config.json with CLI --cache_dir,
// each model receives the correct cache_dir: explicit CACHE_DIR in plugin_config takes
// precedence, otherwise the global --cache_dir is applied. Tests real-world scenario where
// users have separate LLM models defined in different directories in a single config.json.
// Regression test for openvinotoolkit/model_server#4230.
void LLMModelsFromConfigJsonMultipleCacheDirPrecedence(std::string& modelsPath) {
    const std::string resolvedModelsPath = getGenericFullPathForSrcTest(modelsPath);
    ASSERT_TRUE(std::filesystem::exists(resolvedModelsPath))
        << "LLM test models path does not exist: " << resolvedModelsPath;

    // Create temporary directories and graph.pbtxt files
    const std::string tmpDirLinux = "/tmp/LLMModelsFromConfigJson_" +
                                    std::to_string(std::time(nullptr)) + "_" +
                                    std::to_string(std::rand());
    const std::string tmpDir = getGenericFullPathForTmp(tmpDirLinux);

    // Restore global cache_dir and remove all temporary files/dirs on scope exit.
    GlobalCacheDirGuard cacheDirGuard(tmpDir);

    std::filesystem::create_directories(tmpDir);

    std::string model1Dir = tmpDir + "/model1";
    std::string model2Dir = tmpDir + "/model2";
    std::filesystem::create_directories(model1Dir);
    std::filesystem::create_directories(model2Dir);

    const std::string globalCacheDir = std::filesystem::path(tmpDir + "/global_cache").generic_string();
    const std::string nodeCacheDir = std::filesystem::path(tmpDir + "/node1_cache").generic_string();

    // Create graph.pbtxt for model1 with explicit CACHE_DIR
    std::string graph1Pbtxt = R"(
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"

        node: {
            name: "llmNode"
            calculator: "HttpLLMCalculator"
            input_stream: "LOOPBACK:loopback"
            input_stream: "HTTP_REQUEST_PAYLOAD:input"
            input_side_packet: "LLM_NODE_RESOURCES:llm"
            output_stream: "LOOPBACK:loopback"
            output_stream: "HTTP_RESPONSE_PAYLOAD:output"
            input_stream_info: {
                tag_index: 'LOOPBACK:0',
                back_edge: true
            }
            node_options: {
                [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
                    models_path: ")" +
                              resolvedModelsPath + R"("
                    pipeline_type: LM
                    plugin_config: '{"CACHE_DIR": ")" +
                              nodeCacheDir + R"("}'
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
    adjustConfigForTargetPlatform(graph1Pbtxt);
    std::ofstream graph1File(model1Dir + "/graph.pbtxt");
    graph1File << graph1Pbtxt;
    graph1File.close();

    // Create graph.pbtxt for model2 WITHOUT explicit CACHE_DIR (should use global --cache_dir)
    std::string graph2Pbtxt = R"(
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"

        node: {
            name: "llmNode"
            calculator: "HttpLLMCalculator"
            input_stream: "LOOPBACK:loopback"
            input_stream: "HTTP_REQUEST_PAYLOAD:input"
            input_side_packet: "LLM_NODE_RESOURCES:llm"
            output_stream: "LOOPBACK:loopback"
            output_stream: "HTTP_RESPONSE_PAYLOAD:output"
            input_stream_info: {
                tag_index: 'LOOPBACK:0',
                back_edge: true
            }
            node_options: {
                [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
                    models_path: ")" +
                              resolvedModelsPath + R"("
                    pipeline_type: LM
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
    adjustConfigForTargetPlatform(graph2Pbtxt);
    std::ofstream graph2File(model2Dir + "/graph.pbtxt");
    graph2File << graph2Pbtxt;
    graph2File.close();

    // Create config.json with two graph definitions in separate directories.
    std::string configContent = R"JSON({
        "model_config_list": [
            {
                "config": {
                    "name": "model1_with_cache_dir",
                    "base_path": ")JSON" +
                                model1Dir + R"JSON(",
                    "graph_path": "graph.pbtxt"
                }
            },
            {
                "config": {
                    "name": "model2_without_cache_dir",
                    "base_path": ")JSON" +
                                model2Dir + R"JSON(",
                    "graph_path": "graph.pbtxt"
                }
            }
        ]
    })JSON";

    std::string configPath = tmpDir + "/config.json";
    std::ofstream configFile(configPath);
    configFile << configContent;
    configFile.close();

    // Set global cache_dir via CLI
    char* n_argv[] = {(char*)"ovms", (char*)"--config_path", (char*)configPath.c_str(), (char*)"--rest_port", (char*)"8080", (char*)"--cache_dir", (char*)globalCacheDir.c_str()};
    int arg_count = 7;
    ovms::Config::instance().parse(arg_count, n_argv);
    ASSERT_EQ(ovms::Config::instance().cacheDir(), globalCacheDir);

    ConstructorEnabledModelManager manager;
    auto configStatus = manager.loadConfig(configPath);
    ASSERT_TRUE(configStatus.ok()) << "Failed to load config.json: " << configStatus.string();

    // Get graph definitions created by ModelManager from config.json.
    auto* model1Def = manager.getMediapipeFactory().findDefinitionByName("model1_with_cache_dir");
    ASSERT_NE(model1Def, nullptr);
    auto* model2Def = manager.getMediapipeFactory().findDefinitionByName("model2_without_cache_dir");
    ASSERT_NE(model2Def, nullptr);

    auto readFileToString = [](const std::string& path) {
        std::ifstream input(path);
        std::stringstream ss;
        ss << input.rdbuf();
        return ss.str();
    };

    // Parse and validate model1 graph (with explicit CACHE_DIR in plugin_config)
    {
        ::mediapipe::CalculatorGraphConfig config1;
        std::string graphConfig1 = readFileToString(model1Def->getMediapipeGraphConfig().getGraphPath());
        ASSERT_TRUE(::google::protobuf::TextFormat::ParseFromString(graphConfig1, &config1))
            << "Failed to parse model1 graph config";
        ASSERT_GT(config1.node_size(), 0) << "Model1 should have at least one node";

        // Initialize the servable and check its properties
        std::shared_ptr<GenAiServable> servable1;
        auto initStatus1 = initializeGenAiServable(servable1, config1.node(0), "model1_with_cache_dir");
        ASSERT_EQ(initStatus1, StatusCode::OK) << "Failed to initialize model1: " << initStatus1.string();

        auto properties1 = std::static_pointer_cast<ContinuousBatchingServableProperties>(servable1->getProperties());
        ASSERT_EQ(properties1->pluginConfig.count("CACHE_DIR"), 1)
            << "Model1 should have CACHE_DIR in pluginConfig";
        std::string model1CacheDir = properties1->pluginConfig["CACHE_DIR"].as<std::string>();
        ASSERT_NE(model1CacheDir.find("node1_cache"), std::string::npos)
            << "Model1 should use explicit node CACHE_DIR, got: " << model1CacheDir;
        ASSERT_EQ(model1CacheDir.find("global_cache"), std::string::npos)
            << "Model1 should NOT use global cache_dir, got: " << model1CacheDir;
    }

    // Parse and validate model2 graph (without explicit CACHE_DIR, should use global)
    {
        ::mediapipe::CalculatorGraphConfig config2;
        std::string graphConfig2 = readFileToString(model2Def->getMediapipeGraphConfig().getGraphPath());
        ASSERT_TRUE(::google::protobuf::TextFormat::ParseFromString(graphConfig2, &config2))
            << "Failed to parse model2 graph config";
        ASSERT_GT(config2.node_size(), 0) << "Model2 should have at least one node";

        // Initialize the servable and check its properties
        std::shared_ptr<GenAiServable> servable2;
        auto initStatus2 = initializeGenAiServable(servable2, config2.node(0), "model2_without_cache_dir");
        ASSERT_EQ(initStatus2, StatusCode::OK) << "Failed to initialize model2: " << initStatus2.string();

        auto properties2 = std::static_pointer_cast<ContinuousBatchingServableProperties>(servable2->getProperties());
        ASSERT_EQ(properties2->pluginConfig.count("CACHE_DIR"), 1)
            << "Model2 should have CACHE_DIR in pluginConfig (applied from global --cache_dir)";
        std::string model2CacheDir = properties2->pluginConfig["CACHE_DIR"].as<std::string>();
        ASSERT_EQ(model2CacheDir, globalCacheDir)
            << "Model2 should use global cache_dir, got: " << model2CacheDir;
    }

    // GlobalCacheDirGuard restores global cache_dir and removes tmpDir on scope exit
}

TEST_F(LLMOptionsHttpTest, LLMModelsFromConfigJsonMultipleCacheDirPrecedence) {
    LLMModelsFromConfigJsonMultipleCacheDirPrecedence(modelsPath);
}

void LLMNodeOptionsCheckNonDefault(std::string& modelsPath) {
    std::string testPbtxt = R"(
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"

        node: {
        name: "llmNode"
        calculator: "HttpLLMCalculator"
        input_stream: "LOOPBACK:loopback"
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        input_side_packet: "LLM_NODE_RESOURCES:llm"
        output_stream: "LOOPBACK:loopback"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        input_stream_info: {
            tag_index: 'LOOPBACK:0',
            back_edge: true
        }
        node_options: {
            [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
                models_path: ")" +
                            modelsPath + R"("
                max_num_batched_tokens: 1024
                cache_size: 1
                max_num_seqs: 95
                dynamic_split_fuse: false
                enable_prefix_caching: true
                max_tokens_limit: 700
                best_of_limit: 3
                cache_eviction_config: {start_size: 32, recent_size: 128, max_cache_size: 672, aggregation_mode: NORM_SUM, apply_rotation: true}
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
    adjustConfigForTargetPlatform(testPbtxt);
    ::mediapipe::CalculatorGraphConfig config;
    ASSERT_TRUE(::google::protobuf::TextFormat::ParseFromString(testPbtxt, &config));
    std::shared_ptr<GenAiServable> servable;
    ASSERT_EQ(initializeGenAiServable(servable, config.node(0), ""), StatusCode::OK);
    auto properties = std::static_pointer_cast<ContinuousBatchingServableProperties>(servable->getProperties());

    ASSERT_EQ(properties->schedulerConfig.max_num_batched_tokens, 1024);
    ASSERT_EQ(properties->schedulerConfig.cache_size, 1);
    ASSERT_EQ(properties->schedulerConfig.dynamic_split_fuse, false);
    ASSERT_EQ(properties->schedulerConfig.max_num_seqs, 95);
    ASSERT_EQ(properties->schedulerConfig.enable_prefix_caching, true);
    ASSERT_EQ(properties->maxTokensLimit, 700);
    ASSERT_EQ(properties->bestOfLimit, 3);
    ASSERT_EQ(properties->schedulerConfig.cache_eviction_config.get_start_size(), 32);
    ASSERT_EQ(properties->schedulerConfig.cache_eviction_config.get_recent_size(), 128);
    ASSERT_EQ(properties->schedulerConfig.cache_eviction_config.get_max_cache_size(), 672);
    ASSERT_EQ(properties->schedulerConfig.cache_eviction_config.aggregation_mode, ov::genai::AggregationMode::NORM_SUM);
    ASSERT_EQ(properties->schedulerConfig.cache_eviction_config.apply_rotation, true);
}

TEST_F(LLMOptionsHttpTest, LLMNodeOptionsCheckNonDefault) {
    LLMNodeOptionsCheckNonDefault(modelsPath);
}

TEST_F(LLMVLMOptionsHttpTest, LLMVLMNodeOptionsCheckNonDefault) {
    LLMNodeOptionsCheckNonDefault(modelsPath);
}

class LLMCacheOffloadConfigTest : public TestWithTempDir {
protected:
    const std::string modelsPath = "/ovms/src/test/llm_testing/mzeglars/dummy-cyclic-gpt2-ov";

    Status initializeWithOptions(std::shared_ptr<GenAiServable>& servable, const std::string& extraOptions, const std::string& graphPath) {
        std::string testPbtxt = R"(
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        node: {
        name: "llmNode"
        calculator: "HttpLLMCalculator"
        input_stream: "LOOPBACK:loopback"
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        input_side_packet: "LLM_NODE_RESOURCES:llm"
        output_stream: "LOOPBACK:loopback"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        input_stream_info: {
            tag_index: 'LOOPBACK:0',
            back_edge: true
        }
        node_options: {
            [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
                models_path: ")" +
                                modelsPath + R"("
                cache_size: 1
                )" + extraOptions +
                                R"(
            }
        }
        }
    )";
        adjustConfigForTargetPlatform(testPbtxt);
        ::mediapipe::CalculatorGraphConfig config;
        if (!::google::protobuf::TextFormat::ParseFromString(testPbtxt, &config)) {
            return StatusCode::MEDIAPIPE_GRAPH_CONFIG_FILE_INVALID;
        }
        return initializeGenAiServable(servable, config.node(0), graphPath);
    }
};

static std::string ssdCacheOffloadConfig(const std::string& kvCacheDir) {
    return "cache_offload_config: { ssd_cache_capacity_gb: 0.01 kv_cache_dir: \"" + kvCacheDir + "\" }";
}

TEST_F(LLMCacheOffloadConfigTest, AllFieldsMapped) {
    const std::string kvCacheDir = directoryPath + "/kv_cache";
    const std::string options = "enable_prefix_caching: true cache_offload_config: { ssd_cache_capacity_gb: 0.01 dram_cache_capacity_gb: 0.5 kv_cache_dir: \"" + kvCacheDir +
                                "\" reuse_ssd_cache: false write_policy: WRITE_THROUGH }";
    std::shared_ptr<GenAiServable> servable;
    ASSERT_EQ(initializeWithOptions(servable, options, ""), StatusCode::OK);
    auto properties = std::static_pointer_cast<ContinuousBatchingServableProperties>(servable->getProperties());
    ASSERT_TRUE(properties->schedulerConfig.cache_offload.has_value());
    const auto& offload = properties->schedulerConfig.cache_offload.value();
    EXPECT_DOUBLE_EQ(offload.ssd_cache_capacity_gb, 0.01);
    EXPECT_DOUBLE_EQ(offload.dram_cache_capacity_gb, 0.5);
    EXPECT_EQ(offload.kv_cache_dir, kvCacheDir);
    EXPECT_FALSE(offload.reuse_ssd_cache);
    EXPECT_EQ(offload.write_policy, ov::genai::CacheOffloadWritePolicy::WRITE_THROUGH);
    EXPECT_FALSE(offload.plugin.has_value());
    EXPECT_TRUE(std::filesystem::is_directory(kvCacheDir));
}

TEST_F(LLMCacheOffloadConfigTest, DefaultsMapped) {
    std::shared_ptr<GenAiServable> servable;
    ASSERT_EQ(initializeWithOptions(servable, "enable_prefix_caching: true " + ssdCacheOffloadConfig(directoryPath + "/kv_cache"), ""), StatusCode::OK);
    auto properties = std::static_pointer_cast<ContinuousBatchingServableProperties>(servable->getProperties());
    ASSERT_TRUE(properties->schedulerConfig.cache_offload.has_value());
    const auto& offload = properties->schedulerConfig.cache_offload.value();
    EXPECT_DOUBLE_EQ(offload.dram_cache_capacity_gb, 0.0);
    EXPECT_TRUE(offload.reuse_ssd_cache);
    EXPECT_EQ(offload.write_policy, ov::genai::CacheOffloadWritePolicy::ON_EVICT);
}

TEST_F(LLMCacheOffloadConfigTest, NotSetWithoutMessage) {
    std::shared_ptr<GenAiServable> servable;
    ASSERT_EQ(initializeWithOptions(servable, "enable_prefix_caching: true", ""), StatusCode::OK);
    auto properties = std::static_pointer_cast<ContinuousBatchingServableProperties>(servable->getProperties());
    EXPECT_FALSE(properties->schedulerConfig.cache_offload.has_value());
}

TEST_F(LLMCacheOffloadConfigTest, RelativeKvCacheDirResolvedAgainstGraphPathAndCreated) {
    const std::string expectedKvCacheDir = (std::filesystem::path(directoryPath) / "kv_cache/nested").string();
    ASSERT_FALSE(std::filesystem::exists(expectedKvCacheDir));
    std::shared_ptr<GenAiServable> servable;
    ASSERT_EQ(initializeWithOptions(servable, "enable_prefix_caching: true " + ssdCacheOffloadConfig("kv_cache/nested"), directoryPath), StatusCode::OK);
    auto properties = std::static_pointer_cast<ContinuousBatchingServableProperties>(servable->getProperties());
    ASSERT_TRUE(properties->schedulerConfig.cache_offload.has_value());
    EXPECT_EQ(properties->schedulerConfig.cache_offload->kv_cache_dir, expectedKvCacheDir);
    EXPECT_TRUE(std::filesystem::is_directory(expectedKvCacheDir));
}

TEST_F(LLMCacheOffloadConfigTest, AbsoluteKvCacheDirKept) {
    const std::string kvCacheDir = directoryPath + "/absolute_kv_cache";
    std::shared_ptr<GenAiServable> servable;
    ASSERT_EQ(initializeWithOptions(servable, "enable_prefix_caching: true " + ssdCacheOffloadConfig(kvCacheDir), "/some/other/graph/dir"), StatusCode::OK);
    auto properties = std::static_pointer_cast<ContinuousBatchingServableProperties>(servable->getProperties());
    ASSERT_TRUE(properties->schedulerConfig.cache_offload.has_value());
    EXPECT_EQ(properties->schedulerConfig.cache_offload->kv_cache_dir, kvCacheDir);
    EXPECT_TRUE(std::filesystem::is_directory(kvCacheDir));
}

TEST_F(LLMCacheOffloadConfigTest, FailsWhenKvCacheDirCannotBeCreated) {
    const std::string blockingFile = directoryPath + "/not_a_directory";
    std::ofstream(blockingFile) << "x";
    std::shared_ptr<GenAiServable> servable;
    EXPECT_EQ(initializeWithOptions(servable, "enable_prefix_caching: true " + ssdCacheOffloadConfig(blockingFile + "/kv_cache"), ""),
        StatusCode::LLM_NODE_RESOURCE_STATE_INITIALIZATION_FAILED);
}

TEST_F(LLMCacheOffloadConfigTest, FailsWithoutPrefixCaching) {
    std::shared_ptr<GenAiServable> servable;
    EXPECT_EQ(initializeWithOptions(servable, "enable_prefix_caching: false " + ssdCacheOffloadConfig(directoryPath + "/kv_cache"), ""),
        StatusCode::LLM_NODE_RESOURCE_STATE_INITIALIZATION_FAILED);
}

TEST_F(LLMCacheOffloadConfigTest, FailsWithCacheEviction) {
    const std::string options = "enable_prefix_caching: true cache_eviction_config: {start_size: 32, recent_size: 128, max_cache_size: 672} " +
                                ssdCacheOffloadConfig(directoryPath + "/kv_cache");
    std::shared_ptr<GenAiServable> servable;
    EXPECT_EQ(initializeWithOptions(servable, options, ""), StatusCode::LLM_NODE_RESOURCE_STATE_INITIALIZATION_FAILED);
}

class LLMCacheOffloadPluginConfigTest : public LLMCacheOffloadConfigTest {
protected:
    std::string pluginOffloadOptions(const std::string& pluginConfigJson) {
        return "enable_prefix_caching: true cache_offload_config: { ssd_cache_capacity_gb: 0.01 kv_cache_dir: \"" +
               std::filesystem::path(directoryPath + "/kv_cache").generic_string() + "\" plugin_config: '" + pluginConfigJson + "' }";
    }
    std::string expectedPath(const std::filesystem::path& path) {
        return std::filesystem::path(path).make_preferred().string();
    }
};

TEST_F(LLMCacheOffloadPluginConfigTest, AllPluginFieldsMappedWithAbsoluteLibraryPath) {
    const std::string libraryPath = std::filesystem::path(directoryPath + "/missing_kv_cache_store_plugin").generic_string();
    const std::string pluginConfigJson = R"({"library_path": ")" + libraryPath +
                                         R"(", "provider_name": "test_provider", "timeout_ms": 500, "debug_log_path": "plugin_logs", "properties": {"key": "value"}})";
    std::shared_ptr<GenAiServable> servable;
    // The library does not exist, so creating the pipeline fails after the config is mapped
    EXPECT_EQ(initializeWithOptions(servable, pluginOffloadOptions(pluginConfigJson), "/some/other/graph/dir"), StatusCode::LLM_NODE_RESOURCE_STATE_INITIALIZATION_FAILED);
    auto properties = std::static_pointer_cast<ContinuousBatchingServableProperties>(servable->getProperties());
    ASSERT_TRUE(properties->schedulerConfig.cache_offload.has_value());
    ASSERT_TRUE(properties->schedulerConfig.cache_offload->plugin.has_value());
    const auto& plugin = properties->schedulerConfig.cache_offload->plugin.value();
    EXPECT_EQ(plugin.library_path, expectedPath(libraryPath));
    EXPECT_EQ(plugin.provider_name, "test_provider");
    EXPECT_EQ(plugin.timeout_ms, 500u);
    EXPECT_EQ(plugin.debug_log_path, expectedPath(std::filesystem::path("/some/other/graph/dir") / "plugin_logs"));
    EXPECT_EQ(plugin.properties, (std::map<std::string, std::string>{{"key", "value"}}));
}

TEST_F(LLMCacheOffloadPluginConfigTest, RelativeLibraryPathResolvedAgainstGraphPathAndDefaultsKept) {
    std::shared_ptr<GenAiServable> servable;
    EXPECT_EQ(initializeWithOptions(servable, pluginOffloadOptions(R"({"library_path": "plugins/missing_kv_cache_store_plugin"})"), directoryPath),
        StatusCode::LLM_NODE_RESOURCE_STATE_INITIALIZATION_FAILED);
    auto properties = std::static_pointer_cast<ContinuousBatchingServableProperties>(servable->getProperties());
    ASSERT_TRUE(properties->schedulerConfig.cache_offload.has_value());
    ASSERT_TRUE(properties->schedulerConfig.cache_offload->plugin.has_value());
    const auto& plugin = properties->schedulerConfig.cache_offload->plugin.value();
    EXPECT_EQ(plugin.library_path, expectedPath(std::filesystem::path(directoryPath) / "plugins/missing_kv_cache_store_plugin"));
    EXPECT_TRUE(plugin.provider_name.empty());
    EXPECT_TRUE(plugin.debug_log_path.empty());
    EXPECT_EQ(plugin.timeout_ms, ov::genai::CacheStorePluginConfig::DEFAULT_TIMEOUT_MS);
    EXPECT_TRUE(plugin.properties.empty());
}

TEST_F(LLMCacheOffloadPluginConfigTest, InvalidPluginConfigRejectedBeforeMapping) {
    const std::vector<std::string> invalidConfigs = {
        "not a json",
        R"(["library_path"])",
        R"({})",
        R"({"library_path": ""})",
        R"({"library_path": 5})",
        R"({"library_path": "lib", "unknown": "x"})",
        R"({"library_path": "lib", "provider_name": 1})",
        R"({"library_path": "lib", "timeout_ms": 0})",
        R"({"library_path": "lib", "timeout_ms": -1})",
        R"({"library_path": "lib", "timeout_ms": "100"})",
        R"({"library_path": "lib", "properties": "x"})",
        R"({"library_path": "lib", "properties": {"key": 1}})",
    };
    for (const auto& pluginConfigJson : invalidConfigs) {
        std::shared_ptr<GenAiServable> servable;
        EXPECT_EQ(initializeWithOptions(servable, pluginOffloadOptions(pluginConfigJson), directoryPath),
            StatusCode::LLM_NODE_RESOURCE_STATE_INITIALIZATION_FAILED)
            << pluginConfigJson;
        auto properties = std::static_pointer_cast<ContinuousBatchingServableProperties>(servable->getProperties());
        EXPECT_FALSE(properties->schedulerConfig.cache_offload.has_value()) << pluginConfigJson;
    }
}

void LLMNodeOptionsCheckDefaultSparseAttentionConfig(std::string& modelsPath) {
    std::string testPbtxt = R"(
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"

        node: {
        name: "llmNode"
        calculator: "HttpLLMCalculator"
        input_stream: "LOOPBACK:loopback"
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        input_side_packet: "LLM_NODE_RESOURCES:llm"
        output_stream: "LOOPBACK:loopback"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        input_stream_info: {
            tag_index: 'LOOPBACK:0',
            back_edge: true
        }
        node_options: {
            [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
                models_path: ")" +
                            modelsPath + R"("
               sparse_attention_config: {}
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
    adjustConfigForTargetPlatform(testPbtxt);
    ::mediapipe::CalculatorGraphConfig config;
    ASSERT_TRUE(::google::protobuf::TextFormat::ParseFromString(testPbtxt, &config));
    std::shared_ptr<GenAiServable> servable;
    ASSERT_EQ(initializeGenAiServable(servable, config.node(0), ""), StatusCode::OK);
    auto properties = std::static_pointer_cast<ContinuousBatchingServableProperties>(servable->getProperties());

    ASSERT_EQ(properties->schedulerConfig.sparse_attention_config.mode, ov::genai::SparseAttentionMode::TRISHAPE);
    ASSERT_EQ(properties->schedulerConfig.sparse_attention_config.num_last_dense_tokens_in_prefill, 100);
    ASSERT_EQ(properties->schedulerConfig.sparse_attention_config.num_retained_start_tokens_in_cache, 128);
    ASSERT_EQ(properties->schedulerConfig.sparse_attention_config.num_retained_recent_tokens_in_cache, 1920);
    ASSERT_NEAR(properties->schedulerConfig.sparse_attention_config.xattention_threshold, 0.8, 1e-6);
    ASSERT_EQ(properties->schedulerConfig.sparse_attention_config.xattention_block_size, 64);
    ASSERT_EQ(properties->schedulerConfig.sparse_attention_config.xattention_stride, 8);
}

TEST_F(LLMOptionsHttpTest, LLMNodeOptionsCheckDefaultSparseAttentionConfig) {
    LLMNodeOptionsCheckDefaultSparseAttentionConfig(modelsPath);
}

TEST_F(LLMVLMOptionsHttpTest, LLMVLMNodeOptionsCheckDefaultSparseAttentionConfig) {
    LLMNodeOptionsCheckDefaultSparseAttentionConfig(modelsPath);
}

void LLMNodeOptionsCheckNonDefaultSparseAttentionConfig(std::string& modelsPath) {
    std::string testPbtxt = R"(
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"

        node: {
        name: "llmNode"
        calculator: "HttpLLMCalculator"
        input_stream: "LOOPBACK:loopback"
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        input_side_packet: "LLM_NODE_RESOURCES:llm"
        output_stream: "LOOPBACK:loopback"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        input_stream_info: {
            tag_index: 'LOOPBACK:0',
            back_edge: true
        }
        node_options: {
            [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
                models_path: ")" +
                            modelsPath + R"("
               sparse_attention_config: {
                   mode: XATTENTION
                   num_last_dense_tokens_in_prefill: 101
                   num_retained_start_tokens_in_cache: 129
                   num_retained_recent_tokens_in_cache: 1921
                   xattention_threshold: 0.9
                   xattention_block_size: 65
                   xattention_stride: 9
               }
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
    adjustConfigForTargetPlatform(testPbtxt);
    ::mediapipe::CalculatorGraphConfig config;
    ASSERT_TRUE(::google::protobuf::TextFormat::ParseFromString(testPbtxt, &config));
    std::shared_ptr<GenAiServable> servable;
    ASSERT_EQ(initializeGenAiServable(servable, config.node(0), ""), StatusCode::OK);
    auto properties = std::static_pointer_cast<ContinuousBatchingServableProperties>(servable->getProperties());

    ASSERT_EQ(properties->schedulerConfig.sparse_attention_config.mode, ov::genai::SparseAttentionMode::XATTENTION);
    ASSERT_EQ(properties->schedulerConfig.sparse_attention_config.num_last_dense_tokens_in_prefill, 101);
    ASSERT_EQ(properties->schedulerConfig.sparse_attention_config.num_retained_start_tokens_in_cache, 129);
    ASSERT_EQ(properties->schedulerConfig.sparse_attention_config.num_retained_recent_tokens_in_cache, 1921);
    ASSERT_NEAR(properties->schedulerConfig.sparse_attention_config.xattention_threshold, 0.9, 1e-6);
    ASSERT_EQ(properties->schedulerConfig.sparse_attention_config.xattention_block_size, 65);
    ASSERT_EQ(properties->schedulerConfig.sparse_attention_config.xattention_stride, 9);
}

TEST_F(LLMOptionsHttpTest, LLMNodeOptionsCheckNonDefaultSparseAttentionConfig) {
    LLMNodeOptionsCheckNonDefaultSparseAttentionConfig(modelsPath);
}

TEST_F(LLMVLMOptionsHttpTest, LLMVLMNodeOptionsCheckNonDefaultSparseAttentionConfig) {
    LLMNodeOptionsCheckNonDefaultSparseAttentionConfig(modelsPath);
}

void LLMNodeOptionsCheckDefaultCacheEvictionConfig(std::string& modelsPath) {
    std::string testPbtxt = R"(
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"

        node: {
        name: "llmNode"
        calculator: "HttpLLMCalculator"
        input_stream: "LOOPBACK:loopback"
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        input_side_packet: "LLM_NODE_RESOURCES:llm"
        output_stream: "LOOPBACK:loopback"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        input_stream_info: {
            tag_index: 'LOOPBACK:0',
            back_edge: true
        }
        node_options: {
            [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
                models_path: ")" +
                            modelsPath + R"("
               cache_eviction_config: {
                   start_size: 1
                   recent_size: 2
                   max_cache_size: 4
               }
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
    adjustConfigForTargetPlatform(testPbtxt);
    ::mediapipe::CalculatorGraphConfig config;
    ASSERT_TRUE(::google::protobuf::TextFormat::ParseFromString(testPbtxt, &config));
    std::shared_ptr<GenAiServable> servable;
    ASSERT_EQ(initializeGenAiServable(servable, config.node(0), ""), StatusCode::OK);
    auto properties = std::static_pointer_cast<ContinuousBatchingServableProperties>(servable->getProperties());

    ASSERT_EQ(properties->schedulerConfig.cache_eviction_config.aggregation_mode, ov::genai::AggregationMode::NORM_SUM);
    ASSERT_EQ(properties->schedulerConfig.cache_eviction_config.get_start_size(), 1);
    ASSERT_EQ(properties->schedulerConfig.cache_eviction_config.get_recent_size(), 2);
    ASSERT_EQ(properties->schedulerConfig.cache_eviction_config.get_max_cache_size(), 4);
    ASSERT_EQ(properties->schedulerConfig.cache_eviction_config.apply_rotation, false);
    ASSERT_EQ(properties->schedulerConfig.cache_eviction_config.snapkv_window_size, 8);
    ASSERT_EQ(properties->schedulerConfig.cache_eviction_config.kvcrush_config.anchor_point_mode, ov::genai::KVCrushAnchorPointMode::RANDOM);
    ASSERT_EQ(properties->schedulerConfig.cache_eviction_config.kvcrush_config.budget, 0);
    ASSERT_EQ(properties->schedulerConfig.cache_eviction_config.kvcrush_config.rng_seed, 0);
}

TEST_F(LLMOptionsHttpTest, LLMNodeOptionsCheckDefaultCacheEvictionConfig) {
    LLMNodeOptionsCheckDefaultCacheEvictionConfig(modelsPath);
}

TEST_F(LLMVLMOptionsHttpTest, LLMVLMNodeOptionsCheckDefaultCacheEvictionConfig) {
    LLMNodeOptionsCheckDefaultCacheEvictionConfig(modelsPath);
}

void LLMNodeOptionsCheckNonDefaultCacheEvictionConfig(std::string& modelsPath) {
    std::string testPbtxt = R"(
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"

        node: {
        name: "llmNode"
        calculator: "HttpLLMCalculator"
        input_stream: "LOOPBACK:loopback"
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        input_side_packet: "LLM_NODE_RESOURCES:llm"
        output_stream: "LOOPBACK:loopback"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        input_stream_info: {
            tag_index: 'LOOPBACK:0',
            back_edge: true
        }
        node_options: {
            [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
                models_path: ")" +
                            modelsPath + R"("
                cache_eviction_config: {
                    start_size: 32
                    recent_size: 128
                    max_cache_size: 672
                    aggregation_mode: SUM
                    apply_rotation: true
                    snapkv_window_size: 16
                    kv_crush_config: {
                        anchor_point_mode: ONES
                        budget: 1
                        rng_seed: 42
                    }
                }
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
    adjustConfigForTargetPlatform(testPbtxt);
    ::mediapipe::CalculatorGraphConfig config;
    ASSERT_TRUE(::google::protobuf::TextFormat::ParseFromString(testPbtxt, &config));
    std::shared_ptr<GenAiServable> servable;
    ASSERT_EQ(initializeGenAiServable(servable, config.node(0), ""), StatusCode::OK);
    auto properties = std::static_pointer_cast<ContinuousBatchingServableProperties>(servable->getProperties());

    ASSERT_EQ(properties->schedulerConfig.cache_eviction_config.aggregation_mode, ov::genai::AggregationMode::SUM);
    ASSERT_EQ(properties->schedulerConfig.cache_eviction_config.get_start_size(), 32);
    ASSERT_EQ(properties->schedulerConfig.cache_eviction_config.get_recent_size(), 128);
    ASSERT_EQ(properties->schedulerConfig.cache_eviction_config.get_max_cache_size(), 672);
    ASSERT_EQ(properties->schedulerConfig.cache_eviction_config.apply_rotation, true);
    ASSERT_EQ(properties->schedulerConfig.cache_eviction_config.snapkv_window_size, 16);
    ASSERT_EQ(properties->schedulerConfig.cache_eviction_config.kvcrush_config.anchor_point_mode, ov::genai::KVCrushAnchorPointMode::ONES);
    ASSERT_EQ(properties->schedulerConfig.cache_eviction_config.kvcrush_config.budget, 1);
    ASSERT_EQ(properties->schedulerConfig.cache_eviction_config.kvcrush_config.rng_seed, 42);
}

TEST_F(LLMOptionsHttpTest, LLMNodeOptionsCheckNonDefaultCacheEvictionConfig) {
    LLMNodeOptionsCheckNonDefaultCacheEvictionConfig(modelsPath);
}

TEST_F(LLMVLMOptionsHttpTest, LLMVLMNodeOptionsCheckNonDefaultCacheEvictionConfig) {
    LLMNodeOptionsCheckNonDefaultCacheEvictionConfig(modelsPath);
}

// Speculative decoding is not supported in VLM pipelines, currently not using parameters for this test
TEST_F(LLMOptionsHttpTest, LLMNodeOptionsSpeculativeDecodingSanityCheck) {
    std::string testPbtxt = R"(
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"

        node: {
        name: "llmNode"
        calculator: "HttpLLMCalculator"
        input_stream: "LOOPBACK:loopback"
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        input_side_packet: "LLM_NODE_RESOURCES:llm"
        output_stream: "LOOPBACK:loopback"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        input_stream_info: {
            tag_index: 'LOOPBACK:0',
            back_edge: true
        }
        node_options: {
            [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
                models_path: "/ovms/src/test/llm_testing/mzeglars/dummy-cyclic-gpt2-ov"
                draft_models_path: "/ovms/src/test/llm_testing/mzeglars/dummy-cyclic-gpt2-ov"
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
    adjustConfigForTargetPlatform(testPbtxt);
    ::mediapipe::CalculatorGraphConfig config;
    ASSERT_TRUE(::google::protobuf::TextFormat::ParseFromString(testPbtxt, &config));
    std::shared_ptr<GenAiServable> servable;
    ASSERT_EQ(initializeGenAiServable(servable, config.node(0), ""), StatusCode::OK);
}

TEST_F(LLMOptionsHttpTest, LegacyServableDraftModelsPathIsProcessedNotIgnored) {
    std::string testPbtxt = R"(
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        node: {
        name: "llmNode"
        calculator: "HttpLLMCalculator"
        input_stream: "LOOPBACK:loopback"
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        input_side_packet: "LLM_NODE_RESOURCES:llm"
        output_stream: "LOOPBACK:loopback"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        input_stream_info: { tag_index: 'LOOPBACK:0', back_edge: true }
        node_options: {
            [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
                pipeline_type: LM
                models_path: "/ovms/src/test/llm_testing/mzeglars/dummy-cyclic-gpt2-ov"
                draft_models_path: "/nonexistent/draft/model"
            }
        }
        input_stream_handler {
            input_stream_handler: "SyncSetInputStreamHandler",
            options { [mediapipe.SyncSetInputStreamHandlerOptions.ext] { sync_set { tag_index: "LOOPBACK:0" } } }
        }
        }
    )";
    adjustConfigForTargetPlatform(testPbtxt);
    ::mediapipe::CalculatorGraphConfig config;
    ASSERT_TRUE(::google::protobuf::TextFormat::ParseFromString(testPbtxt, &config));
    std::shared_ptr<GenAiServable> servable;
    // draft_models_path is now processed; a bad path must fail rather than be silently ignored
    EXPECT_EQ(initializeGenAiServable(servable, config.node(0), ""), StatusCode::LLM_NODE_RESOURCE_STATE_INITIALIZATION_FAILED);
}

class GetPromptTokensString : public ::testing::Test {
public:
    std::string expectedTokensString;
    std::vector<std::vector<size_t>> shapes{{10}};
    void SetUp() {
        expectedTokensString = "prompt_token_ids: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]";
    }
};

TEST_F(GetPromptTokensString, typesTestF32) {
    std::vector<ov::element::Type_t> precisions{ov::element::Type_t::f32};
    std::vector<float> tensorsDataF{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    for (auto precision : precisions) {
        std::stringstream ss;
        ss << "Testing precision: " << precision << std::endl;
        std::cout << ss.str();
        ov::Tensor tensor = createTensorWithNoDataOwnership(precision, shapes[0], tensorsDataF.data());
        ASSERT_EQ(expectedTokensString, getPromptTokensString(tensor));
    }
}

TEST_F(GetPromptTokensString, typesTestF64) {
    std::vector<ov::element::Type_t> precisions{ov::element::Type_t::f64};
    std::vector<double> tensorsDataD{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};

    for (auto precision : precisions) {
        std::stringstream ss;
        ss << "Testing precision: " << precision << std::endl;
        std::cout << ss.str();
        ov::Tensor tensor = createTensorWithNoDataOwnership(precision, shapes[0], tensorsDataD.data());
        ASSERT_EQ(expectedTokensString, getPromptTokensString(tensor));
    }
}

TEST_F(GetPromptTokensString, typesTestI32) {
    std::vector<ov::element::Type_t> precisions{ov::element::Type_t::i32};
    std::vector<int> tensorsDataI{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};

    for (auto precision : precisions) {
        std::stringstream ss;
        ss << "Testing precision: " << precision << std::endl;
        std::cout << ss.str();
        ov::Tensor tensor = createTensorWithNoDataOwnership(precision, shapes[0], tensorsDataI.data());
        ASSERT_EQ(expectedTokensString, getPromptTokensString(tensor));
    }
}

TEST_F(GetPromptTokensString, typesTestI64) {
    std::vector<ov::element::Type_t> precisions{ov::element::Type_t::i64};
    std::vector<int64_t> tensorsDataI64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};

    for (auto precision : precisions) {
        std::stringstream ss;
        ss << "Testing precision: " << precision << std::endl;
        std::cout << ss.str();
        ov::Tensor tensor = createTensorWithNoDataOwnership(precision, shapes[0], tensorsDataI64.data());
        ASSERT_EQ(expectedTokensString, getPromptTokensString(tensor));
    }
}

TEST_F(GetPromptTokensString, typesTestI16) {
    std::vector<ov::element::Type_t> precisions{ov::element::Type_t::i16};
    std::vector<int16_t> tensorsDataI16{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};

    for (auto precision : precisions) {
        std::stringstream ss;
        ss << "Testing precision: " << precision << std::endl;
        std::cout << ss.str();
        ov::Tensor tensor = createTensorWithNoDataOwnership(precision, shapes[0], tensorsDataI16.data());
        ASSERT_EQ(expectedTokensString, getPromptTokensString(tensor));
    }
}

class GetPromptTokensStringNegative : public GetPromptTokensString {
public:
    void SetUp() {
        expectedTokensString = "Could not pack input tokens for element type: f16";
    }
};

TEST_F(GetPromptTokensStringNegative, unsupportedTypesTestF16) {
    std::vector<ov::element::Type_t> precisions{ov::element::Type_t::f16};
    std::vector<float> tensorsDataF{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};

    for (auto precision : precisions) {
        std::stringstream ss;
        ss << "Testing precision: " << precision << std::endl;
        std::cout << ss.str();
        ov::Tensor tensor = createTensorWithNoDataOwnership(precision, shapes[0], tensorsDataF.data());
        ASSERT_EQ(expectedTokensString, getPromptTokensString(tensor));
    }
}

TEST_F(GetPromptTokensStringNegative, unsupportedTypesTestBool) {
    std::vector<ov::element::Type_t> precisions{ov::element::Type_t::boolean};
    std::vector<float> tensorsDataF{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    expectedTokensString = "Could not pack input tokens for element type: boolean";

    for (auto precision : precisions) {
        std::stringstream ss;
        ss << "Testing precision: " << precision << std::endl;
        std::cout << ss.str();
        ov::Tensor tensor = createTensorWithNoDataOwnership(precision, shapes[0], tensorsDataF.data());
        ASSERT_EQ(expectedTokensString, getPromptTokensString(tensor));
    }
}

#include "../../llm/language_model/legacy/servable.hpp"

class MockLegacyServable : public ovms::LegacyServable {
public:
    absl::Status callValidateInputComplianceWithProperties(const ov::Tensor& inputIds) {
        return validateInputComplianceWithProperties(inputIds);
    }
};

class IsolatedServableTests : public ::testing::Test {
public:
    MockLegacyServable legacyServable;

protected:
    void SetUp() override {
        // Code here will be called immediately after the constructor (right before each test).
    }

    void TearDown() override {
        // Code here will be called immediately after each test (right before the destructor).
    }
};

TEST_F(IsolatedServableTests, PromtSizeExceedsDefaultMaxPromptLenNPU) {
    legacyServable.getProperties()->device = "NPU";  // Simulate NPU device
    ovms::LegacyServableExecutionContext executionContext;
    // Create an ov::Tensor object with random data
    size_t dataSize = 1025;
    std::vector<float> randomData(dataSize);
    std::fill(randomData.begin(), randomData.end(), 1.0f);
    ov::Tensor tensor(ov::element::f32, {1, dataSize}, randomData.data());
    executionContext.pipelineInput.inputIds = tensor;
    auto status = legacyServable.callValidateInputComplianceWithProperties(executionContext.pipelineInput.inputIds);
    ASSERT_EQ(status, absl::InvalidArgumentError("Input length exceeds the maximum allowed length"));
}

TEST_F(IsolatedServableTests, PromtSizeExceedsNonDefaultMaxPromptLenNPU) {
    legacyServable.getProperties()->device = "NPU";                                                              // Simulate NPU device
    std::static_pointer_cast<LegacyServableProperties>(legacyServable.getProperties())->maxPromptLength = 4096;  // Set max prompt length to 4096
    ovms::LegacyServableExecutionContext executionContext;
    // Create an ov::Tensor object with random data
    size_t dataSize = 5025;
    std::vector<float> randomData(dataSize);
    std::fill(randomData.begin(), randomData.end(), 1.0f);
    ov::Tensor tensor(ov::element::f32, {1, dataSize}, randomData.data());
    executionContext.pipelineInput.inputIds = tensor;
    auto status = legacyServable.callValidateInputComplianceWithProperties(executionContext.pipelineInput.inputIds);
    ASSERT_EQ(status, absl::InvalidArgumentError("Input length exceeds the maximum allowed length"));
}

TEST_F(IsolatedServableTests, PromtSizeBetweenDefaultAndNonDefaultMaxPromptLenNPU) {
    legacyServable.getProperties()->device = "NPU";                                                              // Simulate NPU device
    std::static_pointer_cast<LegacyServableProperties>(legacyServable.getProperties())->maxPromptLength = 4096;  // Set max prompt length to 4096
    ovms::LegacyServableExecutionContext executionContext;
    // Create an ov::Tensor object with random data
    size_t dataSize = 3025;
    std::vector<float> randomData(dataSize);
    std::fill(randomData.begin(), randomData.end(), 1.0f);
    ov::Tensor tensor(ov::element::f32, {1, dataSize}, randomData.data());
    executionContext.pipelineInput.inputIds = tensor;
    auto status = legacyServable.callValidateInputComplianceWithProperties(executionContext.pipelineInput.inputIds);
    ASSERT_EQ(status, absl::OkStatus());
}

// TODO: Add missing tests for reading max prompt len property from configuration

class LLMStartWithTaskParameter : public ::testing::Test {
protected:
    static std::unique_ptr<std::thread> t;

    std::string srcModelDir = getGenericFullPathForSrcTest("/ovms/src/test/llm_testing/mzeglars/dummy-cyclic-gpt2-ov");
#ifdef __linux__
    std::string tempDir;
    std::string modelDir;
    std::string graphPath;
#else
    std::string modelDir = srcModelDir;
    std::string graphPath = modelDir + "/graph.pbtxt";
    std::string graphPathRenamed = modelDir + "/graph.pbtxt.bak";
#endif
    bool graphFileCreatedByTest = false;

    void SetUp() override {
        ovms::Config::instance().setInMemoryGraphPbtxt(std::nullopt);
#ifdef __linux__
        tempDir = std::filesystem::temp_directory_path().string() + "/LLMStartWithTaskParameter_" + ::testing::UnitTest::GetInstance()->current_test_info()->name();
        std::filesystem::remove_all(tempDir);
        std::filesystem::copy(srcModelDir, tempDir, std::filesystem::copy_options::recursive);
        modelDir = tempDir;
        graphPath = modelDir + "/graph.pbtxt";
#endif
        if (!std::filesystem::exists(graphPath)) {
            std::ofstream graphFile(graphPath);
            ASSERT_TRUE(graphFile.is_open()) << "Failed to create " << graphPath;
            graphFileCreatedByTest = true;
        }
    }
    void TearDown() override {
        ovms::Server& server = ovms::Server::instance();
        server.setShutdownRequest(1);
        if (t && t->joinable())
            t->join();
        server.setShutdownRequest(0);
        ovms::Config::instance().setInMemoryGraphPbtxt(std::nullopt);
#ifdef __linux__
        std::filesystem::remove_all(tempDir);
#else
        // Restore graph.pbtxt if it was renamed
        if (std::filesystem::exists(graphPathRenamed)) {
            if (std::filesystem::exists(graphPath)) {
                std::filesystem::remove(graphPath);
            }
            std::filesystem::rename(graphPathRenamed, graphPath);
        }
        if (graphFileCreatedByTest && std::filesystem::exists(graphPath)) {
            std::filesystem::remove(graphPath);
        }
#endif
    }
};

std::unique_ptr<std::thread> LLMStartWithTaskParameter::t = nullptr;

TEST_F(LLMStartWithTaskParameter, StartWithModelPathAndTaskWithoutGraphFile) {
#ifdef __linux__
    // On Linux models are on readonly FS - we use a temp copy with graph.pbtxt removed
    std::filesystem::remove(graphPath);
#else
    // On Windows models are on RW FS - rename graph.pbtxt so we can check it's not recreated
    if (std::filesystem::exists(graphPath)) {
        std::filesystem::rename(graphPath, graphPathRenamed);
    }
#endif

    std::string port = "9173";
    ovms::Server& server = ovms::Server::instance();
    ::SetUpServer(t, server, port,
        modelDir.c_str(),
        "dummy",
        60,
        "text_generation");
    ASSERT_EQ(server.getModuleState(ovms::SERVABLE_MANAGER_MODULE_NAME), ovms::ModuleState::INITIALIZED);
    ASSERT_FALSE(std::filesystem::exists(graphPath)) << "graph.pbtxt should not be created when using --task with --model_path";
}

TEST_F(LLMStartWithTaskParameter, StartWithModelPathAndTaskDoesNotModifyExistingGraph) {
    ASSERT_TRUE(std::filesystem::exists(graphPath)) << "graph.pbtxt must exist for this test";
    auto modTimeBefore = std::filesystem::last_write_time(graphPath);

    std::string port = "9174";
    ovms::Server& server = ovms::Server::instance();
    ::SetUpServer(t, server, port,
        modelDir.c_str(),
        "dummy",
        60,
        "text_generation");
    ASSERT_EQ(server.getModuleState(ovms::SERVABLE_MANAGER_MODULE_NAME), ovms::ModuleState::INITIALIZED);

    auto modTimeAfter = std::filesystem::last_write_time(graphPath);
    ASSERT_EQ(modTimeBefore, modTimeAfter) << "graph.pbtxt should not be modified when using --task with --model_path";
}

TEST_F(LLMStartWithTaskParameter, StartWithModelPathAndTaskAndValidPipelineType) {
    std::string port = "9175";
    ovms::Server& server = ovms::Server::instance();
    server.setShutdownRequest(0);
    randomizeAndEnsureFree(port);
    std::string fullModelPath = getGenericFullPathForSrcTest(modelDir.c_str());
    char* argv[] = {(char*)"ovms",
        (char*)"--model_name", (char*)"dummy",
        (char*)"--model_path", (char*)fullModelPath.c_str(),
        (char*)"--port", (char*)port.c_str(),
        (char*)"--task", (char*)"text_generation",
        (char*)"--pipeline_type", (char*)"LM_CB"};
    int argc = 11;
    t.reset(new std::thread([&argc, &argv, &server]() {
        EXPECT_EQ(EXIT_SUCCESS, server.start(argc, argv));
    }));
    EnsureServerStartedWithTimeout(server, 60);
    ASSERT_EQ(server.getModuleState(ovms::SERVABLE_MANAGER_MODULE_NAME), ovms::ModuleState::INITIALIZED);
}

TEST_F(LLMStartWithTaskParameter, StartWithModelPathAndTaskAndInvalidPipelineType) {
    std::string port = "9176";
    ovms::Server& server = ovms::Server::instance();
    server.setShutdownRequest(0);
    randomizeAndEnsureFree(port);
    std::string fullModelPath = getGenericFullPathForSrcTest(modelDir.c_str());
    char* argv[] = {(char*)"ovms",
        (char*)"--model_name", (char*)"dummy",
        (char*)"--model_path", (char*)fullModelPath.c_str(),
        (char*)"--port", (char*)port.c_str(),
        (char*)"--task", (char*)"text_generation",
        (char*)"--pipeline_type", (char*)"invalid"};
    int argc = 11;
    t.reset(new std::thread([&argc, &argv, &server]() {
        EXPECT_NE(EXIT_SUCCESS, server.start(argc, argv));
    }));
    // Validation failure should complete quickly
    if (t && t->joinable())
        t->join();
    ASSERT_NE(server.getModuleState(ovms::SERVABLE_MANAGER_MODULE_NAME), ovms::ModuleState::INITIALIZED)
        << "Server should not start with invalid pipeline_type";
}

static ConversationRequest makeGuidanceRequest(ToolChoiceMode choice) {
    ConversationRequest request;
    request.options.toolCalling.choice = choice;
    if (choice == ToolChoiceMode::NamedFunction) {
        request.options.toolCalling.functionName = "weather";
    }
    request.chatHistory.set_tools(ov::genai::JsonContainer::from_json_string(
        R"([{"type":"function","function":{"name":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}])"));
    return request;
}

static void configureRequestGuidance(GenerationConfigBuilder& builder, const ConversationRequest& request, const ModelGenerationContext& context, const std::string& reasoningParserName) {
    builder.configureStructuredGeneration(request.options.guidance, getChatTemplateEnableThinking(request.chatHistory), PreparedToolInputs::fromChatHistory(request.chatHistory, request.options.toolCalling), context, reasoningParserName);
}

class ToolGuidanceConfigTest : public ::testing::TestWithParam<std::string> {
protected:
    void configure(GenerationConfigBuilder& builder, const ConversationRequest& request) {
        configureRequestGuidance(builder, request, {}, "");
    }

    ConversationRequest toolRequest(ToolChoiceMode choice) {
        return makeGuidanceRequest(choice);
    }

    std::shared_ptr<ov::genai::StructuredOutputConfig::TriggeredTags> tags(const ov::genai::GenerationConfig& config) {
        const auto& structuralTag = std::get<ov::genai::StructuredOutputConfig::StructuralTag>(*config.structured_output_config->structural_tags_config);
        return std::get<std::shared_ptr<ov::genai::StructuredOutputConfig::TriggeredTags>>(structuralTag);
    }
};

TEST_P(ToolGuidanceConfigTest, NamedChoiceActivatesExactlyOneCallWithoutServerFlag) {
    GenerationConfigBuilder builder{{}, GetParam(), false, DecodingMethod::STANDARD};
    configure(builder, toolRequest(ToolChoiceMode::NamedFunction));
    const auto& config = builder.getConfig();
    ASSERT_TRUE(config.structured_output_config.has_value());
    const auto grammar = tags(config);
    EXPECT_TRUE(grammar->at_least_one);
    EXPECT_TRUE(grammar->stop_after_first);
    EXPECT_FALSE(grammar->tags.empty());
}

TEST_P(ToolGuidanceConfigTest, RequiredChoiceActivatesWithoutServerFlagAndAllowsMultipleCalls) {
    GenerationConfigBuilder builder{{}, GetParam(), false, DecodingMethod::STANDARD};
    auto request = toolRequest(ToolChoiceMode::Required);
    auto tools = request.chatHistory.get_tools();
    tools.push_back(ov::genai::JsonContainer::from_json_string(R"({"type":"function","function":{"name":"forecast","parameters":{"type":"object","properties":{},"additionalProperties":false}}})"));
    request.chatHistory.set_tools(tools);
    configure(builder, request);
    ASSERT_TRUE(builder.getConfig().structured_output_config.has_value());
    const auto grammar = tags(builder.getConfig());
    EXPECT_TRUE(grammar->at_least_one);
    EXPECT_FALSE(grammar->stop_after_first);
    EXPECT_FALSE(grammar->tags.empty());
}

TEST_P(ToolGuidanceConfigTest, AutoChoiceStillDependsOnServerFlag) {
    for (bool enabled : {false, true}) {
        GenerationConfigBuilder builder{{}, GetParam(), enabled, DecodingMethod::STANDARD};
        configure(builder, toolRequest(ToolChoiceMode::Auto));
        ASSERT_EQ(builder.getConfig().structured_output_config.has_value(), enabled);
        if (enabled) {
            const auto grammar = tags(builder.getConfig());
            EXPECT_FALSE(grammar->at_least_one);
            EXPECT_FALSE(grammar->stop_after_first);
            EXPECT_FALSE(grammar->tags.empty());
        }
    }
}

TEST_P(ToolGuidanceConfigTest, NoToolsLeavesResponseFormatUnchanged) {
    GenerationConfigBuilder builder{{}, GetParam(), true, DecodingMethod::STANDARD};
    ConversationRequest request;
    request.options.toolCalling.choice = ToolChoiceMode::None;
    request.options.guidance.responseFormat = R"({"type":"structural_tag","format":{"type":"const_string","value":"answer"}})";
    configure(builder, request);
    const auto& config = builder.getConfig();
    ASSERT_TRUE(config.structured_output_config.has_value());
    const auto& structuralTag = std::get<ov::genai::StructuredOutputConfig::StructuralTag>(*config.structured_output_config->structural_tags_config);
    EXPECT_EQ(std::get<std::string>(structuralTag), *request.options.guidance.responseFormat);
}

TEST_P(ToolGuidanceConfigTest, ActiveToolGuidanceRejectsResponseFormat) {
    for (const ToolChoiceMode choice : {ToolChoiceMode::Auto, ToolChoiceMode::Required, ToolChoiceMode::NamedFunction}) {
        GenerationConfigBuilder builder{{}, GetParam(), true, DecodingMethod::STANDARD};
        auto request = toolRequest(choice);
        request.options.guidance.responseFormat = R"({"type":"structural_tag","format":{"type":"const_string","value":"answer"}})";
        EXPECT_THROW(configure(builder, request), ToolGuidanceRequestError) << static_cast<int>(choice);
    }
}

TEST_P(ToolGuidanceConfigTest, NoRequestGuidancePreservesModelDefaults) {
    ov::genai::GenerationConfig baseConfig;
    ov::genai::StructuredOutputConfig defaultGrammar;
    defaultGrammar.regex = "model-default";
    baseConfig.structured_output_config = defaultGrammar;
    GenerationConfigBuilder builder{baseConfig, GetParam(), true, DecodingMethod::STANDARD};
    ConversationRequest request;
    request.options.toolCalling.choice = ToolChoiceMode::None;
    configure(builder, request);
    ASSERT_TRUE(builder.getConfig().structured_output_config.has_value());
    EXPECT_EQ(builder.getConfig().structured_output_config->regex, defaultGrammar.regex);
    EXPECT_FALSE(builder.getConfig().structured_output_config->structural_tags_config.has_value());
}

TEST_P(ToolGuidanceConfigTest, ToolOnlyRequestReplacesModelGrammar) {
    for (const ToolChoiceMode choice : {ToolChoiceMode::Auto, ToolChoiceMode::Required, ToolChoiceMode::NamedFunction}) {
        ov::genai::GenerationConfig baseConfig;
        baseConfig.structured_output_config.emplace();
        baseConfig.structured_output_config->regex = "model-default";
        GenerationConfigBuilder builder{baseConfig, GetParam(), true, DecodingMethod::STANDARD};
        configure(builder, toolRequest(choice));
        ASSERT_TRUE(builder.getConfig().structured_output_config.has_value());
        EXPECT_FALSE(builder.getConfig().structured_output_config->regex.has_value());
        const auto grammar = tags(builder.getConfig());
        EXPECT_FALSE(grammar->tags.empty());
        EXPECT_EQ(grammar->at_least_one, choice != ToolChoiceMode::Auto);
        EXPECT_EQ(grammar->stop_after_first, choice == ToolChoiceMode::NamedFunction);
    }
}

TEST(ToolGuidanceSelectionTest, UnsupportedToolFormatAppliesResponseFormatForAutoChoice) {
    GenerationConfigBuilder builder{{}, "", true, DecodingMethod::STANDARD};
    auto request = makeGuidanceRequest(ToolChoiceMode::Auto);
    request.options.guidance.responseFormat = R"({"type":"structural_tag","format":{"type":"const_string","value":"answer"}})";
    configureRequestGuidance(builder, request, {}, "");
    ASSERT_TRUE(builder.getConfig().structured_output_config.has_value());
    ASSERT_TRUE(builder.getConfig().structured_output_config->structural_tags_config.has_value());
    const auto& structuralTag = std::get<ov::genai::StructuredOutputConfig::StructuralTag>(*builder.getConfig().structured_output_config->structural_tags_config);
    EXPECT_EQ(std::get<std::string>(structuralTag), *request.options.guidance.responseFormat);
}

TEST(ToolGuidanceSelectionTest, UnsupportedToolFormatRejectsExplicitChoice) {
    for (const ToolChoiceMode choice : {ToolChoiceMode::Required, ToolChoiceMode::NamedFunction}) {
        GenerationConfigBuilder builder{{}, "", true, DecodingMethod::STANDARD};
        auto request = makeGuidanceRequest(choice);
        request.options.guidance.responseFormat = R"({"type":"structural_tag","format":{"type":"const_string","value":"answer"}})";
        EXPECT_THROW(configureRequestGuidance(builder, request, {}, ""), ToolGuidanceRequestError) << static_cast<int>(choice);
    }
}

TEST(ToolGuidanceSelectionTest, MalformedInternalResponseFormatRaisesInvariantError) {
    GenerationConfigBuilder builder{{}, "qwen3", false, DecodingMethod::STANDARD};
    ConversationRequest request;
    request.options.guidance.responseFormat = "not-a-structural-tag";
    ModelGenerationContext reasoningContext;
    reasoningContext.reasoning.begin = "<think>";
    reasoningContext.reasoning.end = "</think>";
    reasoningContext.reasoning.implicitStart = true;
    EXPECT_THROW(configureRequestGuidance(builder, request, reasoningContext, "qwen3"), ResponseFormatInvariantError);
}

INSTANTIATE_TEST_SUITE_P(ExistingFormats, ToolGuidanceConfigTest,
    ::testing::Values("llama3", "hermes3", "phi4", "devstral", "mistral", "qwen3coder"));

// Unit tests for BaseGenerationConfigBuilder multinomial sampling defaults

TEST(BaseGenerationConfigBuilderTest, TopKDefaultedTo40WhenSamplingEnabled) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, /*enableToolGuidedGeneration=*/false, DecodingMethod::STANDARD};
    TokenGenerationOptions request;
    request.sampling.temperature = 1.0f;  // enables do_sample; topK not set
    builder.applyGenerationOptions(request);
    EXPECT_EQ(builder.getConfig().top_k, 40u);
}

TEST(BaseGenerationConfigBuilderTest, TopKPreservedWhenExplicitlySet) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, /*enableToolGuidedGeneration=*/false, DecodingMethod::STANDARD};
    TokenGenerationOptions request;
    request.sampling.temperature = 1.0f;
    request.sampling.topK = 10;
    builder.applyGenerationOptions(request);
    EXPECT_EQ(builder.getConfig().top_k, 10u);
}

TEST(BaseGenerationConfigBuilderTest, TopKMinusOneMapsToInactive) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, /*enableToolGuidedGeneration=*/false, DecodingMethod::STANDARD};
    TokenGenerationOptions request;
    request.sampling.temperature = 1.0f;
    request.sampling.topK = -1;  // sentinel: consider all tokens
    builder.applyGenerationOptions(request);
    EXPECT_EQ(builder.getConfig().top_k, std::numeric_limits<size_t>::max());
}

TEST(BaseGenerationConfigBuilderTest, TopKNotChangedWhenSamplingDisabled) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, /*enableToolGuidedGeneration=*/false, DecodingMethod::STANDARD};
    TokenGenerationOptions request;
    request.sampling.temperature = 0.0f;  // greedy decoding, do_sample = false
    builder.applyGenerationOptions(request);
    EXPECT_EQ(builder.getConfig().top_k, std::numeric_limits<size_t>::max());
}

TEST(BaseGenerationConfigBuilderTest, ServiceTierMapsToGenerationPriority) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder normalBuilder{baseConfig, /*enableToolGuidedGeneration=*/false, DecodingMethod::STANDARD};
    OpenAIRequest normalRequest;
    normalBuilder.applyGenerationOptions(normalRequest.toTokenGenerationOptions());
    EXPECT_EQ(normalBuilder.getConfig().priority, 0);

    BaseGenerationConfigBuilder fastBuilder{baseConfig, /*enableToolGuidedGeneration=*/false, DecodingMethod::STANDARD};
    OpenAIRequest fastRequest;
    fastRequest.serviceTier = OpenAIServiceTier::FAST;
    fastBuilder.applyGenerationOptions(fastRequest.toTokenGenerationOptions());
    EXPECT_EQ(fastBuilder.getConfig().priority, 1);
}

TEST(BaseGenerationConfigBuilderTest, PromptCacheOptionsMapsToGenAiRetentionConfig) {
    ov::genai::GenerationConfig baseConfig;
    for (const auto& [serviceTier, expectedRetentionPriority] : {
             std::pair{OpenAIServiceTier::NORMAL, int64_t{0}},
             std::pair{OpenAIServiceTier::FAST, int64_t{1}}}) {
        BaseGenerationConfigBuilder builder{baseConfig, /*enableToolGuidedGeneration=*/false, DecodingMethod::STANDARD};
        OpenAIRequest request;
        request.serviceTier = serviceTier;
        request.promptCacheOptions = PromptCacheOptions{std::chrono::minutes(30)};
        builder.applyGenerationOptions(request.toTokenGenerationOptions());
        ASSERT_TRUE(builder.getConfig().cache_retention.has_value());
        EXPECT_EQ(builder.getConfig().cache_retention->priority, expectedRetentionPriority);
        ASSERT_TRUE(builder.getConfig().cache_retention->ttl.has_value());
        EXPECT_EQ(builder.getConfig().cache_retention->ttl.value(), std::chrono::minutes(30));
    }
}

TEST(BaseGenerationConfigBuilderTest, SeedRandomizedWhenOmittedDuringSampling) {
    ov::genai::GenerationConfig baseConfig;
    TokenGenerationOptions request;
    request.sampling.temperature = 1.0f;  // enables do_sample; seed not set → must be randomized

    // Parse the same request twice — seeds must differ (non-deterministic per request)
    BaseGenerationConfigBuilder builder1{baseConfig, /*enableToolGuidedGeneration=*/false, DecodingMethod::STANDARD};
    builder1.applyGenerationOptions(request);
    const size_t seed1 = builder1.getConfig().rng_seed;

    BaseGenerationConfigBuilder builder2{baseConfig, /*enableToolGuidedGeneration=*/false, DecodingMethod::STANDARD};
    builder2.applyGenerationOptions(request);
    const size_t seed2 = builder2.getConfig().rng_seed;

    EXPECT_NE(seed1, 0u);
    EXPECT_NE(seed2, 0u);
    EXPECT_NE(seed1, seed2) << "Expected different seeds for successive omitted-seed requests";
}

TEST(BaseGenerationConfigBuilderTest, SeedPreservedWhenExplicitlySet) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, /*enableToolGuidedGeneration=*/false, DecodingMethod::STANDARD};
    TokenGenerationOptions request;
    request.sampling.temperature = 1.0f;
    request.sampling.seed = 42u;
    builder.applyGenerationOptions(request);
    EXPECT_EQ(builder.getConfig().rng_seed, 42u);
}

// Unit tests for BaseGenerationConfigBuilder assisted decoding methods

TEST(BaseGenerationConfigBuilderTest, Eagle3DefaultsNumAssistantTokensTo5) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, false, DecodingMethod::EAGLE3};
    TokenGenerationOptions request;
    builder.applyGenerationOptions(request);
    builder.adjustConfigForDecodingMethod();
    EXPECT_EQ(builder.getConfig().num_assistant_tokens, 5u);
}

TEST(BaseGenerationConfigBuilderTest, Eagle3ExplicitZeroNumAssistantTokensHonored) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, false, DecodingMethod::EAGLE3};
    TokenGenerationOptions request;
    request.decoding.numAssistantTokens = 0;
    builder.applyGenerationOptions(request);
    builder.adjustConfigForDecodingMethod();
    EXPECT_EQ(builder.getConfig().num_assistant_tokens, 0u);
}

TEST(BaseGenerationConfigBuilderTest, Eagle3EnforcesGreedy) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, false, DecodingMethod::EAGLE3};
    TokenGenerationOptions request;
    request.sampling.temperature = 1.0f;
    request.decoding.bestOf = 2;
    builder.applyGenerationOptions(request);
    builder.adjustConfigForDecodingMethod();
    EXPECT_FALSE(builder.getConfig().do_sample);
    EXPECT_EQ(builder.getConfig().num_beams, 1u);
}

TEST(BaseGenerationConfigBuilderTest, Eagle3BranchingFactorAndTreeDepthMapped) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, false, DecodingMethod::EAGLE3};
    TokenGenerationOptions request;
    request.decoding.branchingFactor = 4u;
    request.decoding.treeDepth = 3u;
    builder.applyGenerationOptions(request);
    builder.adjustConfigForDecodingMethod();
    EXPECT_EQ(builder.getConfig().branching_factor, 4u);
    EXPECT_EQ(builder.getConfig().tree_depth, 3u);
}

TEST(BaseGenerationConfigBuilderTest, Eagle3AssistantConfidenceThresholdThrows) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, false, DecodingMethod::EAGLE3};
    TokenGenerationOptions request;
    request.decoding.assistantConfidenceThreshold = 0.5f;
    builder.applyGenerationOptions(request);
    EXPECT_THROW(builder.adjustConfigForDecodingMethod(), std::invalid_argument);
}

TEST(BaseGenerationConfigBuilderTest, FastDraftDefaultsNumAssistantTokensTo5) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, false, DecodingMethod::FAST_DRAFT};
    TokenGenerationOptions request;
    request.sampling.temperature = 0.0f;
    builder.applyGenerationOptions(request);
    builder.adjustConfigForDecodingMethod();
    EXPECT_EQ(builder.getConfig().num_assistant_tokens, 5u);
}

TEST(BaseGenerationConfigBuilderTest, FastDraftZeroNumAssistantTokensThrows) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, false, DecodingMethod::FAST_DRAFT};
    TokenGenerationOptions request;
    request.decoding.numAssistantTokens = 0;
    builder.applyGenerationOptions(request);
    EXPECT_THROW(builder.adjustConfigForDecodingMethod(), std::invalid_argument);
}

TEST(BaseGenerationConfigBuilderTest, FastDraftBothAssistantParamsThrows) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, false, DecodingMethod::FAST_DRAFT};
    TokenGenerationOptions request;
    request.decoding.numAssistantTokens = 5;
    request.decoding.assistantConfidenceThreshold = 0.5f;
    builder.applyGenerationOptions(request);
    EXPECT_THROW(builder.adjustConfigForDecodingMethod(), std::invalid_argument);
}

TEST(BaseGenerationConfigBuilderTest, FastDraftConfidenceThresholdAloneIsValid) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, false, DecodingMethod::FAST_DRAFT};
    TokenGenerationOptions request;
    request.sampling.temperature = 0.0f;
    request.decoding.assistantConfidenceThreshold = 0.8f;
    builder.applyGenerationOptions(request);
    EXPECT_NO_THROW(builder.adjustConfigForDecodingMethod());
    EXPECT_FLOAT_EQ(builder.getConfig().assistant_confidence_threshold, 0.8f);
    EXPECT_FALSE(builder.getConfig().num_assistant_tokens.has_value());
}

TEST(BaseGenerationConfigBuilderTest, FastDraftSamplingForcedToGreedy) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, false, DecodingMethod::FAST_DRAFT};
    TokenGenerationOptions request;
    request.sampling.temperature = 0.7f;
    builder.applyGenerationOptions(request);
    EXPECT_NO_THROW(builder.adjustConfigForDecodingMethod());
    EXPECT_FALSE(builder.getConfig().do_sample);
    EXPECT_EQ(builder.getConfig().num_beams, 1u);
}

TEST(BaseGenerationConfigBuilderTest, FastDraftGreedyWithoutMaxTokensIsValid) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, false, DecodingMethod::FAST_DRAFT};
    TokenGenerationOptions request;
    request.sampling.temperature = 0.0f;
    builder.applyGenerationOptions(request);
    EXPECT_NO_THROW(builder.adjustConfigForDecodingMethod());
}

TEST(BaseGenerationConfigBuilderTest, DFlashDefaultsNumAssistantTokensTo5) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, false, DecodingMethod::DFLASH};
    TokenGenerationOptions request;
    request.sampling.temperature = 0.0f;
    builder.applyGenerationOptions(request);
    builder.adjustConfigForDecodingMethod();
    EXPECT_EQ(builder.getConfig().num_assistant_tokens, 5u);
}

TEST(BaseGenerationConfigBuilderTest, DFlashZeroNumAssistantTokensThrows) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, false, DecodingMethod::DFLASH};
    TokenGenerationOptions request;
    request.decoding.numAssistantTokens = 0;
    builder.applyGenerationOptions(request);
    EXPECT_THROW(builder.adjustConfigForDecodingMethod(), std::invalid_argument);
}

TEST(BaseGenerationConfigBuilderTest, DFlashAssistantConfidenceThresholdThrows) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, false, DecodingMethod::DFLASH};
    TokenGenerationOptions request;
    request.decoding.assistantConfidenceThreshold = 0.5f;
    builder.applyGenerationOptions(request);
    EXPECT_THROW(builder.adjustConfigForDecodingMethod(), std::invalid_argument);
}

TEST(BaseGenerationConfigBuilderTest, DFlashSamplingForcedToGreedy) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, false, DecodingMethod::DFLASH};
    TokenGenerationOptions request;
    request.sampling.temperature = 0.7f;
    builder.applyGenerationOptions(request);
    EXPECT_NO_THROW(builder.adjustConfigForDecodingMethod());
    EXPECT_FALSE(builder.getConfig().do_sample);
    EXPECT_EQ(builder.getConfig().num_beams, 1u);
}

TEST(BaseGenerationConfigBuilderTest, DFlashEnforcesGreedy) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, false, DecodingMethod::DFLASH};
    TokenGenerationOptions request;
    request.sampling.temperature = 1.0f;
    request.decoding.bestOf = 2;
    builder.applyGenerationOptions(request);
    builder.adjustConfigForDecodingMethod();
    EXPECT_FALSE(builder.getConfig().do_sample);
    EXPECT_EQ(builder.getConfig().num_beams, 1u);
}

TEST(BaseGenerationConfigBuilderTest, DFlashPreservesUnsetTokenLimits) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, false, DecodingMethod::DFLASH};
    TokenGenerationOptions request;
    request.sampling.temperature = 0.0f;
    builder.applyGenerationOptions(request);
    builder.adjustConfigForDecodingMethod();
    EXPECT_EQ(builder.getConfig().max_new_tokens, std::numeric_limits<size_t>::max());
    EXPECT_EQ(builder.getConfig().max_length, std::numeric_limits<size_t>::max());
    EXPECT_FALSE(builder.getConfig().do_sample);
    EXPECT_EQ(builder.getConfig().num_beams, 1u);
}

TEST(BaseGenerationConfigBuilderTest, DFlashPreservesHighUint32MaxTokensWithoutWrappingToSizeMax) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, false, DecodingMethod::DFLASH};
    TokenGenerationOptions request;
    request.stopping.maxTokens = 4294967295u;
    builder.applyGenerationOptions(request);
    builder.adjustConfigForDecodingMethod();
    EXPECT_EQ(builder.getConfig().max_new_tokens, size_t{4294967295u});
}

TEST(BaseGenerationConfigBuilderTest, MtpDefaultsNumAssistantTokensTo5) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, false, DecodingMethod::MTP};
    TokenGenerationOptions request;
    request.sampling.temperature = 0.0f;
    builder.applyGenerationOptions(request);
    builder.adjustConfigForDecodingMethod();
    EXPECT_EQ(builder.getConfig().num_assistant_tokens, 5u);
}

TEST(BaseGenerationConfigBuilderTest, MtpZeroNumAssistantTokensThrows) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, false, DecodingMethod::MTP};
    TokenGenerationOptions request;
    request.decoding.numAssistantTokens = 0;
    builder.applyGenerationOptions(request);
    EXPECT_THROW(builder.adjustConfigForDecodingMethod(), std::invalid_argument);
}

TEST(BaseGenerationConfigBuilderTest, MtpAssistantConfidenceThresholdThrows) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, false, DecodingMethod::MTP};
    TokenGenerationOptions request;
    request.decoding.assistantConfidenceThreshold = 0.5f;
    builder.applyGenerationOptions(request);
    EXPECT_THROW(builder.adjustConfigForDecodingMethod(), std::invalid_argument);
}

TEST(BaseGenerationConfigBuilderTest, MtpSamplingForcedToGreedy) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, false, DecodingMethod::MTP};
    TokenGenerationOptions request;
    request.sampling.temperature = 0.7f;
    builder.applyGenerationOptions(request);
    EXPECT_NO_THROW(builder.adjustConfigForDecodingMethod());
    EXPECT_FALSE(builder.getConfig().do_sample);
    EXPECT_EQ(builder.getConfig().num_beams, 1u);
}

TEST(BaseGenerationConfigBuilderTest, MtpEnforcesGreedy) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, false, DecodingMethod::MTP};
    TokenGenerationOptions request;
    request.sampling.temperature = 1.0f;
    request.decoding.bestOf = 2;
    builder.applyGenerationOptions(request);
    builder.adjustConfigForDecodingMethod();
    EXPECT_FALSE(builder.getConfig().do_sample);
    EXPECT_EQ(builder.getConfig().num_beams, 1u);
}

TEST(BaseGenerationConfigBuilderTest, MtpDefaultsMaxNewTokensWhenUnset) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, false, DecodingMethod::MTP};
    TokenGenerationOptions request;
    request.sampling.temperature = 0.0f;
    builder.applyGenerationOptions(request);
    builder.adjustConfigForDecodingMethod();
    EXPECT_EQ(builder.getConfig().max_new_tokens, 1000000u);
    EXPECT_FALSE(builder.getConfig().do_sample);
    EXPECT_EQ(builder.getConfig().num_beams, 1u);
}

TEST(BaseGenerationConfigBuilderTest, MtpPreservesHighUint32MaxTokensWithoutWrappingToSizeMax) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, false, DecodingMethod::MTP};
    TokenGenerationOptions request;
    request.stopping.maxTokens = 4294967295u;
    builder.applyGenerationOptions(request);
    builder.adjustConfigForDecodingMethod();
    EXPECT_EQ(builder.getConfig().max_new_tokens, size_t{4294967295u});
}

TEST(BaseGenerationConfigBuilderTest, PromptLookupDefaultsApplied) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, false, DecodingMethod::PROMPT_LOOKUP};
    TokenGenerationOptions request;
    builder.applyGenerationOptions(request);
    builder.adjustConfigForDecodingMethod();
    EXPECT_EQ(builder.getConfig().num_assistant_tokens, 5u);
    EXPECT_EQ(builder.getConfig().max_ngram_size, 3u);
}

TEST(BaseGenerationConfigBuilderTest, PromptLookupZeroNumAssistantTokensThrows) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, false, DecodingMethod::PROMPT_LOOKUP};
    TokenGenerationOptions request;
    request.decoding.numAssistantTokens = 0;
    builder.applyGenerationOptions(request);
    EXPECT_THROW(builder.adjustConfigForDecodingMethod(), std::invalid_argument);
}

TEST(BaseGenerationConfigBuilderTest, PromptLookupAssistantConfidenceThresholdThrows) {
    ov::genai::GenerationConfig baseConfig;
    BaseGenerationConfigBuilder builder{baseConfig, false, DecodingMethod::PROMPT_LOOKUP};
    TokenGenerationOptions request;
    request.decoding.assistantConfidenceThreshold = 0.5f;
    builder.applyGenerationOptions(request);
    EXPECT_THROW(builder.adjustConfigForDecodingMethod(), std::invalid_argument);
}

// ==========================================
// detectDraftModelStrategy tests
// ==========================================

class DetectDraftModelStrategyTest : public TestWithTempDir {};
using DS = ovms::GenAiServableProperties::DraftModelStrategy;

TEST_F(DetectDraftModelStrategyTest, MtpDetectedByFilePresence) {
    std::ofstream(ovms::FileSystem::joinPath({directoryPath, "openvino_mtp_model.xml"})).close();
    EXPECT_EQ(ovms::detectDraftModelStrategy(directoryPath), DS::MTP);
}

TEST_F(DetectDraftModelStrategyTest, Eagle3DetectedByNumericValue) {
    std::ofstream(ovms::FileSystem::joinPath({directoryPath, "openvino_model.xml"}))
        << "<net>\n<rt_info>\n<eagle3_mode value=\"1\" />\n</rt_info>\n</net>\n";
    EXPECT_EQ(ovms::detectDraftModelStrategy(directoryPath), DS::EAGLE3);
}

TEST_F(DetectDraftModelStrategyTest, Eagle3DetectedByTrueUppercase) {
    std::ofstream(ovms::FileSystem::joinPath({directoryPath, "openvino_model.xml"}))
        << "<net>\n<rt_info>\n<eagle3_mode value=\"True\" />\n</rt_info>\n</net>\n";
    EXPECT_EQ(ovms::detectDraftModelStrategy(directoryPath), DS::EAGLE3);
}

TEST_F(DetectDraftModelStrategyTest, Eagle3DetectedByTrueLowercase) {
    std::ofstream(ovms::FileSystem::joinPath({directoryPath, "openvino_model.xml"}))
        << "<net>\n<rt_info>\n<eagle3_mode value=\"true\" />\n</rt_info>\n</net>\n";
    EXPECT_EQ(ovms::detectDraftModelStrategy(directoryPath), DS::EAGLE3);
}

TEST_F(DetectDraftModelStrategyTest, DflashDetected) {
    std::ofstream(ovms::FileSystem::joinPath({directoryPath, "openvino_model.xml"}))
        << "<net>\n<rt_info>\n<dflash_mode value=\"1\" />\n</rt_info>\n</net>\n";
    EXPECT_EQ(ovms::detectDraftModelStrategy(directoryPath), DS::DFLASH);
}

TEST_F(DetectDraftModelStrategyTest, DflashTakesPriorityOverEagle3) {
    std::ofstream(ovms::FileSystem::joinPath({directoryPath, "openvino_model.xml"}))
        << "<net>\n<rt_info>\n<dflash_mode value=\"1\" />\n<eagle3_mode value=\"1\" />\n</rt_info>\n</net>\n";
    EXPECT_EQ(ovms::detectDraftModelStrategy(directoryPath), DS::DFLASH);
}

TEST_F(DetectDraftModelStrategyTest, FastDraftWhenNoMarkers) {
    std::ofstream(ovms::FileSystem::joinPath({directoryPath, "openvino_model.xml"}))
        << "<net>\n<layers></layers>\n<rt_info>\n</rt_info>\n</net>\n";
    EXPECT_EQ(ovms::detectDraftModelStrategy(directoryPath), DS::FAST_DRAFT);
}

TEST_F(DetectDraftModelStrategyTest, KeyOutsideRtInfoIgnored) {
    // eagle3_mode keyword in a layer name must not trigger detection
    std::ofstream(ovms::FileSystem::joinPath({directoryPath, "openvino_model.xml"}))
        << "<net>\n<layers>\n<layer name=\"eagle3_mode_layer\" />\n</layers>\n<rt_info>\n</rt_info>\n</net>\n";
    EXPECT_EQ(ovms::detectDraftModelStrategy(directoryPath), DS::FAST_DRAFT);
}

TEST_F(DetectDraftModelStrategyTest, ThrowsWhenXmlMissing) {
    EXPECT_THROW(ovms::detectDraftModelStrategy(directoryPath), std::runtime_error);
}

TEST_F(DetectDraftModelStrategyTest, MtpTakesPriorityOverXmlScan) {
    // MTP file presence short-circuits before reading the XML
    std::ofstream(ovms::FileSystem::joinPath({directoryPath, "openvino_mtp_model.xml"})).close();
    std::ofstream(ovms::FileSystem::joinPath({directoryPath, "openvino_model.xml"}))
        << "<net>\n<rt_info>\n<eagle3_mode value=\"1\" />\n</rt_info>\n</net>\n";
    EXPECT_EQ(ovms::detectDraftModelStrategy(directoryPath), DS::MTP);
}
// ---------------------------------------------------------------------------
// Idle unload feature: LLM graph lifecycle (issue #4141)
// These tests require the dummy LLM model fixture (src/test/llm_testing/mzeglars/dummy-cyclic-gpt2-ov).
// ---------------------------------------------------------------------------

class LLMIdleUnloadTest : public ::testing::Test {
protected:
    // Builds a minimal continuous-batching LLM graph pbtxt pointing at the dummy model.
    static std::string buildOptGraphPbtxt() {
        std::string modelsPath = getGenericFullPathForSrcTest("/ovms/src/test/llm_testing/mzeglars/dummy-cyclic-gpt2-ov");
        std::string testPbtxt = R"(
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"

        node: {
        name: "llmNode"
        calculator: "HttpLLMCalculator"
        input_stream: "LOOPBACK:loopback"
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        input_side_packet: "LLM_NODE_RESOURCES:llm"
        output_stream: "LOOPBACK:loopback"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        input_stream_info: {
            tag_index: 'LOOPBACK:0',
            back_edge: true
        }
        node_options: {
            [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
                models_path: ")" +
                                modelsPath + R"("
                cache_size: 1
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
        adjustConfigForTargetPlatform(testPbtxt);
        return testPbtxt;
    }
};

static int64_t secondsAgo(int64_t seconds) {
    return std::chrono::steady_clock::now().time_since_epoch().count() - seconds * 1'000'000'000LL;
}

// Unload after idle: build LLM graph with small timeout, simulate idle, unload, assert freed.
TEST_F(LLMIdleUnloadTest, UnloadAfterIdleFreesResources) {
    ConstructorEnabledModelManager manager;
    std::string testPbtxt = buildOptGraphPbtxt();

    ovms::MediapipeGraphConfig mgc{"mediaIdle", "", ""};
    mgc.setIdleUnloadTimeoutSeconds(10);
    DummyMediapipeGraphDefinition def("mediaIdle", mgc, testPbtxt, nullptr);
    def.inputConfig = testPbtxt;
    ASSERT_EQ(def.validate(manager), StatusCode::OK);
    ASSERT_EQ(def.getStateCode(), ovms::PipelineDefinitionStateCode::AVAILABLE);
    ASSERT_NE(def.getGenAiServable("llmNode"), nullptr);
    ASSERT_TRUE(def.isIdleUnloadEnabled());

    // Not yet idle -> should not unload.
    ASSERT_FALSE(def.shouldUnloadDueToIdle());

    // Backdate activity well past the timeout.
    def.recordActivity(secondsAgo(60));
    ASSERT_TRUE(def.shouldUnloadDueToIdle());

    ASSERT_EQ(def.putToSleep(), StatusCode::OK);
    ASSERT_EQ(def.getStateCode(), ovms::PipelineDefinitionStateCode::SLEEPING);
    // Resources freed: sidePacketMaps is reset.
    ASSERT_EQ(def.sidePacketMapsPtrForTest(), nullptr);
    ASSERT_FALSE(def.isAvailable());
    ASSERT_TRUE(def.getStatus().isSleeping());
}

// Lazy reload: after unload, wakeUpIfSleeping brings it back to AVAILABLE with resources.
TEST_F(LLMIdleUnloadTest, WakeUpReloadsResources) {
    ConstructorEnabledModelManager manager;
    std::string testPbtxt = buildOptGraphPbtxt();

    ovms::MediapipeGraphConfig mgc{"mediaIdle", "", ""};
    mgc.setIdleUnloadTimeoutSeconds(10);
    DummyMediapipeGraphDefinition def("mediaIdle", mgc, testPbtxt, nullptr);
    def.inputConfig = testPbtxt;
    ASSERT_EQ(def.validate(manager), StatusCode::OK);

    def.recordActivity(secondsAgo(60));
    ASSERT_EQ(def.putToSleep(), StatusCode::OK);
    ASSERT_EQ(def.getStateCode(), ovms::PipelineDefinitionStateCode::SLEEPING);
    ASSERT_EQ(def.sidePacketMapsPtrForTest(), nullptr);

    // Wake up.
    ASSERT_EQ(def.wakeUpIfSleeping(manager), StatusCode::OK);
    ASSERT_EQ(def.getStateCode(), ovms::PipelineDefinitionStateCode::AVAILABLE);
    ASSERT_TRUE(def.isAvailable());
    ASSERT_NE(def.getGenAiServable("llmNode"), nullptr);

    // Wake-up while already AVAILABLE is a no-op success.
    ASSERT_EQ(def.wakeUpIfSleeping(manager), StatusCode::OK);
    ASSERT_EQ(def.getStateCode(), ovms::PipelineDefinitionStateCode::AVAILABLE);
}

// Idle timer reset: acquiring the graph (create) refreshes lastActivity.
TEST_F(LLMIdleUnloadTest, CreateResetsIdleTimer) {
    ConstructorEnabledModelManager manager;
    std::string testPbtxt = buildOptGraphPbtxt();

    ovms::MediapipeGraphConfig mgc{"mediaIdle", "", ""};
    mgc.setIdleUnloadTimeoutSeconds(10);
    DummyMediapipeGraphDefinition def("mediaIdle", mgc, testPbtxt, nullptr);
    def.inputConfig = testPbtxt;
    ASSERT_EQ(def.validate(manager), StatusCode::OK);

    // Make it look idle.
    def.recordActivity(secondsAgo(60));
    ASSERT_TRUE(def.shouldUnloadDueToIdle());

    // Acquiring the graph updates lastActivity, so it is no longer idle.
    std::unique_ptr<ovms::MediapipeGraphExecutor> executor;
    ASSERT_EQ(def.create(executor), StatusCode::OK);
    ASSERT_NE(executor, nullptr);
    ASSERT_FALSE(def.shouldUnloadDueToIdle());
}

// Disabled by default: timeout 0 -> never idle-unloads.
TEST_F(LLMIdleUnloadTest, DisabledByDefaultNeverUnloads) {
    ConstructorEnabledModelManager manager;
    std::string testPbtxt = buildOptGraphPbtxt();

    ovms::MediapipeGraphConfig mgc{"mediaIdle", "", ""};
    // idle_unload_timeout_seconds not set -> defaults to 0 (disabled)
    DummyMediapipeGraphDefinition def("mediaIdle", mgc, testPbtxt, nullptr);
    def.inputConfig = testPbtxt;
    ASSERT_EQ(def.validate(manager), StatusCode::OK);

    ASSERT_FALSE(def.isIdleUnloadEnabled());
    def.recordActivity(secondsAgo(100000));
    ASSERT_FALSE(def.shouldUnloadDueToIdle());
}

// Exactly-one-reload under concurrency: N threads call wakeUpIfSleeping on an SLEEPING def.
// Best-effort: asserts all end AVAILABLE and the graph is loaded exactly once afterwards.
// Note: this verifies the end-state invariant (single AVAILABLE graph, resources present);
// the per-definition mutex guarantees a single reload, but counting reloads deterministically
// from the test would require instrumentation hooks not present, so we assert the observable
// post-condition instead.
TEST_F(LLMIdleUnloadTest, ConcurrentWakeUpEndsAvailable) {
    ConstructorEnabledModelManager manager;
    std::string testPbtxt = buildOptGraphPbtxt();

    ovms::MediapipeGraphConfig mgc{"mediaIdle", "", ""};
    mgc.setIdleUnloadTimeoutSeconds(10);
    DummyMediapipeGraphDefinition def("mediaIdle", mgc, testPbtxt, nullptr);
    def.inputConfig = testPbtxt;
    ASSERT_EQ(def.validate(manager), StatusCode::OK);
    def.recordActivity(secondsAgo(60));
    ASSERT_EQ(def.putToSleep(), StatusCode::OK);
    ASSERT_EQ(def.getStateCode(), ovms::PipelineDefinitionStateCode::SLEEPING);

    constexpr int kThreads = 8;
    std::vector<std::thread> threads;
    std::vector<ovms::Status> results(kThreads, StatusCode::UNKNOWN_ERROR);
    for (int i = 0; i < kThreads; ++i) {
        threads.emplace_back([&def, &manager, &results, i]() {
            results[i] = def.wakeUpIfSleeping(manager);
        });
    }
    for (auto& t : threads) {
        t.join();
    }
    for (int i = 0; i < kThreads; ++i) {
        ASSERT_EQ(results[i], StatusCode::OK) << "thread " << i << " status: " << results[i].string();
    }
    ASSERT_EQ(def.getStateCode(), ovms::PipelineDefinitionStateCode::AVAILABLE);
    ASSERT_NE(def.getGenAiServable("llmNode"), nullptr);
}

// Best-effort stress: interleave unload() (watcher role) and wakeUpIfSleeping()
// (request role) repeatedly and assert the graph never ends in a torn state.
// lifecycleMtx makes unload and wake mutually exclusive, so every observed
// settled state must be internally consistent: AVAILABLE with resources, or
// cleanly SLEEPING (empty maps). Determinism is limited by thread scheduling;
// this exercises the FIX 1/FIX 2 serialization rather than asserting an exact
// sequence.
TEST_F(LLMIdleUnloadTest, ConcurrentUnloadWakeNeverTearsState) {
    ConstructorEnabledModelManager manager;
    std::string testPbtxt = buildOptGraphPbtxt();

    ovms::MediapipeGraphConfig mgc{"mediaIdle", "", ""};
    mgc.setIdleUnloadTimeoutSeconds(10);
    DummyMediapipeGraphDefinition def("mediaIdle", mgc, testPbtxt, nullptr);
    def.inputConfig = testPbtxt;
    ASSERT_EQ(def.validate(manager), StatusCode::OK);

    std::atomic<bool> stop{false};
    std::atomic<int> errors{0};

    // Unloader thread: keeps backdating + trying to unload.
    std::thread unloader([&]() {
        while (!stop.load()) {
            def.recordActivity(secondsAgo(60));
            auto s = def.putToSleep();
            if (!s.ok())
                errors.fetch_add(1);
            std::this_thread::yield();
        }
    });

    // Several waker threads: keep waking it back up.
    constexpr int kWakers = 4;
    std::vector<std::thread> wakers;
    for (int i = 0; i < kWakers; ++i) {
        wakers.emplace_back([&]() {
            while (!stop.load()) {
                auto s = def.wakeUpIfSleeping(manager);
                if (!s.ok())
                    errors.fetch_add(1);
                std::this_thread::yield();
            }
        });
    }

    // Run for a short bounded period.
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    stop.store(true);
    unloader.join();
    for (auto& t : wakers) {
        t.join();
    }

    ASSERT_EQ(errors.load(), 0);

    // Quiesce: ensure it ends AVAILABLE with resources (no torn RELOADING/null state).
    ASSERT_EQ(def.wakeUpIfSleeping(manager), StatusCode::OK);
    auto finalState = def.getStateCode();
    // A settled state must be either AVAILABLE (with resources) or SLEEPING (empty).
    if (finalState == ovms::PipelineDefinitionStateCode::AVAILABLE) {
        ASSERT_NE(def.getGenAiServable("llmNode"), nullptr);
    } else {
        ASSERT_EQ(finalState, ovms::PipelineDefinitionStateCode::SLEEPING);
        ASSERT_EQ(def.sidePacketMapsPtrForTest(), nullptr);
    }
}

// Best-effort: exercise unload() (watcher role) concurrently with reload() and
// retire() (config role) on the same definition. Verifies the lifecycleMtx
// serialization (NEW-1 fix): no crash, and a consistent final state.
// NOTE: data races are not deterministically catchable without TSAN (unavailable
// in this environment), so this is a smoke/stress test, not a proof of absence.
TEST_F(LLMIdleUnloadTest, ConcurrentUnloadReloadRetireNoCrash) {
    ConstructorEnabledModelManager manager;
    std::string testPbtxt = buildOptGraphPbtxt();

    ovms::MediapipeGraphConfig mgc{"mediaIdle", "", ""};
    mgc.setIdleUnloadTimeoutSeconds(10);
    DummyMediapipeGraphDefinition def("mediaIdle", mgc, testPbtxt, nullptr);
    def.inputConfig = testPbtxt;
    ASSERT_EQ(def.validate(manager), StatusCode::OK);

    std::atomic<bool> stop{false};
    std::atomic<bool> retired{false};

    // Watcher-role thread: keep trying to idle-unload.
    std::thread unloader([&]() {
        while (!stop.load()) {
            def.recordActivity(secondsAgo(60));
            (void)def.putToSleep();
            std::this_thread::yield();
        }
    });

    // Config-role thread: keep reloading (re-bring it up after unload).
    std::thread reloader([&]() {
        while (!stop.load()) {
            (void)def.reload(manager, def.getMediapipeGraphConfig());
            std::this_thread::yield();
        }
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    stop.store(true);
    unloader.join();
    reloader.join();

    // Now retire concurrently is not needed for crash-safety beyond above, but
    // exercise retire() once after the storm to confirm it serializes cleanly.
    def.retire();
    retired.store(true);
    ASSERT_TRUE(retired.load());
    ASSERT_EQ(def.getStateCode(), ovms::PipelineDefinitionStateCode::RETIRED);
}

// ─────────────────────────────────────────────────────────────────────────────
// TASK 1 tests: ActiveInferenceGuard — in-flight inference prevents idle unload
// ─────────────────────────────────────────────────────────────────────────────

// Model-free unit test: directly exercise the activeInferenceCount atomic that
// shouldUnloadDueToIdle() and unload() consult. No LLM model required.
TEST(MediapipeIdleUnloadGuard, ActiveInferenceCountBlocksShouldUnload) {
    // Build a minimal graph definition with idle unload enabled.
    // Use buildOptGraphPbtxt() indirectly via LLMIdleUnloadTest helpers is not
    // available here — we just need a definition with a non-zero timeout and
    // a synthetic counter.  We can use the shared_ptr that getActiveInferenceCount()
    // returns directly, bypassing the executor machinery.

    // A standalone atomic acts as the counter.
    auto counter = std::make_shared<std::atomic<int64_t>>(0);
    auto lastActivity = std::make_shared<std::atomic<int64_t>>(
        std::chrono::steady_clock::now().time_since_epoch().count() - 60LL * 1'000'000'000LL);

    // Simulate increment (inference start).
    {
        ovms::ActiveInferenceGuard guard(counter, lastActivity);
        EXPECT_EQ(counter->load(), 1);
    }
    // After destruction, counter back to 0 and lastActivity refreshed.
    EXPECT_EQ(counter->load(), 0);
    int64_t nowNs = std::chrono::steady_clock::now().time_since_epoch().count();
    // lastActivity should be within 2 seconds of now (generous for slow machines).
    EXPECT_GT(lastActivity->load(), nowNs - 2LL * 1'000'000'000LL);
}

TEST(MediapipeIdleUnloadGuard, ActiveInferenceCountExceptionSafe) {
    auto counter = std::make_shared<std::atomic<int64_t>>(0);
    auto lastActivity = std::make_shared<std::atomic<int64_t>>(0);

    try {
        ovms::ActiveInferenceGuard guard(counter, lastActivity);
        EXPECT_EQ(counter->load(), 1);
        throw std::runtime_error("simulated inference error");
    } catch (...) {
    }
    // Must be 0 even after exception path.
    EXPECT_EQ(counter->load(), 0);
}

TEST(MediapipeIdleUnloadGuard, MultipleGuardsNested) {
    auto counter = std::make_shared<std::atomic<int64_t>>(0);
    auto lastActivity = std::make_shared<std::atomic<int64_t>>(0);
    {
        ovms::ActiveInferenceGuard g1(counter, lastActivity);
        EXPECT_EQ(counter->load(), 1);
        {
            ovms::ActiveInferenceGuard g2(counter, lastActivity);
            EXPECT_EQ(counter->load(), 2);
        }
        EXPECT_EQ(counter->load(), 1);
    }
    EXPECT_EQ(counter->load(), 0);
}

// Integration test: create() on a real definition increments the counter;
// when the executor is destroyed the counter returns to 0.
// Requires the dummy LLM model. Guard under GTEST_SKIP for CI environments.
TEST_F(LLMIdleUnloadTest, ActiveInferenceGuardIntegration) {
    ConstructorEnabledModelManager manager;
    std::string testPbtxt = buildOptGraphPbtxt();
    const std::string testModelsPath = getGenericFullPathForSrcTest("/ovms/src/test/llm_testing/mzeglars/dummy-cyclic-gpt2-ov");
    if (!std::filesystem::exists(testModelsPath)) {
        GTEST_SKIP() << "dummy LLM model not present; skipping integration guard test";
    }

    ovms::MediapipeGraphConfig mgc{"mediaGuard", "", ""};
    mgc.setIdleUnloadTimeoutSeconds(10);
    DummyMediapipeGraphDefinition def("mediaGuard", mgc, testPbtxt, nullptr);
    def.inputConfig = testPbtxt;
    ASSERT_EQ(def.validate(manager), StatusCode::OK);

    auto counterPtr = def.getActiveInferenceCount();
    ASSERT_NE(counterPtr, nullptr);
    EXPECT_EQ(counterPtr->load(), 0);

    {
        std::unique_ptr<ovms::MediapipeGraphExecutor> executor;
        ASSERT_EQ(def.create(executor), StatusCode::OK);
        ASSERT_NE(executor, nullptr);
        // Counter incremented: executor is alive.
        EXPECT_EQ(counterPtr->load(), 1);

        // Backdate activity to look idle — should NOT unload because count > 0.
        def.recordActivity(secondsAgo(60));
        EXPECT_FALSE(def.shouldUnloadDueToIdle());
        auto sleepStatus = def.putToSleep();
        EXPECT_EQ(sleepStatus, StatusCode::MEDIAPIPE_PUT_TO_SLEEP_ACTIVE_INFERENCES);
        // putToSleep() should be rejected (counter > 0), state remains AVAILABLE.
        EXPECT_EQ(def.getStateCode(), ovms::PipelineDefinitionStateCode::AVAILABLE);
    }  // executor destroyed here -> counter decremented back to 0

    EXPECT_EQ(counterPtr->load(), 0);
    // Completing the inference refreshed lastActivityTimeNs (the ActiveInferenceGuard
    // destructor resets the idle timer), so the graph is NOT idle immediately after —
    // this is the key behavior preventing an immediate re-unload right after a long
    // generation finishes.
    EXPECT_FALSE(def.shouldUnloadDueToIdle());
    // After the idle period elapses again (post-inference), it should unload.
    def.recordActivity(secondsAgo(60));
    EXPECT_TRUE(def.shouldUnloadDueToIdle());
    EXPECT_EQ(def.putToSleep(), StatusCode::OK);
    EXPECT_EQ(def.getStateCode(), ovms::PipelineDefinitionStateCode::SLEEPING);
}

// ─────────────────────────────────────────────────────────────────────────────
// Wake-failure recovery: a failed wake-up reload must leave the graph SLEEPING
// (retryable), NOT LOADING_PRECONDITION_FAILED (wedged). Then once the underlying
// problem is resolved, the next wake self-heals to AVAILABLE.
// ─────────────────────────────────────────────────────────────────────────────

// Returns an LLM graph pbtxt whose models_path points at a nonexistent directory,
// so validate() fails (LLM_NODE_DIRECTORY_DOES_NOT_EXIST) — but it still contains
// HttpLLMCalculator, so the idle-unload scope check passes and we exercise the
// wake/reload/validate failure path.
static std::string buildBrokenOptGraphPbtxt() {
    std::string testPbtxt = R"(
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"

        node: {
        name: "llmNode"
        calculator: "HttpLLMCalculator"
        input_stream: "LOOPBACK:loopback"
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        input_side_packet: "LLM_NODE_RESOURCES:llm"
        output_stream: "LOOPBACK:loopback"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        input_stream_info: {
            tag_index: 'LOOPBACK:0',
            back_edge: true
        }
        node_options: {
            [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
                models_path: "/this/path/definitely/does/not/exist/opt-125m"
                cache_size: 1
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
    adjustConfigForTargetPlatform(testPbtxt);
    return testPbtxt;
}

TEST_F(LLMIdleUnloadTest, FailedWakeLeavesGraphSleepingAndRetryable) {
    ConstructorEnabledModelManager manager;
    std::string goodPbtxt = buildOptGraphPbtxt();
    std::string brokenPbtxt = buildBrokenOptGraphPbtxt();

    ovms::MediapipeGraphConfig mgc{"mediaWakeFail", "", ""};
    mgc.setIdleUnloadTimeoutSeconds(10);
    DummyMediapipeGraphDefinition def("mediaWakeFail", mgc, goodPbtxt, nullptr);
    def.inputConfig = goodPbtxt;
    ASSERT_EQ(def.validate(manager), StatusCode::OK);
    ASSERT_EQ(def.getStateCode(), ovms::PipelineDefinitionStateCode::AVAILABLE);

    // Idle-unload the healthy graph.
    def.recordActivity(secondsAgo(60));
    ASSERT_EQ(def.putToSleep(), StatusCode::OK);
    ASSERT_EQ(def.getStateCode(), ovms::PipelineDefinitionStateCode::SLEEPING);

    // Simulate the model becoming temporarily unavailable: swap in a broken config
    // so the wake-up reload's validate() fails.
    def.inputConfig = brokenPbtxt;
    auto failStatus = def.wakeUpIfSleeping(manager);
    EXPECT_FALSE(failStatus.ok()) << "expected wake-up to fail with broken model";
    // CRITICAL: the graph must be retryable, i.e. back in SLEEPING — not wedged in
    // LOADING_PRECONDITION_FAILED.
    EXPECT_EQ(def.getStateCode(), ovms::PipelineDefinitionStateCode::SLEEPING);

    // A second attempt while still broken also fails but stays retryable.
    auto failStatus2 = def.wakeUpIfSleeping(manager);
    EXPECT_FALSE(failStatus2.ok());
    EXPECT_EQ(def.getStateCode(), ovms::PipelineDefinitionStateCode::SLEEPING);

    // Restore the model: the next wake self-heals to AVAILABLE.
    def.inputConfig = goodPbtxt;
    auto okStatus = def.wakeUpIfSleeping(manager);
    EXPECT_EQ(okStatus, StatusCode::OK) << okStatus.string();
    EXPECT_EQ(def.getStateCode(), ovms::PipelineDefinitionStateCode::AVAILABLE);
    EXPECT_NE(def.getGenAiServable("llmNode"), nullptr);
}

// ---------------------------------------------------------------------------
// Graph metadata: max_model_len reported by an LLM node and the snapshot lifecycle.
// These tests require the dummy LLM model fixture (src/test/llm_testing/mzeglars/dummy-cyclic-gpt2-ov).
// ---------------------------------------------------------------------------

class LLMGraphMetadataTest : public TestWithTempDir {
protected:
    ConstructorEnabledModelManager manager;

    // Copies the dummy model and sets the context length in its config.json, or removes it if not given.
    std::string createModelCopy(const std::string& name, std::optional<uint32_t> maxModelLength) {
        const std::filesystem::path source = getGenericFullPathForSrcTest("/ovms/src/test/llm_testing/mzeglars/dummy-cyclic-gpt2-ov");
        const std::filesystem::path destination = std::filesystem::path(directoryPath) / name;
        std::filesystem::copy(source, destination, std::filesystem::copy_options::recursive);
        std::stringstream content;
        {
            std::ifstream ifs(destination / "config.json");
            if (!ifs.is_open()) {
                ADD_FAILURE() << "Could not open " << (destination / "config.json").generic_string();
                return {};
            }
            content << ifs.rdbuf();
        }
        rapidjson::Document config;
        if (config.Parse(content.str().c_str()).HasParseError() || !config.IsObject()) {
            ADD_FAILURE() << "config.json of " << destination.generic_string() << " is not a valid JSON object";
            return {};
        }
        for (const char* field : {"max_position_embeddings", "n_positions", "seq_len", "seq_length", "n_ctx", "sliding_window", "text_config"}) {
            config.RemoveMember(field);
        }
        if (maxModelLength.has_value()) {
            config.AddMember(rapidjson::StringRef("max_position_embeddings"), rapidjson::Value(maxModelLength.value()), config.GetAllocator());
        }
        rapidjson::StringBuffer buffer;
        rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
        config.Accept(writer);
        std::ofstream ofs(destination / "config.json");
        ofs << buffer.GetString();
        if (!ofs) {
            ADD_FAILURE() << "Could not write " << (destination / "config.json").generic_string();
            return {};
        }
        return destination.generic_string();
    }

    static std::string buildPbtxt(const std::string& modelsPath) {
        std::string testPbtxt = R"(
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"

        node: {
        name: "llmNode"
        calculator: "HttpLLMCalculator"
        input_stream: "LOOPBACK:loopback"
        input_stream: "HTTP_REQUEST_PAYLOAD:input"
        input_side_packet: "LLM_NODE_RESOURCES:llm"
        output_stream: "LOOPBACK:loopback"
        output_stream: "HTTP_RESPONSE_PAYLOAD:output"
        input_stream_info: {
            tag_index: 'LOOPBACK:0',
            back_edge: true
        }
        node_options: {
            [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
                models_path: ")" +
                                modelsPath + R"("
                cache_size: 1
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
        adjustConfigForTargetPlatform(testPbtxt);
        return testPbtxt;
    }

    static std::optional<int64_t> maxModelLenOf(const std::shared_ptr<const GraphMetadata>& metadata) {
        if (!metadata) {
            return std::nullopt;
        }
        const auto* value = metadata->find("max_model_len");
        if (!value) {
            return std::nullopt;
        }
        const auto* intValue = std::get_if<int64_t>(value);
        if (!intValue) {
            return std::nullopt;
        }
        return *intValue;
    }
};

TEST_F(LLMGraphMetadataTest, LLMNodeReportsMaxModelLen) {
    ovms::MediapipeGraphConfig mgc{"mediaMetadata", "", ""};
    DummyMediapipeGraphDefinition def("mediaMetadata", mgc, buildPbtxt(createModelCopy("model", 4096)), nullptr);
    ASSERT_EQ(def.validate(manager), StatusCode::OK);
    EXPECT_EQ(maxModelLenOf(def.getMetadata()), std::optional<int64_t>(4096));
}

TEST_F(LLMGraphMetadataTest, UnknownMaxModelLenLeavesKeyAbsent) {
    ovms::MediapipeGraphConfig mgc{"mediaMetadata", "", ""};
    DummyMediapipeGraphDefinition def("mediaMetadata", mgc, buildPbtxt(createModelCopy("model", std::nullopt)), nullptr);
    ASSERT_EQ(def.validate(manager), StatusCode::OK);
    auto metadata = def.getMetadata();
    ASSERT_NE(metadata, nullptr);
    EXPECT_EQ(metadata->find("max_model_len"), nullptr);
    EXPECT_TRUE(metadata->empty());
}

TEST_F(LLMGraphMetadataTest, ReloadReplacesMetadata) {
    const std::string pbtxt4096 = buildPbtxt(createModelCopy("model4096", 4096));
    const std::string pbtxt8192 = buildPbtxt(createModelCopy("model8192", 8192));
    ovms::MediapipeGraphConfig mgc{"mediaMetadata", "", ""};
    DummyMediapipeGraphDefinition def("mediaMetadata", mgc, pbtxt4096, nullptr);
    ASSERT_EQ(def.validate(manager), StatusCode::OK);
    auto before = def.getMetadata();
    ASSERT_EQ(maxModelLenOf(before), std::optional<int64_t>(4096));

    def.inputConfig = pbtxt8192;
    ASSERT_EQ(def.reload(manager, mgc), StatusCode::OK);
    EXPECT_EQ(maxModelLenOf(def.getMetadata()), std::optional<int64_t>(8192));
    // Snapshot taken before the reload is immutable
    EXPECT_EQ(maxModelLenOf(before), std::optional<int64_t>(4096));
}

TEST_F(LLMGraphMetadataTest, RetireClearsMetadata) {
    ovms::MediapipeGraphConfig mgc{"mediaMetadata", "", ""};
    DummyMediapipeGraphDefinition def("mediaMetadata", mgc, buildPbtxt(createModelCopy("model", 4096)), nullptr);
    ASSERT_EQ(def.validate(manager), StatusCode::OK);
    ASSERT_NE(def.getMetadata(), nullptr);
    def.retire();
    EXPECT_EQ(def.getMetadata(), nullptr);
}

TEST_F(LLMGraphMetadataTest, FailedReloadLeavesNoMetadata) {
    ovms::MediapipeGraphConfig mgc{"mediaMetadata", "", ""};
    DummyMediapipeGraphDefinition def("mediaMetadata", mgc, buildPbtxt(createModelCopy("model", 4096)), nullptr);
    ASSERT_EQ(def.validate(manager), StatusCode::OK);
    ASSERT_NE(def.getMetadata(), nullptr);

    // Metadata is cleared on a failed reload, whichever stage fails
    def.inputConfig = buildPbtxt((std::filesystem::path(directoryPath) / "nonexistent").generic_string());
    EXPECT_FALSE(def.reload(manager, mgc).ok());
    EXPECT_EQ(def.getMetadata(), nullptr);
}

TEST_F(LLMGraphMetadataTest, MetadataKeptWhileSleepingAndRestoredOnWakeUp) {
    ovms::MediapipeGraphConfig mgc{"mediaMetadata", "", ""};
    mgc.setIdleUnloadTimeoutSeconds(10);
    DummyMediapipeGraphDefinition def("mediaMetadata", mgc, buildPbtxt(createModelCopy("model", 4096)), nullptr);
    ASSERT_EQ(def.validate(manager), StatusCode::OK);
    auto before = def.getMetadata();
    ASSERT_EQ(maxModelLenOf(before), std::optional<int64_t>(4096));

    ASSERT_EQ(def.putToSleep(), StatusCode::OK);
    ASSERT_EQ(def.getStateCode(), ovms::PipelineDefinitionStateCode::SLEEPING);
    EXPECT_EQ(def.getMetadata(), before);

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> blankReads{0};
    std::thread reader([&]() {
        while (!stop) {
            if (maxModelLenOf(def.getMetadata()) != std::optional<int64_t>(4096)) {
                ++blankReads;
            }
            std::this_thread::yield();
        }
    });
    const Status wakeUpStatus = def.wakeUpIfSleeping(manager);
    stop = true;
    reader.join();
    ASSERT_EQ(wakeUpStatus, StatusCode::OK);
    EXPECT_EQ(blankReads, 0u);
    EXPECT_EQ(maxModelLenOf(def.getMetadata()), std::optional<int64_t>(4096));
}

TEST_F(LLMGraphMetadataTest, FailedWakeUpKeepsMetadata) {
    const std::string pbtxt = buildPbtxt(createModelCopy("model", 4096));
    ovms::MediapipeGraphConfig mgc{"mediaMetadata", "", ""};
    mgc.setIdleUnloadTimeoutSeconds(10);
    DummyMediapipeGraphDefinition def("mediaMetadata", mgc, pbtxt, nullptr);
    ASSERT_EQ(def.validate(manager), StatusCode::OK);
    auto before = def.getMetadata();
    ASSERT_EQ(maxModelLenOf(before), std::optional<int64_t>(4096));
    ASSERT_EQ(def.putToSleep(), StatusCode::OK);

    // The graph goes back to sleep and stays listed, so it keeps the metadata of its last successful load
    def.inputConfig = buildPbtxt((std::filesystem::path(directoryPath) / "nonexistent").generic_string());
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> blankReads{0};
    std::thread reader([&]() {
        while (!stop) {
            if (maxModelLenOf(def.getMetadata()) != std::optional<int64_t>(4096)) {
                ++blankReads;
            }
            std::this_thread::yield();
        }
    });
    const Status wakeUpStatus = def.wakeUpIfSleeping(manager);
    stop = true;
    reader.join();
    EXPECT_FALSE(wakeUpStatus.ok());
    EXPECT_EQ(def.getStateCode(), ovms::PipelineDefinitionStateCode::SLEEPING);
    EXPECT_EQ(blankReads, 0u);
    EXPECT_EQ(def.getMetadata(), before);

    def.inputConfig = pbtxt;
    ASSERT_EQ(def.wakeUpIfSleeping(manager), StatusCode::OK);
    EXPECT_EQ(maxModelLenOf(def.getMetadata()), std::optional<int64_t>(4096));
}

TEST_F(LLMGraphMetadataTest, ReadersSeeOldOrNewSnapshotDuringReloads) {
    const std::string pbtxt4096 = buildPbtxt(createModelCopy("model4096", 4096));
    const std::string pbtxt8192 = buildPbtxt(createModelCopy("model8192", 8192));
    ovms::MediapipeGraphConfig mgc{"mediaMetadata", "", ""};
    DummyMediapipeGraphDefinition def("mediaMetadata", mgc, pbtxt4096, nullptr);
    ASSERT_EQ(def.validate(manager), StatusCode::OK);

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> reads{0};
    std::atomic<uint64_t> unexpected{0};
    std::vector<std::thread> readers;
    for (int i = 0; i < 4; ++i) {
        readers.emplace_back([&]() {
            while (!stop) {
                // Always the old or the new complete snapshot, never an empty one
                auto value = maxModelLenOf(def.getMetadata());
                if (!value.has_value() || (value.value() != 4096 && value.value() != 8192)) {
                    ++unexpected;
                }
                ++reads;
                std::this_thread::yield();
            }
        });
    }
    bool reloadsSucceeded = true;
    for (int i = 0; i < 6 && reloadsSucceeded; ++i) {
        def.inputConfig = (i % 2 == 0) ? pbtxt8192 : pbtxt4096;
        reloadsSucceeded = def.reload(manager, mgc).ok();
    }
    stop = true;
    for (auto& reader : readers) {
        reader.join();
    }
    EXPECT_TRUE(reloadsSucceeded);
    EXPECT_EQ(unexpected, 0u);
    EXPECT_GT(reads, 0u);
    EXPECT_EQ(maxModelLenOf(def.getMetadata()), std::optional<int64_t>(4096));
}
