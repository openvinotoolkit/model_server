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
#include <algorithm>
#include <functional>
#include <memory>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <openvino/genai/continuous_batching_pipeline.hpp>

#include "../../client_connection.hpp"
#include "../../llm/language_model/continuous_batching/servable.hpp"
#include "../platform_utils.hpp"

using namespace ovms;

class MockedClientConnection : public ClientConnection {
public:
    MOCK_METHOD(bool, isDisconnected, (), (const, override));
    MOCK_METHOD(void, registerDisconnectionCallback, (std::function<void()>), (override));
};

// The KV cache holds 2 blocks, so the pipeline drops a request once it needs a third one.
class DroppedRequestTest : public ::testing::Test {
protected:
    std::unique_ptr<ov::genai::ContinuousBatchingPipeline> pipeline;
    std::shared_ptr<ContinuousBatchingServableExecutionContext> cbContext = std::make_shared<ContinuousBatchingServableExecutionContext>();
    std::shared_ptr<GenAiServableExecutionContext> context = cbContext;
    ContinuousBatchingServable servable;

    void SetUp() override {
        ov::genai::SchedulerConfig schedulerConfig;
        schedulerConfig.num_kv_blocks = 2;
        schedulerConfig.max_num_batched_tokens = 32;
        schedulerConfig.dynamic_split_fuse = true;
        pipeline = std::make_unique<ov::genai::ContinuousBatchingPipeline>(getGenericFullPathForSrcTest("/ovms/src/test/llm_testing/mzeglars/dummy-cyclic-gpt2-ov"), schedulerConfig, "CPU");
        cbContext->payload.client = std::make_shared<::testing::NiceMock<MockedClientConnection>>();
    }

    void run(size_t promptLength) {
        ov::Tensor promptIds(ov::element::i64, {1, promptLength});
        std::fill_n(promptIds.data<int64_t>(), promptLength, 10);
        ov::genai::GenerationConfig config;
        config.max_new_tokens = 500;
        config.ignore_eos = true;
        cbContext->generationHandle = pipeline->add_request(0, promptIds, config);
        while (pipeline->has_non_finished_requests()) {
            pipeline->step();
        }
        ASSERT_EQ(cbContext->generationHandle->get_status(), ov::genai::GenerationStatus::IGNORED);
    }
};

TEST_F(DroppedRequestTest, unaryReturnsErrorWhenPromptDoesNotFit) {
    run(400);
    EXPECT_EQ(servable.readCompleteExecutionResults(context).code(), absl::StatusCode::kResourceExhausted);
}

TEST_F(DroppedRequestTest, streamReturnsErrorWhenPromptDoesNotFit) {
    run(400);
    EXPECT_EQ(servable.readPartialExecutionResults(context).code(), absl::StatusCode::kResourceExhausted);
}

TEST_F(DroppedRequestTest, streamSendsGeneratedTokensBeforeTheError) {
    run(10);
    size_t numTokens = 0;
    absl::Status status = servable.readPartialExecutionResults(context);
    while (status.ok()) {
        ASSERT_EQ(context->generationOutputs.size(), 1);
        ASSERT_EQ(context->generationOutputs[0].finish_reason, ov::genai::GenerationFinishReason::NONE);
        numTokens += context->generationOutputs[0].generated_ids.size();
        status = servable.readPartialExecutionResults(context);
    }
    EXPECT_GT(numTokens, 0);
    EXPECT_EQ(status.code(), absl::StatusCode::kResourceExhausted);
}
