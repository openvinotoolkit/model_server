//*****************************************************************************
// Copyright 2022 Intel Corporation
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

#include <openvino/runtime/core.hpp>

#include "../kfs_frontend/kfs_grpc_inference_service.hpp"
#include "../modelversionstatus.hpp"

#include "constructor_enabled_model_manager.hpp"
#include "mockmodelinstancechangingstates.hpp"
#include "test_models_configs.hpp"

using ::testing::NiceMock;
using ::testing::Return;
using ::testing::ReturnRef;

using ovms::Model;
using ovms::model_version_t;
using ovms::ModelInstance;
using ovms::ModelVersionState;

struct Info {
    ovms::Precision precision;
    ovms::shape_t shape;
};
using tensor_desc_map_t = std::unordered_map<std::string, Info>;

static const std::string MODEL_NAME{"UNUSED_NAME"};

class ModelMetadataResponseBuild : public ::testing::Test {
    class MockModel : public Model {
    public:
        MockModel(const std::string& name, std::shared_ptr<ModelInstance> instance) :
            Model(name, instance->getExecutionEngine()) {
            modelVersions.insert({instance->getVersion(), instance});
        }
        void addOneVersion(model_version_t version, std::shared_ptr<ModelInstance> instance) {
            modelVersions.emplace(version, instance);
        }
    };

protected:
    class MockModelInstance : public MockModelInstanceChangingStates {
    public:
        MockModelInstance(ov::Core& ieCore, ovms::ExecutionEngine& executionEngine, model_version_t version = UNUSED_MODEL_VERSION) :
            MockModelInstanceChangingStates(MODEL_NAME, version, ieCore, executionEngine) {
            status = ovms::ModelVersionStatus(MODEL_NAME, this->getVersion(), ovms::ModelVersionState::AVAILABLE);
        }

        // Keeps the model in loading state forever
        ovms::Status loadModel(const ovms::ModelConfig& config, bool lazyLoad = false) override {
            status.setLoading();
            return ovms::StatusCode::OK;
        }
        ov::AnyMap getRTInfo() override {
            return {};
        }
        MOCK_METHOD(const ovms::tensor_map_t&, getInputsInfo, (), (const, override));
        MOCK_METHOD(const ovms::tensor_map_t&, getOutputsInfo, (), (const, override));
        MOCK_METHOD(const std::string&, getName, (), (const, override));
    };

private:
    tensor_desc_map_t inputTensors;
    tensor_desc_map_t outputTensors;
    ovms::tensor_map_t servableInputs;
    ovms::tensor_map_t servableOutputs;

public:
    void prepare(tensor_desc_map_t inTensors, tensor_desc_map_t outTensors) {
        instance = std::make_shared<NiceMock<MockModelInstance>>(*ieCore, executionEngine);
        model = std::make_unique<MockModel>(MODEL_NAME, instance);

        inputTensors = inTensors;
        outputTensors = outTensors;

        auto prepare = [](const tensor_desc_map_t& desc,
                           ovms::tensor_map_t& tensors) {
            for (const auto& pair : desc) {
                tensors[pair.first] = std::make_shared<ovms::TensorInfo>(
                    pair.first,
                    pair.second.precision,
                    pair.second.shape);
            }
        };

        prepare(inputTensors, servableInputs);
        prepare(outputTensors, servableOutputs);

        ON_CALL(*instance, getInputsInfo())
            .WillByDefault(ReturnRef(servableInputs));
        ON_CALL(*instance, getOutputsInfo())
            .WillByDefault(ReturnRef(servableOutputs));
        ON_CALL(*instance, getName())
            .WillByDefault(ReturnRef(modelName));
    }

    void prepare() {
        prepare(tensor_desc_map_t({{"Input_FP32_1_3_224_224", {
                                                                  ovms::Precision::FP32,
                                                                  {1, 3, 224, 224},
                                                              }},
                    {"Input_U8_1_3_62_62", {
                                               ovms::Precision::U8,
                                               {1, 3, 62, 62},
                                           }},
                    {"Input_I64_Scalar", {
                                             ovms::Precision::I64,
                                             {},
                                         }}}),
            tensor_desc_map_t({{"Output_I32_1_2000", {
                                                         ovms::Precision::I32,
                                                         {1, 2000},
                                                     }},
                {"Output_FP32_2_20_3", {
                                           ovms::Precision::FP32,
                                           {2, 20, 3},
                                       }},
                {"Output_I64_Scalar", {
                                          ovms::Precision::I64,
                                          {},
                                      }}}));
    }

protected:
    std::string modelName = "resnet";

    ovms::ExecutionEngine executionEngine;
    std::shared_ptr<NiceMock<MockModelInstance>> instance;
    std::unique_ptr<MockModel> model;
    KFSModelMetadataResponse response;
    std::unique_ptr<ov::Core> ieCore;

    void SetUp() override {
        ieCore = std::make_unique<ov::Core>();
    }

    void TearDown() override {
        ieCore.reset();
    }
};

TEST_F(ModelMetadataResponseBuild, BasicResponseMetadata) {
    prepare();
    KFSModelExtraMetadata extraMetadata;
    ASSERT_EQ(ovms::KFSInferenceServiceImpl::buildResponse(*model, *instance, &response, extraMetadata), ovms::StatusCode::OK);

    EXPECT_EQ(response.name(), modelName);
    EXPECT_EQ(response.versions_size(), 1);
    EXPECT_EQ(response.versions().at(0), std::to_string(UNUSED_MODEL_VERSION));

    EXPECT_EQ(response.platform(), "OpenVINO");
}
TEST_F(ModelMetadataResponseBuild, BasicResponseMetadata2Versions) {
    prepare();
    // we add version - 1 since the default is the highest. We don't want to bother preparing inputs/outputs info for them as well
    // for second version - we just want it to be in various states
    model_version_t secondVersion = instance->getVersion() - 1;
    auto secondInstance = std::make_shared<MockModelInstanceChangingStates>(modelName, secondVersion, *ieCore, executionEngine);
    model->addOneVersion(secondVersion, secondInstance);
    for (auto state : {ModelVersionState::START,
             ModelVersionState::LOADING,
             ModelVersionState::AVAILABLE,
             ModelVersionState::UNLOADING,
             ModelVersionState::END}) {
        response.Clear();
        secondInstance->setState(state);
        KFSModelExtraMetadata extraMetadata;
        ASSERT_EQ(ovms::KFSInferenceServiceImpl::buildResponse(*model, *instance, &response, extraMetadata), ovms::StatusCode::OK);

        EXPECT_EQ(response.name(), modelName);
        EXPECT_EQ(response.platform(), "OpenVINO");
        if (state == ModelVersionState::AVAILABLE) {
            EXPECT_EQ(response.versions_size(), 2) << "failed for state: " << ovms::ModelVersionStateToString(state);
            EXPECT_EQ(response.versions().at(0), std::to_string(secondVersion)) << "failed for state: " << ovms::ModelVersionStateToString(state) << "failed for state: " << ovms::ModelVersionStateToString(state);
            EXPECT_EQ(response.versions().at(1), std::to_string(UNUSED_MODEL_VERSION)) << "failed for state: " << ovms::ModelVersionStateToString(state);
        } else {
            EXPECT_EQ(response.versions_size(), 1) << "failed for state: " << ovms::ModelVersionStateToString(state);
            EXPECT_EQ(response.versions().at(0), std::to_string(UNUSED_MODEL_VERSION)) << "failed for state: " << ovms::ModelVersionStateToString(state);
        }
    }
}

TEST_F(ModelMetadataResponseBuild, ModelVersionNotLoadedAnymore) {
    prepare();
    instance->retireModel();
    KFSModelExtraMetadata extraMetadata;
    EXPECT_EQ(ovms::KFSInferenceServiceImpl::buildResponse(*model, *instance, &response, extraMetadata), ovms::StatusCode::MODEL_VERSION_NOT_LOADED_ANYMORE);
}

TEST_F(ModelMetadataResponseBuild, ModelVersionNotLoadedYet) {
    prepare();
    instance->loadModel(DUMMY_MODEL_CONFIG);
    KFSModelExtraMetadata extraMetadata;
    EXPECT_EQ(ovms::KFSInferenceServiceImpl::buildResponse(*model, *instance, &response, extraMetadata), ovms::StatusCode::MODEL_VERSION_NOT_LOADED_YET);
}

TEST_F(ModelMetadataResponseBuild, SingleInputSingleOutputValidResponse) {
    tensor_desc_map_t inputs = tensor_desc_map_t({{"SingleInput", {ovms::Precision::FP32, {1, 3, 224, 224}}}});
    tensor_desc_map_t outputs = tensor_desc_map_t({{"SingleOutput", {ovms::Precision::I32, {1, 2000}}}});
    prepare(inputs, outputs);
    KFSModelExtraMetadata extraMetadata;
    ASSERT_EQ(ovms::KFSInferenceServiceImpl::buildResponse(*model, *instance, &response, extraMetadata), ovms::StatusCode::OK);

    EXPECT_EQ(response.inputs_size(), 1);
    auto input = response.inputs().at(0);
    EXPECT_EQ(input.name(), "SingleInput");
    EXPECT_EQ(input.datatype(), "FP32");
    EXPECT_EQ(input.shape_size(), 4);
    EXPECT_TRUE(isShapeTheSame(input.shape(), {1, 3, 224, 224}));

    EXPECT_EQ(response.outputs_size(), 1);
    auto output = response.outputs().at(0);
    EXPECT_EQ(output.name(), "SingleOutput");
    EXPECT_EQ(output.datatype(), "INT32");
    EXPECT_EQ(output.shape_size(), 2);
    EXPECT_TRUE(isShapeTheSame(output.shape(), {1, 2000}));
}

TEST_F(ModelMetadataResponseBuild, DoubleInputDoubleOutputValidResponse) {
    tensor_desc_map_t inputs = tensor_desc_map_t({{"FirstInput", {ovms::Precision::FP32, {1, 3, 224, 224}}},
        {"SecondInput", {ovms::Precision::U8, {1, 700, 5}}}});
    tensor_desc_map_t outputs = tensor_desc_map_t({{"FirstOutput", {ovms::Precision::I32, {1, 2000}}},
        {"SecondOutput", {ovms::Precision::FP32, {1, 3, 400, 400}}}});
    prepare(inputs, outputs);
    KFSModelExtraMetadata extraMetadata;
    ASSERT_EQ(ovms::KFSInferenceServiceImpl::buildResponse(*model, *instance, &response, extraMetadata), ovms::StatusCode::OK);

    EXPECT_EQ(response.inputs_size(), 2);
    auto firstInput = response.inputs().at(0);
    EXPECT_EQ(firstInput.name(), "FirstInput");
    EXPECT_EQ(firstInput.datatype(), "FP32");
    EXPECT_EQ(firstInput.shape_size(), 4);
    EXPECT_TRUE(isShapeTheSame(firstInput.shape(), {1, 3, 224, 224}));
    auto secondInput = response.inputs().at(1);
    EXPECT_EQ(secondInput.name(), "SecondInput");
    EXPECT_EQ(secondInput.datatype(), "UINT8");
    EXPECT_EQ(secondInput.shape_size(), 3);
    EXPECT_TRUE(isShapeTheSame(secondInput.shape(), {1, 700, 5}));

    EXPECT_EQ(response.outputs_size(), 2);
    auto firstOutput = response.outputs().at(0);
    EXPECT_EQ(firstOutput.name(), "FirstOutput");
    EXPECT_EQ(firstOutput.datatype(), "INT32");
    EXPECT_EQ(firstOutput.shape_size(), 2);
    EXPECT_TRUE(isShapeTheSame(firstOutput.shape(), {1, 2000}));
    auto secondOutput = response.outputs().at(1);
    EXPECT_EQ(secondOutput.name(), "SecondOutput");
    EXPECT_EQ(secondOutput.datatype(), "FP32");
    EXPECT_EQ(secondOutput.shape_size(), 4);
    EXPECT_TRUE(isShapeTheSame(secondOutput.shape(), {1, 3, 400, 400}));
}

TEST_F(ModelMetadataResponseBuild, ScalarsValidResponse) {
    tensor_desc_map_t inputs = tensor_desc_map_t({{"SingleInput", {ovms::Precision::FP32, {}}}});
    tensor_desc_map_t outputs = tensor_desc_map_t({{"SingleOutput", {ovms::Precision::I32, {}}}});
    prepare(inputs, outputs);
    KFSModelExtraMetadata extraMetadata;
    ASSERT_EQ(ovms::KFSInferenceServiceImpl::buildResponse(*model, *instance, &response, extraMetadata), ovms::StatusCode::OK);

    EXPECT_EQ(response.inputs_size(), 1);
    auto input = response.inputs().at(0);
    EXPECT_EQ(input.name(), "SingleInput");
    EXPECT_EQ(input.datatype(), "FP32");
    EXPECT_EQ(input.shape_size(), 0);
    EXPECT_TRUE(isShapeTheSame(input.shape(), {}));

    EXPECT_EQ(response.outputs_size(), 1);
    auto output = response.outputs().at(0);
    EXPECT_EQ(output.name(), "SingleOutput");
    EXPECT_EQ(output.datatype(), "INT32");
    EXPECT_EQ(output.shape_size(), 0);
    EXPECT_TRUE(isShapeTheSame(output.shape(), {}));
}

TEST_F(ModelMetadataResponseBuild, StringValidRespone) {
    tensor_desc_map_t inputs = tensor_desc_map_t({{"SingleInput", {ovms::Precision::STRING, {}}}});
    tensor_desc_map_t outputs = tensor_desc_map_t({{"SingleOutput", {ovms::Precision::STRING, {}}}});
    prepare(inputs, outputs);
    KFSModelExtraMetadata extraMetadata;
    ASSERT_EQ(ovms::KFSInferenceServiceImpl::buildResponse(*model, *instance, &response, extraMetadata), ovms::StatusCode::OK);

    EXPECT_EQ(response.inputs_size(), 1);
    auto input = response.inputs().at(0);
    EXPECT_EQ(input.name(), "SingleInput");
    EXPECT_EQ(input.datatype(), "BYTES");
    EXPECT_EQ(input.shape_size(), 0);
    EXPECT_TRUE(isShapeTheSame(input.shape(), {}));

    EXPECT_EQ(response.outputs_size(), 1);
    auto output = response.outputs().at(0);
    EXPECT_EQ(output.name(), "SingleOutput");
    EXPECT_EQ(output.datatype(), "BYTES");
    EXPECT_EQ(output.shape_size(), 0);
    EXPECT_TRUE(isShapeTheSame(output.shape(), {}));
}
