//*****************************************************************************
// Copyright 2020-2021 Intel Corporation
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
#include <filesystem>
#include <fstream>
#include <regex>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "spdlog/spdlog.h"

#include "../capi_frontend/server_settings.hpp"
#include "../utils/env_guard.hpp"
#include "../utils/rapidjson_utils.hpp"
#include "../config.hpp"
#include "src/filesystem/filesystem.hpp"
#include "../graph_export/embeddings_graph_cli_parser.hpp"
#include "../graph_export/graph_cli_parser.hpp"
#include "../ovms_exit_codes.hpp"
#include "../systeminfo.hpp"
#include "test_utils.hpp"

#ifdef __linux__
#include <sys/resource.h>

namespace {
class ScopedNoFileRlimitRestore {
public:
    explicit ScopedNoFileRlimitRestore(const struct rlimit& originalLimit) :
        originalLimit(originalLimit) {}
    ~ScopedNoFileRlimitRestore() {
        setrlimit(RLIMIT_NOFILE, &originalLimit);
    }

private:
    struct rlimit originalLimit;
};
}  // namespace
#endif

using testing::_;
using testing::ContainerEq;
using testing::Return;
using testing::ReturnRef;

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wwrite-strings"
class OvmsConfigDeathTest : public ::testing::Test {
public:
    void SetUp() override {
        sbuf = std::cout.rdbuf();
        std::cout.rdbuf(buffer.rdbuf());
    }
    void TearDown() override {
        std::cout.rdbuf(sbuf);
        sbuf = nullptr;
    }

    ::testing::AssertionResult AssertRegexMessageInOutput(std::string regexMessage) {
        std::string stdOut{buffer.str()};
        std::regex re(regexMessage.c_str());
        std::smatch m;
        bool found = std::regex_search(stdOut, m, re);

        return found ? ::testing::AssertionSuccess() : testing::AssertionFailure() << "message not found.";
    }
    static std::string createCmd(int argc, const char* const* argv) {
        std::string result;
        for (int i = 0; i < argc; ++i) {
            result += argv[i];
            result += " ";
        }
        return result;
    }

    std::stringstream buffer{};
    std::streambuf* sbuf;
};

TEST_F(OvmsConfigDeathTest, bufferTest) {
    std::string input{"Test buffer"};
    std::cout << input;
    std::string check{buffer.str()};
    EXPECT_EQ(input, check);
}

TEST_F(OvmsConfigDeathTest, emptyInput) {
    const char* n_argv[] = {"ovms"};
    int arg_count = 1;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_OK), "");

    // EXPECT_TRUE(AssertRegexMessageInOutput(std::string("config_path")));
}

TEST_F(OvmsConfigDeathTest, helpInput) {
    const char* n_argv[] = {"ovms", "--help"};
    int arg_count = 2;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_OK), "");

    // EXPECT_TRUE(AssertRegexMessageInOutput(std::string("config_path")));
}

TEST_F(OvmsConfigDeathTest, versionInput) {
    const char* n_argv[] = {"ovms", "--version"};
    int arg_count = 2;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_OK), "");
}

TEST_F(OvmsConfigDeathTest, badInput) {
    const char* n_argv[] = {"ovms", "--bad_option"};
    int arg_count = 2;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "error parsing options");
}

TEST_F(OvmsConfigDeathTest, negativeTwoParams) {
    const char* n_argv[] = {"ovms", "--config_path", "/path1", "--model_name", "some_name"};
    int arg_count = 5;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "Use either config_path or model_path");
}

TEST_F(OvmsConfigDeathTest, negativeConfigPathWithBatchSize) {
    const char* n_argv[] = {"ovms", "--config_path", "/path1", "--batch_size", "5"};
    int arg_count = 5;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "Model parameters in CLI are exclusive with the config file");
}

TEST_F(OvmsConfigDeathTest, negativeConfigPathWithShape) {
    const char* n_argv[] = {"ovms", "--config_path", "/path1", "--shape", "(1,2)"};
    int arg_count = 5;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "Model parameters in CLI are exclusive with the config file");
}

TEST_F(OvmsConfigDeathTest, negativeConfigPathWithLayout) {
    char* n_argv[] = {(char*)"ovms", (char*)"--config_path", (char*)"/path1", (char*)"--layout", (char*)"NCHW"};
    int arg_count = 5;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "Model parameters in CLI are exclusive with the config file");
}

TEST_F(OvmsConfigDeathTest, negativeConfigPathWithPrecision) {
    char* n_argv[] = {(char*)"ovms", (char*)"--config_path", (char*)"/path1", (char*)"--precision", (char*)"FP32", (char*)"--layout", (char*)"NCHW"};
    int arg_count = 7;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "Model parameters in CLI are exclusive with the config file");
}

TEST_F(OvmsConfigDeathTest, negativeConfigPathWithColorFormat) {
    char* n_argv[] = {(char*)"ovms", (char*)"--config_path", (char*)"/path1", (char*)"--color_format", (char*)"RGB:BGR", (char*)"--layout", (char*)"NCHW"};
    int arg_count = 7;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "Model parameters in CLI are exclusive with the config file");
}

TEST_F(OvmsConfigDeathTest, negativeConfigPathWithMean) {
    char* n_argv[] = {(char*)"ovms", (char*)"--config_path", (char*)"/path1", (char*)"--mean", (char*)"111", (char*)"--layout", (char*)"NCHW"};
    int arg_count = 7;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "Model parameters in CLI are exclusive with the config file");
}

TEST_F(OvmsConfigDeathTest, negativeConfigPathWithScale) {
    char* n_argv[] = {(char*)"ovms", (char*)"--config_path", (char*)"/path1", (char*)"--scale", (char*)"111", (char*)"--layout", (char*)"NCHW"};
    int arg_count = 7;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "Model parameters in CLI are exclusive with the config file");
}

TEST_F(OvmsConfigDeathTest, negativeConfigPathWithNireq) {
    const char* n_argv[] = {"ovms", "--config_path", "/path1", "--nireq", "3"};
    int arg_count = 5;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "Model parameters in CLI are exclusive with the config file");
}

TEST_F(OvmsConfigDeathTest, negativeConfigPathWithModelVersionPolicy) {
    const char* n_argv[] = {"ovms", "--config_path", "/path1", "--model_version_policy", "policy"};
    int arg_count = 5;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "Model parameters in CLI are exclusive with the config file");
}

TEST_F(OvmsConfigDeathTest, negativeConfigPathWithTargetDevice) {
    const char* n_argv[] = {"ovms", "--config_path", "/path1", "--target_device", "GPU"};
    int arg_count = 5;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "Model parameters in CLI are exclusive with the config file");
}

TEST_F(OvmsConfigDeathTest, OVMSDuplicatedMetricsConfig) {
    const char* n_argv[] = {"ovms", "--config_path", "/path/to/config", "--metrics_enable", "--rest_port", "8080"};
    int arg_count = 6;
    ovms::Config::instance().parse(arg_count, n_argv);
    EXPECT_TRUE(ovms::Config::instance().validate());
}

TEST_F(OvmsConfigDeathTest, negativeConfigPathWithPluginConfig) {
    const char* n_argv[] = {"ovms", "--config_path", "/path1", "--plugin_config", "setting"};
    int arg_count = 5;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "Model parameters in CLI are exclusive with the config file");
}

TEST_F(OvmsConfigDeathTest, negativeConfigPathWithDisableInputCountValidation) {
    char* n_argv[] = {(char*)"ovms", (char*)"--config_path", (char*)"/path1", (char*)"--disable_input_count_validation"};
    int arg_count = 4;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "Model parameters in CLI are exclusive with the config file");
}

TEST_F(OvmsConfigDeathTest, disableInputCountValidationWithoutConfigPath) {
    char* n_argv[] = {(char*)"ovms", (char*)"--rest_port", (char*)"8000", (char*)"--model_path", (char*)"/path1", (char*)"--model_name", (char*)"model", (char*)"--disable_input_count_validation"};
    int arg_count = 8;
    EXPECT_TRUE(ovms::Config::instance().parse(arg_count, n_argv).disableInputCountValidation());
}

TEST_F(OvmsConfigDeathTest, negativeMissingPathAndName) {
    const char* n_argv[] = {"ovms", "--rest_port", "8080"};
    int arg_count = 3;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "Use config_path or model_path");
}

TEST_F(OvmsConfigDeathTest, metricMissingRestPort) {
    const char* n_argv[] = {"ovms", "--model_path", "/path/to/model", "--model_name", "some_name", "--metrics_enable"};
    int arg_count = 6;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "rest_port setting is missing, metrics are enabled on rest port");
}

TEST_F(OvmsConfigDeathTest, metricEnableMissing) {
    const char* n_argv[] = {"ovms", "--model_path", "/path/to/model", "--model_name", "some_name", "--metrics_list", "metric1,metric2"};
    int arg_count = 7;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "metrics_enable setting is missing, required when metrics_list is provided");
}

TEST_F(OvmsConfigDeathTest, negativeMissingName) {
    const char* n_argv[] = {"ovms", "--model_path", "/path/to/model"};
    int arg_count = 3;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "Use config_path or model_path");
}

TEST_F(OvmsConfigDeathTest, negativeMissingPath) {
    const char* n_argv[] = {"ovms", "--model_name", "model"};
    int arg_count = 3;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "Use config_path or model_path");
}

TEST_F(OvmsConfigDeathTest, negativeSamePorts) {
    const char* n_argv[] = {"ovms", "--config_path", "/path1", "--rest_port", "8080", "--port", "8080"};
    int arg_count = 7;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "port and rest_port cannot");
}

TEST_F(OvmsConfigDeathTest, negativeRestPortGrpcPortBothNotSet) {
    const char* n_argv[] = {"ovms", "--config_path", "/path1"};
    int arg_count = 3;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "port and rest_port cannot");
}

TEST_F(OvmsConfigDeathTest, restWorkersTooLarge) {
    const char* n_argv[] = {"ovms", "--config_path", "/path1", "--rest_port", "8080", "--port", "8081", "--rest_workers", "100001"};
    int arg_count = 9;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "rest_workers count should be from 2 to ");
}

#ifdef __linux__
TEST_F(OvmsConfigDeathTest, restWorkersDefaultReducedForOpenFilesLimit) {
    // limit allowed number of open files to value that enforce default rest_workers to be determined based on open files limit instead of number of cpu cores alone. This is to test that default rest_workers count is reduced when open files limit is low.
    int cpu_cores = ovms::getCoreCount();
    struct rlimit limit;
    ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &limit), 0);
    ScopedNoFileRlimitRestore restoreOriginalLimit(limit);
    struct rlimit newLimit = {std::min(static_cast<rlim_t>(cpu_cores * 5), limit.rlim_max), limit.rlim_max};
    std::cout << "Setting open files limit to " << newLimit.rlim_cur << " to test that default rest_workers count is reduced based on open files limit" << std::endl;
    ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &newLimit), 0);

    const char* n_argv[] = {"ovms", "--config_path", "/path1", "--rest_port", "8080", "--port", "8081"};
    int arg_count = 7;
    ovms::Config::instance().parse(arg_count, n_argv);
    EXPECT_TRUE(ovms::Config::instance().validate());
}

TEST_F(OvmsConfigDeathTest, restWorkersTooLargeForOpenFilesLimit) {
    // limit allowed number of open files to 1024 to make sure that rest_workers count is too large.
    struct rlimit limit;
    ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &limit), 0);
    ScopedNoFileRlimitRestore restoreOriginalLimit(limit);
    struct rlimit newLimit = {std::min(static_cast<rlim_t>(1024), limit.rlim_max), limit.rlim_max};
    std::cout << "Setting open files limit to " << newLimit.rlim_cur << " to test that rest_workers count is too large for the limit based on number of cpu cores alone" << std::endl;
    ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &newLimit), 0);
    const char* n_argv[] = {"ovms", "--config_path", "/path1", "--rest_port", "8080", "--port", "8081", "--rest_workers", "1000"};
    int arg_count = 9;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "rest_workers count cannot be larger than .* due to open files limit. Current open files limit: .*1024");
}
#endif

TEST_F(OvmsConfigDeathTest, restWorkersDefinedRestPortUndefined) {
    const char* n_argv[] = {"ovms", "--config_path", "/path1", "--port", "8080", "--rest_workers", "60"};
    int arg_count = 7;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "rest_workers is set but rest_port is not set");
}

TEST_F(OvmsConfigDeathTest, invalidRestBindAddress) {
    const char* n_argv[] = {"ovms", "--config_path", "/path1", "--rest_port", "8081", "--port", "8080", "--rest_bind_address", "192.0.2"};
    int arg_count = 9;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "rest_bind_address has invalid format");
}

TEST_F(OvmsConfigDeathTest, invalidGrpcBindAddress) {
    const char* n_argv[] = {"ovms", "--config_path", "/path1", "--port", "8080", "--grpc_bind_address", "192.0.2"};
    int arg_count = 7;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "grpc_bind_address has invalid format");
}

TEST_F(OvmsConfigDeathTest, negativeMultiParams) {
    const char* n_argv[] = {"ovms", "--config_path", "/path1", "--batch_size", "10"};
    int arg_count = 5;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "Model parameters in CLI are exclusive");
}

TEST_F(OvmsConfigDeathTest, missingParams) {
    const char* n_argv[] = {"ovms", "--batch_size", "10"};
    int arg_count = 3;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "Use config_path or model_path");
}

TEST_F(OvmsConfigDeathTest, negativePortMin) {
    const char* n_argv[] = {"ovms", "--config_path", "/path1", "--port", "-1"};
    int arg_count = 5;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "error parsing options: Argument '-1' failed to parse");
}

TEST_F(OvmsConfigDeathTest, negativeRestPortMin) {
    const char* n_argv[] = {"ovms", "--config_path", "/path1", "--rest_port", "-1"};
    int arg_count = 5;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "error parsing options: Argument '-1' failed to parse");
}

TEST_F(OvmsConfigDeathTest, negativePortRange) {
    const char* n_argv[] = {"ovms", "--config_path", "/path1", "--port", "65536"};
    int arg_count = 5;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "port number out of range from 0");
}

TEST_F(OvmsConfigDeathTest, negativeRestPortRange) {
    const char* n_argv[] = {"ovms", "--config_path", "/path1", "--rest_port", "65536"};
    int arg_count = 5;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "port number out of range from 0");
}

TEST_F(OvmsConfigDeathTest, negativePortMax) {
    const char* n_argv[] = {"ovms", "--config_path", "/path1", "--port", "72817"};
    int arg_count = 5;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "port number out of range");
}

TEST_F(OvmsConfigDeathTest, negativeRestPortMax) {
    const char* n_argv[] = {"ovms", "--config_path", "/path1", "--rest_port", "72817"};
    int arg_count = 5;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "rest_port number out of range");
}

TEST_F(OvmsConfigDeathTest, negativeGrpcWorkersMax) {
    const char* n_argv[] = {"ovms", "--model_path", "/path1", "--model_name", "model", "--grpc_workers", "10000"};
    int arg_count = 7;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "grpc_workers count should be from 1");
}

TEST_F(OvmsConfigDeathTest, cpuExtensionMissingPath) {
    const char* n_argv[] = {"ovms", "--model_path", "/path1", "--model_name", "model", "--cpu_extension", "/wrong/dir", "--port", "9178"};
    int arg_count = 9;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "File path provided as an --cpu_extension parameter does not exist in the filesystem");
}

TEST_F(OvmsConfigDeathTest, nonExistingLogLevel) {
    const char* n_argv[] = {"ovms", "--model_path", "/path1", "--model_name", "model", "--log_level", "WRONG", "--port", "9178"};
    int arg_count = 9;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "log_level should be one of");
}

TEST_F(OvmsConfigDeathTest, jsonMaxComplexityZero) {
    const char* n_argv[] = {"ovms", "--config_path", "/path1", "--rest_port", "8080", "--json_max_complexity", "0"};
    int arg_count = 7;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "json_max_complexity must be greater than 0");
}

TEST_F(OvmsConfigDeathTest, RestPortNegativeUint64Max) {
    const char* n_argv[] = {"ovms", "--config_path", "/path1", "--rest_port", "0xffffffffffffffff"};
    int arg_count = 5;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "error parsing options: Argument '0xffffffffffffffff' failed to parse");
}

TEST_F(OvmsConfigDeathTest, NegativeListModelsWithoutModelRepositoryPath) {
    const char* n_argv[] = {"ovms", "--list_models"};
    int arg_count = 2;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "Use --list_models with --model_repository_path");
}

TEST_F(OvmsConfigDeathTest, NegativeInvalidAPIKeyFile) {
    const char* n_argv[] = {"ovms", "--config_path", "/path1", "--api_key_file", "/wrong/dir", "--port", "44"};
    int arg_count = 7;
    EXPECT_THROW(ovms::Config::instance().parse(arg_count, n_argv), std::filesystem::filesystem_error);
}

TEST_F(OvmsConfigDeathTest, negativeMissingDashes) {
    const char* n_argv[] = {
        "ovms",
        "--config_path",
        "/config.json",
        "--port",
        "44",
        "grpc_workers",
        "2",
    };
    int arg_count = 7;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "error parsing options - unmatched arguments: grpc_workers, 2, ");
}

TEST_F(OvmsConfigDeathTest, hfWrongTask) {
    const char* n_argv[] = {
        "ovms",
        "--pull",
        "--source_model",
        "some/model",
        "--model_repository_path",
        "/some/path",
        "--task",
        "bad_task",
    };
    int arg_count = 8;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "error parsing options - --task parameter unsupported value: bad_task");
}

TEST_F(OvmsConfigDeathTest, hfNoTaskParameter) {
    const char* n_argv[] = {
        "ovms",
        "--pull",
        "--source_model",
        "some/model",
        "--model_repository_path",
        "/some/path",
    };
    int arg_count = 6;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "Could not infer model task");
}

TEST_F(OvmsConfigDeathTest, hfBadTextGraphParameter) {
    const char* n_argv[] = {
        "ovms",
        "--pull",
        "--source_model",
        "some/model",
        "--model_repository_path",
        "/some/path",
        "--task",
        "text_generation",
        "--max_allowed_chunks",
        "1400",
    };
    int arg_count = 10;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "task: text_generation - error parsing options - unmatched arguments : --max_allowed_chunks, 1400,");
}

TEST_F(OvmsConfigDeathTest, hfBadRerankGraphParameter) {
    const char* n_argv[] = {
        "ovms",
        "--pull",
        "--source_model",
        "some/model",
        "--model_repository_path",
        "/some/path",
        "--task",
        "rerank",
        "--normalize",
        "true",
    };
    int arg_count = 10;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "task: rerank - error parsing options - unmatched arguments : --normalize, true,");
}

TEST_F(OvmsConfigDeathTest, notSupportedImageGenerationGraphParameter) {
    const char* n_argv[] = {
        "ovms",
        "--pull",
        "--source_model",
        "some/model",
        "--model_repository_path",
        "/some/path",
        "--task",
        "image_generation",
        "--unsupported_param",
        "true",
    };
    int arg_count = 10;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE),
        "task: image_generation - error parsing options - unmatched arguments : --unsupported_param, true,");
}

TEST_F(OvmsConfigDeathTest, negativeImageGenerationGraph_NumStreamsZero) {
    const char* n_argv[] = {
        "ovms",
        "--pull",
        "--source_model",
        "some/model",
        "--model_repository_path",
        "/some/path",
        "--task",
        "image_generation",
        "--num_streams",
        "0",
    };
    int arg_count = 10;
    EXPECT_THROW(ovms::Config::instance().parse(arg_count, n_argv), std::invalid_argument);
}

TEST_F(OvmsConfigDeathTest, negativeImageGenerationGraph_MaxResolutionWrongFormat) {
    const char* n_argv[] = {
        "ovms",
        "--pull",
        "--source_model",
        "some/model",
        "--model_repository_path",
        "/some/path",
        "--task",
        "image_generation",
        "--max_resolution",
        "hello",
    };
    int arg_count = 10;
    EXPECT_THROW(ovms::Config::instance().parse(arg_count, n_argv), std::invalid_argument);
}

TEST_F(OvmsConfigDeathTest, negativeImageGenerationGraph_DefaultResolutionWrongFormat) {
    const char* n_argv[] = {
        "ovms",
        "--pull",
        "--source_model",
        "some/model",
        "--model_repository_path",
        "/some/path",
        "--task",
        "image_generation",
        "--default_resolution",
        "hello",
    };
    int arg_count = 10;
    EXPECT_THROW(ovms::Config::instance().parse(arg_count, n_argv), std::invalid_argument);
}

TEST_F(OvmsConfigDeathTest, negativeImageGenerationGraph_MaxNumberImagesPerPromptZero) {
    const char* n_argv[] = {
        "ovms",
        "--pull",
        "--source_model",
        "some/model",
        "--model_repository_path",
        "/some/path",
        "--task",
        "image_generation",
        "--max_num_images_per_prompt",
        "0",
    };
    int arg_count = 10;
    EXPECT_THROW(ovms::Config::instance().parse(arg_count, n_argv), std::invalid_argument);
}

TEST_F(OvmsConfigDeathTest, negativeImageGenerationGraph_DefaultNumInferenceStepsZero) {
    const char* n_argv[] = {
        "ovms",
        "--pull",
        "--source_model",
        "some/model",
        "--model_repository_path",
        "/some/path",
        "--task",
        "image_generation",
        "--default_num_inference_steps",
        "0",
    };
    int arg_count = 10;
    EXPECT_THROW(ovms::Config::instance().parse(arg_count, n_argv), std::invalid_argument);
}

TEST_F(OvmsConfigDeathTest, negativeImageGenerationGraph_MaxNumInferenceStepsZero) {
    const char* n_argv[] = {
        "ovms",
        "--pull",
        "--source_model",
        "some/model",
        "--model_repository_path",
        "/some/path",
        "--task",
        "image_generation",
        "--max_num_inference_steps",
        "0",
    };
    int arg_count = 10;
    EXPECT_THROW(ovms::Config::instance().parse(arg_count, n_argv), std::invalid_argument);
}

TEST(OvmsGraphConfigTest, negativeEmbeddingsGraph_MaxLengthZero) {
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)"some/model",
        (char*)"--model_repository_path",
        (char*)"/some/path",
        (char*)"--task",
        (char*)"embeddings",
        (char*)"--max_length",
        (char*)"0",
    };
    int arg_count = 10;
    ConstructorEnabledConfig config;
    EXPECT_THROW(config.parse(arg_count, n_argv), std::invalid_argument);
}

TEST(OvmsGraphConfigTest, negativeImageGenerationGraph_SourceLorasEmptyAlias) {
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)"some/model",
        (char*)"--model_repository_path",
        (char*)"/some/path",
        (char*)"--task",
        (char*)"image_generation",
        (char*)"--source_loras",
        (char*)"=org/repo",
    };
    int arg_count = 10;
    ConstructorEnabledConfig config;
    EXPECT_THROW(config.parse(arg_count, n_argv), std::invalid_argument);
}

TEST(OvmsGraphConfigTest, negativeImageGenerationGraph_SourceLorasEmptyRepo) {
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)"some/model",
        (char*)"--model_repository_path",
        (char*)"/some/path",
        (char*)"--task",
        (char*)"image_generation",
        (char*)"--source_loras",
        (char*)"alias=",
    };
    int arg_count = 10;
    ConstructorEnabledConfig config;
    EXPECT_THROW(config.parse(arg_count, n_argv), std::invalid_argument);
}

TEST(OvmsGraphConfigTest, negativeImageGenerationGraph_SourceLorasEmptyFilenameAfterAt) {
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)"some/model",
        (char*)"--model_repository_path",
        (char*)"/some/path",
        (char*)"--task",
        (char*)"image_generation",
        (char*)"--source_loras",
        (char*)"pokemon=org/repo@",
    };
    int arg_count = 10;
    ConstructorEnabledConfig config;
    EXPECT_THROW(config.parse(arg_count, n_argv), std::invalid_argument);
}

TEST_F(OvmsConfigDeathTest, hfBadEmbeddingsGraphParameter) {
    const char* n_argv[] = {
        "ovms",
        "--pull",
        "--source_model",
        "some/model",
        "--model_repository_path",
        "/some/path",
        "--task",
        "embeddings",
        "--max_num_batched_tokens",
        "145",
    };
    int arg_count = 10;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "task: embeddings - error parsing options - unmatched arguments : --max_num_batched_tokens, 145,");
}

TEST_F(OvmsConfigDeathTest, hfBadTextGenGraphParameter) {
    const char* n_argv[] = {
        "ovms",
        "--pull",
        "--source_model",
        "some/model",
        "--model_repository_path",
        "/some/path",
        "--task",
        "text_generation",
        "--normalize",
        "true",
    };
    int arg_count = 10;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "task: text_generation - error parsing options - unmatched arguments : --normalize, true,");
}

TEST_F(OvmsConfigDeathTest, hfBadTextGraphParameterName) {
    const char* n_argv[] = {
        "ovms",
        "--pull",
        "--source_model",
        "some/model",
        "--model_repository_path",
        "/some/path",
        "--task",
        "text_generation",
        "--min_num_batched_tokens",
        "145",
    };
    int arg_count = 10;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "task: text_generation - error parsing options - unmatched arguments : --min_num_batched_tokens, 145,");
}

TEST_F(OvmsConfigDeathTest, hfBadRerankGraphParameterName) {
    const char* n_argv[] = {
        "ovms",
        "--pull",
        "--source_model",
        "some/model",
        "--model_repository_path",
        "/some/path",
        "--task",
        "rerank",
        "--min_doc_length",
        "1400",
    };
    int arg_count = 10;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "task: rerank - error parsing options - unmatched arguments : --min_doc_length, 1400,");
}

TEST_F(OvmsConfigDeathTest, hfBadTextGenGraphParameterName) {
    const char* n_argv[] = {
        "ovms",
        "--pull",
        "--source_model",
        "some/model",
        "--model_repository_path",
        "/some/path",
        "--task",
        "text_generation",
        "--min_num_batched_tokens",
        "145",
    };
    int arg_count = 10;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "task: text_generation - error parsing options - unmatched arguments : --min_num_batched_tokens, 145,");
}

TEST_F(OvmsConfigDeathTest, hfBadEmbeddingsGraphParameterName) {
    const char* n_argv[] = {
        "ovms",
        "--pull",
        "--source_model",
        "some/model",
        "--model_repository_path",
        "/some/path",
        "--task",
        "embeddings",
        "--normalizes",
        "true",
    };
    int arg_count = 10;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "task: embeddings - error parsing options - unmatched arguments : --normalizes, true,");
}

TEST_F(OvmsConfigDeathTest, hfBadEmbeddingsGraphNoPull) {
    const char* n_argv[] = {
        "ovms",
        "--source_model",
        "some/model",
        "--model_repository_path",
        "/some/path",
        "--task",
        "embeddings",
        "--normalizes",
        "true",
    };
    int arg_count = 9;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "task: embeddings - error parsing options - unmatched arguments : --normalizes, true,");
}

TEST_F(OvmsConfigDeathTest, hfBadTextGenGraphNoPull) {
    const char* n_argv[] = {
        "ovms",
        "--source_model",
        "some/model",
        "--model_repository_path",
        "/some/path",
        "--task",
        "text_generation",
        "--normalizes",
        "true",
    };
    int arg_count = 9;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "task: text_generation - error parsing options - unmatched arguments : --normalizes, true,");
}

TEST_F(OvmsConfigDeathTest, hfBadRerankGraphNoPull) {
    const char* n_argv[] = {
        "ovms",
        "--source_model",
        "some/model",
        "--model_repository_path",
        "/some/path",
        "--task",
        "rerank",
        "--normalizes",
        "true",
    };
    int arg_count = 9;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "task: rerank - error parsing options - unmatched arguments : --normalizes, true,");
}

TEST_F(OvmsConfigDeathTest, hfBadEmbeddingsGraphNoPort) {
    const char* n_argv[] = {
        "ovms",
        "--source_model",
        "OpenVINO/model",
        "--model_repository_path",
        "/some/path",
        "--task",
        "embeddings",
        "--normalize",
        "true",
    };
    int arg_count = 9;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "port and rest_port cannot both be unset");
}

TEST_F(OvmsConfigDeathTest, modifyModelConfigEnableButMissingModelPath) {
    const char* n_argv[] = {
        "ovms",
        "--model_name",
        "name",
        "--add_to_config",
        "--config_path",
        "/config/path"};
    int arg_count = 6;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "Set model_name either with model_path or model_repository_path with add_to_config");
}

TEST_F(OvmsConfigDeathTest, modifyModelConfigEnableWithBadAdditionalParameters) {
    const char* n_argv[] = {
        "ovms",
        "--model_name",
        "name",
        "--add_to_config",
        "--config_path",
        "/config/path",
        "--target_device",
        "GPU",
        "--invalid_param",
        "value",
        "--model_path",
        "/model/path"};
    int arg_count = 12;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "error parsing options - unmatched arguments: --invalid_param, value,");
}

TEST_F(OvmsConfigDeathTest, modifyModelConfigDisableMissingModelName) {
    const char* n_argv[] = {
        "ovms",
        "--remove_from_config",
        "--config_path",
        "/config/path"};
    int arg_count = 4;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "Set model_name with add_to_config/remove_from_config");
}

TEST_F(OvmsConfigDeathTest, modifyModelConfigEnableMissingModelName) {
    const char* n_argv[] = {
        "ovms",
        "--model_repository_path",
        "/repo/path",
        "--add_to_config",
        "--config_path",
        "/config/path"};
    int arg_count = 6;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "Set model_name with add_to_config/remove_from_config");
}

TEST_F(OvmsConfigDeathTest, modifyModelConfigDisableMissingModelNameWithPath) {
    const char* n_argv[] = {
        "ovms",
        "--model_path",
        "/path1",
        "--add_to_config",
        "--config_path",
        "/config/path"};
    int arg_count = 6;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "Set model_name with add_to_config/remove_from_config");
}
TEST_F(OvmsConfigDeathTest, hfBadImageGenerationGraphNoPull) {
    const char* n_argv[] = {
        "ovms",
        "--source_model",
        "some/model",
        "--model_repository_path",
        "/some/path",
        "--task",
        "image_generation",
        "--unsupported_param",
        "true",
    };
    int arg_count = 9;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "task: image_generation - error parsing options - unmatched arguments : --unsupported_param, true,");
}

TEST_F(OvmsConfigDeathTest, hfPullNoSourceModel) {
    const char* n_argv[] = {
        "ovms",
        "--pull",
        "--model_repository_path",
        "/some/path",
        "--task",
        "embeddings",
        "--normalize",
        "true",
    };
    int arg_count = 8;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "source_model parameter is required for pull mode");
}

TEST_F(OvmsConfigDeathTest, hfSourceModelWithoutTask) {
    const char* n_argv[] = {
        "ovms",
        "--source_model",
        "some/model",
        "--model_repository_path",
        "/some/path",
    };
    int arg_count = 5;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "Could not infer model task");
}

TEST_F(OvmsConfigDeathTest, hfSourceModelWithoutTaskUnreachableEndpoint) {
    EnvGuard envGuard;
    envGuard.set("https_proxy", "");
    envGuard.set("HF_ENDPOINT", "https://127.0.0.1:1/");
    const char* n_argv[] = {
        "ovms",
        "--source_model",
        "some/model",
        "--model_repository_path",
        "/some/path",
    };
    int arg_count = 5;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "could not reach the model endpoint");
}

TEST_F(OvmsConfigDeathTest, hfSourceModelWithoutTaskInvalidArchitectureLocal) {
    auto currentPath = std::filesystem::current_path();
    auto repoPath = std::filesystem::weakly_canonical(currentPath / ".." / ".." / "src/test/models_config_json").string();
    const char* n_argv[] = {
        "ovms",
        "--source_model",
        "invalid_architecture",
        "--model_repository_path",
        (char*)repoPath.c_str(),
    };
    int arg_count = 5;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "Could not infer model task");
}

TEST_F(OvmsConfigDeathTest, hfSourceModelWithoutTaskNoArchitecturesLocal) {
    auto currentPath = std::filesystem::current_path();
    auto repoPath = std::filesystem::weakly_canonical(currentPath / ".." / ".." / "src/test/models_config_json").string();
    const char* n_argv[] = {
        "ovms",
        "--source_model",
        "no_architectures",
        "--model_repository_path",
        (char*)repoPath.c_str(),
    };
    int arg_count = 5;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "Could not infer model task");
}

TEST_F(OvmsConfigDeathTest, hfPullNoRepositoryPath) {
    const char* n_argv[] = {
        "ovms",
        "--pull",
        "--source_model",
        "some/model",
        "--task",
        "embeddings",
        "--normalize",
        "true",
    };
    int arg_count = 8;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "model_repository_path parameter is required for pull mode");
}

TEST_F(OvmsConfigDeathTest, hfPullWrongPrecisionParameter) {
    const char* n_argv[] = {
        "ovms",
        "--pull",
        "--source_model",
        "Openvino/model",
        "--task",
        "embeddings",
        "--weight-format",
        "int4",
        "--model_repository_path",
        "/models",
    };
    int arg_count = 10;
    EXPECT_THROW(ovms::Config::instance().parse(arg_count, n_argv), std::logic_error);
}

TEST_F(OvmsConfigDeathTest, hfPullWrongQuantizationParameter) {
    const char* n_argv[] = {
        "ovms",
        "--pull",
        "--source_model",
        "Openvino/model",
        "--task",
        "embeddings",
        "--extra_quantization_params",
        "int4",
        "--model_repository_path",
        "/models",
    };
    int arg_count = 10;
    EXPECT_THROW(ovms::Config::instance().parse(arg_count, n_argv), std::logic_error);
}

TEST_F(OvmsConfigDeathTest, WrongPrecisionParameter) {
    const char* n_argv[] = {
        "ovms",
        "--config_path",
        "/config.json",
        "--port",
        "44",
        "--weight-format",
        "int4",
    };
    int arg_count = 7;
    EXPECT_THROW(ovms::Config::instance().parse(arg_count, n_argv), std::logic_error);
}

TEST_F(OvmsConfigDeathTest, WrongQuantizationParameter) {
    const char* n_argv[] = {
        "ovms",
        "--config_path",
        "/config.json",
        "--port",
        "44",
        "--extra_quantization_params",
        "int4",
    };
    int arg_count = 7;
    EXPECT_THROW(ovms::Config::instance().parse(arg_count, n_argv), std::logic_error);
}

TEST_F(OvmsConfigDeathTest, simultaneousPullAndListModels) {
    const char* n_argv[] = {
        "ovms",
        "--pull",
        "--source_model",
        "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov",
        "--model_repository_path",
        "/models",
        "--task",
        "text_generation",
        "--list_models"};
    int arg_count = 9;

    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "--list_models cannot be used with --pull or --task") << createCmd(arg_count, n_argv) << buffer.str();
}

TEST_F(OvmsConfigDeathTest, simultaneousAddToConfigAndListModels) {
    std::string modelName = "name1";
    std::string modelPath = "/path/for/name1";
    std::string configPath = "test/repository";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--add_to_config",
        (char*)"--config_path",
        (char*)configPath.c_str(),
        (char*)"--model_name",
        (char*)modelName.c_str(),
        (char*)"--model_path",
        (char*)modelPath.c_str(),
        "--list_models"};
    int arg_count = 9;

    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "--list_models cannot be used with --add_to_config") << createCmd(arg_count, n_argv) << buffer.str();
}

TEST_F(OvmsConfigDeathTest, simultaneousRemoveFromConfigAndListModels) {
    std::string modelName = "name1";
    std::string configPath = "test/repository";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--remove_from_config",
        (char*)"--config_path",
        (char*)configPath.c_str(),
        (char*)"--model_name",
        (char*)modelName.c_str(),
        "--list_models"};
    int arg_count = 7;

    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "--list_models cannot be used with --remove_from_config") << createCmd(arg_count, n_argv) << buffer.str();
}

TEST_F(OvmsConfigDeathTest, simultaneousRemoveFromConfigAndModelPath) {
    std::string modelName = "name1";
    std::string configPath = "test/repository";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--remove_from_config",
        (char*)"--config_path",
        (char*)configPath.c_str(),
        (char*)"--model_name",
        (char*)modelName.c_str(),
        (char*)"--model_path",
        (char*)configPath.c_str()};
    int arg_count = 8;

    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "--model_path cannot be used with --remove_from_config") << createCmd(arg_count, n_argv) << buffer.str();
}

TEST_F(OvmsConfigDeathTest, simultaneousPullAndAdd) {
    std::string modelName = "name1";
    std::string modelPath = "/path/for/name1";
    std::string configPath = "test/repository";
    const char* n_argv[] = {
        "ovms",
        "--pull",
        "--source_model",
        "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov",
        "--model_repository_path",
        "/models",
        "--task",
        "text_generation",
        (char*)"--add_to_config",
        (char*)"--config_path",
        (char*)configPath.c_str(),
        (char*)"--model_name",
        (char*)modelName.c_str(),
        (char*)"--model_path",
        (char*)modelPath.c_str(),
    };
    int arg_count = 15;

    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "--add_to_config cannot be used with --pull or --task") << createCmd(arg_count, n_argv) << buffer.str();
}

TEST_F(OvmsConfigDeathTest, simultaneousPullAndRemove) {
    std::string modelName = "name1";
    std::string configPath = "test/repository";
    const char* n_argv[] = {
        "ovms",
        "--pull",
        "--source_model",
        "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov",
        "--model_repository_path",
        "/models",
        "--task",
        "text_generation",
        (char*)"--remove_from_config",
        (char*)"--config_path",
        (char*)configPath.c_str(),
        (char*)"--model_name",
        (char*)modelName.c_str(),
    };
    int arg_count = 13;

    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "--remove_from_config cannot be used with --pull or --task") << createCmd(arg_count, n_argv) << buffer.str();
}

TEST(OvmsGraphConfigTest, positiveAllChangedTextGeneration) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--task",
        (char*)"text_generation",
        (char*)"--pipeline_type",
        (char*)"VLM",
        (char*)"--max_num_seqs",
        (char*)"128",
        (char*)"--target_device",
        (char*)"NPU",
        (char*)"--enable_prefix_caching",
        (char*)"true",
        (char*)"--cache_size",
        (char*)"20",
        (char*)"--max_num_batched_tokens",
        (char*)"16",
        (char*)"--dynamic_split_fuse",
        (char*)"true",
        (char*)"--draft_source_model",
        (char*)"/draft/model/source",
        (char*)"--reasoning_parser",
        (char*)"qwen3",
        (char*)"--tool_parser",
        (char*)"hermes3",
        (char*)"--enable_tool_guided_generation",
        (char*)"true",
        (char*)"--model_distribution_policy",
        (char*)"TENSOR_PARALLEL",
        (char*)"--max_prompt_len",
        (char*)"2048",
        (char*)"--kv_cache_precision",
        (char*)"u8"};

    int arg_count = 36;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    auto& hfSettings = config.getServerSettings().hfSettings;
    auto& exportSettings = hfSettings.exportSettings;
    ASSERT_EQ(hfSettings.sourceModel, modelName);
    ASSERT_EQ(hfSettings.downloadPath, downloadPath);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_MODE);
    ovms::TextGenGraphSettingsImpl graphSettings = std::get<ovms::TextGenGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_EQ(graphSettings.pipelineType.value(), "VLM");
    ASSERT_EQ(exportSettings.modelPath, "./");
    ASSERT_EQ(graphSettings.maxNumSeqs, 128);
    ASSERT_EQ(exportSettings.targetDevice, "NPU");
    ASSERT_EQ(exportSettings.pluginConfig.kvCachePrecision.has_value(), true);
    ASSERT_EQ(exportSettings.pluginConfig.kvCachePrecision.value(), "u8");
    ASSERT_EQ(graphSettings.enablePrefixCaching, "true");
    ASSERT_EQ(graphSettings.cacheSize, 20);
    ASSERT_EQ(graphSettings.maxNumBatchedTokens.value(), 16);
    ASSERT_EQ(graphSettings.dynamicSplitFuse, "true");
    ASSERT_EQ(graphSettings.draftModelDirName.value(), "/draft/model/source");
    ASSERT_EQ(graphSettings.reasoningParser.value(), "qwen3");
    ASSERT_EQ(graphSettings.toolParser.value(), "hermes3");
    ASSERT_EQ(graphSettings.enableToolGuidedGeneration, "true");
    ASSERT_EQ(exportSettings.pluginConfig.modelDistributionPolicy.has_value(), true);
    ASSERT_EQ(exportSettings.pluginConfig.modelDistributionPolicy.value(), "TENSOR_PARALLEL");
    ASSERT_EQ(exportSettings.pluginConfig.maxPromptLength.has_value(), true);
    ASSERT_EQ(exportSettings.pluginConfig.maxPromptLength.value(), 2048);
    ASSERT_EQ(exportSettings.pluginConfig.kvCachePrecision.value(), "u8");
    ASSERT_EQ(exportSettings.pluginConfig.useNpuPrefixCaching.value(), true);
}

TEST(OvmsGraphConfigTest, positiveSomeChangedTextGeneration) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--overwrite_models",
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--task",
        (char*)"text_generation",
        (char*)"--pipeline_type",
        (char*)"VLM",
        (char*)"--max_num_seqs",
        (char*)"128",
        (char*)"--target_device",
        (char*)"NPU",
    };

    int arg_count = 15;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    auto& hfSettings = config.getServerSettings().hfSettings;
    auto& exportSettings = hfSettings.exportSettings;
    ASSERT_EQ(hfSettings.sourceModel, modelName);
    ASSERT_EQ(hfSettings.downloadPath, downloadPath);
    ASSERT_EQ(hfSettings.overwriteModels, true);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_MODE);
    ovms::TextGenGraphSettingsImpl graphSettings = std::get<ovms::TextGenGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_EQ(exportSettings.modelName, modelName);
    ASSERT_EQ(graphSettings.pipelineType.value(), "VLM");
    ASSERT_EQ(exportSettings.modelPath, "./");
    ASSERT_EQ(graphSettings.maxNumSeqs, 128);
    ASSERT_EQ(exportSettings.targetDevice, "NPU");
    ASSERT_EQ(exportSettings.pluginConfig.kvCachePrecision.has_value(), false);
    ASSERT_EQ(graphSettings.enablePrefixCaching, "true");
    ASSERT_EQ(graphSettings.cacheSize, 0);
    ASSERT_EQ(graphSettings.maxNumBatchedTokens.has_value(), false);
    ASSERT_EQ(graphSettings.dynamicSplitFuse, "true");
    ASSERT_EQ(graphSettings.draftModelDirName.has_value(), false);
}

TEST(OvmsGraphConfigTest, positiveTaskTextGen) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--task",
        (char*)"text_generation",
    };

    int arg_count = 8;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);
    auto& hfSettings = config.getServerSettings().hfSettings;
    auto& exportSettings = hfSettings.exportSettings;
    ASSERT_EQ(hfSettings.sourceModel, modelName);
    ASSERT_EQ(hfSettings.downloadPath, downloadPath);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_MODE);
    ovms::TextGenGraphSettingsImpl graphSettings = std::get<ovms::TextGenGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_EQ(exportSettings.modelName, modelName);
    ASSERT_EQ(graphSettings.pipelineType.has_value(), false);
    ASSERT_EQ(exportSettings.modelPath, "./");
    ASSERT_EQ(graphSettings.maxNumSeqs, 256);
    ASSERT_EQ(exportSettings.targetDevice, "");
    ASSERT_EQ(exportSettings.pluginConfig.kvCachePrecision.has_value(), false);
    ASSERT_EQ(graphSettings.enablePrefixCaching, "true");
    ASSERT_EQ(graphSettings.cacheSize, 0);
    ASSERT_EQ(graphSettings.maxNumBatchedTokens.has_value(), false);
    ASSERT_EQ(graphSettings.dynamicSplitFuse, "true");
    ASSERT_EQ(graphSettings.draftModelDirName.has_value(), false);
    ASSERT_EQ(graphSettings.reasoningParser.has_value(), false);
    ASSERT_EQ(graphSettings.toolParser.has_value(), false);
}

TEST(OvmsExportHfSettingsTest, positiveDefault) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--overwrite_models",
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--task",
        (char*)"text_generation",
    };

    int arg_count = 9;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    auto& hfSettings = config.getServerSettings().hfSettings;
    ASSERT_EQ(hfSettings.sourceModel, modelName);
    ASSERT_EQ(hfSettings.downloadPath, downloadPath);
    ASSERT_EQ(hfSettings.overwriteModels, true);
    ASSERT_EQ(hfSettings.exportSettings.precision, "int8");
    ASSERT_EQ(hfSettings.exportSettings.targetDevice, "");
    ASSERT_EQ(hfSettings.downloadType, ovms::GIT_CLONE_DOWNLOAD);
    ASSERT_EQ(hfSettings.exportSettings.extraQuantizationParams.has_value(), false);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_MODE);
}
TEST(OvmsExportHfSettingsTest, pullFromHfOutsideOvOrg) {
    std::string modelName = "NonOpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--task",
        (char*)"text_generation",
    };

    int arg_count = 8;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    auto& hfSettings = config.getServerSettings().hfSettings;
    ASSERT_EQ(hfSettings.sourceModel, modelName);
    ASSERT_EQ(hfSettings.downloadPath, downloadPath);
    ASSERT_EQ(hfSettings.downloadType, ovms::GIT_CLONE_DOWNLOAD);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_MODE);
}

TEST(OvmsExportHfSettingsTest, allChanged) {
    std::string modelName = "NonOpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--overwrite_models",
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--weight-format",
        (char*)"fp64",
        (char*)"--extra_quantization_params",
        (char*)"--sym --ratio 1.0",
        (char*)"--target_device",
        (char*)"NPU",
        (char*)"--task",
        (char*)"text_generation",
        (char*)"--plugin_config",
        (char*)"{\"NUM_STREAMS\":\"2\"}",
        (char*)"--cache_dir",
        (char*)"/tmp/cache_dir_with_gold"};

    int arg_count = 19;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    auto& serverSettings = config.getServerSettings();
    auto& hfSettings = serverSettings.hfSettings;
    auto& exportSettings = hfSettings.exportSettings;
    ASSERT_EQ(hfSettings.sourceModel, modelName);
    ASSERT_EQ(hfSettings.downloadPath, downloadPath);
    ASSERT_EQ(hfSettings.overwriteModels, true);
    ASSERT_EQ(exportSettings.precision, "fp64");
    ASSERT_EQ(exportSettings.targetDevice, "NPU");
    ASSERT_EQ(hfSettings.downloadType, ovms::OPTIMUM_CLI_DOWNLOAD);
    ASSERT_EQ(exportSettings.extraQuantizationParams.value(), "--sym --ratio 1.0");
    ASSERT_EQ(exportSettings.pluginConfig.cacheDir.value(), "/tmp/cache_dir_with_gold");
    // here we expect only what is passed by user not all plugin parameters passed to genai
    ASSERT_EQ(hfSettings.exportSettings.pluginConfig.manualString.value(), "{\"NUM_STREAMS\":\"2\"}");
    ASSERT_EQ(serverSettings.cacheDir, "/tmp/cache_dir_with_gold");
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_MODE);
}

TEST(OvmsExportHfSettingsTest, allChangedPullAndStart) {
    std::string modelName = "NonOpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--rest_port",
        (char*)"8080",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--overwrite_models",
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--weight-format",
        (char*)"fp64",
        (char*)"--extra_quantization_params",
        (char*)"--sym --ratio 1.0",
        (char*)"--target_device",
        (char*)"NPU",
        (char*)"--task",
        (char*)"text_generation",
        (char*)"--plugin_config",
        (char*)"{\"NUM_STREAMS\":\"2\"}",
        (char*)"--cache_dir",
        (char*)"/tmp/cache_dir_with_gold"};

    int arg_count = 20;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    auto& hfSettings = config.getServerSettings().hfSettings;
    auto& exportSettings = hfSettings.exportSettings;
    ASSERT_EQ(hfSettings.sourceModel, modelName);
    ASSERT_EQ(hfSettings.downloadPath, downloadPath);
    ASSERT_EQ(hfSettings.overwriteModels, true);
    ASSERT_EQ(exportSettings.precision, "fp64");
    ASSERT_EQ(exportSettings.targetDevice, "NPU");
    ASSERT_EQ(hfSettings.downloadType, ovms::OPTIMUM_CLI_DOWNLOAD);
    ASSERT_EQ(exportSettings.extraQuantizationParams.value(), "--sym --ratio 1.0");
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_AND_START_MODE);
    ASSERT_EQ(exportSettings.pluginConfig.manualString.value(), "{\"NUM_STREAMS\":\"2\"}");
    ASSERT_EQ(exportSettings.pluginConfig.cacheDir.value(), "/tmp/cache_dir_with_gold");
}

TEST(OvmsGraphConfigTest, positiveDefault) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--task",
        (char*)"text_generation",
    };

    int arg_count = 8;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);
    auto& hfSettings = config.getServerSettings().hfSettings;
    auto& exportSettings = hfSettings.exportSettings;
    ASSERT_EQ(hfSettings.sourceModel, modelName);
    ASSERT_EQ(hfSettings.downloadPath, downloadPath);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_MODE);
    ASSERT_EQ(hfSettings.task, ovms::TEXT_GENERATION_GRAPH);
    ovms::TextGenGraphSettingsImpl graphSettings = std::get<ovms::TextGenGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_EQ(graphSettings.pipelineType.has_value(), false);
    ASSERT_EQ(exportSettings.modelPath, "./");
    ASSERT_EQ(graphSettings.maxNumSeqs, 256);
    ASSERT_EQ(exportSettings.targetDevice, "");
    ASSERT_EQ(exportSettings.pluginConfig.kvCachePrecision.has_value(), false);
    ASSERT_EQ(graphSettings.enablePrefixCaching, "true");
    ASSERT_EQ(graphSettings.cacheSize, 0);
    ASSERT_EQ(graphSettings.maxNumBatchedTokens.has_value(), false);
    ASSERT_EQ(graphSettings.dynamicSplitFuse, "true");
    ASSERT_EQ(graphSettings.draftModelDirName.has_value(), false);
    ASSERT_EQ(graphSettings.reasoningParser.has_value(), false);
    ASSERT_EQ(graphSettings.toolParser.has_value(), false);
}

TEST(OvmsGraphConfigTest, ggufFilenameWithoutTaskDefaultsToTextGeneration) {
    std::string modelName = "Qwen/Qwen2.5-0.5B-Instruct-GGUF";
    std::string ggufFilename = "qwen2.5-0.5b-instruct-q4_k_m.gguf";
    std::string downloadPath = "test/repository";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--gguf_filename",
        (char*)ggufFilename.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
    };

    int arg_count = 8;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);
    auto& hfSettings = config.getServerSettings().hfSettings;
    ASSERT_EQ(hfSettings.sourceModel, modelName);
    ASSERT_EQ(hfSettings.ggufFilename.value(), ggufFilename);
    ASSERT_EQ(hfSettings.downloadType, ovms::GGUF_DOWNLOAD);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_MODE);
    ASSERT_EQ(hfSettings.task, ovms::TEXT_GENERATION_GRAPH);
    ASSERT_TRUE(std::holds_alternative<ovms::TextGenGraphSettingsImpl>(hfSettings.graphSettings));
}

TEST(OvmsGraphConfigTest, positiveDefaultStart) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--task",
        (char*)"text_generation",
        (char*)"--port",
        (char*)"8080",
    };

    int arg_count = 9;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);
    auto& hfSettings = config.getServerSettings().hfSettings;
    auto& exportSettings = hfSettings.exportSettings;
    ASSERT_EQ(hfSettings.sourceModel, modelName);
    ASSERT_EQ(hfSettings.downloadPath, downloadPath);
    ASSERT_EQ(hfSettings.overwriteModels, false);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_AND_START_MODE);
    ASSERT_EQ(hfSettings.task, ovms::TEXT_GENERATION_GRAPH);
    ovms::TextGenGraphSettingsImpl graphSettings = std::get<ovms::TextGenGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_EQ(graphSettings.pipelineType.has_value(), false);
    ASSERT_EQ(exportSettings.modelPath, "./");
    ASSERT_EQ(graphSettings.maxNumSeqs, 256);
    ASSERT_EQ(exportSettings.targetDevice, "");
    ASSERT_EQ(exportSettings.pluginConfig.kvCachePrecision.has_value(), false);
    ASSERT_EQ(graphSettings.enablePrefixCaching, "true");
    ASSERT_EQ(graphSettings.cacheSize, 0);
    ASSERT_EQ(graphSettings.maxNumBatchedTokens.has_value(), false);
    ASSERT_EQ(graphSettings.dynamicSplitFuse, "true");
    ASSERT_EQ(graphSettings.draftModelDirName.has_value(), false);
    ASSERT_EQ(graphSettings.reasoningParser.has_value(), false);
    ASSERT_EQ(graphSettings.toolParser.has_value(), false);
}

TEST(OvmsGraphConfigTest, positiveTargetDeviceHetero) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--task",
        (char*)"text_generation",
        (char*)"--target_device",
        (char*)"HETERO",
    };

    int arg_count = 10;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);
    auto& hfSettings = config.getServerSettings().hfSettings;
    ovms::TextGenGraphSettingsImpl graphSettings = std::get<ovms::TextGenGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_EQ(hfSettings.exportSettings.targetDevice, "HETERO");
}

TEST(OvmsGraphConfigTest, positiveTargetDeviceSpecificGPU) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--task",
        (char*)"text_generation",
        (char*)"--target_device",
        (char*)"GPU.1",
    };

    int arg_count = 10;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);
    auto& hfSettings = config.getServerSettings().hfSettings;
    ovms::TextGenGraphSettingsImpl graphSettings = std::get<ovms::TextGenGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_EQ(hfSettings.exportSettings.targetDevice, "GPU.1");
}

TEST(OvmsGraphConfigTest, negativePipelineType) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--task",
        (char*)"text_generation",
        (char*)"--pipeline_type",
        (char*)"INVALID",
    };

    int arg_count = 10;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "pipeline_type: INVALID is not allowed. Supported types: LM, LM_CB, VLM, VLM_CB, OMNI, AUTO");
}

TEST(OvmsGraphConfigTest, negativeTargetDevice) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--task",
        (char*)"text_generation",
        (char*)"--target_device",
        (char*)"INVALID",
    };

    int arg_count = 10;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "target_device: INVALID is not allowed. Supported devices: CPU, GPU, NPU, HETERO");
}

TEST(OvmsGraphConfigTest, negativeEnablePrefixCaching) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--task",
        (char*)"text_generation",
        (char*)"--enable_prefix_caching",
        (char*)"INVALID",
    };

    int arg_count = 10;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "enable_prefix_caching: INVALID is not allowed. Supported values: true, false");
}

TEST(OvmsGraphConfigTest, negativeDynamicSplitFuse) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--task",
        (char*)"text_generation",
        (char*)"--dynamic_split_fuse",
        (char*)"INVALID",
    };

    int arg_count = 10;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "dynamic_split_fuse: INVALID is not allowed. Supported values: true, false");
}

TEST(OvmsGraphConfigTest, positiveAllChangedRerank) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    std::string servingName = "FastDraft";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--task",
        (char*)"rerank",
        (char*)"--target_device",
        (char*)"GPU",
        (char*)"--max_allowed_chunks",
        (char*)"1002",
        (char*)"--num_streams",
        (char*)"2",
        (char*)"--model_name",
        (char*)servingName.c_str(),
        (char*)"--plugin_config",
        (char*)"{\"SOME_KEY\":\"SOME_VALUE\"}",
        (char*)"--cache_dir",
        (char*)"/tmp/cache_dir_with_emptiness"};

    int arg_count = 20;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    auto& hfSettings = config.getServerSettings().hfSettings;
    auto& exportSettings = hfSettings.exportSettings;
    ASSERT_EQ(hfSettings.sourceModel, modelName);
    ASSERT_EQ(hfSettings.downloadPath, downloadPath);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_MODE);
    ASSERT_EQ(hfSettings.task, ovms::RERANK_GRAPH);
    ovms::RerankGraphSettingsImpl rerankGraphSettings = std::get<ovms::RerankGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_EQ(rerankGraphSettings.maxAllowedChunks, 1002);
    ASSERT_EQ(exportSettings.pluginConfig.numStreams, 2);
    ASSERT_EQ(exportSettings.targetDevice, "GPU");
    ASSERT_EQ(exportSettings.modelName, servingName);
    ASSERT_EQ(exportSettings.modelPath, "./");
    ASSERT_EQ(hfSettings.exportSettings.pluginConfig.cacheDir.value(), "/tmp/cache_dir_with_emptiness");
    ASSERT_EQ(hfSettings.exportSettings.pluginConfig.manualString.value(), "{\"SOME_KEY\":\"SOME_VALUE\"}");
}

TEST(OvmsGraphConfigTest, positiveAllChangedRerankStart) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    std::string servingName = "FastDraft";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--task",
        (char*)"rerank",
        (char*)"--target_device",
        (char*)"GPU",
        (char*)"--max_allowed_chunks",
        (char*)"1002",
        (char*)"--num_streams",
        (char*)"2",
        (char*)"--model_name",
        (char*)servingName.c_str(),
        (char*)"--port",
        (char*)"8080",
    };

    int arg_count = 17;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    auto& hfSettings = config.getServerSettings().hfSettings;
    auto& exportSettings = hfSettings.exportSettings;
    ASSERT_EQ(hfSettings.sourceModel, modelName);
    ASSERT_EQ(hfSettings.downloadPath, downloadPath);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_AND_START_MODE);
    ASSERT_EQ(hfSettings.task, ovms::RERANK_GRAPH);
    ovms::RerankGraphSettingsImpl rerankGraphSettings = std::get<ovms::RerankGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_EQ(rerankGraphSettings.maxAllowedChunks, 1002);
    ASSERT_EQ(exportSettings.pluginConfig.numStreams, 2);
    ASSERT_EQ(exportSettings.targetDevice, "GPU");
    ASSERT_EQ(exportSettings.modelName, servingName);
    ASSERT_EQ(exportSettings.modelPath, "./");
}

TEST(OvmsGraphConfigTest, positiveDefaultRerank) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    std::string servingName = "FastDraft";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--task",
        (char*)"rerank",
    };

    int arg_count = 8;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    auto& hfSettings = config.getServerSettings().hfSettings;
    auto& exportSettings = hfSettings.exportSettings;
    ASSERT_EQ(hfSettings.sourceModel, modelName);
    ASSERT_EQ(hfSettings.downloadPath, downloadPath);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_MODE);
    ASSERT_EQ(hfSettings.task, ovms::RERANK_GRAPH);
    ovms::RerankGraphSettingsImpl rerankGraphSettings = std::get<ovms::RerankGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_EQ(rerankGraphSettings.maxAllowedChunks, 10000);
    ASSERT_EQ(exportSettings.pluginConfig.numStreams, 1);
    ASSERT_EQ(exportSettings.targetDevice, "");
    ASSERT_EQ(exportSettings.modelName, modelName);
    ASSERT_EQ(exportSettings.modelPath, "./");
}

TEST(OvmsGraphConfigTest, positiveSomeChangedRerank) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    std::string servingName = "FastDraft";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--max_allowed_chunks",
        (char*)"2",
        (char*)"--task",
        (char*)"rerank",
        (char*)"--target_device",
        (char*)"GPU",
        (char*)"--model_name",
        (char*)servingName.c_str(),
    };

    int arg_count = 14;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    auto& hfSettings = config.getServerSettings().hfSettings;
    auto& exportSettings = hfSettings.exportSettings;
    ASSERT_EQ(hfSettings.sourceModel, modelName);
    ASSERT_EQ(hfSettings.downloadPath, downloadPath);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_MODE);
    ASSERT_EQ(hfSettings.task, ovms::RERANK_GRAPH);
    ovms::RerankGraphSettingsImpl rerankGraphSettings = std::get<ovms::RerankGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_EQ(rerankGraphSettings.maxAllowedChunks, 2);
    ASSERT_EQ(exportSettings.pluginConfig.numStreams, 1);
    ASSERT_EQ(exportSettings.targetDevice, "GPU");
    ASSERT_EQ(exportSettings.modelName, servingName);
    ASSERT_EQ(exportSettings.modelPath, "./");
}

TEST(OvmsGraphConfigTest, positiveAllChangedImageGeneration) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--task",
        (char*)"image_generation",
        (char*)"--cache_dir",
        (char*)"/cache",
        (char*)"--target_device",
        (char*)"GPU GPU NPU",
        (char*)"--num_streams",
        (char*)"14",
        (char*)"--num_images_per_prompt",
        (char*)"6",
        (char*)"--guidance_scale",
        (char*)"8.2",
        (char*)"--resolution",
        (char*)" 3000x4000 200x700 100x200",
        (char*)"--max_resolution",
        (char*)"3000x4000",
        (char*)"--default_resolution",
        (char*)"300x400",
        (char*)"--max_num_images_per_prompt",
        (char*)"7",
        (char*)"--default_num_inference_steps",
        (char*)"2",
        (char*)"--max_num_inference_steps",
        (char*)"3",
        (char*)"--plugin_config",
        (char*)"{\"SOME_KEY\":\"SOME_VALUE\"}",
    };

    int arg_count = 32;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    auto& hfSettings = config.getServerSettings().hfSettings;
    auto& exportSettings = hfSettings.exportSettings;
    ASSERT_EQ(hfSettings.sourceModel, modelName);
    ASSERT_EQ(hfSettings.downloadPath, downloadPath);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_MODE);
    ASSERT_EQ(hfSettings.task, ovms::IMAGE_GENERATION_GRAPH);
    ovms::ImageGenerationGraphSettingsImpl imageGenerationGraphSettings = std::get<ovms::ImageGenerationGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_EQ(exportSettings.targetDevice, "GPU GPU NPU");
    ASSERT_EQ(imageGenerationGraphSettings.resolution, " 3000x4000 200x700 100x200");
    ASSERT_TRUE(imageGenerationGraphSettings.guidanceScale.has_value());
    ASSERT_NEAR(imageGenerationGraphSettings.guidanceScale.value(), 8.2, 1e-5);
    ASSERT_TRUE(imageGenerationGraphSettings.numImagesPerPrompt.has_value());
    ASSERT_EQ(imageGenerationGraphSettings.numImagesPerPrompt.value(), 6);
    ASSERT_EQ(imageGenerationGraphSettings.defaultResolution, "300x400");
    ASSERT_TRUE(imageGenerationGraphSettings.maxNumberImagesPerPrompt.has_value());
    ASSERT_EQ(imageGenerationGraphSettings.maxNumberImagesPerPrompt.value(), 7);
    ASSERT_TRUE(imageGenerationGraphSettings.defaultNumInferenceSteps.has_value());
    ASSERT_EQ(imageGenerationGraphSettings.defaultNumInferenceSteps.value(), 2);
    ASSERT_TRUE(imageGenerationGraphSettings.maxNumInferenceSteps.has_value());
    ASSERT_EQ(imageGenerationGraphSettings.maxNumInferenceSteps.value(), 3);
    ASSERT_EQ(exportSettings.pluginConfig.numStreams, 14);
    ASSERT_EQ(exportSettings.pluginConfig.cacheDir.value(), "/cache");
    ASSERT_EQ(exportSettings.pluginConfig.manualString.value(), "{\"SOME_KEY\":\"SOME_VALUE\"}");
}

TEST(OvmsGraphConfigTest, positiveImageGenerationWithSourceLoras) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--task",
        (char*)"image_generation",
        (char*)"--source_loras=pokemon=juliensimon/sd-pokemon-lora@weights.safetensors,anime=org/anime-lora",
    };

    int arg_count = 9;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    auto& hfSettings = config.getServerSettings().hfSettings;
    ASSERT_EQ(hfSettings.task, ovms::IMAGE_GENERATION_GRAPH);
    ovms::ImageGenerationGraphSettingsImpl imageGenerationGraphSettings = std::get<ovms::ImageGenerationGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_EQ(imageGenerationGraphSettings.loraAdapters.size(), 2);
    ASSERT_EQ(imageGenerationGraphSettings.loraAdapters[0].alias, "pokemon");
    ASSERT_EQ(imageGenerationGraphSettings.loraAdapters[0].sourceLora, "juliensimon/sd-pokemon-lora");
    ASSERT_EQ(imageGenerationGraphSettings.loraAdapters[0].safetensorsFile.value(), "weights.safetensors");
    ASSERT_EQ(imageGenerationGraphSettings.loraAdapters[0].sourceType, ovms::LoraSourceType::HF_REPO);
    ASSERT_EQ(imageGenerationGraphSettings.loraAdapters[1].alias, "anime");
    ASSERT_EQ(imageGenerationGraphSettings.loraAdapters[1].sourceLora, "org/anime-lora");
    ASSERT_FALSE(imageGenerationGraphSettings.loraAdapters[1].safetensorsFile.has_value());
    ASSERT_EQ(imageGenerationGraphSettings.loraAdapters[1].sourceType, ovms::LoraSourceType::HF_REPO);
}

TEST(OvmsGraphConfigTest, positiveDefaultImageGeneration) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--task",
        (char*)"image_generation",
    };

    int arg_count = 8;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    auto& hfSettings = config.getServerSettings().hfSettings;
    auto& exportSettings = hfSettings.exportSettings;
    ASSERT_EQ(hfSettings.sourceModel, modelName);
    ASSERT_EQ(hfSettings.downloadPath, downloadPath);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_MODE);
    ASSERT_EQ(hfSettings.task, ovms::IMAGE_GENERATION_GRAPH);
    ovms::ImageGenerationGraphSettingsImpl imageGenerationGraphSettings = std::get<ovms::ImageGenerationGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_EQ(exportSettings.targetDevice, "");
    ASSERT_TRUE(imageGenerationGraphSettings.maxResolution.empty());
    ASSERT_TRUE(imageGenerationGraphSettings.defaultResolution.empty());
    ASSERT_FALSE(imageGenerationGraphSettings.maxNumberImagesPerPrompt.has_value());
    ASSERT_FALSE(imageGenerationGraphSettings.defaultNumInferenceSteps.has_value());
    ASSERT_FALSE(imageGenerationGraphSettings.maxNumInferenceSteps.has_value());
    ASSERT_TRUE(exportSettings.pluginConfig.empty());
}

TEST(OvmsGraphConfigTest, positiveAllChangedEmbeddings) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    std::string servingName = "FastDraft";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--pooling",
        (char*)"CLS",
        (char*)"--task",
        (char*)"embeddings",
        (char*)"--target_device",
        (char*)"GPU",
        (char*)"--normalize",
        (char*)"false",
        (char*)"--truncate",
        (char*)"true",
        (char*)"--num_streams",
        (char*)"2",
        (char*)"--model_name",
        (char*)servingName.c_str(),
        (char*)"--plugin_config",
        (char*)"{\"SOME_KEY\":\"SOME_VALUE\"}",
        (char*)"--cache_dir",
        (char*)"/tmp/cache_dir_with_emptiness",
        (char*)"--max_length",
        (char*)"512"};

    int arg_count = 26;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    auto& hfSettings = config.getServerSettings().hfSettings;
    auto& exportSettings = hfSettings.exportSettings;
    ASSERT_EQ(hfSettings.sourceModel, modelName);
    ASSERT_EQ(hfSettings.downloadPath, downloadPath);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_MODE);
    ASSERT_EQ(hfSettings.task, ovms::EMBEDDINGS_GRAPH);
    ovms::EmbeddingsGraphSettingsImpl embeddingsGraphSettings = std::get<ovms::EmbeddingsGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_EQ(embeddingsGraphSettings.normalize, "false");
    ASSERT_EQ(embeddingsGraphSettings.truncate, "true");
    ASSERT_TRUE(embeddingsGraphSettings.pooling.has_value());
    ASSERT_EQ(embeddingsGraphSettings.pooling.value(), "CLS");
    ASSERT_TRUE(embeddingsGraphSettings.maxLength.has_value());
    ASSERT_EQ(embeddingsGraphSettings.maxLength.value(), 512);
    ASSERT_EQ(exportSettings.pluginConfig.numStreams, 2);
    ASSERT_EQ(exportSettings.targetDevice, "GPU");
    ASSERT_EQ(exportSettings.modelName, servingName);
    ASSERT_EQ(exportSettings.modelPath, "./");
    ASSERT_EQ(exportSettings.pluginConfig.cacheDir.value(), "/tmp/cache_dir_with_emptiness");
    ASSERT_EQ(exportSettings.pluginConfig.manualString.value(), "{\"SOME_KEY\":\"SOME_VALUE\"}");
}

TEST(OvmsGraphConfigTest, positiveAllChangedEmbeddingsStart) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    std::string servingName = "FastDraft";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--pooling",
        (char*)"LAST",
        (char*)"--task",
        (char*)"embeddings",
        (char*)"--target_device",
        (char*)"GPU",
        (char*)"--normalize",
        (char*)"false",
        (char*)"--truncate",
        (char*)"true",
        (char*)"--num_streams",
        (char*)"2",
        (char*)"--model_name",
        (char*)servingName.c_str(),
        (char*)"--port",
        (char*)"8080",
    };

    int arg_count = 21;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    auto& hfSettings = config.getServerSettings().hfSettings;
    auto& exportSettings = hfSettings.exportSettings;
    ASSERT_EQ(hfSettings.sourceModel, modelName);
    ASSERT_EQ(hfSettings.downloadPath, downloadPath);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_AND_START_MODE);
    ASSERT_EQ(hfSettings.task, ovms::EMBEDDINGS_GRAPH);
    ovms::EmbeddingsGraphSettingsImpl embeddingsGraphSettings = std::get<ovms::EmbeddingsGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_EQ(embeddingsGraphSettings.normalize, "false");
    ASSERT_EQ(embeddingsGraphSettings.truncate, "true");
    ASSERT_TRUE(embeddingsGraphSettings.pooling.has_value());
    ASSERT_EQ(embeddingsGraphSettings.pooling.value(), "LAST");
    ASSERT_EQ(exportSettings.pluginConfig.numStreams, 2);
    ASSERT_EQ(exportSettings.targetDevice, "GPU");
    ASSERT_EQ(exportSettings.modelName, servingName);
    ASSERT_EQ(exportSettings.modelPath, "./");
}

TEST(OvmsGraphConfigTest, positiveDefaultEmbeddings) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--task",
        (char*)"embeddings",
    };

    int arg_count = 8;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    auto& hfSettings = config.getServerSettings().hfSettings;
    auto& exportSettings = hfSettings.exportSettings;
    ASSERT_EQ(hfSettings.sourceModel, modelName);
    ASSERT_EQ(hfSettings.downloadPath, downloadPath);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_MODE);
    ASSERT_EQ(hfSettings.task, ovms::EMBEDDINGS_GRAPH);
    ovms::EmbeddingsGraphSettingsImpl embeddingsGraphSettings = std::get<ovms::EmbeddingsGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_EQ(embeddingsGraphSettings.normalize, "true");
    ASSERT_EQ(embeddingsGraphSettings.truncate, "false");
    ASSERT_FALSE(embeddingsGraphSettings.pooling.has_value());
    ASSERT_FALSE(embeddingsGraphSettings.maxLength.has_value());
    ASSERT_EQ(exportSettings.pluginConfig.numStreams, 1);
    ASSERT_EQ(exportSettings.targetDevice, "");
    ASSERT_EQ(exportSettings.modelName, modelName);
}

TEST(OvmsGraphConfigTest, positiveSomeChangedEmbeddings) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    std::string servingName = "FastDraft";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--pooling",
        (char*)"LAST",
        (char*)"--task",
        (char*)"embeddings",
        (char*)"--target_device",
        (char*)"GPU",
        (char*)"--normalize",
        (char*)"false",
        (char*)"--model_name",
        (char*)servingName.c_str(),
    };

    int arg_count = 16;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    auto& hfSettings = config.getServerSettings().hfSettings;
    auto& exportSettings = config.getServerSettings().hfSettings.exportSettings;
    ASSERT_EQ(hfSettings.sourceModel, modelName);
    ASSERT_EQ(hfSettings.downloadPath, downloadPath);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_MODE);
    ASSERT_EQ(hfSettings.task, ovms::EMBEDDINGS_GRAPH);
    ovms::EmbeddingsGraphSettingsImpl embeddingsGraphSettings = std::get<ovms::EmbeddingsGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_TRUE(embeddingsGraphSettings.pooling.has_value());
    ASSERT_EQ(embeddingsGraphSettings.pooling.value(), "LAST");
    ASSERT_EQ(exportSettings.pluginConfig.numStreams, 1);
    ASSERT_EQ(embeddingsGraphSettings.normalize, "false");
    ASSERT_EQ(exportSettings.targetDevice, "GPU");
    ASSERT_EQ(exportSettings.modelName, servingName);
    ASSERT_EQ(exportSettings.modelPath, "./");
}

TEST(OvmsGraphConfigTest, positiveAllChangedTextToSpeech) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    std::string servingName = "FastDraft";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--task",
        (char*)"text2speech",
        (char*)"--target_device",
        (char*)"GPU",
        (char*)"--num_streams",
        (char*)"2",
        (char*)"--model_name",
        (char*)servingName.c_str(),
    };

    int arg_count = 14;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    auto& hfSettings = config.getServerSettings().hfSettings;
    ASSERT_EQ(hfSettings.sourceModel, modelName);
    ASSERT_EQ(hfSettings.downloadPath, downloadPath);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_MODE);
    ASSERT_EQ(hfSettings.task, ovms::TEXT_TO_SPEECH_GRAPH);
    ASSERT_EQ(hfSettings.exportSettings.pluginConfig.numStreams, 2);
    ASSERT_EQ(hfSettings.exportSettings.targetDevice, "GPU");
    ASSERT_EQ(hfSettings.exportSettings.modelName, servingName);
    ASSERT_EQ(hfSettings.exportSettings.modelPath, "./");
}

TEST(OvmsGraphConfigTest, positiveAllChangedTextToSpeechStart) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    std::string servingName = "FastDraft";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--task",
        (char*)"text2speech",
        (char*)"--target_device",
        (char*)"GPU",
        (char*)"--num_streams",
        (char*)"2",
        (char*)"--model_name",
        (char*)servingName.c_str(),
        (char*)"--port",
        (char*)"8080",
    };

    int arg_count = 15;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    auto& hfSettings = config.getServerSettings().hfSettings;
    ASSERT_EQ(hfSettings.sourceModel, modelName);
    ASSERT_EQ(hfSettings.downloadPath, downloadPath);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_AND_START_MODE);
    ASSERT_EQ(hfSettings.task, ovms::TEXT_TO_SPEECH_GRAPH);
    ASSERT_EQ(hfSettings.exportSettings.pluginConfig.numStreams, 2);
    ASSERT_EQ(hfSettings.exportSettings.targetDevice, "GPU");
    ASSERT_EQ(hfSettings.exportSettings.modelName, servingName);
    ASSERT_EQ(hfSettings.exportSettings.modelPath, "./");
}

TEST(OvmsGraphConfigTest, positiveDefaultTextToSpeech) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--task",
        (char*)"text2speech",
    };

    int arg_count = 8;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    auto& hfSettings = config.getServerSettings().hfSettings;
    ASSERT_EQ(hfSettings.sourceModel, modelName);
    ASSERT_EQ(hfSettings.downloadPath, downloadPath);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_MODE);
    ASSERT_EQ(hfSettings.task, ovms::TEXT_TO_SPEECH_GRAPH);
    ASSERT_EQ(hfSettings.exportSettings.pluginConfig.numStreams, 1);
    ASSERT_EQ(hfSettings.exportSettings.targetDevice, "");
    ASSERT_EQ(hfSettings.exportSettings.modelName, modelName);
}

TEST(OvmsGraphConfigTest, positiveSomeChangedTextToSpeech) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    std::string servingName = "FastDraft";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--task",
        (char*)"text2speech",
        (char*)"--target_device",
        (char*)"GPU",
        (char*)"--model_name",
        (char*)servingName.c_str(),
    };

    int arg_count = 12;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    auto& hfSettings = config.getServerSettings().hfSettings;
    ASSERT_EQ(hfSettings.sourceModel, modelName);
    ASSERT_EQ(hfSettings.downloadPath, downloadPath);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_MODE);
    ASSERT_EQ(hfSettings.task, ovms::TEXT_TO_SPEECH_GRAPH);
    ASSERT_EQ(hfSettings.exportSettings.pluginConfig.numStreams, 1);
    ASSERT_EQ(hfSettings.exportSettings.targetDevice, "GPU");
    ASSERT_EQ(hfSettings.exportSettings.modelName, servingName);
    ASSERT_EQ(hfSettings.exportSettings.modelPath, "./");
}

TEST(OvmsGraphConfigTest, positiveAllChangedSpeechToText) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    std::string servingName = "FastDraft";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--task",
        (char*)"speech2text",
        (char*)"--target_device",
        (char*)"GPU",
        (char*)"--num_streams",
        (char*)"2",
        (char*)"--model_name",
        (char*)servingName.c_str(),
    };

    int arg_count = 14;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    auto& hfSettings = config.getServerSettings().hfSettings;
    ASSERT_EQ(hfSettings.sourceModel, modelName);
    ASSERT_EQ(hfSettings.downloadPath, downloadPath);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_MODE);
    ASSERT_EQ(hfSettings.task, ovms::SPEECH_TO_TEXT_GRAPH);
    ASSERT_EQ(hfSettings.exportSettings.pluginConfig.numStreams, 2);
    ASSERT_EQ(hfSettings.exportSettings.targetDevice, "GPU");
    ASSERT_EQ(hfSettings.exportSettings.modelName, servingName);
    ASSERT_EQ(hfSettings.exportSettings.modelPath, "./");
}

TEST(OvmsGraphConfigTest, positiveAllChangedSpeechToTextStart) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    std::string servingName = "FastDraft";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--task",
        (char*)"speech2text",
        (char*)"--target_device",
        (char*)"GPU",
        (char*)"--num_streams",
        (char*)"2",
        (char*)"--model_name",
        (char*)servingName.c_str(),
        (char*)"--port",
        (char*)"8080",
    };

    int arg_count = 15;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    auto& hfSettings = config.getServerSettings().hfSettings;
    ASSERT_EQ(hfSettings.sourceModel, modelName);
    ASSERT_EQ(hfSettings.downloadPath, downloadPath);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_AND_START_MODE);
    ASSERT_EQ(hfSettings.task, ovms::SPEECH_TO_TEXT_GRAPH);
    ASSERT_EQ(hfSettings.exportSettings.pluginConfig.numStreams, 2);
    ASSERT_EQ(hfSettings.exportSettings.targetDevice, "GPU");
    ASSERT_EQ(hfSettings.exportSettings.modelName, servingName);
    ASSERT_EQ(hfSettings.exportSettings.modelPath, "./");
}

TEST(OvmsGraphConfigTest, positiveDefaultSpeechToText) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--task",
        (char*)"speech2text",
    };

    int arg_count = 8;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    auto& hfSettings = config.getServerSettings().hfSettings;
    ASSERT_EQ(hfSettings.sourceModel, modelName);
    ASSERT_EQ(hfSettings.downloadPath, downloadPath);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_MODE);
    ASSERT_EQ(hfSettings.task, ovms::SPEECH_TO_TEXT_GRAPH);
    ASSERT_EQ(hfSettings.exportSettings.pluginConfig.numStreams, 1);
    ASSERT_EQ(hfSettings.exportSettings.targetDevice, "");
    ASSERT_EQ(hfSettings.exportSettings.modelName, modelName);
}

TEST(OvmsGraphConfigTest, positiveSomeChangedSpeechToText) {
    std::string modelName = "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov";
    std::string downloadPath = "test/repository";
    std::string servingName = "FastDraft";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--pull",
        (char*)"--source_model",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)downloadPath.c_str(),
        (char*)"--task",
        (char*)"speech2text",
        (char*)"--target_device",
        (char*)"GPU",
        (char*)"--model_name",
        (char*)servingName.c_str(),
    };

    int arg_count = 12;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    auto& hfSettings = config.getServerSettings().hfSettings;
    ASSERT_EQ(hfSettings.sourceModel, modelName);
    ASSERT_EQ(hfSettings.downloadPath, downloadPath);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_MODE);
    ASSERT_EQ(hfSettings.task, ovms::SPEECH_TO_TEXT_GRAPH);
    ASSERT_EQ(hfSettings.exportSettings.pluginConfig.numStreams, 1);
    ASSERT_EQ(hfSettings.exportSettings.targetDevice, "GPU");
    ASSERT_EQ(hfSettings.exportSettings.modelName, servingName);
    ASSERT_EQ(hfSettings.exportSettings.modelPath, "./");
}

TEST(OvmsAPIKeyConfig, positiveAPIKeyFile) {
    // Create a temporary API key file
    std::ofstream apiKeyFileTmp("api_key.txt");
    apiKeyFileTmp << "1234";
    apiKeyFileTmp.close();
    std::string modelName = "test_name";
    std::string modelPath = "model_path";
    std::string apiKeyFile = "api_key.txt";
    std::string rest_port = "8080";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--model_path",
        (char*)modelPath.c_str(),
        (char*)"--model_name",
        (char*)modelName.c_str(),
        (char*)"--api_key_file",
        (char*)apiKeyFile.c_str(),
        (char*)"--rest_port",
        (char*)rest_port.c_str(),
    };

    int arg_count = 9;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    ASSERT_EQ(config.getServerSettings().apiKey, "1234");
    // Clean up the temporary file
    std::remove("api_key.txt");
}

TEST(OvmsAPIKeyConfig, positivePriorityAPIKeyFile) {
    std::ofstream priorityApiKeyFileTmp("priority_api_key.txt");
    priorityApiKeyFileTmp << "5678";
    priorityApiKeyFileTmp.close();
    std::string modelName = "test_name";
    std::string modelPath = "model_path";
    std::string priorityApiKeyFile = "priority_api_key.txt";
    std::string rest_port = "8080";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--model_path",
        (char*)modelPath.c_str(),
        (char*)"--model_name",
        (char*)modelName.c_str(),
        (char*)"--priority_api_key_file",
        (char*)priorityApiKeyFile.c_str(),
        (char*)"--rest_port",
        (char*)rest_port.c_str(),
    };

    int arg_count = 9;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    ASSERT_EQ(config.getServerSettings().priorityApiKey, "5678");
    std::remove("priority_api_key.txt");
}

TEST(OvmsAPIKeyConfig, positiveAPIKeyEnv) {
    EnvGuard envGuard;
    envGuard.set("API_KEY", "ABCD");
    std::string modelName = "test_name";
    std::string modelPath = "model_path";
    std::string apiKeyFile = "api_key.txt";
    std::string rest_port = "8080";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--model_path",
        (char*)modelPath.c_str(),
        (char*)"--model_name",
        (char*)modelName.c_str(),
        (char*)"--rest_port",
        (char*)rest_port.c_str(),
    };

    int arg_count = 7;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    ASSERT_EQ(config.getServerSettings().apiKey, "ABCD");
}

TEST(OvmsAPIKeyConfig, positivePriorityAPIKeyEnv) {
    EnvGuard envGuard;
    envGuard.set("PRIORITY_API_KEY", "EFGH");
    std::string modelName = "test_name";
    std::string modelPath = "model_path";
    std::string rest_port = "8080";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--model_path",
        (char*)modelPath.c_str(),
        (char*)"--model_name",
        (char*)modelName.c_str(),
        (char*)"--rest_port",
        (char*)rest_port.c_str(),
    };

    int arg_count = 7;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    ASSERT_EQ(config.getServerSettings().priorityApiKey, "EFGH");
}

class OvmsParamsTest : public ::testing::Test {
};

TEST_F(OvmsParamsTest, hostname_ip_regex) {
    EXPECT_EQ(ovms::Config::check_hostname_or_ip("0.0.0.0"), true);
    EXPECT_EQ(ovms::Config::check_hostname_or_ip("127.0.0.1"), true);
    EXPECT_EQ(ovms::Config::check_hostname_or_ip("localhost"), true);
    EXPECT_EQ(ovms::Config::check_hostname_or_ip("example.com"), true);
    EXPECT_EQ(ovms::Config::check_hostname_or_ip("    "), false);
    EXPECT_EQ(ovms::Config::check_hostname_or_ip("(%$#*F"), false);
    std::string too_long(256, 'a');
    EXPECT_EQ(ovms::Config::check_hostname_or_ip(too_long), false);
    // Uncompressed IPv6 address
    EXPECT_EQ(ovms::Config::check_hostname_or_ip(
                  "fe80:0000:0000:0000:0202:b3ff:fe1e:8329"),
        true);
    // Zero compressed IPv6 address
    EXPECT_EQ(ovms::Config::check_hostname_or_ip(
                  "2001:db8:85a3::8a2e:370:7334"),
        true);
    EXPECT_EQ(ovms::Config::check_hostname_or_ip("0:0:0:0:0:0:0:0"), true);
    EXPECT_EQ(ovms::Config::check_hostname_or_ip("::1"), true);
    EXPECT_EQ(ovms::Config::check_hostname_or_ip("::"), true);
    // Link-local IPv6 with zone index (RFC 4007 § 11) - unsupported
    EXPECT_EQ(ovms::Config::check_hostname_or_ip("fe80::1234%eth0"), false);
    EXPECT_EQ(ovms::Config::check_hostname_or_ip("fe80::1234%1"), false);
    // IPv4-Embedded IPv6 addresses
    EXPECT_EQ(ovms::Config::check_hostname_or_ip("64:ff9b::192.0.2.33"), true);
    EXPECT_EQ(ovms::Config::check_hostname_or_ip(
                  "2001:db8:122:344::192.0.2.33"),
        true);
    // IPv4-mapped IPv6 addresses
    EXPECT_EQ(ovms::Config::check_hostname_or_ip("::ffff:192.0.2.128"), true);
    //  IPv4-translated IPv6 addresses
    EXPECT_EQ(ovms::Config::check_hostname_or_ip("::ffff:0:192.0.2.128"), true);

    // Multiple selections
    EXPECT_EQ(ovms::Config::check_hostname_or_ip("0.0.0.0"), true);
    EXPECT_EQ(ovms::Config::check_hostname_or_ip("0.0.0.0,0:0:0:0:0:0:0:0"), true);
    EXPECT_EQ(ovms::Config::check_hostname_or_ip("127.0.0.1,::1"), true);
    EXPECT_EQ(ovms::Config::check_hostname_or_ip("127.0.0.1,0:0:0:0:0:0:0:1"), true);
    EXPECT_EQ(ovms::Config::check_hostname_or_ip("192.0.2.33,fe80::1234"), true);
    EXPECT_EQ(ovms::Config::check_hostname_or_ip("192.0.2.33,fe80::1234,192.0.2.34,192.0.2.35,fe80::1235,fe80::1236"), true);
}

TEST_F(OvmsParamsTest, check_is_ipv6_address) {
    EXPECT_EQ(ovms::Config::is_ipv6("fe80:0000:0000:0000:0202:b3ff:fe1e:8329"), true);
    EXPECT_EQ(ovms::Config::is_ipv6("2001:db8:85a3::8a2e:370:7334"), true);
    EXPECT_EQ(ovms::Config::is_ipv6("0:0:0:0:0:0:0:0"), true);
    EXPECT_EQ(ovms::Config::is_ipv6("::1"), true);
    EXPECT_EQ(ovms::Config::is_ipv6("::"), true);
    EXPECT_EQ(ovms::Config::is_ipv6("64:ff9b::192.0.2.33"), true);
    EXPECT_EQ(ovms::Config::is_ipv6("2001:db8:122:344::192.0.2.33"), true);
    EXPECT_EQ(ovms::Config::is_ipv6("::ffff:192.0.2.128"), true);
    EXPECT_EQ(ovms::Config::is_ipv6("::ffff:0:192.0.2.128"), true);

    EXPECT_EQ(ovms::Config::is_ipv6("127.0.0.1"), false);
    EXPECT_EQ(ovms::Config::is_ipv6("192.0.2.33"), false);
    EXPECT_EQ(ovms::Config::is_ipv6("10.0.0.255"), false);
}

TEST(OvmsConfigTest, positiveMulti) {
#ifdef _WIN32
    const std::string cpu_extension_lib_path = "tmp_cpu_extension_library_dir";
    std::filesystem::create_directory(cpu_extension_lib_path);
#endif

    const char* n_argv[] = {"ovms",
        "--port", "44",
        "--rest_workers", "46",
        "--grpc_bind_address", "1.1.1.1",
        "--rest_port", "45",
        "--rest_bind_address", "2.2.2.2",
        "--grpc_channel_arguments", "grpc_channel_args",
        "--file_system_poll_wait_seconds", "2",
        "--memory_trimming_interval_seconds", "8",
        "--allow_credentials",
        "--allowed_headers", "Content-Type",
        "--allowed_methods", "GET,POST",
        "--allowed_origins", "example.com,example.org",
#ifdef _WIN32
        "--grpc_workers", "1",
        "--cpu_extension", "tmp_cpu_extension_library_dir",
#else
        "--cpu_extension", "/ovms",
        "--grpc_workers", "2",
#endif
        "--cache_dir", "/tmp/model_cache",
        "--allowed_local_media_path", "/tmp/path",
        "--allowed_media_domains", "raw.githubusercontent.com,githubusercontent.com,google.com",
        "--log_path", "/tmp/log_path",
        "--log_level", "ERROR",
        "--grpc_max_threads", "100",
        "--grpc_memory_quota", "1000000",
        "--json_max_complexity", "123456",
        "--config_path", "/config.json"};

    int arg_count = 46;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    EXPECT_EQ(config.port(), 44);
    EXPECT_EQ(config.restWorkers(), 46);
    EXPECT_EQ(config.grpcBindAddress(), "1.1.1.1");
    EXPECT_EQ(config.restPort(), 45);
    EXPECT_EQ(config.restBindAddress(), "2.2.2.2");
    EXPECT_EQ(config.grpcChannelArguments(), "grpc_channel_args");
    EXPECT_EQ(config.filesystemPollWaitMilliseconds(), 2000);
    EXPECT_EQ(config.memoryTrimmingIntervalSeconds(), 8);
#ifdef _WIN32
    EXPECT_EQ(config.cpuExtensionLibraryPath(), cpu_extension_lib_path);
    EXPECT_EQ(config.grpcWorkers(), 1);
#else
    EXPECT_EQ(config.cpuExtensionLibraryPath(), "/ovms");

    EXPECT_EQ(config.grpcWorkers(), 2);
#endif
    EXPECT_EQ(config.cacheDir(), "/tmp/model_cache");
    ASSERT_TRUE(config.getServerSettings().allowedLocalMediaPath.has_value());
    EXPECT_EQ(config.getServerSettings().allowedLocalMediaPath.value(), ovms::FileSystem::normalizeConfiguredPath("/tmp/path"));
    ASSERT_TRUE(config.getServerSettings().allowedMediaDomains.has_value());
    EXPECT_EQ(config.getServerSettings().allowedMediaDomains.value().size(), 3);
    EXPECT_EQ(config.getServerSettings().allowedMediaDomains.value()[0], "raw.githubusercontent.com");
    EXPECT_EQ(config.getServerSettings().allowedMediaDomains.value()[1], "githubusercontent.com");
    EXPECT_EQ(config.getServerSettings().allowedMediaDomains.value()[2], "google.com");
    EXPECT_EQ(config.logPath(), "/tmp/log_path");
    EXPECT_EQ(config.logLevel(), "ERROR");
    EXPECT_EQ(config.configPath(), "/config.json");
    EXPECT_EQ(config.grpcMaxThreads(), 100);
    EXPECT_EQ(config.grpcMemoryQuota(), (size_t)1000000);
    EXPECT_EQ(config.jsonMaxComplexity(), (size_t)123456);
    EXPECT_TRUE(config.allowCredentials());
    EXPECT_EQ(config.allowedHeaders(), "Content-Type");
    EXPECT_EQ(config.allowedMethods(), "GET,POST");
    EXPECT_EQ(config.allowedOrigins(), "example.com,example.org");

#ifdef _WIN32
    std::filesystem::remove_all(cpu_extension_lib_path);
#endif
}

TEST(OvmsConfigTest, disableInputCountValidationDefaultsToFalse) {
    const char* n_argv[] = {
        "ovms",
        "--rest_port",
        "45",
        "--model_name",
        "model",
        "--model_path",
        "/path",
    };
    int arg_count = 7;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);
    EXPECT_FALSE(config.disableInputCountValidation());
}

TEST(OvmsConfigTest, jsonMaxComplexityDefaultsToBuiltInLimit) {
    const char* n_argv[] = {
        "ovms",
        "--rest_port",
        "45",
        "--model_name",
        "model",
        "--model_path",
        "/path",
    };
    int arg_count = 7;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);
    EXPECT_EQ(config.jsonMaxComplexity(), ovms::DEFAULT_MAX_JSON_COMPLEXITY);
}

TEST(OvmsConfigTest, allowedLocalMediaPathRelativeIsNormalized) {
    const char* n_argv[] = {
        "ovms",
        "--rest_port", "45",
        "--allowed_local_media_path",
        "src/test",
        "--config_path",
        "/config.json"};

    int arg_count = 7;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    ASSERT_TRUE(config.getServerSettings().allowedLocalMediaPath.has_value());
    const auto configuredPath = std::filesystem::path(config.getServerSettings().allowedLocalMediaPath.value());
    const auto expectedPath = std::filesystem::path(ovms::FileSystem::normalizeConfiguredPath("src/test"));
    EXPECT_EQ(configuredPath.lexically_normal(), expectedPath.lexically_normal());
}

TEST(OvmsConfigTest, positiveSingle) {
#ifdef _WIN32
    const std::string cpu_extension_lib_path = "tmp_cpu_extension_library_dir";
    std::filesystem::create_directory(cpu_extension_lib_path);
#endif

    const char* n_argv[] = {
        "ovms",
        "--port",
        "44",
        "--rest_workers",
        "46",
        "--grpc_bind_address",
        "1.1.1.1",
        "--rest_port",
        "45",
        "--rest_bind_address",
        "2.2.2.2",
        "--grpc_channel_arguments",
        "grpc_channel_args",
        "--file_system_poll_wait_seconds",
        "2",
        "--memory_trimming_interval_seconds",
        "8",
#ifdef _WIN32
        "--cpu_extension",
        "tmp_cpu_extension_library_dir",
        "--grpc_workers",
        "1",
#else
        "--cpu_extension",
        "/ovms",
        "--grpc_workers",
        "2",
#endif
        "--cache_dir",
        "/tmp/model_cache",
        "--log_path",
        "/tmp/log_path",
        "--log_level",
        "ERROR",
        "--model_name",
        "model",
        "--model_path",
        "/path",
        "--batch_size",
        "(3:5)",
        "--shape",
        "(3:5,5:6)",
        "--layout",
        "nchw:nhwc",
        "--mean",
        "[123.675,116.28,103.53]",
        "--scale",
        "[58.395,57.12,57.375]",
        "--color_format",
        "BGR:RGB",
        "--precision",
        "FP16:INT16",
        "--disable_input_count_validation",
        "--model_version_policy",
        "setting",
        "--nireq",
        "2",
        "--target_device",
        "GPU",
        "--plugin_config",
        "pluginsetting",
        "--metrics_enable",
        "--metrics_list",
        "ovms_streams,ovms_other",
    };
    int arg_count = 57;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    EXPECT_EQ(config.port(), 44);
    EXPECT_EQ(config.restWorkers(), 46);
    EXPECT_EQ(config.grpcBindAddress(), "1.1.1.1");
    EXPECT_EQ(config.restPort(), 45);
    EXPECT_EQ(config.restBindAddress(), "2.2.2.2");
    EXPECT_EQ(config.grpcChannelArguments(), "grpc_channel_args");
    EXPECT_EQ(config.filesystemPollWaitMilliseconds(), 2000);
    EXPECT_EQ(config.memoryTrimmingIntervalSeconds(), 8);
#ifdef _WIN32
    EXPECT_EQ(config.cpuExtensionLibraryPath(), cpu_extension_lib_path);
    EXPECT_EQ(config.grpcWorkers(), 1);
#else
    EXPECT_EQ(config.cpuExtensionLibraryPath(), "/ovms");
    EXPECT_EQ(config.grpcWorkers(), 2);
#endif
    EXPECT_EQ(config.cacheDir(), "/tmp/model_cache");
    EXPECT_EQ(config.logPath(), "/tmp/log_path");
    EXPECT_EQ(config.logLevel(), "ERROR");
    EXPECT_EQ(config.modelPath(), "/path");
    EXPECT_EQ(config.modelName(), "model");
    EXPECT_EQ(config.batchSize(), "(3:5)");
    EXPECT_EQ(config.shape(), "(3:5,5:6)");
    EXPECT_EQ(config.layout(), "nchw:nhwc");
    EXPECT_EQ(config.means(), "[123.675,116.28,103.53]");
    EXPECT_EQ(config.scales(), "[58.395,57.12,57.375]");
    EXPECT_EQ(config.precision(), "FP16:INT16");
    EXPECT_EQ(config.colorFormat(), "BGR:RGB");
    EXPECT_TRUE(config.disableInputCountValidation());
    EXPECT_EQ(config.modelVersionPolicy(), "setting");
    EXPECT_EQ(config.nireq(), 2);
    EXPECT_EQ(config.targetDevice(), "GPU");
    EXPECT_EQ(config.pluginConfig(), "pluginsetting");
    EXPECT_EQ(config.metricsEnabled(), true);
    EXPECT_EQ(config.metricsList(), "ovms_streams,ovms_other");
    EXPECT_EQ(config.grpcMaxThreads(), ovms::getCoreCount() * 8.0);
    EXPECT_EQ(config.grpcMemoryQuota(), (size_t)2 * 1024 * 1024 * 1024);

#ifdef _WIN32
    std::filesystem::remove_all(cpu_extension_lib_path);
#endif
}

TEST(OvmsConfigTest, positiveModelPreprocessingParams) {
    const char* n_argv[] = {
        "ovms",
        "--port",
        "44",
        "--model_name",
        "model",
        "--model_path",
        "/path",
        "--layout",
        "nchw:nhwc",
        "--mean",
        "[123.675,116.28,103.53]",
        "--scale",
        "[58.395,57.12,57.375]",
        "--color_format",
        "BGR:RGB",
        "--precision",
        "FP16:INT16"};
    int arg_count = 17;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);

    EXPECT_EQ(config.port(), 44);
    EXPECT_EQ(config.modelPath(), "/path");
    EXPECT_EQ(config.modelName(), "model");
    EXPECT_EQ(config.layout(), "nchw:nhwc");
    EXPECT_EQ(config.means(), "[123.675,116.28,103.53]");
    EXPECT_EQ(config.scales(), "[58.395,57.12,57.375]");
    EXPECT_EQ(config.colorFormat(), "BGR:RGB");
    EXPECT_EQ(config.precision(), "FP16:INT16");
}

TEST(OvmsConfigTest, missingLayoutModelPreprocessingMean) {
    const char* n_argv[] = {
        "ovms",
        "--port",
        "44",
        "--model_name",
        "model",
        "--model_path",
        "/path",
        "--mean",
        "11.432"};
    int arg_count = 9;
    ConstructorEnabledConfig config;
    EXPECT_THROW(config.parse(arg_count, n_argv), std::logic_error);
}

TEST(OvmsConfigTest, missingLayoutModelPreprocessingScale) {
    const char* n_argv[] = {
        "ovms",
        "--port",
        "44",
        "--model_name",
        "model",
        "--model_path",
        "/path",
        "--scale",
        "11.432"};
    int arg_count = 9;
    ConstructorEnabledConfig config;
    EXPECT_THROW(config.parse(arg_count, n_argv), std::logic_error);
}

TEST(OvmsConfigTest, missingLayoutModelPreprocessingColorFormat) {
    const char* n_argv[] = {
        "ovms",
        "--port",
        "44",
        "--model_name",
        "model",
        "--model_path",
        "/path",
        "--color_format",
        "BGR:RGB"};
    int arg_count = 9;
    ConstructorEnabledConfig config;
    EXPECT_THROW(config.parse(arg_count, n_argv), std::logic_error);
}

TEST(OvmsConfigTest, missingLayoutModelPreprocessingPrecision) {
    const char* n_argv[] = {
        "ovms",
        "--port",
        "44",
        "--model_name",
        "model",
        "--model_path",
        "/path",
        "--precision",
        "F16"};
    int arg_count = 9;
    ConstructorEnabledConfig config;
    EXPECT_THROW(config.parse(arg_count, n_argv), std::logic_error);
}

TEST(OvmsConfigManipulationTest, positiveEnableModel) {
    std::string modelName = "name1";
    std::string modelPath = "/path/for/name1";
    std::string configPath = "test/repository";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--add_to_config",
        (char*)"--config_path",
        (char*)configPath.c_str(),
        (char*)"--model_name",
        (char*)modelName.c_str(),
        (char*)"--model_path",
        (char*)modelPath.c_str(),
    };

    int arg_count = 8;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);
    auto& serverSettigns = config.getServerSettings();
    ASSERT_EQ(serverSettigns.exportConfigType, ovms::ENABLE_MODEL);

    auto& modelSettings = config.getModelSettings();
    ASSERT_EQ(modelSettings.modelName, modelName);
    ASSERT_EQ(modelSettings.modelPath, modelPath);
    ASSERT_EQ(modelSettings.configPath, configPath);
}

TEST(OvmsConfigManipulationTest, positiveEnableModelRepoParam) {
    std::string modelName = "name1";
    std::string modelPath = "/path/for/name1";
    std::string configPath = "test/repository";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--add_to_config",
        (char*)"--config_path",
        (char*)configPath.c_str(),
        (char*)"--model_name",
        (char*)modelName.c_str(),
        (char*)"--model_repository_path",
        (char*)modelPath.c_str(),
    };

    int arg_count = 8;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);
    auto& serverSettigns = config.getServerSettings();
    ASSERT_EQ(serverSettigns.exportConfigType, ovms::ENABLE_MODEL);

    auto& modelSettings = config.getModelSettings();
    ASSERT_EQ(modelSettings.modelName, modelName);
    ASSERT_EQ(modelSettings.modelPath, ovms::FileSystem::joinPath({modelPath, modelName}));
    ASSERT_EQ(modelSettings.configPath, configPath);
}

TEST(OvmsConfigManipulationTest, positiveDisableModel) {
    std::string modelName = "name1";
    std::string configPath = "test/repository";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--remove_from_config",
        (char*)"--config_path",
        (char*)configPath.c_str(),
        (char*)"--model_name",
        (char*)modelName.c_str(),
    };

    int arg_count = 6;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);
    auto& serverSettigns = config.getServerSettings();
    ASSERT_EQ(serverSettigns.exportConfigType, ovms::DISABLE_MODEL);

    auto& modelSettings = config.getModelSettings();
    ASSERT_EQ(modelSettings.modelName, modelName);
    ASSERT_EQ(modelSettings.configPath, configPath);
}

// ===================== Inferred Default Task Tests =====================
// Fixture providing resolved paths to pre-built test model directories.
class OvmsInferredTaskTest : public ::testing::Test {
public:
    static std::string resolveTestModelPath(const std::string& modelDirName) {
        const std::string relPath = std::string("src/test/models_config_json/") + modelDirName;
        auto current = std::filesystem::current_path();
        auto candidate = std::filesystem::weakly_canonical(current / ".." / ".." / relPath);
        if (std::filesystem::exists(candidate))
            return candidate.string();
        auto search = current;
        while (search != search.parent_path()) {
            auto c = search / relPath;
            if (std::filesystem::exists(c))
                return c.string();
            search = search.parent_path();
        }
        return candidate.string();
    }

    static std::string resolveTestModelsRepoPath() {
        const std::string relPath = "src/test/models_config_json";
        auto current = std::filesystem::current_path();
        auto candidate = std::filesystem::weakly_canonical(current / ".." / ".." / relPath);
        if (std::filesystem::exists(candidate))
            return candidate.string();
        auto search = current;
        while (search != search.parent_path()) {
            auto c = search / relPath;
            if (std::filesystem::exists(c))
                return c.string();
            search = search.parent_path();
        }
        return candidate.string();
    }
};

// Scenario 1: --source_model with no explicit --task and a locally available repo copy.
// The task must be detected from the model config.json and the server must start.
TEST_F(OvmsInferredTaskTest, positiveSourceModelInferTaskFromLocalRepo) {
    const std::string repoPath = resolveTestModelsRepoPath();
    const std::filesystem::path llamaConfig = std::filesystem::path(repoPath) / "llama" / "config.json";
    if (!std::filesystem::exists(llamaConfig)) {
        FAIL() << "Test prerequisite missing: " << llamaConfig.string();
    }
    const std::string sourceModel = "llama";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--source_model",
        (char*)sourceModel.c_str(),
        (char*)"--model_repository_path",
        (char*)repoPath.c_str(),
        (char*)"--rest_port",
        (char*)"8080",
    };
    int arg_count = 7;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);
    ASSERT_EQ(config.getServerSettings().hfSettings.task, ovms::TEXT_GENERATION_GRAPH);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_AND_START_MODE);
}

// Scenario 2: --model_path points to a directory that has config.json but NO graph.pbtxt.
// The task must be inferred and the server must start in IN_MEMORY_GRAPH_MODE.
TEST_F(OvmsInferredTaskTest, positiveModelPathNoGraphPbtxtInferTask) {
    const std::string modelPath = resolveTestModelPath("llama");
    const std::filesystem::path configJson = std::filesystem::path(modelPath) / "config.json";
    if (!std::filesystem::exists(configJson)) {
        FAIL() << "Test prerequisite missing: " << configJson.string();
    }
    // Verify the test fixture truly has no graph.pbtxt so the scenario is meaningful.
    ASSERT_FALSE(std::filesystem::exists(std::filesystem::path(modelPath) / "graph.pbtxt"))
        << "Unexpected graph.pbtxt in test model dir " << modelPath;
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--model_path",
        (char*)modelPath.c_str(),
        (char*)"--model_name",
        (char*)"llama",
        (char*)"--rest_port",
        (char*)"8080",
    };
    int arg_count = 7;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);
    ASSERT_EQ(config.getServerSettings().hfSettings.task, ovms::TEXT_GENERATION_GRAPH);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::IN_MEMORY_GRAPH_MODE);
}

// Scenario 3: Ambiguous architecture (Qwen3ForCausalLM) — modules.json present with Pooling type,
// or model name contains "embed" keyword, infers embeddings.
TEST_F(OvmsInferredTaskTest, positiveSourceModelInferEmbeddingsForAmbiguousArchitecture) {
    const std::string repoPath = resolveTestModelsRepoPath();
    const std::string sourceModel = "Qwen3-Embedding-0.6B";
    const std::filesystem::path configJson = std::filesystem::path(repoPath) / sourceModel / "config.json";
    if (!std::filesystem::exists(configJson)) {
        FAIL() << "Test prerequisite missing: " << configJson.string();
    }
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--source_model",
        (char*)sourceModel.c_str(),
        (char*)"--model_repository_path",
        (char*)repoPath.c_str(),
        (char*)"--rest_port",
        (char*)"8080",
    };
    int arg_count = 7;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);
    ASSERT_EQ(config.getServerSettings().hfSettings.task, ovms::EMBEDDINGS_GRAPH);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_AND_START_MODE);
}

// Scenario 4: Ambiguous architecture (Qwen3ForCausalLM) — modules.json present with LogitScore type,
// or model name contains "rerank" keyword, infers rerank.
TEST_F(OvmsInferredTaskTest, positiveModelPathInferRerankForAmbiguousArchitecture) {
    const std::string modelPath = resolveTestModelPath("Qwen3-Reranker-0.6B");
    const std::filesystem::path configJson = std::filesystem::path(modelPath) / "config.json";
    if (!std::filesystem::exists(configJson)) {
        FAIL() << "Test prerequisite missing: " << configJson.string();
    }
    ASSERT_FALSE(std::filesystem::exists(std::filesystem::path(modelPath) / "graph.pbtxt"))
        << "Unexpected graph.pbtxt in test model dir " << modelPath;
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--model_path",
        (char*)modelPath.c_str(),
        (char*)"--model_name",
        (char*)"qwen3-reranker",
        (char*)"--rest_port",
        (char*)"8080",
    };
    int arg_count = 7;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);
    ASSERT_EQ(config.getServerSettings().hfSettings.task, ovms::RERANK_GRAPH);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::IN_MEMORY_GRAPH_MODE);
}

// Scenario 5: Qwen3ForCausalLM without modules.json and without an embedding/rerank
// keyword in the model name defaults to text_generation.
TEST_F(OvmsInferredTaskTest, positiveSourceModelQwen3WithoutKeywordInfersTextGeneration) {
    const std::string repoPath = resolveTestModelsRepoPath();
    const std::string sourceModel = "Qwen3-8B";
    const std::filesystem::path configJson = std::filesystem::path(repoPath) / sourceModel / "config.json";
    if (!std::filesystem::exists(configJson)) {
        FAIL() << "Test prerequisite missing: " << configJson.string();
    }
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--source_model",
        (char*)sourceModel.c_str(),
        (char*)"--model_repository_path",
        (char*)repoPath.c_str(),
        (char*)"--rest_port",
        (char*)"8080",
    };
    int arg_count = 7;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);
    ASSERT_EQ(config.getServerSettings().hfSettings.task, ovms::TEXT_GENERATION_GRAPH);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_AND_START_MODE);
}

// Scenario 6: Null architectures with n_mels field should infer text2speech task.
TEST_F(OvmsInferredTaskTest, positiveSourceModelInferText2SpeechForNullArchitecturesWithNMels) {
    const std::string repoPath = resolveTestModelsRepoPath();
    const std::string sourceModel = "Kokoro";
    const std::filesystem::path configJson = std::filesystem::path(repoPath) / sourceModel / "config.json";
    if (!std::filesystem::exists(configJson)) {
        FAIL() << "Test prerequisite missing: " << configJson.string();
    }
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--source_model",
        (char*)sourceModel.c_str(),
        (char*)"--model_repository_path",
        (char*)repoPath.c_str(),
        (char*)"--rest_port",
        (char*)"8080",
    };
    int arg_count = 7;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);
    ASSERT_EQ(config.getServerSettings().hfSettings.task, ovms::TEXT_TO_SPEECH_GRAPH);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::HF_PULL_AND_START_MODE);
}

// Scenario 6b: Null architectures without special fields should fail.
TEST_F(OvmsConfigDeathTest, negativeSourceModelNullArchitecturesWithoutSpecialFields) {
    auto currentPath = std::filesystem::current_path();
    auto repoPath = std::filesystem::weakly_canonical(currentPath / ".." / ".." / "src/test/models_config_json").string();
    const std::string sourceModel = "NullArch";
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--source_model",
        (char*)sourceModel.c_str(),
        (char*)"--model_repository_path",
        (char*)repoPath.c_str(),
    };
    int arg_count = 5;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv), ::testing::ExitedWithCode(OVMS_EX_USAGE), "Could not infer model task");
}

// Scenario 7: --model_path (LLM/text_generation model) with no explicit --task but with
// an embeddings-specific parameter (--pooling). Task is inferred as text_generation and
// --pooling is not a recognised text_generation option, so parsing must fail.
TEST_F(OvmsConfigDeathTest, negativeModelPathInferredTaskWithMismatchedParam) {
    const std::string modelPath = OvmsInferredTaskTest::resolveTestModelPath("llama");
    if (!std::filesystem::exists(std::filesystem::path(modelPath) / "config.json")) {
        FAIL() << "Test prerequisite missing: " << modelPath << "/config.json";
    }
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--model_path", (char*)modelPath.c_str(),
        (char*)"--model_name", (char*)"llama",
        (char*)"--rest_port", (char*)"8080",
        (char*)"--pooling", (char*)"LAST",  // embeddings-only param, invalid for text_generation
    };
    int arg_count = 9;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv),
        ::testing::ExitedWithCode(OVMS_EX_USAGE),
        "task: text_generation - error parsing options - unmatched arguments");
}

TEST(OvmsGraphCliParserTest, invalidToolParserNameThrowsInvalidArgument) {
    ovms::HFSettingsImpl hfSettings;
    ovms::GraphCLIParser parser;
    std::vector<std::string> args = {"--tool_parser", "nonexistent_parser"};
    parser.parse(args);
    EXPECT_THROW({
        try {
            parser.prepare(ovms::HF_PULL_MODE, hfSettings, "test_model");
        } catch (const std::invalid_argument& e) {
            EXPECT_NE(std::string(e.what()).find("Unsupported tool_parser"), std::string::npos);
            EXPECT_NE(std::string(e.what()).find("nonexistent_parser"), std::string::npos);
            throw;
        } }, std::invalid_argument);
}

TEST(OvmsGraphCliParserTest, invalidReasoningParserNameThrowsInvalidArgument) {
    ovms::HFSettingsImpl hfSettings;
    ovms::GraphCLIParser parser;
    std::vector<std::string> args = {"--reasoning_parser", "nonexistent_parser"};
    parser.parse(args);
    EXPECT_THROW({
        try {
            parser.prepare(ovms::HF_PULL_MODE, hfSettings, "test_model");
        } catch (const std::invalid_argument& e) {
            EXPECT_NE(std::string(e.what()).find("Unsupported reasoning_parser"), std::string::npos);
            EXPECT_NE(std::string(e.what()).find("nonexistent_parser"), std::string::npos);
            throw;
        } }, std::invalid_argument);
}

TEST(OvmsGraphCliParserTest, chatTemplateEngineOptions) {
    ovms::HFSettingsImpl hfSettings;
    ovms::GraphCLIParser parser;
    parser.parse({"--chat_template_engine", "minja"});
    parser.prepare(ovms::HF_PULL_MODE, hfSettings, "test_model");
    EXPECT_EQ(std::get<ovms::TextGenGraphSettingsImpl>(hfSettings.graphSettings).chatTemplateEngine, "MINJA");
}

TEST(OvmsGraphCliParserTest, jinjaChatTemplateEngineIsAccepted) {
    ovms::HFSettingsImpl hfSettings;
    ovms::GraphCLIParser parser;
    parser.parse({"--chat_template_engine", "jinja"});
    parser.prepare(ovms::HF_PULL_MODE, hfSettings, "test_model");
    EXPECT_EQ(std::get<ovms::TextGenGraphSettingsImpl>(hfSettings.graphSettings).chatTemplateEngine, "JINJA");
}

TEST(OvmsGraphCliParserTest, invalidChatTemplateEngineIsRejected) {
    ovms::HFSettingsImpl hfSettings;
    ovms::GraphCLIParser parser;
    parser.parse({"--chat_template_engine", "invalid"});
    EXPECT_THROW(parser.prepare(ovms::HF_PULL_MODE, hfSettings, "test_model"), std::invalid_argument);
}

TEST(OvmsGraphCliParserTest, inputVideoOptions) {
    ovms::HFSettingsImpl hfSettings;
    ovms::GraphCLIParser parser;
    parser.parse({"--input_video_fps", "1.5", "--input_video_max_frames", "8"});
    parser.prepare(ovms::HF_PULL_MODE, hfSettings, "test_model");
    const auto& graphSettings = std::get<ovms::TextGenGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_TRUE(graphSettings.inputVideoFps.has_value());
    EXPECT_FLOAT_EQ(graphSettings.inputVideoFps.value(), 1.5F);
    EXPECT_EQ(graphSettings.inputVideoMaxFrames, 8);
}

TEST(OvmsGraphCliParserTest, offloadMoeRatioOptions) {
    for (const std::string value : {"0", "40", "100"}) {
        ovms::HFSettingsImpl hfSettings;
        ovms::GraphCLIParser parser;
        EXPECT_TRUE(parser.parse({"--offload_moe_ratio", value}).empty());
        parser.prepare(ovms::HF_PULL_MODE, hfSettings, "test_model");
        EXPECT_EQ(std::get<ovms::TextGenGraphSettingsImpl>(hfSettings.graphSettings).offloadMoeRatio, value);
    }
    ovms::HFSettingsImpl hfSettings;
    ovms::GraphCLIParser parser;
    parser.parse({"--offload_moe_ratio", "101"});
    EXPECT_THROW(parser.prepare(ovms::HF_PULL_MODE, hfSettings, "test_model"), std::invalid_argument);
    for (const std::string value : {"-1", "1.5", "invalid", "AUTO"}) {
        ovms::GraphCLIParser invalidParser;
        ovms::HFSettingsImpl invalidSettings;
        EXPECT_ANY_THROW({
            invalidParser.parse({"--offload_moe_ratio", value});
            invalidParser.prepare(ovms::HF_PULL_MODE, invalidSettings, "test_model");
        }) << value;
    }
}

TEST(OvmsGraphCliParserTest, invalidInputVideoOptionsAreRejected) {
    for (const auto& args : std::vector<std::vector<std::string>>{
             {"--input_video_fps", "0"},
             {"--input_video_fps", "-1"},
             {"--input_video_max_frames", "0"}}) {
        ovms::HFSettingsImpl hfSettings;
        ovms::GraphCLIParser parser;
        parser.parse(args);
        EXPECT_THROW(parser.prepare(ovms::HF_PULL_MODE, hfSettings, "test_model"), std::invalid_argument) << args[0] << " " << args[1];
    }
}

TEST(OvmsGraphCliParserTest, kvCacheOffloadOptions) {
    ovms::HFSettingsImpl hfSettings;
    ovms::GraphCLIParser parser;
    parser.parse({"--kv_cache_offload_dir", "/tmp/kv",
        "--kv_cache_offload_ssd_capacity_gb", "1.5",
        "--kv_cache_offload_dram_capacity_gb", "0.5",
        "--kv_cache_offload_reuse_ssd_cache", "false",
        "--kv_cache_offload_write_policy", "write_through",
        "--kv_cache_offload_plugin_config", R"({"properties": {"key": "value"}})",
        "--kv_cache_offload_plugin_path", "C:\\plugins\\store.dll",
        "--kv_cache_offload_plugin_provider", "provider",
        "--kv_cache_offload_plugin_timeout_ms", "500",
        "--kv_cache_offload_plugin_debug_log_path", "plugin_logs"});
    parser.prepare(ovms::HF_PULL_MODE, hfSettings, "test_model");
    const auto& graphSettings = std::get<ovms::TextGenGraphSettingsImpl>(hfSettings.graphSettings);
    EXPECT_TRUE(graphSettings.hasKvCacheOffload());
    EXPECT_TRUE(graphSettings.hasKvCacheOffloadPlugin());
    EXPECT_EQ(graphSettings.kvCacheOffloadDir, "/tmp/kv");
    ASSERT_TRUE(graphSettings.kvCacheOffloadSsdCapacityGb.has_value());
    EXPECT_DOUBLE_EQ(graphSettings.kvCacheOffloadSsdCapacityGb.value(), 1.5);
    ASSERT_TRUE(graphSettings.kvCacheOffloadDramCapacityGb.has_value());
    EXPECT_DOUBLE_EQ(graphSettings.kvCacheOffloadDramCapacityGb.value(), 0.5);
    EXPECT_EQ(graphSettings.kvCacheOffloadReuseSsdCache, "false");
    EXPECT_EQ(graphSettings.kvCacheOffloadWritePolicy, "WRITE_THROUGH");
    EXPECT_EQ(graphSettings.kvCacheOffloadPluginConfig, R"({"properties": {"key": "value"}})");
    EXPECT_EQ(graphSettings.kvCacheOffloadPluginPath, "C:\\plugins\\store.dll");
    EXPECT_EQ(graphSettings.kvCacheOffloadPluginProvider, "provider");
    EXPECT_EQ(graphSettings.kvCacheOffloadPluginTimeoutMs, 500u);
    EXPECT_EQ(graphSettings.kvCacheOffloadPluginDebugLogPath, "plugin_logs");
}

TEST(OvmsGraphCliParserTest, kvCacheOffloadPluginOptionAloneEnablesOffload) {
    ovms::HFSettingsImpl hfSettings;
    ovms::GraphCLIParser parser;
    parser.parse({"--kv_cache_offload_plugin_path", "libstore.so"});
    parser.prepare(ovms::HF_PULL_MODE, hfSettings, "test_model");
    EXPECT_TRUE(std::get<ovms::TextGenGraphSettingsImpl>(hfSettings.graphSettings).hasKvCacheOffload());
}

TEST(OvmsGraphCliParserTest, zeroKvCacheOffloadPluginTimeoutIsRejected) {
    ovms::HFSettingsImpl hfSettings;
    ovms::GraphCLIParser parser;
    parser.parse({"--kv_cache_offload_plugin_timeout_ms", "0"});
    EXPECT_THROW(parser.prepare(ovms::HF_PULL_MODE, hfSettings, "test_model"), std::invalid_argument);
}

TEST(OvmsGraphCliParserTest, kvCacheOffloadUnsetByDefault) {
    ovms::HFSettingsImpl hfSettings;
    ovms::GraphCLIParser parser;
    parser.parse({});
    parser.prepare(ovms::HF_PULL_MODE, hfSettings, "test_model");
    EXPECT_FALSE(std::get<ovms::TextGenGraphSettingsImpl>(hfSettings.graphSettings).hasKvCacheOffload());
}

TEST(OvmsGraphCliParserTest, invalidKvCacheOffloadWritePolicyIsRejected) {
    ovms::HFSettingsImpl hfSettings;
    ovms::GraphCLIParser parser;
    parser.parse({"--kv_cache_offload_write_policy", "always"});
    EXPECT_THROW(parser.prepare(ovms::HF_PULL_MODE, hfSettings, "test_model"), std::invalid_argument);
}

TEST(OvmsGraphCliParserTest, embeddingsMaxLengthZeroThrowsInvalidArgument) {
    ovms::HFSettingsImpl hfSettings;
    ovms::EmbeddingsGraphCLIParser parser;
    std::vector<std::string> args = {"--max_length", "0"};
    parser.parse(args);
    EXPECT_THROW({
        try {
            parser.prepare(ovms::HF_PULL_MODE, hfSettings, "test_model");
        } catch (const std::invalid_argument& e) {
            EXPECT_NE(std::string(e.what()).find("max_length must be greater than 0"), std::string::npos);
            throw;
        } }, std::invalid_argument);
}

TEST(OvmsGraphCliParserTest, embeddingsMaxLengthNonZeroIsAccepted) {
    ovms::HFSettingsImpl hfSettings;
    ovms::EmbeddingsGraphCLIParser parser;
    std::vector<std::string> args = {"--max_length", "1"};
    parser.parse(args);
    EXPECT_NO_THROW(parser.prepare(ovms::HF_PULL_MODE, hfSettings, "test_model"));
    auto& embeddingsGraphSettings = std::get<ovms::EmbeddingsGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_TRUE(embeddingsGraphSettings.maxLength.has_value());
    ASSERT_EQ(embeddingsGraphSettings.maxLength.value(), 1u);
}

TEST(OvmsGraphCliParserTest, embeddingsMaxBatchSizeZeroThrowsInvalidArgument) {
    ovms::HFSettingsImpl hfSettings;
    ovms::EmbeddingsGraphCLIParser parser;
    parser.parse({"--max_batch_size", "0"});
    EXPECT_THROW(parser.prepare(ovms::HF_PULL_MODE, hfSettings, "test_model"), std::invalid_argument);
}

TEST(OvmsGraphCliParserTest, embeddingsMaxBatchSizeNonZeroIsAccepted) {
    ovms::HFSettingsImpl hfSettings;
    ovms::EmbeddingsGraphCLIParser parser;
    parser.parse({"--max_batch_size", "32"});
    parser.prepare(ovms::HF_PULL_MODE, hfSettings, "test_model");
    const auto& settings = std::get<ovms::EmbeddingsGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_EQ(settings.maxBatchSize, 32u);
}

TEST(OvmsGraphCliParserTest, validParserNamesAreAccepted) {
    ovms::HFSettingsImpl hfSettings;
    ovms::GraphCLIParser parser;
    std::vector<std::string> args = {"--tool_parser", "hermes3", "--reasoning_parser", "qwen3"};
    parser.parse(args);
    EXPECT_NO_THROW(parser.prepare(ovms::HF_PULL_MODE, hfSettings, "test_model"));
    auto& graphSettings = std::get<ovms::TextGenGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_TRUE(graphSettings.toolParser.has_value());
    EXPECT_EQ(graphSettings.toolParser.value(), "hermes3");
    ASSERT_TRUE(graphSettings.reasoningParser.has_value());
    EXPECT_EQ(graphSettings.reasoningParser.value(), "qwen3");
}

TEST(OvmsGraphCliParserTest, emptyParserNamesAreAccepted) {
    ovms::HFSettingsImpl hfSettings;
    ovms::GraphCLIParser parser;
    std::vector<std::string> args = {"--tool_parser", "", "--reasoning_parser", ""};
    parser.parse(args);
    EXPECT_NO_THROW(parser.prepare(ovms::HF_PULL_MODE, hfSettings, "test_model"));
    auto& graphSettings = std::get<ovms::TextGenGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_TRUE(graphSettings.toolParser.has_value());
    EXPECT_EQ(graphSettings.toolParser.value(), "");
    ASSERT_TRUE(graphSettings.reasoningParser.has_value());
    EXPECT_EQ(graphSettings.reasoningParser.value(), "");
}

TEST(OvmsGraphCliParserTest, noneParserNamesAreAccepted) {
    ovms::HFSettingsImpl hfSettings;
    ovms::GraphCLIParser parser;
    std::vector<std::string> args = {"--tool_parser", "none", "--reasoning_parser", "none"};
    parser.parse(args);
    EXPECT_NO_THROW(parser.prepare(ovms::HF_PULL_MODE, hfSettings, "test_model"));
    auto& graphSettings = std::get<ovms::TextGenGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_TRUE(graphSettings.toolParser.has_value());
    EXPECT_EQ(graphSettings.toolParser.value(), "none");
    ASSERT_TRUE(graphSettings.reasoningParser.has_value());
    EXPECT_EQ(graphSettings.reasoningParser.value(), "none");
}

TEST(OvmsGraphCliParserTest, PrioritySchedulingOptionsAreParsed) {
    ovms::HFSettingsImpl hfSettings;
    ovms::GraphCLIParser parser;
    std::vector<std::string> args = {
        "--priority_scheduling_preemption_mode", "keep_if_possible",
        "--priority_scheduling_preemption_threshold", "3",
        "--priority_scheduling_max_lower_priority_tokens_per_step", "64",
        "--share_in_flight_prefix", "true"};
    parser.parse(args);
    EXPECT_NO_THROW(parser.prepare(ovms::HF_PULL_MODE, hfSettings, "test_model"));
    auto& graphSettings = std::get<ovms::TextGenGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_TRUE(graphSettings.prioritySchedulingPreemptionMode.has_value());
    EXPECT_EQ(graphSettings.prioritySchedulingPreemptionMode.value(), "KEEP_IF_POSSIBLE");
    ASSERT_TRUE(graphSettings.prioritySchedulingPreemptionThreshold.has_value());
    EXPECT_EQ(graphSettings.prioritySchedulingPreemptionThreshold.value(), 3);
    ASSERT_TRUE(graphSettings.prioritySchedulingMaxLowerPriorityTokensPerStep.has_value());
    EXPECT_EQ(graphSettings.prioritySchedulingMaxLowerPriorityTokensPerStep.value(), 64u);
    EXPECT_EQ(graphSettings.shareInFlightPrefix, "true");
}

TEST(OvmsGraphCliParserTest, PrioritySchedulingOptionsAreValidated) {
    ovms::HFSettingsImpl hfSettings;
    ovms::GraphCLIParser parser;
    parser.parse({"--priority_scheduling_preemption_mode", "invalid"});
    EXPECT_THROW(parser.prepare(ovms::HF_PULL_MODE, hfSettings, "test_model"), std::invalid_argument);

    ovms::HFSettingsImpl thresholdSettings;
    ovms::GraphCLIParser thresholdParser;
    thresholdParser.parse({"--priority_scheduling_preemption_threshold", "0"});
    EXPECT_THROW(thresholdParser.prepare(ovms::HF_PULL_MODE, thresholdSettings, "test_model"), std::invalid_argument);

    ovms::HFSettingsImpl sharingSettings;
    ovms::GraphCLIParser sharingParser;
    sharingParser.parse({"--enable_prefix_caching", "false", "--share_in_flight_prefix", "true"});
    EXPECT_THROW(sharingParser.prepare(ovms::HF_PULL_MODE, sharingSettings, "test_model"), std::invalid_argument);
}

TEST(OvmsGraphCliParserTest, LinearAttentionCheckpointModeIsParsedAndValidated) {
    ovms::HFSettingsImpl hfSettings;
    ovms::GraphCLIParser parser;
    parser.parse({"--linear_attention_checkpoint_mode", "message_boundary"});
    EXPECT_NO_THROW(parser.prepare(ovms::HF_PULL_MODE, hfSettings, "test_model"));
    const auto& graphSettings = std::get<ovms::TextGenGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_TRUE(graphSettings.linearAttentionCheckpointMode.has_value());
    EXPECT_EQ(graphSettings.linearAttentionCheckpointMode.value(), "MESSAGE_BOUNDARY");

    ovms::HFSettingsImpl invalidModeSettings;
    ovms::GraphCLIParser invalidModeParser;
    invalidModeParser.parse({"--linear_attention_checkpoint_mode", "invalid"});
    EXPECT_THROW(invalidModeParser.prepare(ovms::HF_PULL_MODE, invalidModeSettings, "test_model"), std::invalid_argument);

    ovms::HFSettingsImpl noPrefixCachingSettings;
    ovms::GraphCLIParser noPrefixCachingParser;
    noPrefixCachingParser.parse({"--enable_prefix_caching", "false", "--linear_attention_checkpoint_mode", "MESSAGE_BOUNDARY"});
    EXPECT_THROW(noPrefixCachingParser.prepare(ovms::HF_PULL_MODE, noPrefixCachingSettings, "test_model"), std::invalid_argument);
}

TEST(OvmsGraphCliParserTest, draftSourceModelIsParsed) {
    ovms::HFSettingsImpl hfSettings;
    ovms::GraphCLIParser parser;
    std::vector<std::string> args = {"--draft_source_model", "org/draft-model"};
    parser.parse(args);
    EXPECT_NO_THROW(parser.prepare(ovms::HF_PULL_MODE, hfSettings, "test_model"));
    auto& graphSettings = std::get<ovms::TextGenGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_TRUE(graphSettings.draftModelDirName.has_value());
    EXPECT_EQ(graphSettings.draftModelDirName.value(), "org/draft-model");
    EXPECT_FALSE(graphSettings.draftModelPath.has_value());
}

TEST(OvmsGraphCliParserTest, draftModelPathIsParsed) {
    ovms::HFSettingsImpl hfSettings;
    ovms::GraphCLIParser parser;
    std::vector<std::string> args = {"--draft_model_path", "."};
    parser.parse(args);
    EXPECT_NO_THROW(parser.prepare(ovms::HF_PULL_MODE, hfSettings, "test_model"));
    auto& graphSettings = std::get<ovms::TextGenGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_TRUE(graphSettings.draftModelPath.has_value());
    EXPECT_EQ(graphSettings.draftModelPath.value(), ".");
    EXPECT_FALSE(graphSettings.draftModelDirName.has_value());
}

TEST(OvmsGraphCliParserTest, draftDeviceIsParsed) {
    ovms::HFSettingsImpl hfSettings;
    ovms::GraphCLIParser parser;
    std::vector<std::string> args = {"--draft_model_path", ".", "--draft_device", "GPU"};
    parser.parse(args);
    EXPECT_NO_THROW(parser.prepare(ovms::HF_PULL_MODE, hfSettings, "test_model"));
    auto& graphSettings = std::get<ovms::TextGenGraphSettingsImpl>(hfSettings.graphSettings);
    ASSERT_TRUE(graphSettings.draftDevice.has_value());
    EXPECT_EQ(graphSettings.draftDevice.value(), "GPU");
}

TEST(OvmsGraphCliParserTest, draftModelPathAndDraftSourceModelAreMutuallyExclusive) {
    ovms::HFSettingsImpl hfSettings;
    ovms::GraphCLIParser parser;
    std::vector<std::string> args = {"--draft_source_model", "org/draft-model", "--draft_model_path", "."};
    parser.parse(args);
    EXPECT_THROW({
        try {
            parser.prepare(ovms::HF_PULL_MODE, hfSettings, "test_model");
        } catch (const std::invalid_argument& e) {
            EXPECT_NE(std::string(e.what()).find("mutually exclusive"), std::string::npos);
            throw;
        } }, std::invalid_argument);
}

TEST_F(OvmsInferredTaskTest, positiveConfigureModeInfersTaskFromModel) {
    const std::string modelPath = resolveTestModelPath("llama");
    const std::filesystem::path configJson = std::filesystem::path(modelPath) / "config.json";
    if (!std::filesystem::exists(configJson)) {
        FAIL() << "Test prerequisite missing: " << configJson.string();
    }
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--configure",
        (char*)"--model_path",
        (char*)modelPath.c_str(),
        (char*)"--cache_size",
        (char*)"3",
    };
    int arg_count = 6;
    ConstructorEnabledConfig config;
    config.parse(arg_count, n_argv);
    ASSERT_EQ(config.getServerSettings().hfSettings.task, ovms::TEXT_GENERATION_GRAPH);
    ASSERT_EQ(config.getServerSettings().serverMode, ovms::CONFIGURE_MODE);
}

TEST_F(OvmsConfigDeathTest, negativeConfigureModeRequiresTaskWhenCannotInfer) {
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--configure",
        (char*)"--model_path",
        (char*)"/non/existing/model/path",
    };
    int arg_count = 4;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv),
        ::testing::ExitedWithCode(OVMS_EX_USAGE),
        "Could not infer model task");
}

TEST_F(OvmsConfigDeathTest, negativeConfigureModeCannotBeUsedWithModelName) {
    const char* n_argv[] = {
        (char*)"ovms",
        (char*)"--configure",
        (char*)"--model_path",
        (char*)"/non/existing/model/path",
        (char*)"--task",
        (char*)"embeddings",
        (char*)"--model_name",
        (char*)"some_name",
    };
    int arg_count = 8;
    EXPECT_EXIT(ovms::Config::instance().parse(arg_count, n_argv),
        ::testing::ExitedWithCode(OVMS_EX_USAGE),
        "--model_name cannot be used with --configure");
}

#pragma GCC diagnostic pop
