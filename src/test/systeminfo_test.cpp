//*****************************************************************************
// Copyright 2023 Intel Corporation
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
#include <string>
#include <thread>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#ifdef __linux__
#include <unistd.h>
#endif

#include "src/status.hpp"
#include "../systeminfo.hpp"

using namespace testing;
using ovms::getCoreCount;
using ovms::StatusCode;

TEST(SystemInfo, getCoreCount) {
    uint16_t cpuCount = getCoreCount();
    EXPECT_GE(cpuCount, 1);
    EXPECT_LE(cpuCount, std::thread::hardware_concurrency());
}

#ifdef __linux__
class SystemInfoContainerDetection : public ::testing::Test {
protected:
    std::filesystem::path root;

    void SetUp() override {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        root = std::filesystem::temp_directory_path() / (std::string("ovms_systeminfo_") + info->name() + "_" + std::to_string(getpid()));
        std::filesystem::remove_all(root);
        std::filesystem::create_directories(root);
    }
    void TearDown() override {
        std::filesystem::remove_all(root);
    }
    void createFile(const std::string& path, const std::string& content) {
        std::filesystem::create_directories((root / path).parent_path());
        std::ofstream(root / path) << content;
    }
};

TEST_F(SystemInfoContainerDetection, BareHost) {
    createFile("proc/self/cgroup", "0::/user.slice/user-1000.slice/session-1.scope\n");
    createFile("sys/fs/cgroup/cgroup.controllers", "cpuset cpu io memory pids\n");
    EXPECT_FALSE(ovms::isRunningInDocker(root.string()));
}

TEST_F(SystemInfoContainerDetection, DockerMarkerFile) {
    createFile(".dockerenv", "");
    EXPECT_TRUE(ovms::isRunningInDocker(root.string()));
}

TEST_F(SystemInfoContainerDetection, KubernetesCgroupPath) {
    createFile("proc/self/cgroup", "0::/kubepods.slice/kubepods-burstable.slice\n");
    EXPECT_TRUE(ovms::isRunningInDocker(root.string()));
}

TEST_F(SystemInfoContainerDetection, PrivateCgroupNamespace) {
    createFile("proc/self/cgroup", "0::/\n");
    createFile("sys/fs/cgroup/cpu.max", "200000 100000\n");
    EXPECT_TRUE(ovms::isRunningInDocker(root.string()));
}
#endif
