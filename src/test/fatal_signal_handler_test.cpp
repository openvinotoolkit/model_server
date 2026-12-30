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
#include <csignal>
#include <string>
#include <thread>

#include <gtest/gtest.h>

#include "../fatal_signal_handler.hpp"

#ifdef __linux__
using testing::KilledBySignal;

static void crashWhileLoading() {
    signal(SIGSEGV, SIG_DFL);
    ovms::installFatalSignalHandlers();
    ovms::ServableLoadingScope scope("graph", "qwen", "/models/qwen/graph.pbtxt");
    // Fault in another thread, as OpenVINO compiles models in its own worker threads.
    std::thread([] { raise(SIGSEGV); }).join();
}

TEST(FatalSignalHandlerDeathTest, ReportsServableBeingLoadedAndKeepsSignal) {
    EXPECT_EXIT(crashWhileLoading(), KilledBySignal(SIGSEGV),
        "Fatal signal SIGSEGV received.*OpenVINO backend: .*graph: qwen path: /models/qwen/graph.pbtxt");
}
#endif

TEST(FatalSignalHandler, OnlyServablesStillLoadingAreReported) {
    ovms::ServableLoadingScope loading("graph", "qwen", "/models/qwen");
    {
        ovms::ServableLoadingScope finished("model", "dummy", "/models/dummy/1");
    }
    testing::internal::CaptureStderr();
    ovms::writeFatalErrorContext();
    const std::string output = testing::internal::GetCapturedStderr();
    EXPECT_NE(output.find("graph: qwen path: /models/qwen"), std::string::npos) << output;
    EXPECT_EQ(output.find("dummy"), std::string::npos) << output;
}

TEST(FatalSignalHandler, NothingReportedWhenNoServableIsLoading) {
    testing::internal::CaptureStderr();
    ovms::writeFatalErrorContext();
    const std::string output = testing::internal::GetCapturedStderr();
    EXPECT_EQ(output.find("Crash occurred while loading"), std::string::npos) << output;
}
