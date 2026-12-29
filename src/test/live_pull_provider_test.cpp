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
//*****************************************************************************
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>

#include <gtest/gtest.h>

#include "src/pull_module/hf_snapshot_downloader.hpp"
#include "src/pull_module/oci_downloader.hpp"
#include "src/status.hpp"

namespace ovms {

TEST(LivePullProviderTest, PrivateOrGatedHuggingFaceRepository) {
    const char* repository = std::getenv("OVMS_TEST_HF_PRIVATE_REPO");
    if (repository == nullptr || repository[0] == '\0') {
        GTEST_SKIP() << "Set OVMS_TEST_HF_PRIVATE_REPO and HF_TOKEN for this live fixture";
    }
    const char* token = std::getenv("HF_TOKEN");
    if (token == nullptr || token[0] == '\0') {
        GTEST_SKIP() << "HF_TOKEN is required for the live private Hugging Face fixture";
    }

    const std::filesystem::path destination = std::filesystem::temp_directory_path() /
                                              "ovms_live_hf_private_fixture";
    std::error_code error;
    std::filesystem::remove_all(destination, error);

    HfSnapshotDownloader downloader(repository, destination.string(),
        "https://huggingface.co/", token, "main", std::nullopt,
        {"README.md"}, {}, 2, false, false);
    Status status = downloader.downloadModel();

    EXPECT_TRUE(status.ok()) << status.string();
    EXPECT_TRUE(std::filesystem::exists(destination / "README.md"));
    std::filesystem::remove_all(destination, error);
}

TEST(LivePullProviderTest, PrivateOrGatedOciRegistry) {
    const char* source = std::getenv("OVMS_TEST_OCI_SOURCE");
    if (source == nullptr || source[0] == '\0') {
        GTEST_SKIP() << "Set OVMS_TEST_OCI_SOURCE and, where required, OCI_TOKEN";
    }

    const std::filesystem::path destination = std::filesystem::temp_directory_path() /
                                              "ovms_live_oci_fixture";
    std::error_code error;
    std::filesystem::remove_all(destination, error);

    OciDownloader downloader(source, destination.string(), false);
    Status status = downloader.downloadModel();

    EXPECT_TRUE(status.ok()) << status.string();
    bool hasGguf = false;
    for (std::filesystem::recursive_directory_iterator iterator(destination), end;
        iterator != end && !hasGguf; ++iterator) {
        hasGguf = iterator->is_regular_file() && iterator->path().extension() == ".gguf";
    }
    EXPECT_TRUE(hasGguf);
    std::filesystem::remove_all(destination, error);
}

}  // namespace ovms
