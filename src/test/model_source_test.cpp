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
#include <filesystem>
#include <fstream>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "src/pull_module/model_source.hpp"
#include "src/pull_module/pull_manifest.hpp"
#include "src/pull_module/pull_lock.hpp"
#include "src/pull_module/file_digest.hpp"
#include "src/pull_module/oci_downloader.hpp"
#include "src/pull_module/pull_transaction.hpp"

namespace ovms {

TEST(ModelSourceTest, ParsesHuggingFaceReference) {
    const auto reference = parseModelSourceReference(
        "OpenVINO/gemma-4-12B-it-int4-ov", "https://huggingface.co/");

    EXPECT_EQ(reference.kind, ModelSourceKind::HUGGING_FACE);
    EXPECT_EQ(reference.repository, "OpenVINO/gemma-4-12B-it-int4-ov");
    EXPECT_EQ(reference.revision, "main");
}

TEST(ModelSourceTest, ParsesModelScopeEndpoint) {
    const auto reference = parseModelSourceReference(
        "Qwen/Qwen2.5-0.5B-Instruct", "https://modelscope.ai/");

    EXPECT_EQ(reference.kind, ModelSourceKind::MODELSCOPE);
    EXPECT_EQ(reference.repository, "Qwen/Qwen2.5-0.5B-Instruct");
    EXPECT_EQ(reference.revision, "master");
}

TEST(ModelSourceTest, ParsesOCIReferenceWithoutRegistry) {
    const auto reference = parseModelSourceReference("oci://ai/gemma3:Q4_K_M", "");

    EXPECT_EQ(reference.kind, ModelSourceKind::OCI);
    EXPECT_EQ(reference.registry, "docker.io");
    EXPECT_EQ(reference.repository, "ai/gemma3");
    EXPECT_EQ(reference.revision, "Q4_K_M");
}

TEST(ModelSourceTest, ParsesOCIReferenceWithRegistryAndDigest) {
    const auto reference = parseModelSourceReference(
        "oci://registry.example.com/team/model@sha256:abcdef", "");

    EXPECT_EQ(reference.kind, ModelSourceKind::OCI);
    EXPECT_EQ(reference.registry, "registry.example.com");
    EXPECT_EQ(reference.repository, "team/model");
    EXPECT_EQ(reference.revision, "sha256:abcdef");
}

TEST(ModelSourceTest, ExtractsBearerChallenge) {
    const std::string headers = "HTTP/1.1 401 Unauthorized\r\nWww-Authenticate: Bearer realm=\"https://auth.example.com/token\",service=\"registry.example.com\",scope=\"repository:test/model:pull\"\r\n";
    EXPECT_EQ(extractBearerRealm(headers), "https://auth.example.com/token");
    EXPECT_EQ(extractBearerService(headers), "registry.example.com");
}

TEST(ModelSourceTest, ExtractsNextLinkUrl) {
    EXPECT_EQ(extractNextLinkUrl("HTTP/1.1 200 OK\r\nLink: <https://huggingface.co/api/models/a/tree/main?cursor=abc>; rel=\"next\"\r\n"),
        "https://huggingface.co/api/models/a/tree/main?cursor=abc");
    EXPECT_TRUE(extractNextLinkUrl("HTTP/1.1 200 OK\r\n").empty());
}

TEST(ModelSourceTest, ReadsPullManifest) {
    std::filesystem::path temporary = std::filesystem::temp_directory_path() /
                                      "ovms_pull_manifest_read_test";
    std::error_code error;
    std::filesystem::remove_all(temporary, error);
    std::filesystem::create_directories(temporary, error);

    const std::vector<PullManifestFile> files = {{"openvino/model.xml", 1234, "abc123"}};
    ASSERT_TRUE(writePullManifest(temporary.string(), "OpenVINO/model", "revision-1", files).ok());

    std::string source;
    std::string revision;
    std::vector<PullManifestFile> readFiles;
    ASSERT_TRUE(readPullManifest(temporary.string(), source, revision, readFiles).ok());
    EXPECT_EQ(source, "OpenVINO/model");
    EXPECT_EQ(revision, "revision-1");
    ASSERT_EQ(readFiles.size(), 1);
    EXPECT_EQ(readFiles[0].path, "openvino/model.xml");

    std::filesystem::remove_all(temporary, error);
}

TEST(ModelSourceTest, DetectsUnchangedAndModifiedManagedFiles) {
    std::filesystem::path temporary = std::filesystem::temp_directory_path() /
                                      "ovms_stale_managed_test";
    std::error_code error;
    std::filesystem::remove_all(temporary, error);
    std::filesystem::create_directories(temporary, error);

    std::ofstream unchanged(temporary / "unchanged.bin", std::ios::binary);
    unchanged << "abc";
    unchanged.close();
    PullManifestFile unchangedFile{"unchanged.bin", 3, ""};
    EXPECT_TRUE(isManagedFileUnchanged(unchangedFile, (temporary / "unchanged.bin").string()));

    std::ofstream modified(temporary / "modified.bin", std::ios::binary);
    modified << "changed";
    modified.close();
    PullManifestFile modifiedFile{"modified.bin", 3, ""};
    EXPECT_FALSE(isManagedFileUnchanged(modifiedFile, (temporary / "modified.bin").string()));

    std::filesystem::remove_all(temporary, error);
}

TEST(ModelSourceTest, ReconcilesStaleManagedFilesInUpdateIntegration) {
    std::filesystem::path temporary = std::filesystem::temp_directory_path() /
                                      "ovms_stale_update_integration_test";
    std::error_code error;
    std::filesystem::remove_all(temporary, error);
    std::filesystem::create_directories(temporary, error);

    std::ofstream unchanged(temporary / "unchanged.txt", std::ios::binary);
    unchanged << "old";
    unchanged.close();
    std::ofstream modified(temporary / "modified.txt", std::ios::binary);
    modified << "locally changed";
    modified.close();

    const std::vector<PullManifestFile> oldFiles = {
        {"unchanged.txt", 3, ""},
        {"modified.txt", 3, ""},
    };
    removeStaleManagedFiles(temporary.string(), oldFiles, {});

    EXPECT_FALSE(std::filesystem::exists(temporary / "unchanged.txt"));
    EXPECT_TRUE(std::filesystem::exists(temporary / "modified.txt"));

    std::ifstream modifiedInput(temporary / "modified.txt");
    std::string modifiedContents((std::istreambuf_iterator<char>(modifiedInput)), std::istreambuf_iterator<char>());
    EXPECT_EQ(modifiedContents, "locally changed");

    std::filesystem::remove_all(temporary, error);
}

TEST(ModelSourceTest, SelectsSingleExistingOciGgufAutomatically) {
    std::filesystem::path temporary = std::filesystem::temp_directory_path() /
                                      "ovms_oci_single_gguf_test";
    std::error_code error;
    std::filesystem::remove_all(temporary, error);
    std::filesystem::create_directories(temporary, error);
    std::ofstream gguf(temporary / "model-Q4_K_M.gguf", std::ios::binary);
    gguf << "gguf";
    gguf.close();

    OciDownloader downloader("oci://example.com/team/model:latest", temporary.string(), false);
    Status status = downloader.downloadModel();

    EXPECT_TRUE(status.ok());
    ASSERT_TRUE(downloader.getDownloadedGgufFilename().has_value());
    EXPECT_EQ(downloader.getDownloadedGgufFilename().value(), "model-Q4_K_M.gguf");
    std::filesystem::remove_all(temporary, error);
}

TEST(ModelSourceTest, RequiresFilenameForMultipleExistingOciGgufs) {
    std::filesystem::path temporary = std::filesystem::temp_directory_path() /
                                      "ovms_oci_multiple_gguf_test";
    std::error_code error;
    std::filesystem::remove_all(temporary, error);
    std::filesystem::create_directories(temporary, error);
    std::ofstream first(temporary / "model-Q4_K_M.gguf", std::ios::binary);
    first << "first";
    first.close();
    std::ofstream second(temporary / "model-Q8_0.gguf", std::ios::binary);
    second << "second";
    second.close();

    OciDownloader downloader("oci://example.com/team/model:latest", temporary.string(), false);
    Status status = downloader.downloadModel();

    EXPECT_FALSE(status.ok());
    EXPECT_NE(status.string().find("multiple GGUF files"), std::string::npos);
    EXPECT_NE(status.string().find("model-Q4_K_M.gguf"), std::string::npos);
    EXPECT_NE(status.string().find("model-Q8_0.gguf"), std::string::npos);

    OciDownloader selected("oci://example.com/team/model:latest", temporary.string(), false,
        "model-Q8_0.gguf");
    EXPECT_TRUE(selected.downloadModel().ok());
    ASSERT_TRUE(selected.getDownloadedGgufFilename().has_value());
    EXPECT_EQ(selected.getDownloadedGgufFilename().value(), "model-Q8_0.gguf");
    std::filesystem::remove_all(temporary, error);
}

TEST(ModelSourceTest, WritesPullManifestAndLock) {
    std::filesystem::path temporary = std::filesystem::temp_directory_path() /
                                      "ovms_pull_phase_test";
    std::error_code error;
    std::filesystem::remove_all(temporary, error);
    std::filesystem::create_directories(temporary, error);

    PullLock lock(temporary.string());
    ASSERT_TRUE(lock.acquire().ok());

    const std::vector<PullManifestFile> files = {{"openvino/model.xml", 1234, "abc123"}};
    EXPECT_TRUE(writePullManifest(temporary.string(), "OpenVINO/model", "revision-1", files).ok());

    std::ifstream manifest(temporary / ".ovms-pull.json");
    nlohmann::json parsed;
    manifest >> parsed;
    EXPECT_EQ(parsed["revision"], "revision-1");
    EXPECT_EQ(parsed["files"][0]["path"], "openvino/model.xml");

    std::filesystem::remove_all(temporary, error);
}

TEST(ModelSourceTest, PullTransactionCommitAndRecovery) {
    std::filesystem::path temporary = std::filesystem::temp_directory_path() /
                                      "ovms_pull_transaction_test";
    std::error_code error;
    std::filesystem::remove_all(temporary, error);
    std::filesystem::create_directories(temporary, error);

    std::ofstream original(temporary / "model.bin");
    original << "original";
    original.close();

    PullTransaction transaction(temporary.string());
    ASSERT_TRUE(transaction.begin().ok());

    std::ifstream backupCheck(temporary / ".ovms-pull.backup" / "model.bin");
    std::string backupContents((std::istreambuf_iterator<char>(backupCheck)), std::istreambuf_iterator<char>());
    EXPECT_EQ(backupContents, "original");

    std::ofstream changed(temporary / "model.bin", std::ios::trunc);
    changed << "changed";
    changed.close();

    ASSERT_TRUE(transaction.recover().ok());
    std::ifstream restored(temporary / "model.bin");
    std::string restoredContents((std::istreambuf_iterator<char>(restored)), std::istreambuf_iterator<char>());
    EXPECT_EQ(restoredContents, "original");

    PullTransaction committed(temporary.string());
    ASSERT_TRUE(committed.begin().ok());
    ASSERT_TRUE(committed.commit().ok());

    std::filesystem::remove_all(temporary, error);
}

TEST(ModelSourceTest, ComputesSha256) {
    std::filesystem::path temporary = std::filesystem::temp_directory_path() /
                                      "ovms_digest_test.txt";
    std::ofstream output(temporary);
    output << "OVMS";
    output.close();

    std::string digest;
    EXPECT_TRUE(computeFileSha256(temporary.string(), digest).ok());
    EXPECT_EQ(digest, "5f689804269c203be188e522c26da64c2407cea4bde8ffd5ace10add5ae6b1e0");

    std::error_code error;
    std::filesystem::remove(temporary, error);
}

TEST(ModelSourceTest, IncludesAndExcludesRepositoryPaths) {
    EXPECT_TRUE(matchesRepositoryGlob("openvino/model.xml", "openvino/*.xml"));
    EXPECT_TRUE(matchesRepositoryGlob("openvino/nested/model.xml", "openvino/**/*.xml"));
    EXPECT_FALSE(matchesRepositoryGlob("openvino/nested/model.xml", "openvino/*.xml"));

    const std::vector<std::string> includes = {"openvino/**", "*.json"};
    const std::vector<std::string> excludes = {"**/*.bin"};
    EXPECT_TRUE(isRepositoryPathSelected("openvino/model.xml", includes, excludes));
    EXPECT_FALSE(isRepositoryPathSelected("openvino/model.bin", includes, excludes));
    EXPECT_TRUE(isRepositoryPathSelected("config.json", includes, excludes));
    EXPECT_FALSE(isRepositoryPathSelected("README.md", includes, excludes));
}

}  // namespace ovms
