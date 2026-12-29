//*****************************************************************************
// Copyright 2026 Intel Corporation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//*****************************************************************************
#include "pull_manifest.hpp"

#include <filesystem>
#include <fstream>
#include <utility>

#include <nlohmann/json.hpp>

#include "src/logging.hpp"
#include "file_digest.hpp"

namespace ovms {

bool isManagedFileUnchanged(const PullManifestFile& oldFile,
    const std::string& localPath) {
    std::error_code error;
    if (!std::filesystem::exists(localPath, error)) {
        return false;
    }
    const uint64_t actualSize = std::filesystem::file_size(localPath, error);
    if (error) {
        return false;
    }
    if (oldFile.size != 0 && actualSize != oldFile.size) {
        return false;
    }
    if (!oldFile.identity.empty()) {
        std::string actualDigest;
        Status digestStatus = computeFileSha256(localPath, actualDigest);
        return digestStatus.ok() && actualDigest == oldFile.identity;
    }
    return oldFile.size == 0 || actualSize == oldFile.size;
}

void removeStaleManagedFiles(const std::string& destination,
    const std::vector<PullManifestFile>& oldFiles,
    const std::set<std::string>& selectedPaths) {
    for (const auto& oldFile : oldFiles) {
        if (selectedPaths.find(oldFile.path) != selectedPaths.end()) {
            continue;
        }
        std::filesystem::path relativePath(oldFile.path);
        if (relativePath.is_absolute()) {
            continue;
        }
        bool unsafePath = false;
        for (const auto& component : relativePath) {
            if (component == "..") {
                unsafePath = true;
                break;
            }
        }
        if (unsafePath) {
            continue;
        }
        std::filesystem::path stalePath = std::filesystem::path(destination) / relativePath;
        std::error_code error;
        if (std::filesystem::exists(stalePath, error) && isManagedFileUnchanged(oldFile, stalePath.string())) {
            std::filesystem::remove(stalePath, error);
        } else if (std::filesystem::exists(stalePath, error)) {
            SPDLOG_WARN("Preserving locally modified managed file: {}", stalePath.string());
        }
    }
}

Status readPullManifest(const std::string& destination,
    std::string& source,
    std::string& revision,
    std::vector<PullManifestFile>& files) {
    const std::filesystem::path manifestPath = std::filesystem::path(destination) / ".ovms-pull.json";
    std::ifstream input(manifestPath);
    if (!input) {
        return Status(StatusCode::PATH_INVALID, "Pull manifest not found");
    }

    try {
        nlohmann::json manifest;
        input >> manifest;
        if (!manifest.contains("version") || manifest["version"] != 1) {
            return Status(StatusCode::INTERNAL_ERROR, "Unsupported pull manifest version");
        }
        source = manifest.value("source", "");
        revision = manifest.value("revision", "");
        if (!manifest.contains("files") || !manifest["files"].is_array()) {
            return Status(StatusCode::INTERNAL_ERROR, "Pull manifest has no file list");
        }
        files.clear();
        for (const auto& entry : manifest["files"]) {
            if (!entry.contains("path") || !entry["path"].is_string()) {
                continue;
            }
            PullManifestFile file;
            file.path = entry["path"].get<std::string>();
            file.size = entry.value("size", uint64_t(0));
            file.identity = entry.value("identity", "");
            files.push_back(std::move(file));
        }
    } catch (const nlohmann::json::exception& error) {
        SPDLOG_ERROR("Failed to read pull manifest: {}", error.what());
        return StatusCode::INTERNAL_ERROR;
    }
    return StatusCode::OK;
}

Status writePullManifest(const std::string& destination,
    const std::string& source,
    const std::string& revision,
    const std::vector<PullManifestFile>& files) {
    nlohmann::json manifest;
    manifest["version"] = 1;
    manifest["source"] = source;
    manifest["revision"] = revision;
    manifest["files"] = nlohmann::json::array();
    for (const auto& file : files) {
        manifest["files"].push_back({
            {"path", file.path},
            {"size", file.size},
            {"identity", file.identity},
        });
    }

    std::filesystem::path manifestPath = std::filesystem::path(destination) / ".ovms-pull.json";
    std::filesystem::path temporaryManifestPath = manifestPath;
    temporaryManifestPath += ".tmp";
    std::ofstream output(temporaryManifestPath, std::ios::trunc);
    if (!output) {
        SPDLOG_ERROR("Failed to write pull manifest: {}", manifestPath.string());
        return StatusCode::INTERNAL_ERROR;
    }
    output << manifest.dump(2);
    if (!output) {
        SPDLOG_ERROR("Failed to finish pull manifest: {}", manifestPath.string());
        return StatusCode::INTERNAL_ERROR;
    }
    output.close();
    std::error_code error;
    std::filesystem::rename(temporaryManifestPath, manifestPath, error);
    if (error) {
        std::filesystem::remove(manifestPath, error);
        std::filesystem::rename(temporaryManifestPath, manifestPath, error);
    }
    if (error) {
        SPDLOG_ERROR("Failed to publish pull manifest: {}", error.message());
        return StatusCode::INTERNAL_ERROR;
    }
    return StatusCode::OK;
}

}  // namespace ovms
