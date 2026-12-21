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
#include "hf_snapshot_downloader.hpp"

#include <atomic>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <set>
#include <nlohmann/json.hpp>
#include <thread>

#include "curl_downloader.hpp"
#include "model_source.hpp"
#include "pull_lock.hpp"
#include "pull_manifest.hpp"
#include "file_digest.hpp"
#include "pull_transaction.hpp"
#include "src/logging.hpp"

namespace ovms {

namespace {

std::string ensureTrailingSlash(std::string endpoint) {
    if (!endpoint.empty() && endpoint.back() != '/') {
        endpoint.push_back('/');
    }
    return endpoint;
}

}  // namespace

HfSnapshotDownloader::HfSnapshotDownloader(const std::string& sourceModel,
    const std::string& downloadPath,
    const std::string& endpoint,
    const std::string& authToken,
    const std::string& revision,
    const std::optional<std::string>& modelSubfolder,
    const std::vector<std::string>& includePatterns,
    const std::vector<std::string>& excludePatterns,
    uint32_t downloadWorkers,
    bool overwriteModels,
    bool updateModels) :
    IModelDownloader(sourceModel, downloadPath, overwriteModels),
    endpoint(ensureTrailingSlash(endpoint)),
    authToken(authToken),
    revision(revision),
    modelSubfolder(modelSubfolder),
    includePatterns(includePatterns),
    excludePatterns(excludePatterns),
    downloadWorkers(downloadWorkers),
    updateModels(updateModels) {}

Status HfSnapshotDownloader::downloadModel() {
    if (downloadWorkers == 0) {
        return Status(StatusCode::INTERNAL_ERROR, "downloadWorkers must be greater than zero");
    }

    PullLock lock(downloadPath);
    Status lockStatus = lock.acquire();
    if (!lockStatus.ok()) {
        return lockStatus;
    }

    std::filesystem::path destination(downloadPath);
    if (std::filesystem::exists(destination) && !overwriteModels && !updateModels) {
        std::string oldSource;
        std::string oldRevision;
        std::vector<PullManifestFile> oldFiles;
        Status manifestStatus = readPullManifest(destination.string(), oldSource, oldRevision, oldFiles);
        bool hasRuntimeFile = false;
        std::error_code traversalError;
        for (std::filesystem::recursive_directory_iterator iterator(destination), end; iterator != end; ++iterator) {
            if (!iterator->is_regular_file()) {
                continue;
            }
            const std::string extension = iterator->path().extension().string();
            if (extension == ".gguf" || extension == ".xml") {
                hasRuntimeFile = true;
                break;
            }
        }
        if (manifestStatus.ok() && oldSource == sourceModel && !oldFiles.empty() && hasRuntimeFile) {
            SPDLOG_INFO("Model files already exist and overwrite/update is disabled, skipping download: {}", sourceModel);
            return StatusCode::OK;
        }
        SPDLOG_WARN("Existing model directory is incomplete or has no pull manifest; downloading: {}", destination.string());
    }

    if (overwriteModels) {
        Status status = IModelDownloader::checkIfOverwriteAndRemove();
        if (!status.ok()) {
            return status;
        }
    }

    std::filesystem::create_directories(destination);

    const bool isModelScope = endpoint.find("modelscope") != std::string::npos;
    std::string effectiveRevision = revision;
    if (isModelScope && effectiveRevision == "main") {
        effectiveRevision = "master";
    }

    if (!isModelScope) {
        std::string revisionUrl = endpoint + "api/models/" + sourceModel + "/revision/" + effectiveRevision;
        std::string revisionBody;
        int revisionHttpCode = 0;
        Status revisionStatus = fetchUrlToString(revisionUrl, authToken, revisionBody, revisionHttpCode);
        if (revisionStatus.ok()) {
            try {
                nlohmann::json revisionJson = nlohmann::json::parse(revisionBody);
                if (revisionJson.contains("sha") && revisionJson["sha"].is_string()) {
                    effectiveRevision = revisionJson["sha"].get<std::string>();
                }
            } catch (const nlohmann::json::exception& error) {
                SPDLOG_DEBUG("Could not pin Hugging Face revision: {}", error.what());
            }
        }
    }

    std::string treeUrl;
    if (isModelScope) {
        treeUrl = endpoint + "api/v1/models/" + sourceModel +
            "/repo/files?Revision=" + effectiveRevision + "&Recursive=true";
    } else {
        treeUrl = endpoint + "api/models/" + sourceModel +
            "/tree/" + effectiveRevision + "?recursive=true&expand=true&limit=100";
    }
    nlohmann::json tree = nlohmann::json::array();
    std::string pageUrl = treeUrl;
    std::set<std::string> visitedPages;
    for (size_t pageNumber = 0; pageNumber < 1000; ++pageNumber) {
        if (!visitedPages.insert(pageUrl).second) {
            SPDLOG_ERROR("Repeated Hugging Face repository pagination URL: {}", pageUrl);
            return Status(StatusCode::INTERNAL_ERROR, "Repeated repository pagination URL");
        }

        std::string treeBody;
        std::string treeHeaders;
        int httpCode = 0;
        Status status = fetchUrlToStringWithHeaders(pageUrl, authToken, treeBody, treeHeaders, httpCode);
        if (!status.ok()) {
            return status;
        }

        try {
            nlohmann::json treeResponse = nlohmann::json::parse(treeBody);
            if (isModelScope) {
                if (!treeResponse.contains("Data") || !treeResponse["Data"].contains("Files") ||
                    !treeResponse["Data"]["Files"].is_array()) {
                    SPDLOG_ERROR("Unexpected ModelScope repository file-list response");
                    return StatusCode::INTERNAL_ERROR;
                }
                for (const auto& entry : treeResponse["Data"]["Files"]) {
                    tree.push_back(entry);
                }
            } else {
                if (!treeResponse.is_array()) {
                    SPDLOG_ERROR("Unexpected Hugging Face repository tree response");
                    return StatusCode::INTERNAL_ERROR;
                }
                for (const auto& entry : treeResponse) {
                    tree.push_back(entry);
                }
            }
        } catch (const nlohmann::json::exception& error) {
            SPDLOG_ERROR("Failed to parse repository file-list response: {}", error.what());
            return StatusCode::INTERNAL_ERROR;
        }

        if (isModelScope) {
            break;
        }

        std::string nextUrl = extractNextLinkUrl(treeHeaders);
        if (nextUrl.empty()) {
            break;
        }
        if (nextUrl.rfind("http", 0) != 0) {
            nextUrl = endpoint + nextUrl;
        }
        pageUrl = nextUrl;
    }
    if (!tree.is_array()) {
        SPDLOG_ERROR("Unexpected Hugging Face repository tree response");
        return StatusCode::INTERNAL_ERROR;
    }

    std::filesystem::path staging = destination;
    staging += ".ovms-stage";
    std::error_code error;
    std::filesystem::remove_all(staging, error);
    std::filesystem::create_directories(staging, error);

    struct DownloadTask {
        std::string repositoryPath;
        std::filesystem::path stagedFile;
        std::string resolvedUrl;
        uint64_t expectedSize = 0;
        std::string identity;
    };

    std::vector<DownloadTask> tasks;
    for (const auto& entry : tree) {
        std::string repositoryPath;
        if (isModelScope) {
            if (!entry.contains("Path") || !entry["Path"].is_string()) {
                continue;
            }
            repositoryPath = entry["Path"].get<std::string>();
        } else {
            if (!entry.contains("type") || entry["type"].get<std::string>() != "file") {
                continue;
            }
            if (!entry.contains("path") || !entry["path"].is_string()) {
                continue;
            }
            repositoryPath = entry["path"].get<std::string>();
        }

        if (modelSubfolder.has_value()) {
            const std::string prefix = modelSubfolder.value() + "/";
            if (repositoryPath.rfind(prefix, 0) != 0) {
                continue;
            }
            repositoryPath = repositoryPath.substr(prefix.size());
        }

        if (!isRepositoryPathSelected(repositoryPath, includePatterns, excludePatterns)) {
            continue;
        }

        const std::filesystem::path relativePath(repositoryPath);
        if (relativePath.is_absolute() || relativePath.empty()) {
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
            std::filesystem::remove_all(staging, error);
            return Status(StatusCode::PATH_INVALID, "Repository contained unsafe relative path");
        }

        std::filesystem::path stagedFile = staging / relativePath;
        std::filesystem::create_directories(stagedFile.parent_path(), error);

        DownloadTask task;
        task.repositoryPath = repositoryPath;
        task.stagedFile = stagedFile;
        task.resolvedUrl = endpoint + sourceModel + "/resolve/" + effectiveRevision + "/" + repositoryPath;
        if (isModelScope) {
            task.expectedSize = entry.contains("Size") && entry["Size"].is_number_unsigned()
                ? entry["Size"].get<uint64_t>() : 0;
            task.identity = entry.contains("Sha256") && entry["Sha256"].is_string()
                ? entry["Sha256"].get<std::string>() : "";
        } else {
            task.expectedSize = entry.contains("size") && entry["size"].is_number_unsigned()
                ? entry["size"].get<uint64_t>() : 0;
            if (entry.contains("lfs") && entry["lfs"].is_object() &&
                entry["lfs"].contains("oid") && entry["lfs"]["oid"].is_string()) {
                task.identity = entry["lfs"]["oid"].get<std::string>();
            } else if (entry.contains("oid") && entry["oid"].is_string()) {
                task.identity = entry["oid"].get<std::string>();
            }
        }
        tasks.push_back(std::move(task));
    }

    if (tasks.empty()) {
        std::filesystem::remove_all(staging, error);
        SPDLOG_ERROR("No repository files selected for {}", sourceModel);
        return StatusCode::INTERNAL_ERROR;
    }

    std::atomic<size_t> nextTask{0};
    std::mutex failureMutex;
    std::atomic<bool> downloadFailed{false};
    std::string downloadFailure;
    const size_t workerCount = std::min<size_t>(downloadWorkers, tasks.size());
    std::vector<std::thread> workers;
    for (size_t worker = 0; worker < workerCount; ++worker) {
        workers.emplace_back([&]() {
            while (true) {
                if (downloadFailed.load()) {
                    return;
                }
                const size_t index = nextTask.fetch_add(1);
                if (index >= tasks.size()) {
                    return;
                }
                const DownloadTask& task = tasks[index];
                std::error_code directoryError;
                std::filesystem::create_directories(task.stagedFile.parent_path(), directoryError);
                Status downloadStatus = downloadFileWithCurlResumable(task.resolvedUrl, task.stagedFile.string(), authToken);
                if (!downloadStatus.ok()) {
                    std::lock_guard<std::mutex> lock(failureMutex);
                    downloadFailed.store(true);
                    downloadFailure = task.repositoryPath;
                    return;
                }
                if (task.expectedSize != 0) {
                    std::error_code sizeError;
                    const uint64_t actualSize = std::filesystem::file_size(task.stagedFile, sizeError);
                    if (sizeError || actualSize != task.expectedSize) {
                        std::lock_guard<std::mutex> lock(failureMutex);
                        downloadFailed.store(true);
                        downloadFailure = task.repositoryPath;
                        return;
                    }
                }
                if (!task.identity.empty() && isModelScope) {
                    std::string actualDigest;
                    Status digestStatus = computeFileSha256(task.stagedFile.string(), actualDigest);
                    if (!digestStatus.ok() || actualDigest != task.identity) {
                        std::lock_guard<std::mutex> lock(failureMutex);
                        downloadFailed.store(true);
                        downloadFailure = task.repositoryPath;
                        return;
                    }
                }
            }
        });
    }
    for (auto& worker : workers) {
        worker.join();
    }
    if (downloadFailed.load()) {
        std::filesystem::remove_all(staging, error);
        SPDLOG_ERROR("Failed to download repository file: {}", downloadFailure);
        return StatusCode::INTERNAL_ERROR;
    }

    PullTransaction transaction(downloadPath);
    Status transactionStatus = transaction.begin();
    if (!transactionStatus.ok()) {
        std::filesystem::remove_all(staging, error);
        return transactionStatus;
    }

    if (overwriteModels) {
        std::filesystem::create_directories(destination, error);
    }
    if (updateModels) {
        std::string oldSource;
        std::string oldRevision;
        std::vector<PullManifestFile> oldFiles;
        Status manifestStatus = readPullManifest(destination.string(), oldSource, oldRevision, oldFiles);
        if (manifestStatus.ok() && oldSource == sourceModel) {
            std::set<std::string> selectedPaths;
            for (const auto& task : tasks) {
                selectedPaths.insert(task.repositoryPath);
            }
            for (const auto& oldFile : oldFiles) {
                if (selectedPaths.find(oldFile.path) != selectedPaths.end()) {
                    continue;
                }
                std::filesystem::path stalePath = destination / oldFile.path;
                if (stalePath.is_absolute()) {
                    continue;
                }
                bool unsafeStalePath = false;
                for (const auto& component : stalePath) {
                    if (component == "..") {
                        unsafeStalePath = true;
                        break;
                    }
                }
                if (unsafeStalePath) {
                    continue;
                }
                if (!stalePath.empty() && std::filesystem::exists(stalePath, error)) {
                    bool unchanged = isManagedFileUnchanged(oldFile, stalePath.string());
                    if (unchanged) {
                        std::filesystem::remove(stalePath, error);
                    } else {
                        SPDLOG_WARN("Preserving locally modified managed file: {}", stalePath.string());
                    }
                }
            }
        }
    }

    for (std::filesystem::recursive_directory_iterator iterator(staging), end; iterator != end; ++iterator) {
        if (!iterator->is_regular_file()) {
            continue;
        }
        std::filesystem::path relative = std::filesystem::relative(iterator->path(), staging, error);
        std::filesystem::path target = destination / relative;
        std::filesystem::create_directories(target.parent_path(), error);
        std::filesystem::rename(iterator->path(), target, error);
        if (error) {
            std::filesystem::copy_file(iterator->path(), target, std::filesystem::copy_options::overwrite_existing, error);
            if (error) {
                std::filesystem::remove_all(staging, error);
                return StatusCode::INTERNAL_ERROR;
            }
        }
    }

    std::vector<PullManifestFile> manifestFiles;
    manifestFiles.reserve(tasks.size());
    for (const auto& task : tasks) {
        manifestFiles.push_back({task.repositoryPath, task.expectedSize, task.identity});
    }
    Status manifestStatus = writePullManifest(destination.string(), sourceModel,
        effectiveRevision, manifestFiles);
    if (!manifestStatus.ok()) {
        std::filesystem::remove_all(staging, error);
        return manifestStatus;
    }

    transactionStatus = transaction.commit();
    if (!transactionStatus.ok()) {
        std::filesystem::remove_all(staging, error);
        return transactionStatus;
    }

    std::filesystem::remove_all(staging, error);
    SPDLOG_INFO("Hugging Face snapshot downloaded: {} files", tasks.size());
    return StatusCode::OK;
}

}  // namespace ovms
