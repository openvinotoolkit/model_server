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
#include "oci_downloader.hpp"

#include <filesystem>
#include <set>
#include <vector>
#include <nlohmann/json.hpp>

#include "curl_downloader.hpp"
#include "model_source.hpp"
#include "pull_lock.hpp"
#include "file_digest.hpp"
#include "model_source.hpp"
#include "src/logging.hpp"

namespace ovms {

namespace {

std::string stripOciScheme(const std::string& reference) {
    return reference.substr(6);
}

bool isSafeFilename(const std::string& filename) {
    if (filename.empty() || filename.find_first_of("/\\") != std::string::npos) {
        return false;
    }
    const std::filesystem::path path(filename);
    return !path.is_absolute() && filename != "." && filename != "..";
}

}  // namespace

OciDownloader::OciDownloader(const std::string& sourceReference,
    const std::string& downloadPath,
    bool overwriteModels,
    const std::optional<std::string>& ggufFilename,
    bool updateModels) :
    IModelDownloader(sourceReference, downloadPath, overwriteModels),
    sourceReference(sourceReference),
    ggufFilename(ggufFilename),
    updateModels(updateModels) {}

std::optional<std::string> OciDownloader::getDownloadedGgufFilename() const {
    return ggufFilename;
}

Status OciDownloader::downloadModel() {
    if (sourceReference.size() <= 6 || sourceReference.rfind("oci://", 0) != 0) {
        return Status(StatusCode::INTERNAL_ERROR, "OCI source must start with oci://");
    }

    PullLock lock(downloadPath);
    Status lockStatus = lock.acquire();
    if (!lockStatus.ok()) {
        return lockStatus;
    }

    std::filesystem::path destination(downloadPath);
    if (std::filesystem::exists(destination) && !overwriteModels && !updateModels) {
        std::set<std::string> existingGgufFiles;
        std::error_code ec;
        for (std::filesystem::recursive_directory_iterator iterator(destination), end; iterator != end; ++iterator) {
            if (iterator->is_regular_file() && iterator->path().extension() == ".gguf") {
                existingGgufFiles.insert(iterator->path().filename().string());
            }
        }
        if (!existingGgufFiles.empty()) {
            if (ggufFilename.has_value()) {
                if (existingGgufFiles.find(ggufFilename.value()) == existingGgufFiles.end()) {
                    std::string available;
                    for (const auto& filename : existingGgufFiles) {
                        if (!available.empty()) {
                            available += ", ";
                        }
                        available += filename;
                    }
                    return Status(StatusCode::INTERNAL_ERROR,
                        "OCI GGUF file '" + ggufFilename.value() + "' was not found. Available GGUF files: " + available);
                }
            } else if (existingGgufFiles.size() == 1) {
                ggufFilename = *existingGgufFiles.begin();
            } else {
                std::string available;
                for (const auto& filename : existingGgufFiles) {
                    if (!available.empty()) {
                        available += ", ";
                    }
                    available += filename;
                }
                return Status(StatusCode::INTERNAL_ERROR,
                    "OCI artifact contains multiple GGUF files; specify --gguf_filename. Available GGUF files: " + available);
            }
            SPDLOG_INFO("OCI model files already exist and overwrite is disabled: {}", sourceReference);
            return StatusCode::OK;
        }
        SPDLOG_WARN("OCI destination exists but contains no GGUF; downloading: {}", destination.string());
    }

    if (overwriteModels) {
        Status status = IModelDownloader::checkIfOverwriteAndRemove();
        if (!status.ok()) {
            return status;
        }
    }

    const std::string reference = stripOciScheme(sourceReference);
    ModelSourceReference parsed = parseModelSourceReference(sourceReference, "");
    std::string registry = parsed.registry;
    if (registry.empty()) {
        registry = "docker.io";
    }

    std::string tokenUrl = registry == "docker.io"
                               ? "https://auth.docker.io/token?service=registry.docker.io&scope=repository:" + parsed.repository + ":pull"
                               : "https://" + registry + "/v2/";

    std::string bearerToken;
    if (registry == "docker.io") {
        std::string tokenBody;
        int tokenHttpCode = 0;
        Status tokenStatus = fetchUrlToString(tokenUrl, "", tokenBody, tokenHttpCode);
        if (!tokenStatus.ok()) {
            return tokenStatus;
        }
        try {
            nlohmann::json tokenJson = nlohmann::json::parse(tokenBody);
            if (tokenJson.contains("token") && tokenJson["token"].is_string()) {
                bearerToken = tokenJson["token"].get<std::string>();
            } else if (tokenJson.contains("access_token") && tokenJson["access_token"].is_string()) {
                bearerToken = tokenJson["access_token"].get<std::string>();
            }
        } catch (const nlohmann::json::exception& error) {
            SPDLOG_ERROR("Failed to parse OCI registry token: {}", error.what());
            return StatusCode::INTERNAL_ERROR;
        }
        if (bearerToken.empty()) {
            return Status(StatusCode::INTERNAL_ERROR, "OCI registry returned no pull token");
        }
    } else {
        const char* ociTokenEnvironment = std::getenv("OCI_TOKEN");
        bearerToken = ociTokenEnvironment == nullptr ? "" : ociTokenEnvironment;
        if (bearerToken.empty()) {
            std::string challengeBody;
            std::string challengeHeaders;
            int challengeHttpCode = 0;
            std::string challengeUrl = "https://" + registry + "/v2/";
            fetchUrlToStringWithHeaders(challengeUrl, "", challengeBody, challengeHeaders, challengeHttpCode);

            const std::string realm = extractBearerRealm(challengeHeaders);
            const std::string service = extractBearerService(challengeHeaders);
            if (realm.empty()) {
                return Status(StatusCode::INTERNAL_ERROR, "OCI registry requires authentication but no Bearer realm was provided");
            }

            std::string tokenUrl = realm + "?service=" + service + "&scope=repository:" + parsed.repository + ":pull";
            std::string tokenBody;
            int tokenHttpCode = 0;
            Status tokenStatus = fetchUrlToString(tokenUrl, "", tokenBody, tokenHttpCode);
            if (!tokenStatus.ok()) {
                return tokenStatus;
            }
            nlohmann::json tokenJson = nlohmann::json::parse(tokenBody);
            if (tokenJson.contains("token") && tokenJson["token"].is_string()) {
                bearerToken = tokenJson["token"].get<std::string>();
            } else if (tokenJson.contains("access_token") && tokenJson["access_token"].is_string()) {
                bearerToken = tokenJson["access_token"].get<std::string>();
            }
        }
    }

    std::string baseUrl = registry == "docker.io"
                              ? "https://registry-1.docker.io"
                              : "https://" + registry;
    std::string manifestUrl = baseUrl + "/v2/" + parsed.repository + "/manifests/" + parsed.revision;
    std::string manifestBody;
    std::string manifestHeaders;
    int manifestHttpCode = 0;
    Status manifestStatus = fetchOciManifest(manifestUrl, bearerToken, manifestBody, manifestHeaders, manifestHttpCode);

    if ((manifestHttpCode == 401 || manifestHttpCode == 403)) {
        const std::string realm = extractBearerRealm(manifestHeaders);
        const std::string service = extractBearerService(manifestHeaders);
        if (!realm.empty()) {
            std::string tokenUrl = realm + "?service=" + service + "&scope=repository:" + parsed.repository + ":pull";
            std::string tokenBody;
            int tokenHttpCode = 0;
            Status tokenStatus = fetchUrlToString(tokenUrl, "", tokenBody, tokenHttpCode);
            if (tokenStatus.ok()) {
                try {
                    nlohmann::json tokenJson = nlohmann::json::parse(tokenBody);
                    if (tokenJson.contains("token") && tokenJson["token"].is_string()) {
                        bearerToken = tokenJson["token"].get<std::string>();
                    } else if (tokenJson.contains("access_token") && tokenJson["access_token"].is_string()) {
                        bearerToken = tokenJson["access_token"].get<std::string>();
                    }
                } catch (const nlohmann::json::exception& error) {
                    return Status(StatusCode::INTERNAL_ERROR, "Failed to parse OCI registry token");
                }
                manifestStatus = fetchOciManifest(manifestUrl, bearerToken, manifestBody, manifestHeaders, manifestHttpCode);
            }
        }
    }
    if (!manifestStatus.ok()) {
        return manifestStatus;
    }
    if (manifestHttpCode == 401 || manifestHttpCode == 403) {
        return Status(StatusCode::INTERNAL_ERROR, "OCI registry denied manifest pull after authentication");
    }
    if (manifestHttpCode == 404) {
        return Status(StatusCode::PATH_INVALID, "OCI manifest or repository not found");
    }
    if (manifestHttpCode != 200) {
        return Status(StatusCode::INTERNAL_ERROR, "OCI manifest request returned unexpected HTTP status");
    }

    if (manifestHttpCode != 200) {
        SPDLOG_ERROR("OCI manifest request returned HTTP {} body prefix: {}", manifestHttpCode,
            manifestBody.substr(0, 80));
    }

    nlohmann::json manifest;
    try {
        manifest = nlohmann::json::parse(manifestBody);
    } catch (const nlohmann::json::exception& error) {
        SPDLOG_ERROR("Failed to parse OCI manifest: {}", error.what());
        return StatusCode::INTERNAL_ERROR;
    }

    if (manifest.contains("manifests") && manifest["manifests"].is_array()) {
        std::string hostArchitecture;
#if defined(__aarch64__) || defined(_M_ARM64)
        hostArchitecture = "arm64";
#else
        hostArchitecture = "amd64";
#endif

        std::string selectedDigest;
        for (const auto& descriptor : manifest["manifests"]) {
            if (!descriptor.contains("digest") || !descriptor["digest"].is_string()) {
                continue;
            }
            if (descriptor.contains("platform") && descriptor["platform"].is_object()) {
                const auto& platform = descriptor["platform"];
                if (platform.contains("os") && platform["os"].is_string() &&
                    platform.contains("architecture") && platform["architecture"].is_string() &&
                    platform["os"].get<std::string>() == "linux" &&
                    platform["architecture"].get<std::string>() == hostArchitecture) {
                    selectedDigest = descriptor["digest"].get<std::string>();
                    break;
                }
            }
        }
        if (selectedDigest.empty()) {
            return Status(StatusCode::INTERNAL_ERROR, "OCI manifest index has no matching linux platform descriptor");
        }

        manifestUrl = baseUrl + "/v2/" + parsed.repository + "/manifests/" + selectedDigest;
        manifestStatus = fetchOciManifest(manifestUrl, bearerToken, manifestBody, manifestHeaders, manifestHttpCode);
        if (!manifestStatus.ok()) {
            return manifestStatus;
        }
        try {
            manifest = nlohmann::json::parse(manifestBody);
        } catch (const nlohmann::json::exception& error) {
            SPDLOG_ERROR("Failed to parse selected OCI manifest: {}", error.what());
            return StatusCode::INTERNAL_ERROR;
        }
    }

    if (!manifest.contains("layers") || !manifest["layers"].is_array()) {
        return Status(StatusCode::INTERNAL_ERROR, "OCI manifest has no model layers");
    }

    struct GgufLayer {
        const nlohmann::json* descriptor;
        std::string filename;
    };
    std::vector<GgufLayer> ggufLayers;
    for (const auto& layer : manifest["layers"]) {
        if (!layer.contains("mediaType") || !layer["mediaType"].is_string()) {
            continue;
        }
        const std::string mediaType = layer["mediaType"].get<std::string>();
        if (mediaType == "application/vnd.docker.ai.gguf.v3" ||
            mediaType == "application/vnd.cncf.model.weight.v1.raw") {
            std::string annotationFilename;
            if (layer.contains("annotations") && layer["annotations"].is_object()) {
                const auto& annotations = layer["annotations"];
                if (annotations.contains("org.cncf.model.filepath") && annotations["org.cncf.model.filepath"].is_string()) {
                    annotationFilename = annotations["org.cncf.model.filepath"].get<std::string>();
                } else if (annotations.contains("org.opencontainers.image.title") && annotations["org.opencontainers.image.title"].is_string()) {
                    annotationFilename = annotations["org.opencontainers.image.title"].get<std::string>();
                }
            }
            if (!annotationFilename.empty() && annotationFilename.find(".gguf") != std::string::npos) {
                const std::filesystem::path annotationPath(annotationFilename);
                ggufLayers.push_back({&layer, annotationPath.filename().string()});
            } else {
                ggufLayers.push_back({&layer, "model.gguf"});
            }
        }
    }

    if (ggufLayers.empty()) {
        return Status(StatusCode::INTERNAL_ERROR, "OCI model manifest contains no supported GGUF weight");
    }

    const nlohmann::json* selectedLayer = nullptr;
    std::string selectedFilename;
    if (ggufFilename.has_value()) {
        for (const auto& ggufLayer : ggufLayers) {
            if (ggufLayer.filename == ggufFilename.value()) {
                selectedLayer = ggufLayer.descriptor;
                selectedFilename = ggufLayer.filename;
                break;
            }
        }
        if (selectedLayer == nullptr) {
            std::string available;
            for (const auto& ggufLayer : ggufLayers) {
                if (!available.empty()) {
                    available += ", ";
                }
                available += ggufLayer.filename;
            }
            return Status(StatusCode::INTERNAL_ERROR,
                "OCI GGUF file '" + ggufFilename.value() + "' was not found. Available GGUF files: " + available);
        }
    } else if (ggufLayers.size() == 1) {
        selectedLayer = ggufLayers.front().descriptor;
        selectedFilename = ggufLayers.front().filename;
        ggufFilename = selectedFilename;
    } else {
        std::string available;
        for (const auto& ggufLayer : ggufLayers) {
            if (!available.empty()) {
                available += ", ";
            }
            available += ggufLayer.filename;
        }
        return Status(StatusCode::INTERNAL_ERROR,
            "OCI artifact contains multiple GGUF files; specify --gguf_filename. Available GGUF files: " + available);
    }
    if (!isSafeFilename(selectedFilename)) {
        selectedFilename = "model.gguf";
    }

    if (!selectedLayer->contains("digest") || !selectedLayer->contains("size") ||
        !(*selectedLayer)["digest"].is_string() || !(*selectedLayer)["size"].is_number_unsigned()) {
        return Status(StatusCode::INTERNAL_ERROR, "OCI GGUF descriptor has no digest or size");
    }

    const std::string digest = (*selectedLayer)["digest"].get<std::string>();
    const uint64_t expectedSize = (*selectedLayer)["size"].get<uint64_t>();
    std::filesystem::create_directories(destination);

    std::string blobUrl = baseUrl + "/v2/" + parsed.repository + "/blobs/" + digest;
    std::filesystem::path target = destination / selectedFilename;
    Status downloadStatus = downloadFileWithCurlResumable(blobUrl, target.string(), bearerToken);
    if (!downloadStatus.ok()) {
        return downloadStatus;
    }

    std::error_code error;
    const uint64_t actualSize = std::filesystem::file_size(target, error);
    if (error || actualSize != expectedSize) {
        std::filesystem::remove(target, error);
        return Status(StatusCode::INTERNAL_ERROR, "OCI GGUF size verification failed");
    }

    if (digest.rfind("sha256:", 0) == 0) {
        std::string actualDigest;
        Status digestStatus = computeFileSha256(target.string(), actualDigest);
        if (!digestStatus.ok() || actualDigest != digest.substr(7)) {
            std::filesystem::remove(target, error);
            return Status(StatusCode::INTERNAL_ERROR, "OCI GGUF digest verification failed");
        }
    }

    SPDLOG_INFO("OCI GGUF model downloaded to: {}", target.string());
    return StatusCode::OK;
}

}  // namespace ovms
