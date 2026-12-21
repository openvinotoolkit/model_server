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
#include "curl_downloader.hpp"

#include <array>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <iostream>
#include <memory>
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#include <string>

#include <curl/curl.h>
#include <stdio.h>

#include "src/logging.hpp"
#include "src/status.hpp"
#include "src/version.hpp"

namespace ovms {

static constexpr std::array<const char*, 5> sizeUnits = {"B", "KB", "MB", "GB", "TB"};

static void print_download_speed_info(size_t received_size, size_t elapsed_time) {
    double recv_len = (double)received_size;
    uint64_t elapsed = (uint64_t)elapsed_time;
    double rate;
    rate = elapsed ? recv_len / elapsed : received_size;

    size_t rate_unit_idx = 0;
    while (rate > 1000 && rate_unit_idx + 1 < sizeUnits.size()) {
        rate /= 1000.0;
        rate_unit_idx++;
    }
    printf(" [%.2f %s/s] ", rate, sizeUnits.at(rate_unit_idx));
}

int computeProgressBarCells(size_t count, size_t max, int barWidth) {
    if (max == 0 || barWidth <= 0) {
        return 0;
    }
    const double ratio = static_cast<double>(count) / static_cast<double>(max);
    if (ratio <= 0.0) {
        return 0;
    } else if (ratio >= 1.0) {
        return barWidth;
    }
    return static_cast<int>(ratio * barWidth);
}

static void print_progress(size_t count, size_t max, bool first_run, size_t elapsed_time) {
    // A response with no Content-Length reports dltotal == 0, so there is no ratio to show
    if (max == 0) {
        double received = (double)count;
        size_t receivedUnitId = 0;
        while (received > 1000 && receivedUnitId + 1 < sizeUnits.size()) {
            received /= 1000.0;
            receivedUnitId++;
        }
        printf("\rProgress: %.2f %s downloaded, total size unknown", received, sizeUnits.at(receivedUnitId));
        print_download_speed_info(count, elapsed_time);
        fflush(stdout);
        return;
    }

    float progress = (float)count / max;
    if (!first_run && progress < 0.01 && count > 0)
        return;

    const int bar_width = 50;
    const int bar_length = computeProgressBarCells(count, max, bar_width);

    printf("\rProgress: [");
    int i;
    for (i = 0; i < bar_length; ++i) {
        printf("#");
    }
    for (i = bar_length; i < bar_width; ++i) {
        printf(" ");
    }
    size_t totalSizeUnitId = 0;
    double totalSize = max;
    while (totalSize > 1000 && totalSizeUnitId + 1 < sizeUnits.size()) {
        totalSize /= 1000.0;
        totalSizeUnitId++;
    }
    printf("] %.2f%% of %.2f %s", progress * 100, totalSize, sizeUnits.at(totalSizeUnitId));
    print_download_speed_info(count, elapsed_time);
    if (progress == 1.0)
        printf("\n");
    fflush(stdout);
}

struct CurlDownloadFile {
    const char* filename;
    FILE* stream;
    CurlDownloadFile() = delete;
    CurlDownloadFile(const CurlDownloadFile&) = delete;
    CurlDownloadFile& operator=(const CurlDownloadFile&) = delete;
    CurlDownloadFile(const char* fname, FILE* str) :
        filename(fname),
        stream(str) {}
    ~CurlDownloadFile() {
        if (stream) {
            fclose(stream);
        }
        if (!success) {
            std::filesystem::remove(filename);
        }
    }
    bool success = false;
};

static size_t file_write_callback(void* buffer, size_t size, size_t nmemb, void* stream) {
    CurlDownloadFile* out = static_cast<CurlDownloadFile*>(stream);
    if (!out->stream) {
        out->stream = fopen(out->filename, "wb");
        if (!out->stream) {
            fprintf(stderr, "failure, cannot open file to write: %s\n",
                out->filename);
            return 0;
        }
    }
    return fwrite(buffer, size, nmemb, out->stream);
}

#define CHECK_CURL_CALL(call)                                                                            \
    do {                                                                                                 \
        CURLcode curlCode = call;                                                                        \
        if (curlCode != CURLE_OK) {                                                                      \
            SPDLOG_ERROR("curl error: {}. Error code: {}", curl_easy_strerror(curlCode), (int)curlCode); \
            return StatusCode::INTERNAL_ERROR;                                                           \
        }                                                                                                \
    } while (0)

struct ProgressData {
    time_t started_download;
    time_t last_print_time;
    bool fullDownloadPrinted = false;
};

static int progress_callback(void* clientp,
    curl_off_t dltotal,
    curl_off_t dlnow,
    curl_off_t ultotal,
    curl_off_t ulnow) {
    ProgressData* pcs = reinterpret_cast<ProgressData*>(clientp);
    if (dlnow == 0) {
        pcs->started_download = time(NULL);
        pcs->last_print_time = time(NULL);
    }
    time_t currentTime = time(NULL);
    bool shouldPrintDueToTime = (currentTime - pcs->last_print_time >= 1);
    if ((dltotal == dlnow) && dltotal < 10000) {
        return 0;
    }
    if (pcs->fullDownloadPrinted) {
        return 0;
    }
    if (!shouldPrintDueToTime && (dltotal != dlnow)) {
        return 0;
    }
    pcs->fullDownloadPrinted = (dltotal == dlnow);
    pcs->last_print_time = currentTime;
    print_progress(dlnow, dltotal, (dlnow == 0), currentTime - pcs->started_download);
    std::cout.flush();
    return 0;
}

Status downloadFileWithCurl(const std::string& url, const std::string& filePath) {
    return downloadFileWithCurl(url, filePath, "");
}

Status downloadFileWithCurl(const std::string& url, const std::string& filePath, const std::string& authTokenHF) {
    std::string agentString = std::string(PROJECT_NAME) + "/" + std::string(getProjectVersion());

    CURL* curl = nullptr;
    curl = curl_easy_init();
    if (!curl) {
        SPDLOG_ERROR("Failed to initialize cURL.");
        return StatusCode::INTERNAL_ERROR;
    }
    auto handleGuard = std::unique_ptr<CURL, decltype(&curl_easy_cleanup)>(curl, curl_easy_cleanup);
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_URL, url.c_str()));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, file_write_callback));
    CurlDownloadFile downloadFile{filePath.c_str(), NULL};
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_WRITEDATA, &downloadFile));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_USERAGENT, agentString.c_str()));
    struct curl_slist* headers = nullptr;
    std::string authHeader;
    if (!authTokenHF.empty()) {
        authHeader = "Authorization: Bearer " + authTokenHF;
        headers = curl_slist_append(headers, authHeader.c_str());
        CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers));
    }
    auto headersGuard = std::unique_ptr<struct curl_slist, decltype(&curl_slist_free_all)>(headers, curl_slist_free_all);
    ProgressData progressData;
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, progress_callback));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_XFERINFODATA, &progressData));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 30L));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_SSL_OPTIONS, CURLSSLOPT_NATIVE_CA));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_USE_SSL, CURLUSESSL_ALL));
    CHECK_CURL_CALL(curl_easy_perform(curl));
    int32_t http_code = 0;
    CHECK_CURL_CALL(curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http_code));
    SPDLOG_TRACE("HTTP response code: {}", http_code);
    if (http_code != 200) {
        SPDLOG_ERROR("Failed to download file from URL: {} HTTP response code: {}", url, http_code);
        return StatusCode::PATH_INVALID;
    }
    downloadFile.success = true;
    return StatusCode::OK;
}

static size_t string_header_callback(char* buffer, size_t size, size_t nmemb, void* userdata) {
    const size_t length = size * nmemb;
    std::string* headers = static_cast<std::string*>(userdata);
    if (headers->size() + length <= 1024 * 1024) {
        headers->append(buffer, length);
    }
    return length;
}

static size_t string_write_callback(void* buffer, size_t size, size_t nmemb, void* userData) {
    auto* body = static_cast<std::string*>(userData);
    body->append(static_cast<char*>(buffer), size * nmemb);
    return size * nmemb;
}

struct ResumableCurlDownload {
    std::string partPath;
    FILE* stream = nullptr;
    uint64_t offset = 0;
    int httpCode = 0;
    uint64_t contentRangeStart = 0;
    bool hasContentRange = false;
    uint64_t written = 0;
    bool success = false;

    ~ResumableCurlDownload() {
        if (stream) {
            fclose(stream);
        }
    }
};

static size_t resumable_header_callback(char* buffer, size_t size, size_t nmemb, void* userdata) {
    const size_t length = size * nmemb;
    ResumableCurlDownload* download = static_cast<ResumableCurlDownload*>(userdata);
    std::string line(buffer, length);
    if (line.rfind("HTTP/", 0) == 0) {
        char protocol[16];
        int code = 0;
        if (sscanf(line.c_str(), "%15s %d", protocol, &code) == 2) {
            download->httpCode = code;
        }
    }
    if (line.rfind("Content-Range:", 0) == 0 || line.rfind("content-range:", 0) == 0) {
        const size_t bytesPos = line.find("bytes ");
        if (bytesPos != std::string::npos) {
            const size_t dashPos = line.find('-', bytesPos);
            if (dashPos != std::string::npos) {
                try {
                    download->contentRangeStart = std::stoull(line.substr(bytesPos + 6, dashPos - bytesPos - 6));
                    download->hasContentRange = true;
                } catch (...) {
                    download->hasContentRange = false;
                }
            }
        }
    }
    return length;
}

static size_t resumable_write_callback(void* buffer, size_t size, size_t nmemb, void* userdata) {
    ResumableCurlDownload* download = static_cast<ResumableCurlDownload*>(userdata);
    if (!download->stream) {
        if (download->httpCode == 206) {
            if (!download->hasContentRange || download->contentRangeStart != download->offset) {
                return 0;
            }
            download->stream = fopen(download->partPath.c_str(), "ab");
        } else {
            download->stream = fopen(download->partPath.c_str(), "wb");
        }
        if (!download->stream) {
            return 0;
        }
    }
    const size_t writeCount = fwrite(buffer, size, nmemb, download->stream);
    download->written += writeCount;
    return writeCount;
}

Status downloadFileWithCurlResumable(const std::string& url, const std::string& filePath, const std::string& authTokenHF) {
    const std::string partPath = filePath + ".ovms_part";
    std::error_code ec;
    uint64_t offset = 0;
    if (std::filesystem::exists(partPath, ec)) {
        offset = std::filesystem::file_size(partPath, ec);
    }

    ResumableCurlDownload download;
    download.partPath = partPath;
    download.offset = offset;

    CURL* curl = curl_easy_init();
    if (!curl) {
        SPDLOG_ERROR("Failed to initialize cURL.");
        return StatusCode::INTERNAL_ERROR;
    }
    auto handleGuard = std::unique_ptr<CURL, decltype(&curl_easy_cleanup)>(curl, curl_easy_cleanup);

    std::string agentString = std::string(PROJECT_NAME) + "/" + std::string(getProjectVersion());
    struct curl_slist* headers = nullptr;
    std::string authHeader;
    if (!authTokenHF.empty()) {
        authHeader = "Authorization: Bearer " + authTokenHF;
        headers = curl_slist_append(headers, authHeader.c_str());
    }
    if (offset > 0) {
        CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_RESUME_FROM_LARGE, static_cast<curl_off_t>(offset)));
    }
    auto headersGuard = std::unique_ptr<struct curl_slist, decltype(&curl_slist_free_all)>(headers, curl_slist_free_all);

    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_URL, url.c_str()));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, resumable_header_callback));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_HEADERDATA, &download));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, resumable_write_callback));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_WRITEDATA, &download));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_USERAGENT, agentString.c_str()));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 30L));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_TIMEOUT, 0L));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_SSL_OPTIONS, CURLSSLOPT_NATIVE_CA));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L));

    CURLcode performCode = curl_easy_perform(curl);
    if (performCode == CURLE_RANGE_ERROR && offset > 0) {
        if (download.stream) {
            fclose(download.stream);
            download.stream = nullptr;
        }
        std::error_code removeError;
        std::filesystem::remove(partPath, removeError);
        return downloadFileWithCurlResumable(url, filePath, authTokenHF);
    }
    if (performCode != CURLE_OK) {
        SPDLOG_ERROR("curl error: {}. Error code: {}", curl_easy_strerror(performCode), static_cast<int>(performCode));
        return StatusCode::INTERNAL_ERROR;
    }
    long httpCode = 0;  // NOLINT(runtime/int)
    CHECK_CURL_CALL(curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &httpCode));
    if (httpCode != 200 && httpCode != 206) {
        SPDLOG_ERROR("Failed resumable download from {} HTTP code {}", url, httpCode);
        return StatusCode::PATH_INVALID;
    }

    if (httpCode == 200 && offset > 0) {
        if (download.stream) {
            fflush(download.stream);
        }
    }

    if (download.stream) {
        SPDLOG_DEBUG("Resumable HTTP status {} Range start {} bytes written {}", httpCode, download.offset, download.written);
        fflush(download.stream);
        fclose(download.stream);
        download.stream = nullptr;
    }

    if (httpCode == 200 && offset > 0) {
        SPDLOG_INFO("Server ignored Range for {}; restarted from byte zero", url);
    }

    std::filesystem::rename(partPath, filePath, ec);
    if (ec) {
        std::filesystem::remove(filePath, ec);
        std::filesystem::rename(partPath, filePath, ec);
    }
    if (ec) {
        std::filesystem::remove(partPath, ec);
        SPDLOG_ERROR("Failed to publish resumable download: {}", ec.message());
        return StatusCode::INTERNAL_ERROR;
    }
    download.success = true;
    return StatusCode::OK;
}

Status fetchUrlToStringWithHeaders(const std::string& url, const std::string& authToken,
    std::string& responseBody, std::string& headersOutput, int& httpCode) {
    std::string agentString = std::string(PROJECT_NAME) + "/" + std::string(getProjectVersion());

    httpCode = -1;

    CURL* curl = nullptr;
    curl = curl_easy_init();
    if (!curl) {
        SPDLOG_ERROR("Failed to initialize cURL.");
        return StatusCode::INTERNAL_ERROR;
    }
    auto handleGuard = std::unique_ptr<CURL, decltype(&curl_easy_cleanup)>(curl, curl_easy_cleanup);
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_URL, url.c_str()));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, string_write_callback));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_WRITEDATA, &responseBody));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, string_header_callback));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_HEADERDATA, &headersOutput));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_USERAGENT, agentString.c_str()));
    struct curl_slist* headers = nullptr;
    std::string authHeader;
    if (!authToken.empty()) {
        authHeader = "Authorization: Bearer " + authToken;
        headers = curl_slist_append(headers, authHeader.c_str());
    }
    headers = curl_slist_append(headers, "Accept: application/vnd.oci.image.manifest.v1+json, application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.v2+json");
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers));
    auto headersGuard = std::unique_ptr<struct curl_slist, decltype(&curl_slist_free_all)>(headers, curl_slist_free_all);
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 30L));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_TIMEOUT, 60L));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_SSL_OPTIONS, CURLSSLOPT_NATIVE_CA));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_USE_SSL, CURLUSESSL_ALL));
    CURLcode curlStatus = curl_easy_perform(curl);
    if (curlStatus != CURLE_OK) {
        SPDLOG_ERROR("HTTP request to {} failed with cURL error: {}", url, curl_easy_strerror(curlStatus));
        return StatusCode::INTERNAL_ERROR;
    }
    long httpCodeValue = 0;  // NOLINT(runtime/int):
                             // CURLINFO_RESPONSE_CODE requires long*.
    CHECK_CURL_CALL(curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &httpCodeValue));
    httpCode = static_cast<int>(httpCodeValue);
    if (httpCodeValue == 401 || httpCodeValue == 403 || httpCodeValue == 404) {
        return StatusCode::OK;
    }
    if (httpCodeValue != 200) {
        SPDLOG_ERROR("HTTP request to {} failed with code: {}", url, httpCodeValue);
        return StatusCode::PATH_INVALID;
    }
    return StatusCode::OK;
}

Status fetchOciManifest(const std::string& url, const std::string& bearerToken,
    std::string& responseBody, std::string& headersOutput, int& httpCode) {
    std::string agentString = std::string(PROJECT_NAME) + "/" + std::string(getProjectVersion());
    httpCode = -1;
    CURL* curl = curl_easy_init();
    if (!curl) {
        return StatusCode::INTERNAL_ERROR;
    }
    auto handleGuard = std::unique_ptr<CURL, decltype(&curl_easy_cleanup)>(curl, curl_easy_cleanup);
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_URL, url.c_str()));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, string_write_callback));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_WRITEDATA, &responseBody));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, string_header_callback));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_HEADERDATA, &headersOutput));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_USERAGENT, agentString.c_str()));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 30L));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_TIMEOUT, 60L));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_SSL_OPTIONS, CURLSSLOPT_NATIVE_CA));
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 0L));

    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, "Accept: application/vnd.oci.image.manifest.v1+json, application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.v2+json");
    if (!bearerToken.empty()) {
        std::string authorization = "Authorization: Bearer " + bearerToken;
        headers = curl_slist_append(headers, authorization.c_str());
    }
    CHECK_CURL_CALL(curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers));
    auto headersGuard = std::unique_ptr<struct curl_slist, decltype(&curl_slist_free_all)>(headers, curl_slist_free_all);

    CURLcode curlStatus = curl_easy_perform(curl);
    if (curlStatus != CURLE_OK) {
        return StatusCode::INTERNAL_ERROR;
    }
    long httpCodeValue = 0;  // NOLINT(runtime/int)
    CHECK_CURL_CALL(curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &httpCodeValue));
    httpCode = static_cast<int>(httpCodeValue);
    if (httpCodeValue >= 300 && httpCodeValue < 400) {
        return Status(StatusCode::INTERNAL_ERROR, "OCI manifest request returned a redirect");
    }
    if (httpCodeValue == 200 || httpCodeValue == 401 || httpCodeValue == 403 || httpCodeValue == 404) {
        return StatusCode::OK;
    }
    return StatusCode::PATH_INVALID;
}

Status fetchUrlToString(const std::string& url, const std::string& authToken,
    std::string& responseBody, int& httpCode) {
    std::string headers;
    return fetchUrlToStringWithHeaders(url, authToken, responseBody, headers, httpCode);
}

#undef CHECK_CURL_CALL

}  // namespace ovms
