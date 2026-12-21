//*****************************************************************************
// Copyright 2026 Intel Corporation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//*****************************************************************************
#include "file_digest.hpp"

#include <array>
#include <cstdio>

#ifdef _WIN32
#include <memory>
#include <vector>
#include <windows.h>
#include <bcrypt.h>
#else
#include <openssl/evp.h>
#endif

#include "src/logging.hpp"

namespace ovms {

#ifdef _WIN32
Status computeFileSha256(const std::string& filePath, std::string& digest) {
    std::unique_ptr<FILE, decltype(&fclose)> file(fopen(filePath.c_str(), "rb"), fclose);
    if (!file) {
        return Status(StatusCode::INTERNAL_ERROR, "Failed to open file for SHA-256 verification");
    }

    struct HashHandles {
        BCRYPT_ALG_HANDLE algorithm = nullptr;
        BCRYPT_HASH_HANDLE hash = nullptr;
        ~HashHandles() {
            if (hash) {
                BCryptDestroyHash(hash);
            }
            if (algorithm) {
                BCryptCloseAlgorithmProvider(algorithm, 0);
            }
        }
    } handles;

    if (BCryptOpenAlgorithmProvider(&handles.algorithm, BCRYPT_SHA256_ALGORITHM, nullptr, 0) < 0 ||
        BCryptCreateHash(handles.algorithm, &handles.hash, nullptr, 0, nullptr, 0, 0) < 0) {
        return Status(StatusCode::INTERNAL_ERROR, "Failed to initialize SHA-256");
    }

    std::vector<unsigned char> buffer(1024 * 1024);
    while (true) {
        const size_t readCount = fread(buffer.data(), 1, buffer.size(), file.get());
        if (readCount > 0 && BCryptHashData(handles.hash, buffer.data(), static_cast<ULONG>(readCount), 0) < 0) {
            return Status(StatusCode::INTERNAL_ERROR, "Failed to update SHA-256");
        }
        if (readCount < buffer.size()) {
            if (ferror(file.get())) {
                return Status(StatusCode::INTERNAL_ERROR, "Failed while reading file for SHA-256");
            }
            break;
        }
    }

    std::array<unsigned char, 32> hash{};
    if (BCryptFinishHash(handles.hash, hash.data(), static_cast<ULONG>(hash.size()), 0) < 0) {
        return Status(StatusCode::INTERNAL_ERROR, "Failed to finalize SHA-256");
    }

    static constexpr char hex[] = "0123456789abcdef";
    digest.clear();
    digest.reserve(hash.size() * 2);
    for (unsigned char byte : hash) {
        digest.push_back(hex[byte >> 4]);
        digest.push_back(hex[byte & 0x0f]);
    }
    return StatusCode::OK;
}
#else
Status computeFileSha256(const std::string& filePath, std::string& digest) {
    FILE* file = fopen(filePath.c_str(), "rb");
    if (!file) {
        return Status(StatusCode::INTERNAL_ERROR, "Failed to open file for SHA-256 verification");
    }

    EVP_MD_CTX* context = EVP_MD_CTX_new();
    if (!context) {
        fclose(file);
        return Status(StatusCode::INTERNAL_ERROR, "Failed to allocate SHA-256 context");
    }

    if (EVP_DigestInit_ex(context, EVP_sha256(), nullptr) != 1) {
        EVP_MD_CTX_free(context);
        fclose(file);
        return Status(StatusCode::INTERNAL_ERROR, "Failed to initialize SHA-256");
    }

    std::array<unsigned char, 1024 * 1024> buffer{};
    while (true) {
        const size_t readCount = fread(buffer.data(), 1, buffer.size(), file);
        if (readCount > 0 && EVP_DigestUpdate(context, buffer.data(), readCount) != 1) {
            EVP_MD_CTX_free(context);
            fclose(file);
            return Status(StatusCode::INTERNAL_ERROR, "Failed to update SHA-256");
        }
        if (readCount < buffer.size()) {
            if (ferror(file)) {
                EVP_MD_CTX_free(context);
                fclose(file);
                return Status(StatusCode::INTERNAL_ERROR, "Failed while reading file for SHA-256");
            }
            break;
        }
    }

    std::array<unsigned char, EVP_MAX_MD_SIZE> hash{};
    unsigned int hashSize = 0;
    if (EVP_DigestFinal_ex(context, hash.data(), &hashSize) != 1) {
        EVP_MD_CTX_free(context);
        fclose(file);
        return Status(StatusCode::INTERNAL_ERROR, "Failed to finalize SHA-256");
    }
    EVP_MD_CTX_free(context);
    fclose(file);

    static constexpr char hex[] = "0123456789abcdef";
    digest.clear();
    digest.reserve(hashSize * 2);
    for (unsigned int index = 0; index < hashSize; ++index) {
        digest.push_back(hex[hash[index] >> 4]);
        digest.push_back(hex[hash[index] & 0x0f]);
    }
    return StatusCode::OK;
}
#endif

}  // namespace ovms
