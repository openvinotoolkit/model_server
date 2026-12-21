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

#include <openssl/evp.h>

#include "src/logging.hpp"

namespace ovms {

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

}  // namespace ovms
