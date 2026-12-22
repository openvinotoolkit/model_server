//*****************************************************************************
// Copyright 2026 Intel Corporation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//*****************************************************************************
#include "pull_lock.hpp"

#include <filesystem>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#else
#include <windows.h>
#endif

#include "src/logging.hpp"

namespace ovms {

PullLock::PullLock(const std::string& destination) {
    std::filesystem::path parent(destination);
    std::error_code error;
    std::filesystem::create_directories(parent, error);
    lockPath = (parent / ".ovms-pull.lock").string();
}

Status PullLock::acquire() {
#ifndef _WIN32
    descriptor = open(lockPath.c_str(), O_CREAT | O_RDWR, 0600);
    if (descriptor < 0) {
        SPDLOG_ERROR("Failed to open pull lock: {}", lockPath);
        return StatusCode::INTERNAL_ERROR;
    }
    if (flock(descriptor, LOCK_EX) != 0) {
        close(descriptor);
        descriptor = -1;
        SPDLOG_ERROR("Failed to acquire pull lock: {}", lockPath);
        return StatusCode::INTERNAL_ERROR;
    }
#else
    handle = CreateFileA(lockPath.c_str(), GENERIC_READ | GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
        handle = nullptr;
        return StatusCode::INTERNAL_ERROR;
    }
    OVERLAPPED overlapped{};
    if (!LockFileEx(handle, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &overlapped)) {
        CloseHandle(handle);
        handle = nullptr;
        return StatusCode::INTERNAL_ERROR;
    }
#endif
    return StatusCode::OK;
}

PullLock::~PullLock() {
#ifndef _WIN32
    if (descriptor >= 0) {
        flock(descriptor, LOCK_UN);
        close(descriptor);
        descriptor = -1;
    }
#else
    if (handle != nullptr) {
        OVERLAPPED overlapped{};
        UnlockFileEx(handle, 0, 1, 0, &overlapped);
        CloseHandle(handle);
        handle = nullptr;
    }
#endif
}

}  // namespace ovms
