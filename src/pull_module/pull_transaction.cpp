//*****************************************************************************
// Copyright 2026 Intel Corporation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//*****************************************************************************
#include "pull_transaction.hpp"

#include <algorithm>
#include <fstream>
#include <vector>

#include "src/logging.hpp"

namespace ovms {

PullTransaction::PullTransaction(const std::string& destination) :
    destination(destination),
    journalPath(std::filesystem::path(destination) / ".ovms-pull.transaction") {}

Status PullTransaction::begin() {
    std::error_code error;
    std::filesystem::create_directories(destination, error);
    if (error) {
        return Status(StatusCode::INTERNAL_ERROR, "Failed to create transaction destination");
    }

    Status recoveredStatus = recover();
    if (!recoveredStatus.ok()) {
        return recoveredStatus;
    }

    std::filesystem::path backup = destination / ".ovms-pull.backup";
    std::vector<std::filesystem::path> liveFiles;
    for (std::filesystem::recursive_directory_iterator iterator(destination), end; iterator != end; ++iterator) {
        if (iterator->path().filename() == ".ovms-pull.backup" ||
            iterator->path().filename() == ".ovms-pull.transaction" ||
            iterator->path().filename().string().find(".ovms-stage") == 0) {
            continue;
        }
        if (iterator->is_regular_file()) {
            liveFiles.push_back(iterator->path());
        }
    }

    std::filesystem::remove_all(backup, error);
    std::filesystem::create_directories(backup, error);
    for (const auto& liveFile : liveFiles) {
        std::filesystem::path relative = std::filesystem::relative(liveFile, destination, error);
        std::filesystem::path target = backup / relative;
        std::filesystem::create_directories(target.parent_path(), error);
        std::filesystem::copy_file(liveFile, target,
            std::filesystem::copy_options::overwrite_existing, error);
    }

    std::ofstream journal(journalPath, std::ios::trunc);
    if (!journal) {
        return Status(StatusCode::INTERNAL_ERROR, "Failed to create pull transaction journal");
    }
    journal << "started\n";
    journal.flush();
    journal.close();
    if (journal.fail()) {
        return Status(StatusCode::INTERNAL_ERROR, "Failed to persist pull transaction journal");
    }
    return StatusCode::OK;
}

Status PullTransaction::recover() {
    std::error_code error;
    if (!std::filesystem::exists(journalPath, error)) {
        return StatusCode::OK;
    }

    std::ifstream journal(journalPath);
    if (!journal) {
        return Status(StatusCode::INTERNAL_ERROR, "Failed to read pull transaction journal");
    }

    std::filesystem::path backup = std::filesystem::path(destination) / ".ovms-pull.backup";
    if (std::filesystem::exists(backup, error)) {
        std::vector<std::filesystem::path> liveFiles;
        for (std::filesystem::recursive_directory_iterator iterator(destination), end; iterator != end; ++iterator) {
            std::string relativeBackupCheck = std::filesystem::relative(iterator->path(), destination, error).string();
            if (relativeBackupCheck.rfind(".ovms-pull.backup", 0) == 0 ||
                iterator->path() == backup ||
                iterator->path().filename() == ".ovms-pull.transaction" ||
                iterator->path().filename().string().find(".ovms-stage") == 0) {
                continue;
            }
            liveFiles.push_back(iterator->path());
        }
        std::sort(liveFiles.begin(), liveFiles.end(), [](const std::filesystem::path& left, const std::filesystem::path& right) {
            return left.string().size() > right.string().size();
        });
        for (const auto& livePath : liveFiles) {
            std::error_code removeError;
            if (livePath == destination) {
                continue;
            }
            if (std::filesystem::is_directory(livePath, removeError)) {
                std::filesystem::remove(livePath, removeError);
            } else {
                std::filesystem::remove(livePath, removeError);
            }
        }

        error.clear();
        std::vector<std::filesystem::path> backupFiles;
        for (std::filesystem::recursive_directory_iterator iterator(backup), end; iterator != end; ++iterator) {
            if (iterator->is_regular_file()) {
                backupFiles.push_back(iterator->path());
            }
        }
        for (const auto& backupFile : backupFiles) {
            std::filesystem::path relative = std::filesystem::relative(backupFile, backup, error);
            std::filesystem::path target = std::filesystem::path(destination) / relative;
            std::filesystem::create_directories(target.parent_path(), error);
            std::filesystem::copy_file(backupFile, target,
                std::filesystem::copy_options::overwrite_existing, error);
        }
        std::filesystem::remove_all(backup, error);
        SPDLOG_INFO("Recovered interrupted pull transaction in {}", destination.string());
    }

    std::filesystem::remove(journalPath, error);
    return StatusCode::OK;
}

Status PullTransaction::commit() {
    std::error_code error;
    std::filesystem::remove(journalPath, error);
    std::filesystem::remove_all(destination / ".ovms-pull.backup", error);
    if (error) {
        return Status(StatusCode::INTERNAL_ERROR, "Failed to complete pull transaction");
    }
    return StatusCode::OK;
}

}  // namespace ovms
