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
#pragma once

#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "src/status.hpp"

namespace ovms {

struct PullManifestFile {
    std::string path;
    uint64_t size = 0;
    std::string identity;
};

bool isManagedFileUnchanged(const PullManifestFile& oldFile,
    const std::string& localPath);
void removeStaleManagedFiles(const std::string& destination,
    const std::vector<PullManifestFile>& oldFiles,
    const std::set<std::string>& selectedPaths);
Status readPullManifest(const std::string& destination,
    std::string& source,
    std::string& revision,
    std::vector<PullManifestFile>& files);
Status writePullManifest(const std::string& destination,
    const std::string& source,
    const std::string& revision,
    const std::vector<PullManifestFile>& files);

}  // namespace ovms
