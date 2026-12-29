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
#pragma once

#include <optional>
#include <string>
#include <vector>

namespace ovms {

enum class ModelSourceKind {
    HUGGING_FACE,
    MODELSCOPE,
    OCI,
};

struct ModelSourceReference {
    ModelSourceKind kind;
    std::string registry;
    std::string repository;
    std::string revision;
};

ModelSourceReference parseModelSourceReference(const std::string& source, const std::string& hfEndpoint);
bool matchesRepositoryGlob(const std::string& path, const std::string& pattern);
std::string extractBearerRealm(const std::string& headers);
std::string extractBearerService(const std::string& headers);
std::string extractNextLinkUrl(const std::string& headers);
bool isRepositoryPathSelected(const std::string& path,
    const std::vector<std::string>& includePatterns,
    const std::vector<std::string>& excludePatterns);

}  // namespace ovms
