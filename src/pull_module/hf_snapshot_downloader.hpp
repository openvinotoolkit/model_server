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

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "model_downloader.hpp"

namespace ovms {

class HfSnapshotDownloader : public IModelDownloader {
public:
    HfSnapshotDownloader(const std::string& sourceModel,
        const std::string& downloadPath,
        const std::string& endpoint,
        const std::string& authToken,
        const std::string& revision,
        const std::optional<std::string>& modelSubfolder,
        const std::vector<std::string>& includePatterns,
        const std::vector<std::string>& excludePatterns,
        uint32_t downloadWorkers,
        bool overwriteModels,
        bool updateModels);

    Status downloadModel() override;

private:
    std::string endpoint;
    std::string authToken;
    std::string revision;
    std::optional<std::string> modelSubfolder;
    std::vector<std::string> includePatterns;
    std::vector<std::string> excludePatterns;
    uint32_t downloadWorkers;
    bool updateModels;
};

}  // namespace ovms
