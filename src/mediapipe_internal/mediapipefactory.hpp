//*****************************************************************************
// Copyright 2023 Intel Corporation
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

#include <map>
#include <memory>
#include <set>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ovms {

class MetricProvider;
class ServableNameChecker;
class Status;
class MediapipeGraphConfig;
class MediapipeGraphDefinition;
class MediapipeGraphExecutor;
class MediapipeGraphExecutorInterface;
struct ExecutionEngine;

class MediapipeFactory {
    std::map<std::string, std::shared_ptr<MediapipeGraphDefinition>> definitions;
    std::map<std::string, std::string> loraAliases;  // alias -> real graph definition name
    mutable std::shared_mutex definitionsMtx;
    ExecutionEngine* executionEngine{nullptr};
    void registerLoraAliasesForUnlocked(const std::string& graphName);

public:
    MediapipeFactory() = delete;
    MediapipeFactory(ExecutionEngine* executionEngine = nullptr);
    // metrics must outlive the resulting graph definition, including lazy loads.
    Status createDefinition(const std::string& pipelineName,
        const MediapipeGraphConfig& config,
        MetricProvider& metrics,
        const ServableNameChecker& checker,
        bool lazyLoad = false);

    bool definitionExists(const std::string& name) const;

public:
    Status create(std::unique_ptr<MediapipeGraphExecutor>& pipeline,
        const std::string& name) const;
    Status createHandle(std::unique_ptr<MediapipeGraphExecutorInterface>& pipeline,
        const std::string& name) const;

    MediapipeGraphDefinition* findDefinitionByName(const std::string& name) const;
    void registerLoraAliasesFor(const std::string& graphName);
    void clearLoraAliases(const std::string& graphName);
    bool aliasesConflictExcluding(const std::vector<std::string>& aliases, const std::string& ownGraphName) const;
    Status reloadDefinition(const std::string& pipelineName,
        const MediapipeGraphConfig& config,
        const ServableNameChecker& checker);

    [[nodiscard]] Status wakeUpDefinition(const std::string& pipelineName, const ServableNameChecker& checker);
    [[nodiscard]] Status putToSleepDefinition(const std::string& pipelineName);
    Status retireDefinition(const std::string& pipelineName);
    Status revalidatePipelines();
    const std::vector<std::string> getMediapipePipelinesNames() const;
    const std::vector<std::string> getNamesOfAvailableMediapipePipelines() const;
    ~MediapipeFactory();
};

}  // namespace ovms
