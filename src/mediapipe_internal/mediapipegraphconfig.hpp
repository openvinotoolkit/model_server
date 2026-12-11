//*****************************************************************************
// Copyright 2020 Intel Corporation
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
#include <utility>

#pragma warning(push)
#pragma warning(disable : 6313)
#include <rapidjson/document.h>
#pragma warning(pop)

namespace ovms {

extern const std::string DEFAULT_GRAPH_FILENAME;
extern const std::string DEFAULT_SUBCONFIG_FILENAME;
extern const std::string DEFAULT_MODELMESH_SUBCONFIG_FILENAME;

class Status;

class MediapipeGraphConfig {
private:
    std::string graphName;
    std::string basePath;
    std::string graphPath;

    /**
     * @brief Json config directory path
     */
    std::string rootDirectoryPath;

    /**
     * @brief Json config path
     */
    std::string subconfigPath;

    /**
     * @brief Optional model mesh subconfig path
     */
    std::string modelMeshSubconfigPath;

    /**
     * @brief MD5 hash for graph pbtxt file
     */
    std::string currentGraphPbTxtMD5;

    /**
     * @brief Graph queue size configuration.
     *
     * - std::nullopt => queue disabled (not set or explicitly cleared)
     * - int > 0      => queue enabled with this size (resolved from AUTO or explicit value)
     */
    std::optional<int> graphQueueSize;

    /**
     * @brief Optional pbtxt content used in IN_MEMORY_GRAPH_MODE.
     *
     * Populated by ModelManager::startFromConfig from the pbtxt that
     * Server::startModules produced via MediapipeRuntimeApi. When set,
     * MediapipeGraphDefinition::validateForConfigFileExistence uses this
     * instead of reading graph.pbtxt from disk. Not thread-safe by design:
     * set during startup, read afterwards.
     */
    std::optional<std::string> inMemoryGraphPbTxt;

    /**
     * @brief Idle unload timeout in seconds.
     * 0 (default) = feature disabled.
     * When > 0, the graph's heavy resources are freed after this many seconds
     * of zero in-flight requests, and lazily reloaded on the next inference.
     */
    int idleUnloadTimeoutSeconds = 0;

    /**
     * @brief Group name for idle model management. Defaults to graph name.
     */
    std::string groupName;

    /**
     * @brief Device execution priority. Applied live (no graph reload) through the device execution registry.
     */
    int32_t executionPriority = 5;

public:
    MediapipeGraphConfig(const std::string& graphName = "",
        const std::string& basePath = "",
        const std::string& graphPath = "",
        const std::string& subconfigPath = "",
        const std::string& currentGraphPbTxtMD5 = "") :
        graphName(graphName),
        basePath(basePath),
        graphPath(graphPath),
        currentGraphPbTxtMD5(currentGraphPbTxtMD5) {
    }

    void clear() {
        graphName.clear();
        graphPath.clear();
    }

    const std::string& getGraphName() const {
        return this->graphName;
    }

    void setGraphName(const std::string& graphName) {
        this->graphName = graphName;
    }

    const std::string& getGraphPath() const {
        return this->graphPath;
    }

    const std::string& getBasePath() const {
        return this->basePath;
    }

    void setGraphPath(const std::string& graphPath);

    /**
     * @brief Set the Base Path using RootDirectoryPath (when base_path is not defined)
     *
     * @param basePath
     */
    void setBasePathWithRootPath();

    void setBasePath(const std::string& basePath);

    /**
     * @brief Get the ModelsConfig Path
     *
     * @return const std::string&
     */
    const std::string& getSubconfigPath() const {
        return this->subconfigPath;
    }

    /**
     * @brief Set the Models Config Path
     *
     * @param subconfigPath
     */
    void setSubconfigPath(const std::string& subconfigPath);

    const std::string& getModelMeshSubconfigPath() const {
        return this->modelMeshSubconfigPath;
    }
    void setModelMeshSubconfigPath(const std::string& subconfigPath);

    void setRootDirectoryPath(const std::string& rootDirectoryPath) {
        this->rootDirectoryPath = rootDirectoryPath;
    }

    const std::string& getRootDirectoryPath() const {
        return this->rootDirectoryPath;
    }

    void setCurrentGraphPbTxtMD5(const std::string& currentGraphPbTxtMD5) {
        this->currentGraphPbTxtMD5 = currentGraphPbTxtMD5;
    }

    /**
     * @brief Populate the in-memory pbtxt buffer used in IN_MEMORY_GRAPH_MODE.
     *        Called by ModelManager::startFromConfig. The value is stored in
     *        this configuration; passing an rvalue allows its contents to be moved.
     */
    void setInMemoryGraphPbTxt(std::string pbtxt) {
        this->inMemoryGraphPbTxt = std::move(pbtxt);
    }

    /**
     * @brief Access the in-memory pbtxt content, if any.
     */
    const std::optional<std::string>& getInMemoryGraphPbTxt() const {
        return this->inMemoryGraphPbTxt;
    }

    /**
     * @brief Get the graph queue size setting.
     *
     * @return const std::optional<int>& - nullopt if disabled, positive int if enabled
     */
    const std::optional<int>& getGraphQueueSize() const {
        return this->graphQueueSize;
    }

    void setGraphQueueSize(int size) {
        this->graphQueueSize = size;
    }

    void clearGraphQueueSize() {
        this->graphQueueSize.reset();
    }

    /**
     * @brief Get the resolved graph queue size as a concrete integer.
     *
     * Returns:
     *   0   => queue creation disabled (or not set)
     *   >0  => queue enabled with this size
     */
    int getInitialQueueSize() const {
        return this->graphQueueSize.value_or(0);
    }

    int getIdleUnloadTimeoutSeconds() const {
        return this->idleUnloadTimeoutSeconds;
    }

    void setIdleUnloadTimeoutSeconds(int seconds) {
        this->idleUnloadTimeoutSeconds = seconds;
    }

    const std::string& getGroupName() const {
        return this->groupName;
    }

    void setGroupName(const std::string& groupName) {
        this->groupName = groupName;
    }

    int32_t getExecutionPriority() const {
        return this->executionPriority;
    }

    void setExecutionPriority(int32_t executionPriority) {
        this->executionPriority = executionPriority;
    }

    bool isReloadRequired(const MediapipeGraphConfig& rhs) const;

    /**
     * @brief  Parses all settings from a JSON node
     *
     * @return Status
     */
    Status parseNode(const rapidjson::Value& v);

    void logGraphConfigContent() const;
};
}  // namespace ovms
