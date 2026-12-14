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

#include <level_zero/zes_api.h>

#include "systeminfo.hpp"

namespace ovms {
namespace detail {
struct MemoryLimit {
    bool known = false;
    std::optional<uint64_t> remaining;
    bool visibleKnown = false;
};

struct SysmanApi {
    decltype(&zesInit) init = nullptr;
    decltype(&zesDriverGet) driverGet = nullptr;
    decltype(&zesDeviceGet) deviceGet = nullptr;
    decltype(&zesDeviceGetProperties) deviceProperties = nullptr;
    decltype(&zesDeviceEnumMemoryModules) memoryModules = nullptr;
    decltype(&zesMemoryGetProperties) memoryProperties = nullptr;
    decltype(&zesMemoryGetState) memoryState = nullptr;
    decltype(&zesDevicePciGetProperties) pciProperties = nullptr;
    std::optional<bool> (*deviceMemoryUsageHidden)(const zes_pci_address_t&, bool) = nullptr;
    MemoryLimit (*memoryLimitRemaining)() = nullptr;
};

GpuMemoryInfoResult collectGpuMemoryInfo(std::vector<GpuMemoryInfo> devices, const SysmanApi& api);
#ifdef __linux__
bool isInitialUserNamespace(const std::string& namespaceIdentity);
bool deviceMemoryUsageHiddenForDriver(const std::string& driver, bool privileged, bool allRegionsShowUsage);
/** @brief Tightest visible allowance; known is false when a counter cannot be read. */
MemoryLimit cgroupMemoryRemaining(const std::string& cgroupRoot, const std::string& selfCgroup, bool legacyAtRoot = false, bool systemRoot = false);
MemoryLimit cgroupMemoryFromMounts(const std::string& selfCgroup, const std::string& mountInfo, bool systemRoot = true);
#endif
}  // namespace detail
}  // namespace ovms
