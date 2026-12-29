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

#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <level_zero/zes_api.h>

#include "gpu_memory_info.hpp"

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
    MemoryLimit (*memoryLimitRemaining)() = nullptr;
};

class CachedSysmanInit {
    std::once_flag once;
    ze_result_t result = ZE_RESULT_ERROR_UNINITIALIZED;

public:
    ze_result_t run(decltype(&zesInit) init, zes_init_flags_t flags);
};

GpuMemoryInfoResult collectGpuMemoryInfo(std::vector<GpuMemoryInfo> devices, const SysmanApi& api);
#ifdef __linux__
/** @brief Tightest visible allowance; known is false when a counter cannot be read. */
MemoryLimit cgroupMemoryRemaining(const std::string& cgroupRoot, const std::string& selfCgroup, bool legacyAtRoot = false, bool systemRoot = false);
MemoryLimit cgroupMemoryFromMounts(const std::string& selfCgroup, const std::string& mountInfo, bool systemRoot = true);
#endif
}  // namespace detail
}  // namespace ovms
