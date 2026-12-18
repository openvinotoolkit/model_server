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
#include "gpu_memory_info_internal.hpp"

#include <algorithm>
#include <exception>
#include <filesystem>
#include <limits>
#include <memory>
#include <utility>

#include <openvino/runtime/core.hpp>
#include <openvino/runtime/properties.hpp>

#ifdef _WIN32
#include <mutex>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#ifdef __linux__
#include <linux/capability.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cstdio>
#include <fstream>
#include <sstream>
#endif

namespace ovms {
namespace {
using Uuid = std::array<uint8_t, 16>;

#ifdef __linux__
constexpr unsigned CAPABILITY_PERFMON = 38;
constexpr const char* INITIAL_CGROUP_NAMESPACE = "cgroup:[4026531835]";

bool hasEffectiveCapability(unsigned capability) {
    __user_cap_header_struct header{_LINUX_CAPABILITY_VERSION_3, 0};
    __user_cap_data_struct data[_LINUX_CAPABILITY_U32S_3]{};
    if (syscall(SYS_capget, &header, data) != 0)
        return false;
    return (data[capability / 32].effective & (1u << (capability % 32))) != 0;
}

bool inInitialUserNamespace() {
    std::error_code error;
    const auto identity = std::filesystem::read_symlink("/proc/self/ns/user", error);
    return !error && detail::isInitialUserNamespace(identity.string());
}

std::optional<bool> linuxMemoryUsageHidden(const zes_pci_address_t& address, bool allRegionsShowUsage) {
    char device[32];
    std::snprintf(device, sizeof(device), "%04x:%02x:%02x.%x", address.domain, address.bus, address.device, address.function);
    std::error_code error;
    const auto driver = std::filesystem::read_symlink(std::string("/sys/bus/pci/devices/") + device + "/driver", error);
    if (error)
        return std::nullopt;
    const bool privileged = driver.filename() == "xe" &&
                            (hasEffectiveCapability(CAPABILITY_PERFMON) || hasEffectiveCapability(CAP_SYS_ADMIN)) && inInitialUserNamespace();
    return detail::deviceMemoryUsageHiddenForDriver(driver.filename().string(), privileged, allRegionsShowUsage);
}

std::optional<uint64_t> readCgroupCounter(const std::filesystem::path& file) {
    std::ifstream input(file);
    std::string value;
    if (!(input >> value) || value == "max")
        return std::nullopt;
    try {
        size_t parsed = 0;
        const uint64_t counter = std::stoull(value, &parsed);
        if (parsed != value.size() || value.front() == '-')
            return std::nullopt;
        return counter;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

detail::MemoryLimit processMemoryLimitRemaining() {
    std::error_code error;
    const auto cgroupNamespace = std::filesystem::read_symlink("/proc/self/ns/cgroup", error);
    const bool systemRoot = !error && cgroupNamespace == INITIAL_CGROUP_NAMESPACE;
    std::ifstream input("/proc/self/cgroup");
    std::ifstream mountsInput("/proc/self/mountinfo");
    if (!input || !mountsInput)
        return {};
    std::stringstream cgroups;
    std::stringstream mounts;
    cgroups << input.rdbuf();
    mounts << mountsInput.rdbuf();
    auto limit = detail::cgroupMemoryFromMounts(cgroups.str(), mounts.str(), systemRoot);
    if (!systemRoot)
        limit.known = false;
    return limit;
}
#endif

std::optional<bool> deviceMemoryUsageHidden(zes_device_handle_t device, const detail::SysmanApi& api, bool allRegionsShowUsage) {
    if (!api.deviceMemoryUsageHidden)
        return false;
    if (!api.pciProperties)
        return std::nullopt;
    zes_pci_properties_t properties{};
    properties.stype = ZES_STRUCTURE_TYPE_PCI_PROPERTIES;
    if (api.pciProperties(device, &properties) != ZE_RESULT_SUCCESS)
        return std::nullopt;
    return api.deviceMemoryUsageHidden(properties.address, allRegionsShowUsage);
}

bool validUuid(const Uuid& uuid) {
    return std::any_of(uuid.begin(), uuid.end(), [](uint8_t value) { return value != 0; });
}

GpuMemoryStatus failureStatus(ze_result_t result) {
    return result == ZE_RESULT_ERROR_UNSUPPORTED_FEATURE ||
                   result == ZE_RESULT_ERROR_UNINITIALIZED ||
                   result == ZE_RESULT_ERROR_INSUFFICIENT_PERMISSIONS ||
                   result == ZE_RESULT_ERROR_DEPENDENCY_UNAVAILABLE
               ? GpuMemoryStatus::UNAVAILABLE
               : GpuMemoryStatus::ERROR;
}

std::string failureReason(const char* operation, ze_result_t result) {
    return std::string(operation) + " failed (Level Zero result " + std::to_string(static_cast<uint32_t>(result)) + ")";
}

template <typename Handle, typename Enumerate>
ze_result_t enumerate(std::vector<Handle>& handles, Enumerate&& query) {
    for (size_t attempt = 0; attempt < 2; ++attempt) {
        uint32_t count = 0;
        ze_result_t result = query(&count, nullptr);
        if (result != ZE_RESULT_SUCCESS || count == 0)
            return result;
        handles.resize(count);
        result = query(&count, handles.data());
        if (result == ZE_RESULT_SUCCESS && count <= handles.size()) {
            handles.resize(count);
            return result;
        }
        handles.clear();
        if (result != ZE_RESULT_SUCCESS && result != ZE_RESULT_ERROR_INVALID_SIZE)
            return result;
    }
    return ZE_RESULT_ERROR_INVALID_SIZE;
}

struct SysmanLoader {
    std::shared_ptr<void> library;
    detail::SysmanApi api;

    SysmanLoader() {
#ifdef _WIN32
        HMODULE handle = nullptr;
        HMODULE module = nullptr;
        if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                reinterpret_cast<LPCWSTR>(&failureStatus), &module)) {
            constexpr DWORD pathCapacity = 32768;
            std::vector<wchar_t> path(pathCapacity);
            const DWORD size = GetModuleFileNameW(module, path.data(), pathCapacity);
            if (size > 0 && size < path.size()) {
                const auto loaderPath = std::filesystem::path(path.data()).parent_path() / L"ze_loader.dll";
                handle = LoadLibraryExW(loaderPath.c_str(), nullptr,
                    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
            }
        }
        if (!handle)
            handle = LoadLibraryExW(L"ze_loader.dll", nullptr, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (!handle)
            return;
        library = std::shared_ptr<void>(handle, [](void* loadedModule) { FreeLibrary(static_cast<HMODULE>(loadedModule)); });
#else
        void* handle = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!handle)
            return;
        library = std::shared_ptr<void>(handle, [](void* module) { dlclose(module); });
#endif
        api.init = symbol<decltype(api.init)>("zesInit");
        api.driverGet = symbol<decltype(api.driverGet)>("zesDriverGet");
        api.deviceGet = symbol<decltype(api.deviceGet)>("zesDeviceGet");
        api.deviceProperties = symbol<decltype(api.deviceProperties)>("zesDeviceGetProperties");
        api.memoryModules = symbol<decltype(api.memoryModules)>("zesDeviceEnumMemoryModules");
        api.memoryProperties = symbol<decltype(api.memoryProperties)>("zesMemoryGetProperties");
        api.memoryState = symbol<decltype(api.memoryState)>("zesMemoryGetState");
        api.pciProperties = symbol<decltype(api.pciProperties)>("zesDevicePciGetProperties");
#ifdef __linux__
        api.deviceMemoryUsageHidden = linuxMemoryUsageHidden;
        api.memoryLimitRemaining = processMemoryLimitRemaining;
#endif
    }

    template <typename Function>
    Function symbol(const char* name) const {
#ifdef _WIN32
        return reinterpret_cast<Function>(GetProcAddress(static_cast<HMODULE>(library.get()), name));
#else
        return reinterpret_cast<Function>(dlsym(library.get(), name));
#endif
    }
};

void queryMemory(GpuMemoryInfo& info, zes_device_handle_t device, const detail::SysmanApi& api) {
    if (!api.memoryModules || !api.memoryProperties || !api.memoryState) {
        info.reason = "Level Zero memory telemetry symbols are unavailable";
        return;
    }
    std::vector<zes_mem_handle_t> modules;
    ze_result_t result = enumerate(modules, [&](uint32_t* count, zes_mem_handle_t* handles) {
        return api.memoryModules(device, count, handles);
    });
    if (result != ZE_RESULT_SUCCESS) {
        info.status = failureStatus(result);
        info.reason = failureReason("zesDeviceEnumMemoryModules", result);
        return;
    }
    uint64_t total = 0;
    uint64_t free = 0;
    uint64_t sharedMemoryStateSize = 0;
    bool capacityKnown = true;
    bool freeKnown = true;
    bool allRegionsShowUsage = true;
    bool rootMemory = false;
    bool tileMemory = false;
    bool poolsOverlap = false;
    size_t selectedModules = 0;
    const auto recordFailure = [&](ze_result_t failure, const char* operation) {
        if (info.status != GpuMemoryStatus::ERROR) {
            info.status = failureStatus(failure);
            info.reason = failureReason(operation, failure);
        }
    };
    for (const auto& module : modules) {
        zes_mem_properties_t properties{};
        properties.stype = ZES_STRUCTURE_TYPE_MEM_PROPERTIES;
        result = api.memoryProperties(module, &properties);
        if (result != ZE_RESULT_SUCCESS) {
            capacityKnown = false;
            freeKnown = false;
            recordFailure(result, "zesMemoryGetProperties");
            continue;
        }
        if (properties.type == ZES_MEM_TYPE_SRAM || properties.type == ZES_MEM_TYPE_L1 ||
            properties.type == ZES_MEM_TYPE_L3 || properties.type == ZES_MEM_TYPE_GRF || properties.type == ZES_MEM_TYPE_SLM)
            continue;
        if (properties.location != (info.sharedMemory ? ZES_MEM_LOC_SYSTEM : ZES_MEM_LOC_DEVICE))
            continue;
        rootMemory |= !properties.onSubdevice;
        tileMemory |= properties.onSubdevice != 0;
        ++selectedModules;
        poolsOverlap |= (rootMemory && tileMemory) || (info.sharedMemory && selectedModules > 1);
        zes_mem_state_t state{};
        state.stype = ZES_STRUCTURE_TYPE_MEM_STATE;
        state.free = std::numeric_limits<uint64_t>::max();
    #ifdef _WIN32
        static std::mutex memoryStateMutex;
        {
            std::lock_guard<std::mutex> lock(memoryStateMutex);
            result = api.memoryState(module, &state);
        }
    #else
        result = api.memoryState(module, &state);
    #endif
        if (result != ZE_RESULT_SUCCESS) {
            freeKnown = false;
            recordFailure(result, "zesMemoryGetState");
        } else if (state.free == std::numeric_limits<uint64_t>::max()) {
            freeKnown = false;
            if (info.reason.empty())
                info.reason = "Sysman did not report free memory";
        }
        const bool stateKnown = result == ZE_RESULT_SUCCESS && state.free != std::numeric_limits<uint64_t>::max();
        if ((stateKnown && properties.physicalSize && state.free > properties.physicalSize) ||
            (stateKnown && !info.sharedMemory && state.size && state.free > state.size) ||
            (!poolsOverlap && properties.physicalSize > std::numeric_limits<uint64_t>::max() - total) ||
            (!poolsOverlap && stateKnown && state.free > std::numeric_limits<uint64_t>::max() - free)) {
            info.status = GpuMemoryStatus::ERROR;
            info.reason = "Invalid or overflowing physical memory counters";
            return;
        }
        capacityKnown &= properties.physicalSize != 0;
        if (!poolsOverlap)
            total += properties.physicalSize;
        if (stateKnown) {
            if (!poolsOverlap)
                free += state.free;
            allRegionsShowUsage &= state.size != 0 && state.free < state.size;
            if (info.sharedMemory)
                sharedMemoryStateSize = state.size;
        }
    }
    if (selectedModules == 0) {
        if (info.reason.empty())
            info.reason = "No supported global memory modules reported by Sysman";
        return;
    }
    if (poolsOverlap) {
        if (info.reason.empty())
            info.reason = "Memory pools may overlap; no aggregate is available";
        return;
    }
    if (capacityKnown)
        info.totalPhysicalBytes = total;
    if (freeKnown && !info.sharedMemory) {
        const auto hidden = deviceMemoryUsageHidden(device, api, allRegionsShowUsage);
        if (!hidden || *hidden) {
            info.reason = hidden ? "GPU memory usage is hidden or cannot be verified" : "Cannot determine whether GPU memory usage is visible";
            return;
        }
    }
    if (freeKnown) {
        if (info.sharedMemory)
            info.sharedMemoryStateSizeBytes = sharedMemoryStateSize;
        if (info.sharedMemory && api.memoryLimitRemaining) {
            const auto limit = api.memoryLimitRemaining();
            if (limit.visibleKnown)
                info.visibleMemoryLimitRemainingBytes = limit.remaining;
            if (!limit.known) {
                if (limit.visibleKnown)
                    info.sharedMemoryUpperBoundBytes = limit.remaining ? std::min(free, *limit.remaining) : free;
                info.reason = "Process memory limit is unavailable";
                return;
            }
            info.memoryLimitRemainingBytes = limit.remaining;
            if (info.memoryLimitRemainingBytes)
                free = std::min(free, *info.memoryLimitRemainingBytes);
        }
        info.availablePhysicalBytes = free;
        info.status = GpuMemoryStatus::AVAILABLE;
        info.reason = capacityKnown ? "" : "Physical capacity is unknown";
    }
}

template <typename Result, typename Query>
Result collectGpuInfo(Result output, const detail::SysmanApi& api, Query&& query, bool telemetrySupported) {
    if (output.devices.empty()) {
        output.status = GpuMemoryStatus::AVAILABLE;
        return output;
    }
    const auto fail = [&](GpuMemoryStatus status, const std::string& reason) {
        output.status = status;
        output.reason = reason;
        for (auto& info : output.devices) {
            info.status = status;
            info.reason = reason;
        }
    };
    if (!api.init || !api.driverGet || !api.deviceGet || !api.deviceProperties || !telemetrySupported) {
        fail(GpuMemoryStatus::UNAVAILABLE, "Level Zero loader or standalone Sysman symbols are unavailable");
        return output;
    }
    ze_result_t result = api.init(0);
    if (result != ZE_RESULT_SUCCESS) {
        fail(failureStatus(result), failureReason("zesInit", result));
        return output;
    }
    std::vector<zes_driver_handle_t> drivers;
    result = enumerate(drivers, [&](uint32_t* count, zes_driver_handle_t* handles) { return api.driverGet(count, handles); });
    if (result != ZE_RESULT_SUCCESS) {
        fail(failureStatus(result), failureReason("zesDriverGet", result));
        return output;
    }
    std::vector<std::pair<Uuid, zes_device_handle_t>> identities;
    const auto recordFailure = [&](ze_result_t failure, const char* operation) {
        if (output.status != GpuMemoryStatus::ERROR) {
            output.status = failureStatus(failure);
            output.reason = failureReason(operation, failure);
        }
    };
    for (const auto& driver : drivers) {
        std::vector<zes_device_handle_t> handles;
        result = enumerate(handles, [&](uint32_t* count, zes_device_handle_t* devices) { return api.deviceGet(driver, count, devices); });
        if (result != ZE_RESULT_SUCCESS) {
            recordFailure(result, "zesDeviceGet");
            continue;
        }
        for (const auto& handle : handles) {
            zes_device_ext_properties_t extended{};
            extended.stype = ZES_STRUCTURE_TYPE_DEVICE_EXT_PROPERTIES;
            zes_device_properties_t properties{};
            properties.stype = ZES_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            properties.pNext = &extended;
            properties.core.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            result = api.deviceProperties(handle, &properties);
            if (result != ZE_RESULT_SUCCESS) {
                recordFailure(result, "zesDeviceGetProperties");
                continue;
            }
            Uuid uuid{};
            std::copy_n(extended.uuid.id, uuid.size(), uuid.begin());
            if (extended.type == ZES_DEVICE_TYPE_GPU && !(extended.flags & ZES_DEVICE_PROPERTY_FLAG_SUBDEVICE) && validUuid(uuid))
                identities.emplace_back(uuid, handle);
        }
    }
    if (output.reason.empty())
        output.status = GpuMemoryStatus::AVAILABLE;
    for (auto& info : output.devices) {
        if (!info.uuid || !validUuid(*info.uuid) || info.deviceType == GpuDeviceType::UNKNOWN) {
            info.reason = "OpenVINO GPU identity or device type is unavailable";
            continue;
        }
        const size_t matches = std::count_if(identities.begin(), identities.end(), [&](const auto& identity) { return identity.first == *info.uuid; });
        const size_t aliases = std::count_if(output.devices.begin(), output.devices.end(), [&](const auto& candidate) { return candidate.uuid == info.uuid; });
        if (matches != 1 || aliases != 1) {
            info.reason = "No unique physical Sysman GPU matches the OpenVINO UUID";
            continue;
        }
        const auto identity = std::find_if(identities.begin(), identities.end(), [&](const auto& candidate) { return candidate.first == *info.uuid; });
        query(info, identity->second, api);
    }
    return output;
}

template <typename Info>
std::vector<Info> openvinoGpuIdentities(const ov::Core& core) {
    std::vector<Info> devices;
    for (const auto& device : core.get_available_devices()) {
        if (device != "GPU" && device.rfind("GPU.", 0) != 0)
            continue;
        if (device.rfind("GPU.", 0) == 0 && device.find('.', 4) != std::string::npos)
            continue;
        Info info;
        info.deviceId = device;
        try {
            info.deviceName = core.get_property(device, ov::device::full_name);
        } catch (const std::exception&) {
            info.deviceName = device;
        }
        try {
            const auto uuid = core.get_property(device, ov::device::uuid);
            info.uuid = uuid.uuid;
        } catch (const std::exception&) {
            info.reason = "OpenVINO GPU UUID is unavailable";
        }
        try {
            const auto type = core.get_property(device, ov::device::type);
            if (type == ov::device::Type::INTEGRATED)
                info.deviceType = GpuDeviceType::INTEGRATED;
            else if (type == ov::device::Type::DISCRETE)
                info.deviceType = GpuDeviceType::DISCRETE;
        } catch (const std::exception&) {
            info.reason = "OpenVINO GPU type is unavailable";
        }
        devices.push_back(std::move(info));
    }
    return devices;
}

const detail::SysmanApi& sysmanApi() {
    static const SysmanLoader loader;
    return loader.api;
}
}  // namespace

namespace detail {
#ifdef __linux__
bool isInitialUserNamespace(const std::string& namespaceIdentity) {
    return namespaceIdentity == "user:[4026531837]";
}

bool deviceMemoryUsageHiddenForDriver(const std::string& driver, bool privileged, bool allRegionsShowUsage) {
    if (driver == "xe")
        return !privileged;
    if (driver == "i915")
        return !allRegionsShowUsage;
    return false;
}
#endif
GpuMemoryInfoResult collectGpuMemoryInfo(std::vector<GpuMemoryInfo> devices, const SysmanApi& api) {
    GpuMemoryInfoResult output;
    output.devices = std::move(devices);
    for (auto& info : output.devices) {
        info.totalPhysicalBytes.reset();
        info.availablePhysicalBytes.reset();
        info.sharedMemoryStateSizeBytes.reset();
        info.memoryLimitRemainingBytes.reset();
        info.visibleMemoryLimitRemainingBytes.reset();
        info.sharedMemoryUpperBoundBytes.reset();
        info.status = GpuMemoryStatus::UNAVAILABLE;
        info.reason.clear();
        info.sharedMemory = info.deviceType == GpuDeviceType::INTEGRATED;
    }
    return collectGpuInfo(std::move(output), api, queryMemory, api.memoryModules && api.memoryProperties && api.memoryState);
}

#ifdef __linux__
MemoryLimit cgroupMemoryRemaining(const std::string& cgroupRoot, const std::string& selfCgroup, bool legacyAtRoot, bool systemRoot) {
    // cgroup v1 reports "unlimited" as a value close to 2^63.
    constexpr uint64_t UNLIMITED = uint64_t{1} << 62;
    std::optional<uint64_t> remaining;
    bool unavailable = false;
    bool found = false;
    const auto childMemoryControlDisabled = [](const std::filesystem::path& parent) {
        std::ifstream input(parent / "cgroup.subtree_control");
        if (!input)
            return false;
        std::string controller;
        while (input >> controller) {
            if (controller == "memory")
                return false;
        }
        return true;
    };
    const auto consider = [&](const std::filesystem::path& base, const std::string& cgroupPath, const char* limitName, const char* usageName) {
        std::vector<std::filesystem::path> levels{base};
        for (const auto& part : std::filesystem::path(cgroupPath).relative_path()) {
            if (part == ".." || part == ".") {
                unavailable = true;
                return;
            }
            if (!part.empty())
                levels.push_back(levels.back() / part);
        }
        for (const auto& level : levels) {
            std::ifstream limitInput(level / limitName);
            std::string limitValue;
            if (!(limitInput >> limitValue)) {
                std::error_code error;
                const bool limitExists = std::filesystem::exists(level / limitName, error);
                if (std::string(limitName) == "memory.max" && !error && !limitExists) {
                    if (systemRoot && level == base && std::filesystem::exists(level / "cgroup.controllers"))
                        continue;
                    // Ancestor limits still apply when the parent does not delegate the memory controller.
                    if (level != base && childMemoryControlDisabled(level.parent_path()))
                        continue;
                }
                unavailable = true;
                continue;
            }
            if (limitValue == "max")
                continue;
            const auto limit = readCgroupCounter(level / limitName);
            if (!limit) {
                unavailable = true;
                continue;
            }
            if (*limit >= UNLIMITED)
                continue;
            const auto usage = readCgroupCounter(level / usageName);
            if (!usage) {
                unavailable = true;
                continue;
            }
            const uint64_t left = *limit > *usage ? *limit - *usage : 0;
            remaining = remaining ? std::min(*remaining, left) : left;
        }
    };
    std::istringstream lines(selfCgroup);
    std::string line;
    while (std::getline(lines, line)) {
        const auto first = line.find(':');
        const auto second = first == std::string::npos ? std::string::npos : line.find(':', first + 1);
        if (second == std::string::npos)
            continue;
        const std::string controllers = line.substr(first + 1, second - first - 1);
        const std::string path = line.substr(second + 1);
        if (line.compare(0, first, "0") == 0 && controllers.empty()) {
            found = true;
            consider(cgroupRoot, path, "memory.max", "memory.current");
        } else if (("," + controllers + ",").find(",memory,") != std::string::npos) {
            found = true;
            consider(legacyAtRoot ? std::filesystem::path(cgroupRoot) : std::filesystem::path(cgroupRoot) / "memory", path, "memory.limit_in_bytes", "memory.usage_in_bytes");
        }
    }
    return {found && !unavailable, unavailable ? std::nullopt : remaining, found && !unavailable};
}

MemoryLimit cgroupMemoryFromMounts(const std::string& selfCgroup, const std::string& mountInfo, bool systemRoot) {
    std::string selectedCgroup;
    bool unified = false;
    std::istringstream cgroups(selfCgroup);
    std::string cgroup;
    while (std::getline(cgroups, cgroup)) {
        const auto first = cgroup.find(':');
        const auto second = first == std::string::npos ? std::string::npos : cgroup.find(':', first + 1);
        if (second == std::string::npos)
            continue;
        const std::string controllers = cgroup.substr(first + 1, second - first - 1);
        if (("," + controllers + ",").find(",memory,") != std::string::npos) {
            selectedCgroup = cgroup;
            unified = false;
            break;
        }
        if (cgroup.compare(0, first, "0") == 0 && controllers.empty()) {
            selectedCgroup = cgroup;
            unified = true;
        }
    }
    if (selectedCgroup.empty())
        return {};
    const auto decodeMountPath = [](const std::string& encoded) {
        std::string decoded;
        for (size_t index = 0; index < encoded.size(); ++index) {
            if (encoded[index] == '\\' && index + 3 < encoded.size() &&
                encoded[index + 1] >= '0' && encoded[index + 1] <= '7' &&
                encoded[index + 2] >= '0' && encoded[index + 2] <= '7' &&
                encoded[index + 3] >= '0' && encoded[index + 3] <= '7') {
                decoded += static_cast<char>((encoded[index + 1] - '0') * 64 + (encoded[index + 2] - '0') * 8 + encoded[index + 3] - '0');
                index += 3;
            } else {
                decoded += encoded[index];
            }
        }
        return decoded;
    };
    std::istringstream lines(mountInfo);
    std::string line;
    MemoryLimit visibleLimit;
    while (std::getline(lines, line)) {
        std::istringstream fields(line);
        std::string id, parent, device, root, mountpoint, field;
        if (!(fields >> id >> parent >> device >> root >> mountpoint))
            continue;
        while (fields >> field && field != "-") {
        }
        std::string type, source, options;
        if (field != "-" || !(fields >> type >> source >> options))
            continue;
        if ((unified && type != "cgroup2") ||
            (!unified && (type != "cgroup" || ("," + options + ",").find(",memory,") == std::string::npos)))
            continue;
        const auto separator = selectedCgroup.find(':', selectedCgroup.find(':') + 1);
        const std::filesystem::path mountRoot(decodeMountPath(root));
        const std::filesystem::path cgroupPath(selectedCgroup.substr(separator + 1));
        if (!mountRoot.is_absolute() || !cgroupPath.is_absolute())
            continue;
        const auto relative = cgroupPath.lexically_relative(mountRoot);
        if (relative.empty() || std::any_of(relative.begin(), relative.end(), [](const auto& part) { return part == ".."; }))
            continue;
        const auto path = relative == "." ? std::filesystem::path("/") : std::filesystem::path("/") / relative;
        const std::string mappedCgroup = selectedCgroup.substr(0, separator + 1) + path.string();
        auto result = cgroupMemoryRemaining(decodeMountPath(mountpoint), mappedCgroup, !unified, systemRoot && mountRoot == "/");
        if (mountRoot != "/")
            result.known = false;
        if (result.known)
            return result;
        if (result.visibleKnown && (!visibleLimit.visibleKnown ||
                                       (result.remaining && (!visibleLimit.remaining || *result.remaining < *visibleLimit.remaining))))
            visibleLimit = result;
    }
    return visibleLimit;
}
#endif
}  // namespace detail

GpuMemoryInfoResult getGpuMemoryInfo(const ov::Core& core) {
    try {
        auto devices = openvinoGpuIdentities<GpuMemoryInfo>(core);
        if (devices.empty())
            return {GpuMemoryStatus::AVAILABLE, "", {}};
        try {
            return detail::collectGpuMemoryInfo(devices, sysmanApi());
        } catch (const std::exception& error) {
            for (auto& device : devices) {
                device.status = GpuMemoryStatus::ERROR;
                device.reason = error.what();
            }
            return {GpuMemoryStatus::ERROR, error.what(), std::move(devices)};
        }
    } catch (const std::exception& error) {
        return {GpuMemoryStatus::ERROR, error.what(), {}};
    }
}
}  // namespace ovms
