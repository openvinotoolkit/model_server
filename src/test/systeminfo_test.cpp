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

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <openvino/core/model.hpp>
#include <openvino/op/parameter.hpp>
#include <openvino/op/result.hpp>
#include <openvino/runtime/core.hpp>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#ifdef __linux__
#include <unistd.h>
#endif

#include "src/status.hpp"
#include "src/gpu_memory_info_internal.hpp"
#include "../systeminfo.hpp"
#include "gpuenvironment.hpp"

using namespace testing;
using ovms::getCoreCount;
using ovms::StatusCode;

TEST(SystemInfo, getCoreCount) {
    uint16_t cpuCount = getCoreCount();
    EXPECT_GE(cpuCount, 1);
    EXPECT_LE(cpuCount, std::thread::hardware_concurrency());
}

namespace {
using ovms::GpuDeviceType;
using ovms::GpuMemoryInfo;
using ovms::GpuMemoryStatus;

std::atomic<unsigned int> sysmanInitCalls{0};

ze_result_t ZE_APICALL countingFailingSysmanInit(zes_init_flags_t) {
    ++sysmanInitCalls;
    return ZE_RESULT_ERROR_UNINITIALIZED;
}

TEST(SystemInfo, SysmanInitializationIsCachedAcrossThreads) {
    ovms::detail::CachedSysmanInit cache;
    sysmanInitCalls = 0;
    std::array<ze_result_t, 16> results{};
    std::vector<std::thread> threads;
    for (size_t index = 0; index < results.size(); ++index) {
        threads.emplace_back([&cache, &results, index] {
            results[index] = cache.run(countingFailingSysmanInit, 0);
        });
    }
    for (auto& thread : threads)
        thread.join();
    EXPECT_EQ(sysmanInitCalls.load(), 1);
    for (const auto result : results)
        EXPECT_EQ(result, ZE_RESULT_ERROR_UNINITIALIZED);
}

bool allGpuMemoryReadingsUnavailable(const std::vector<GpuMemoryInfo>& devices) {
    return !devices.empty() && std::all_of(devices.begin(), devices.end(), [](const auto& info) {
        return info.status == GpuMemoryStatus::UNAVAILABLE && !info.availablePhysicalBytes;
    });
}

TEST(SystemInfo, GpuMemoryUnavailableRequiresAllDevicesToBeConsistent) {
    std::vector<GpuMemoryInfo> devices(2);
    EXPECT_TRUE(allGpuMemoryReadingsUnavailable(devices));
    devices[0].status = GpuMemoryStatus::ERROR;
    EXPECT_FALSE(allGpuMemoryReadingsUnavailable(devices));
    devices[0].status = GpuMemoryStatus::AVAILABLE;
    EXPECT_FALSE(allGpuMemoryReadingsUnavailable(devices));
    devices[0].status = GpuMemoryStatus::UNAVAILABLE;
    devices[0].availablePhysicalBytes = 0;
    EXPECT_FALSE(allGpuMemoryReadingsUnavailable(devices));
    EXPECT_FALSE(allGpuMemoryReadingsUnavailable({}));
}

constexpr uint64_t DEFAULT_SYSMAN_PHYSICAL_CAPACITY = 1024;
constexpr uint64_t DEFAULT_SYSMAN_FREE_MEMORY = 512;
constexpr uint64_t DEFAULT_SYSMAN_STATE_SIZE = 768;

struct MemoryModule {
    uint64_t size = DEFAULT_SYSMAN_PHYSICAL_CAPACITY;
    uint64_t free = DEFAULT_SYSMAN_FREE_MEMORY;
    uint64_t stateSize = DEFAULT_SYSMAN_STATE_SIZE;
    bool tile = false;
    zes_mem_loc_t location = ZES_MEM_LOC_DEVICE;
    zes_mem_type_t type = ZES_MEM_TYPE_DDR;
    ze_result_t propertiesResult = ZE_RESULT_SUCCESS;
    ze_result_t stateResult = ZE_RESULT_SUCCESS;
    bool writeFree = true;
};

struct PhysicalGpu {
    uint8_t uuid = 1;
    std::vector<MemoryModule> modules{MemoryModule{}};
    ze_result_t enumerationResult = ZE_RESULT_SUCCESS;
    ze_result_t propertiesResult = ZE_RESULT_SUCCESS;
};

class GpuMemoryInfoTest : public ::testing::Test {
protected:
    static thread_local GpuMemoryInfoTest* active;
    std::vector<PhysicalGpu> physical{PhysicalGpu{}};
    ze_result_t initializationResult = ZE_RESULT_SUCCESS;
    ze_result_t driverResult = ZE_RESULT_SUCCESS;
    ze_result_t deviceResult = ZE_RESULT_SUCCESS;
    std::optional<uint64_t> memoryLimit;
    bool shrinkDeviceCount = false;
    bool retryDeviceCount = false;
    ovms::detail::SysmanApi api{init, drivers, devices, properties, modules, memoryProperties, memoryState};

    void SetUp() override { active = this; }
    void TearDown() override { active = nullptr; }

    static GpuMemoryInfo identity(uint8_t uuid = 1, GpuDeviceType type = GpuDeviceType::DISCRETE) {
        GpuMemoryInfo info;
        info.deviceId = "GPU." + std::to_string(uuid - 1);
        info.deviceType = type;
        info.uuid = std::array<uint8_t, 16>{};
        (*info.uuid)[0] = uuid;
        return info;
    }

    ovms::GpuMemoryInfoResult collectGpuMemoryFromFakeSysman(std::vector<GpuMemoryInfo> identities = {identity()}) {
        return ovms::detail::collectGpuMemoryInfo(std::move(identities), api);
    }

    static ze_result_t ZE_APICALL init(zes_init_flags_t flags) {
        EXPECT_EQ(flags, 0);
        return active->initializationResult;
    }
    static ze_result_t ZE_APICALL drivers(uint32_t* count, zes_driver_handle_t* handles) {
        if (!handles)
            *count = 1;
        else
            handles[0] = reinterpret_cast<zes_driver_handle_t>(active);
        return active->driverResult;
    }
    static ze_result_t ZE_APICALL devices(zes_driver_handle_t, uint32_t* count, zes_device_handle_t* handles) {
        const uint32_t available = static_cast<uint32_t>(active->physical.size());
        if (!handles) {
            *count = available;
        } else {
            if (active->retryDeviceCount) {
                active->retryDeviceCount = false;
                return ZE_RESULT_ERROR_INVALID_SIZE;
            }
            *count = std::min(*count, available);
            if (active->shrinkDeviceCount)
                *count = 0;
            for (uint32_t index = 0; index < *count; ++index)
                handles[index] = reinterpret_cast<zes_device_handle_t>(&active->physical[index]);
        }
        return active->deviceResult;
    }
    static ze_result_t ZE_APICALL properties(zes_device_handle_t device, zes_device_properties_t* output) {
        EXPECT_EQ(output->stype, ZES_STRUCTURE_TYPE_DEVICE_PROPERTIES);
        auto* extended = static_cast<zes_device_ext_properties_t*>(output->pNext);
        EXPECT_EQ(extended->stype, ZES_STRUCTURE_TYPE_DEVICE_EXT_PROPERTIES);
        const auto* gpu = reinterpret_cast<PhysicalGpu*>(device);
        extended->uuid.id[0] = gpu->uuid;
        extended->type = ZES_DEVICE_TYPE_GPU;
        return gpu->propertiesResult;
    }
    static ze_result_t ZE_APICALL modules(zes_device_handle_t device, uint32_t* count, zes_mem_handle_t* handles) {
        auto* gpu = reinterpret_cast<PhysicalGpu*>(device);
        if (!handles) {
            *count = static_cast<uint32_t>(gpu->modules.size());
        } else {
            *count = std::min(*count, static_cast<uint32_t>(gpu->modules.size()));
            for (uint32_t index = 0; index < *count; ++index)
                handles[index] = reinterpret_cast<zes_mem_handle_t>(&gpu->modules[index]);
        }
        return gpu->enumerationResult;
    }
    static ze_result_t ZE_APICALL memoryProperties(zes_mem_handle_t module, zes_mem_properties_t* output) {
        EXPECT_EQ(output->stype, ZES_STRUCTURE_TYPE_MEM_PROPERTIES);
        EXPECT_EQ(output->pNext, nullptr);
        const auto* memory = reinterpret_cast<MemoryModule*>(module);
        output->physicalSize = memory->size;
        output->onSubdevice = memory->tile;
        output->location = memory->location;
        output->type = memory->type;
        return memory->propertiesResult;
    }
    static ze_result_t ZE_APICALL memoryState(zes_mem_handle_t module, zes_mem_state_t* output) {
        EXPECT_EQ(output->stype, ZES_STRUCTURE_TYPE_MEM_STATE);
        EXPECT_EQ(output->pNext, nullptr);
        const auto* memory = reinterpret_cast<MemoryModule*>(module);
        if (memory->writeFree)
            output->free = memory->free;
        output->size = memory->stateSize;
        return memory->stateResult;
    }
    static ovms::detail::MemoryLimit memoryLimitRemaining() { return {true, active->memoryLimit}; }
};
thread_local GpuMemoryInfoTest* GpuMemoryInfoTest::active = nullptr;

TEST_F(GpuMemoryInfoTest, PhysicalCapacityAndLiveFreeBytes) {
    auto result = collectGpuMemoryFromFakeSysman();
    ASSERT_EQ(result.status, GpuMemoryStatus::AVAILABLE);
    ASSERT_EQ(result.devices.size(), 1);
    EXPECT_EQ(result.devices[0].totalPhysicalBytes, DEFAULT_SYSMAN_PHYSICAL_CAPACITY);
    EXPECT_EQ(result.devices[0].availablePhysicalBytes, DEFAULT_SYSMAN_FREE_MEMORY);
    EXPECT_FALSE(result.devices[0].sharedMemoryStateSizeBytes);
    physical[0].modules[0].free = 0;
    result = collectGpuMemoryFromFakeSysman();
    EXPECT_EQ(result.devices[0].status, GpuMemoryStatus::AVAILABLE);
    EXPECT_EQ(result.devices[0].availablePhysicalBytes, 0);
}

TEST_F(GpuMemoryInfoTest, MissingFreeCounterPreservesCapacity) {
    physical[0].modules[0].writeFree = false;
    const auto result = collectGpuMemoryFromFakeSysman();
    ASSERT_EQ(result.devices.size(), 1);
    EXPECT_EQ(result.devices[0].status, GpuMemoryStatus::UNAVAILABLE);
    EXPECT_EQ(result.devices[0].totalPhysicalBytes, DEFAULT_SYSMAN_PHYSICAL_CAPACITY);
    EXPECT_FALSE(result.devices[0].availablePhysicalBytes);
    EXPECT_EQ(result.devices[0].reason, "Sysman did not report free memory");
}

TEST_F(GpuMemoryInfoTest, MapsReorderedMixedCardsByUuid) {
    physical = {PhysicalGpu{2}, PhysicalGpu{1}};
    physical[0].modules[0].location = ZES_MEM_LOC_SYSTEM;
    physical[0].modules[0].free = 128;
    const auto result = collectGpuMemoryFromFakeSysman({identity(), identity(2, GpuDeviceType::INTEGRATED)});
    ASSERT_EQ(result.devices.size(), 2);
    EXPECT_EQ(result.devices[0].deviceId, "GPU.0");
    EXPECT_EQ(result.devices[0].availablePhysicalBytes, DEFAULT_SYSMAN_FREE_MEMORY);
    EXPECT_FALSE(result.devices[0].sharedMemory);
    EXPECT_EQ(result.devices[1].deviceId, "GPU.1");
    EXPECT_EQ(result.devices[1].availablePhysicalBytes, 128);
    EXPECT_EQ(result.devices[1].sharedMemoryStateSizeBytes, DEFAULT_SYSMAN_STATE_SIZE);
    EXPECT_TRUE(result.devices[1].sharedMemory);
}

TEST_F(GpuMemoryInfoTest, SharedMemoryStateSizeIsReportedOnlyOnSuccess) {
    physical[0].modules[0].location = ZES_MEM_LOC_SYSTEM;
    physical[0].modules[0].stateSize = 0;
    auto result = collectGpuMemoryFromFakeSysman({identity(1, GpuDeviceType::INTEGRATED)});
    EXPECT_EQ(result.devices[0].sharedMemoryStateSizeBytes, 0);
    physical[0].modules[0].stateResult = ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
    result = collectGpuMemoryFromFakeSysman({identity(1, GpuDeviceType::INTEGRATED)});
    EXPECT_FALSE(result.devices[0].sharedMemoryStateSizeBytes);
}

TEST_F(GpuMemoryInfoTest, FullyFreeDeviceMemoryIsReported) {
    physical[0].modules[0].free = physical[0].modules[0].stateSize;
    const auto result = collectGpuMemoryFromFakeSysman();
    EXPECT_EQ(result.devices[0].status, GpuMemoryStatus::AVAILABLE);
    EXPECT_EQ(result.devices[0].totalPhysicalBytes, DEFAULT_SYSMAN_PHYSICAL_CAPACITY);
    EXPECT_EQ(result.devices[0].availablePhysicalBytes, DEFAULT_SYSMAN_STATE_SIZE);
}

TEST_F(GpuMemoryInfoTest, SharedMemoryIsCappedAtProcessMemoryLimit) {
    physical = {PhysicalGpu{1}, PhysicalGpu{2}};
    physical[1].modules[0].location = ZES_MEM_LOC_SYSTEM;
    physical[1].modules[0].stateSize = 256;
    api.memoryLimitRemaining = memoryLimitRemaining;
    const auto identities = std::vector<GpuMemoryInfo>{identity(), identity(2, GpuDeviceType::INTEGRATED)};
    memoryLimit = 100;
    auto result = collectGpuMemoryFromFakeSysman(identities);
    EXPECT_EQ(result.devices[0].availablePhysicalBytes, DEFAULT_SYSMAN_FREE_MEMORY);
    EXPECT_FALSE(result.devices[0].memoryLimitRemainingBytes);
    EXPECT_EQ(result.devices[1].availablePhysicalBytes, 100);
    EXPECT_EQ(result.devices[1].memoryLimitRemainingBytes, 100);
    EXPECT_EQ(result.devices[1].sharedMemoryStateSizeBytes, 256);
    memoryLimit = 4096;
    EXPECT_EQ(collectGpuMemoryFromFakeSysman(identities).devices[1].availablePhysicalBytes, DEFAULT_SYSMAN_FREE_MEMORY);
    memoryLimit.reset();
    result = collectGpuMemoryFromFakeSysman(identities);
    EXPECT_EQ(result.devices[1].availablePhysicalBytes, DEFAULT_SYSMAN_FREE_MEMORY);
    EXPECT_FALSE(result.devices[1].memoryLimitRemainingBytes);
    api.memoryLimitRemaining = []() -> ovms::detail::MemoryLimit { return {}; };
    EXPECT_FALSE(collectGpuMemoryFromFakeSysman(identities).devices[1].availablePhysicalBytes);
    api.memoryLimitRemaining = []() -> ovms::detail::MemoryLimit { return {false, 100, true}; };
    result = collectGpuMemoryFromFakeSysman(identities);
    EXPECT_FALSE(result.devices[1].availablePhysicalBytes);
    EXPECT_FALSE(result.devices[1].memoryLimitRemainingBytes);
    EXPECT_EQ(result.devices[1].visibleMemoryLimitRemainingBytes, 100);
    EXPECT_EQ(result.devices[1].sharedMemoryUpperBoundBytes, 100);
    EXPECT_EQ(result.devices[1].sharedMemoryStateSizeBytes, 256);
}

#ifdef __linux__
class CgroupMemoryLimitTest : public ::testing::Test {
protected:
    std::filesystem::path root;

    void SetUp() override {
        const auto* test = ::testing::UnitTest::GetInstance()->current_test_info();
        root = std::filesystem::temp_directory_path() / (std::string("ovms_cgroup_") + test->name() + "_" + std::to_string(getpid()));
        std::filesystem::remove_all(root);
    }
    void TearDown() override { std::filesystem::remove_all(root); }

    void writeCgroupFile(const std::filesystem::path& relative, const std::string& value) {
        std::filesystem::create_directories((root / relative).parent_path());
        std::ofstream(root / relative) << value << "\n";
    }
};

TEST_F(CgroupMemoryLimitTest, UnifiedHierarchyUsesTightestAncestorLimit) {
    writeCgroupFile("memory.max", "max");
    writeCgroupFile("pod/memory.max", "1000");
    writeCgroupFile("pod/memory.current", "300");
    writeCgroupFile("pod/ovms/memory.max", "4000");
    writeCgroupFile("pod/ovms/memory.current", "200");
    EXPECT_EQ(ovms::detail::cgroupMemoryRemaining(root.string(), "0::/pod/ovms\n").remaining, 700);
    writeCgroupFile("pod/memory.current", "1200");
    EXPECT_EQ(ovms::detail::cgroupMemoryRemaining(root.string(), "0::/pod/ovms\n").remaining, 0);
}

TEST_F(CgroupMemoryLimitTest, UnlimitedOrMissingLimitIsAbsent) {
    EXPECT_FALSE(ovms::detail::cgroupMemoryRemaining(root.string(), "0::/\n").known);
    writeCgroupFile("memory.max", "max");
    EXPECT_TRUE(ovms::detail::cgroupMemoryRemaining(root.string(), "0::/\n").known);
    EXPECT_FALSE(ovms::detail::cgroupMemoryRemaining(root.string(), "0::/\n").remaining);
    writeCgroupFile("memory/memory.limit_in_bytes", "9223372036854771712");
    EXPECT_TRUE(ovms::detail::cgroupMemoryRemaining(root.string(), "4:memory:/\n").known);
    EXPECT_FALSE(ovms::detail::cgroupMemoryRemaining(root.string(), "4:memory:/\n").remaining);
}

TEST_F(CgroupMemoryLimitTest, MissingUsageIsNotReportedAsZero) {
    writeCgroupFile("memory.max", "1000");
    EXPECT_FALSE(ovms::detail::cgroupMemoryRemaining(root.string(), "0::/\n").known);
}

TEST_F(CgroupMemoryLimitTest, MissingOrInvalidAncestorDoesNotPublishAllowance) {
    writeCgroupFile("pod/memory.max", "1000");
    writeCgroupFile("pod/memory.current", "100");
    auto result = ovms::detail::cgroupMemoryRemaining(root.string(), "0::/pod\n");
    EXPECT_FALSE(result.known);
    EXPECT_FALSE(result.remaining);
    writeCgroupFile("memory.max", "1000invalid");
    result = ovms::detail::cgroupMemoryRemaining(root.string(), "0::/pod\n");
    EXPECT_FALSE(result.known);
    EXPECT_FALSE(result.remaining);
}

TEST_F(CgroupMemoryLimitTest, ChildWithoutDelegatedMemoryControllerUsesParentLimit) {
    writeCgroupFile("memory.max", "max");
    writeCgroupFile("pod/memory.max", "1000");
    writeCgroupFile("pod/memory.current", "300");
    writeCgroupFile("pod/cgroup.subtree_control", "cpu io");
    writeCgroupFile("pod/ovms/cgroup.procs", "1");
    auto result = ovms::detail::cgroupMemoryRemaining(root.string(), "0::/pod/ovms\n");
    EXPECT_TRUE(result.known);
    EXPECT_EQ(result.remaining, 700);
    writeCgroupFile("pod/cgroup.subtree_control", "cpu memory");
    result = ovms::detail::cgroupMemoryRemaining(root.string(), "0::/pod/ovms\n");
    EXPECT_FALSE(result.known);
    EXPECT_FALSE(result.remaining);
}

TEST_F(CgroupMemoryLimitTest, RejectsPathsOutsideTheCgroupRoot) {
    writeCgroupFile("memory.max", "max");
    const auto result = ovms::detail::cgroupMemoryRemaining(root.string(), "0::/../other\n");
    EXPECT_FALSE(result.known);
    EXPECT_FALSE(result.remaining);
}

TEST_F(CgroupMemoryLimitTest, ResolvesMountedHierarchyAndRejectsHiddenMountRoots) {
    writeCgroupFile("cgroup.controllers", "memory");
    writeCgroupFile("pod/memory.max", "1000");
    writeCgroupFile("pod/memory.current", "200");
    const std::string prefix = "1 0 0:1 / " + root.string() + " rw - cgroup2 cgroup rw\n";
    const auto result = ovms::detail::cgroupMemoryFromMounts("0::/pod\n", prefix);
    EXPECT_TRUE(result.known);
    EXPECT_EQ(result.remaining, 800);
    const std::string hidden = "1 0 0:1 /hidden " + root.string() + " rw - cgroup2 cgroup rw\n";
    EXPECT_FALSE(ovms::detail::cgroupMemoryFromMounts("0::/pod\n", hidden).known);
}

TEST_F(CgroupMemoryLimitTest, NamespaceRootRequiresReadableLimit) {
    writeCgroupFile("cgroup.controllers", "memory");
    const std::string mounts = "1 0 0:1 / " + root.string() + " rw - cgroup2 cgroup rw\n";
    EXPECT_FALSE(ovms::detail::cgroupMemoryFromMounts("0::/\n", mounts, false).known);
    writeCgroupFile("memory.max", "1000");
    writeCgroupFile("memory.current", "200");
    const auto result = ovms::detail::cgroupMemoryFromMounts("0::/\n", mounts, false);
    EXPECT_TRUE(result.visibleKnown);
    EXPECT_EQ(result.remaining, 800);
}

TEST_F(CgroupMemoryLimitTest, MountedSubtreeProvidesOnlyVisibleUpperBound) {
    writeCgroupFile("memory.max", "1000");
    writeCgroupFile("memory.current", "200");
    writeCgroupFile("pod/memory.max", "600");
    writeCgroupFile("pod/memory.current", "100");
    const std::string mounts = "1 0 0:1 /container " + root.string() + " rw - cgroup2 cgroup rw\n";
    const auto result = ovms::detail::cgroupMemoryFromMounts("0::/container/pod\n", mounts);
    EXPECT_FALSE(result.known);
    EXPECT_TRUE(result.visibleKnown);
    EXPECT_EQ(result.remaining, 500);
}

TEST_F(CgroupMemoryLimitTest, TightestLimitWinsAcrossVisibleSubtreeMounts) {
    writeCgroupFile("leaf/memory.max", "max");
    writeCgroupFile("parent/memory.max", "1000");
    writeCgroupFile("parent/memory.current", "200");
    writeCgroupFile("parent/pod/memory.max", "max");
    const std::string mounts = "1 0 0:1 /container/pod " + (root / "leaf").string() + " rw - cgroup2 cgroup rw\n" +
                               "2 0 0:1 /container " + (root / "parent").string() + " rw - cgroup2 cgroup rw\n";
    const auto result = ovms::detail::cgroupMemoryFromMounts("0::/container/pod\n", mounts);
    EXPECT_FALSE(result.known);
    EXPECT_TRUE(result.visibleKnown);
    EXPECT_EQ(result.remaining, 800);
}

TEST_F(CgroupMemoryLimitTest, FullHierarchyPreferredOverEarlierSubtreeMount) {
    writeCgroupFile("subtree/memory.max", "1000");
    writeCgroupFile("subtree/memory.current", "200");
    writeCgroupFile("full/cgroup.controllers", "memory");
    writeCgroupFile("full/container/memory.max", "600");
    writeCgroupFile("full/container/memory.current", "200");
    const std::string mounts = "1 0 0:1 /container " + (root / "subtree").string() + " rw - cgroup2 cgroup rw\n" +
                               "2 0 0:1 / " + (root / "full").string() + " rw - cgroup2 cgroup rw\n";
    const auto result = ovms::detail::cgroupMemoryFromMounts("0::/container\n", mounts);
    EXPECT_TRUE(result.known);
    EXPECT_EQ(result.remaining, 400);
}

TEST_F(CgroupMemoryLimitTest, CgroupPathMayContainColon) {
    writeCgroupFile("memory.max", "max");
    writeCgroupFile("pod:service/memory.max", "1000");
    writeCgroupFile("pod:service/memory.current", "200");
    const std::string mounts = "1 0 0:1 / " + root.string() + " rw - cgroup2 cgroup rw\n";
    const auto result = ovms::detail::cgroupMemoryFromMounts("0::/pod:service\n", mounts);
    EXPECT_TRUE(result.known);
    EXPECT_EQ(result.remaining, 800);
}

TEST_F(CgroupMemoryLimitTest, ResolvesLegacyMemoryControllerInHybridHierarchy) {
    writeCgroupFile("memory.limit_in_bytes", "2000");
    writeCgroupFile("memory.usage_in_bytes", "500");
    writeCgroupFile("pod/memory.limit_in_bytes", "1000");
    writeCgroupFile("pod/memory.usage_in_bytes", "200");
    const std::string mounts = "1 0 0:1 / " + root.string() + " rw - cgroup cgroup rw,cpu,memory\n";
    const auto result = ovms::detail::cgroupMemoryFromMounts("0::/pod\n4:cpu,memory:/pod\n", mounts);
    EXPECT_TRUE(result.known);
    EXPECT_EQ(result.remaining, 800);
}

TEST_F(CgroupMemoryLimitTest, DecodesEscapedMountPoint) {
    writeCgroupFile("with space/cgroup.controllers", "memory");
    writeCgroupFile("with space/memory.max", "1000");
    writeCgroupFile("with space/memory.current", "200");
    const std::string mounts = "1 0 0:1 / " + root.string() + "/with\\040space rw - cgroup2 cgroup rw\n";
    const auto result = ovms::detail::cgroupMemoryFromMounts("0::/\n", mounts);
    EXPECT_TRUE(result.known);
    EXPECT_EQ(result.remaining, 800);
}

TEST_F(CgroupMemoryLimitTest, LegacyHierarchyReadsMemoryController) {
    writeCgroupFile("memory/memory.limit_in_bytes", "9223372036854771712");
    writeCgroupFile("memory/docker/memory.limit_in_bytes", "9223372036854771712");
    writeCgroupFile("memory/docker/abc/memory.limit_in_bytes", "2048");
    writeCgroupFile("memory/docker/abc/memory.usage_in_bytes", "512");
    EXPECT_EQ(ovms::detail::cgroupMemoryRemaining(root.string(), "7:cpu,cpuacct:/docker/abc\n4:memory:/docker/abc\n").remaining, 1536);
}
#endif

TEST_F(GpuMemoryInfoTest, MissingSymbolsAndInitializationFailuresAreExplicit) {
    api.memoryState = nullptr;
    EXPECT_EQ(collectGpuMemoryFromFakeSysman().status, GpuMemoryStatus::UNAVAILABLE);
    api.memoryState = memoryState;
    initializationResult = ZE_RESULT_ERROR_INSUFFICIENT_PERMISSIONS;
    const auto result = collectGpuMemoryFromFakeSysman();
    EXPECT_EQ(result.status, GpuMemoryStatus::UNAVAILABLE);
    EXPECT_FALSE(result.devices[0].availablePhysicalBytes);
    initializationResult = ZE_RESULT_SUCCESS;
    EXPECT_EQ(collectGpuMemoryFromFakeSysman().devices[0].availablePhysicalBytes, DEFAULT_SYSMAN_FREE_MEMORY);
}

TEST_F(GpuMemoryInfoTest, EnumerationFailureIsNotNoDevices) {
    driverResult = ZE_RESULT_ERROR_DEVICE_LOST;
    EXPECT_EQ(collectGpuMemoryFromFakeSysman().status, GpuMemoryStatus::ERROR);
    driverResult = ZE_RESULT_SUCCESS;
    deviceResult = ZE_RESULT_ERROR_DEVICE_LOST;
    EXPECT_EQ(collectGpuMemoryFromFakeSysman().status, GpuMemoryStatus::ERROR);
    EXPECT_EQ(collectGpuMemoryFromFakeSysman({}).status, GpuMemoryStatus::AVAILABLE);
}

TEST_F(GpuMemoryInfoTest, EnumerationPreservesSeriousError) {
    physical.push_back(PhysicalGpu{2});
    physical[0].propertiesResult = ZE_RESULT_ERROR_DEVICE_LOST;
    physical[1].propertiesResult = ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
    const auto result = collectGpuMemoryFromFakeSysman();
    EXPECT_EQ(result.status, GpuMemoryStatus::ERROR);
    EXPECT_NE(result.reason.find(std::to_string(static_cast<uint32_t>(ZE_RESULT_ERROR_DEVICE_LOST))), std::string::npos);
    std::swap(physical[0].propertiesResult, physical[1].propertiesResult);
    const auto reversed = collectGpuMemoryFromFakeSysman();
    EXPECT_EQ(reversed.status, GpuMemoryStatus::ERROR);
    EXPECT_NE(reversed.reason.find(std::to_string(static_cast<uint32_t>(ZE_RESULT_ERROR_DEVICE_LOST))), std::string::npos);
}

TEST_F(GpuMemoryInfoTest, UnknownZeroUnmatchedAndDuplicateUuidsAreUnavailable) {
    auto unknown = identity();
    unknown.uuid.reset();
    EXPECT_FALSE(collectGpuMemoryFromFakeSysman({unknown}).devices[0].availablePhysicalBytes);
    unknown.uuid.emplace(std::array<uint8_t, 16>{});
    EXPECT_FALSE(collectGpuMemoryFromFakeSysman({unknown}).devices[0].availablePhysicalBytes);
    EXPECT_FALSE(collectGpuMemoryFromFakeSysman({identity(3)}).devices[0].availablePhysicalBytes);
    EXPECT_FALSE(collectGpuMemoryFromFakeSysman({identity(), identity()}).devices[0].availablePhysicalBytes);
    physical.push_back(PhysicalGpu{});
    EXPECT_FALSE(collectGpuMemoryFromFakeSysman().devices[0].availablePhysicalBytes);
}

TEST_F(GpuMemoryInfoTest, ReturnedDeviceCountIsRespected) {
    shrinkDeviceCount = true;
    EXPECT_FALSE(collectGpuMemoryFromFakeSysman().devices[0].availablePhysicalBytes);
    shrinkDeviceCount = false;
    retryDeviceCount = true;
    EXPECT_EQ(collectGpuMemoryFromFakeSysman().devices[0].availablePhysicalBytes, DEFAULT_SYSMAN_FREE_MEMORY);
}

TEST_F(GpuMemoryInfoTest, UnsupportedCardDoesNotDiscardHealthyCard) {
    physical.push_back(PhysicalGpu{2});
    physical[0].modules[0].stateResult = ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
    const auto result = collectGpuMemoryFromFakeSysman({identity(), identity(2)});
    EXPECT_EQ(result.status, GpuMemoryStatus::AVAILABLE);
    EXPECT_EQ(result.devices[0].status, GpuMemoryStatus::UNAVAILABLE);
    EXPECT_FALSE(result.devices[0].availablePhysicalBytes);
    EXPECT_EQ(result.devices[0].totalPhysicalBytes, DEFAULT_SYSMAN_PHYSICAL_CAPACITY);
    EXPECT_EQ(result.devices[1].availablePhysicalBytes, DEFAULT_SYSMAN_FREE_MEMORY);
}

TEST_F(GpuMemoryInfoTest, UnknownCapacityDoesNotInvalidateFreeReading) {
    physical[0].modules[0].size = 0;
    const auto result = collectGpuMemoryFromFakeSysman();
    EXPECT_FALSE(result.devices[0].totalPhysicalBytes);
    EXPECT_EQ(result.devices[0].availablePhysicalBytes, DEFAULT_SYSMAN_FREE_MEMORY);
}

TEST_F(GpuMemoryInfoTest, AggregatesTilesButNotOverlappingRootAndTilePools) {
    physical[0].modules = {MemoryModule{}, MemoryModule{}};
    for (auto& module : physical[0].modules)
        module.tile = true;
    auto result = collectGpuMemoryFromFakeSysman();
    EXPECT_EQ(result.devices[0].totalPhysicalBytes, 2 * DEFAULT_SYSMAN_PHYSICAL_CAPACITY);
    EXPECT_EQ(result.devices[0].availablePhysicalBytes, 2 * DEFAULT_SYSMAN_FREE_MEMORY);
    physical[0].modules[0].tile = false;
    EXPECT_FALSE(collectGpuMemoryFromFakeSysman().devices[0].availablePhysicalBytes);
}

TEST_F(GpuMemoryInfoTest, DoesNotMultiplySharedMemoryPools) {
    physical[0].modules = {MemoryModule{}, MemoryModule{}};
    for (auto& module : physical[0].modules)
        module.location = ZES_MEM_LOC_SYSTEM;
    const auto result = collectGpuMemoryFromFakeSysman({identity(1, GpuDeviceType::INTEGRATED)});
    EXPECT_TRUE(result.devices[0].sharedMemory);
    EXPECT_FALSE(result.devices[0].availablePhysicalBytes);
}

TEST_F(GpuMemoryInfoTest, IgnoresCachesAndSystemPoolsOnDiscreteGpu) {
    physical[0].modules = {MemoryModule{}, MemoryModule{}, MemoryModule{}};
    physical[0].modules[1].location = ZES_MEM_LOC_SYSTEM;
    physical[0].modules[2].type = ZES_MEM_TYPE_L1;
    EXPECT_EQ(collectGpuMemoryFromFakeSysman().devices[0].totalPhysicalBytes, DEFAULT_SYSMAN_PHYSICAL_CAPACITY);
}

TEST_F(GpuMemoryInfoTest, PartialModuleFailureDoesNotPublishPartialTotals) {
    physical[0].modules.push_back(MemoryModule{});
    physical[0].modules[1].propertiesResult = ZE_RESULT_ERROR_DEVICE_LOST;
    auto result = collectGpuMemoryFromFakeSysman();
    EXPECT_EQ(result.devices[0].status, GpuMemoryStatus::ERROR);
    EXPECT_FALSE(result.devices[0].availablePhysicalBytes);
    EXPECT_FALSE(result.devices[0].totalPhysicalBytes);
    physical[0].modules[1].propertiesResult = ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
    result = collectGpuMemoryFromFakeSysman();
    EXPECT_EQ(result.devices[0].status, GpuMemoryStatus::UNAVAILABLE);
    EXPECT_FALSE(result.devices[0].availablePhysicalBytes);
    EXPECT_FALSE(result.devices[0].totalPhysicalBytes);
}

TEST_F(GpuMemoryInfoTest, ModuleFailurePreservesSeriousError) {
    physical[0].modules.push_back(MemoryModule{});
    physical[0].modules[0].stateResult = ZE_RESULT_ERROR_DEVICE_LOST;
    physical[0].modules[1].stateResult = ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
    auto result = collectGpuMemoryFromFakeSysman();
    EXPECT_EQ(result.devices[0].status, GpuMemoryStatus::ERROR);
    EXPECT_NE(result.devices[0].reason.find(std::to_string(static_cast<uint32_t>(ZE_RESULT_ERROR_DEVICE_LOST))), std::string::npos);
    std::swap(physical[0].modules[0].stateResult, physical[0].modules[1].stateResult);
    result = collectGpuMemoryFromFakeSysman();
    EXPECT_EQ(result.devices[0].status, GpuMemoryStatus::ERROR);
    EXPECT_NE(result.devices[0].reason.find(std::to_string(static_cast<uint32_t>(ZE_RESULT_ERROR_DEVICE_LOST))), std::string::npos);
    std::swap(physical[0].modules[0].stateResult, physical[0].modules[1].stateResult);
    physical[0].modules[1].propertiesResult = ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
    result = collectGpuMemoryFromFakeSysman();
    EXPECT_EQ(result.devices[0].status, GpuMemoryStatus::ERROR);
    EXPECT_NE(result.devices[0].reason.find(std::to_string(static_cast<uint32_t>(ZE_RESULT_ERROR_DEVICE_LOST))), std::string::npos);
    EXPECT_FALSE(result.devices[0].availablePhysicalBytes);
    EXPECT_FALSE(result.devices[0].totalPhysicalBytes);
    std::swap(physical[0].modules[0], physical[0].modules[1]);
    result = collectGpuMemoryFromFakeSysman();
    EXPECT_EQ(result.devices[0].status, GpuMemoryStatus::ERROR);
    EXPECT_NE(result.devices[0].reason.find(std::to_string(static_cast<uint32_t>(ZE_RESULT_ERROR_DEVICE_LOST))), std::string::npos);
    EXPECT_FALSE(result.devices[0].availablePhysicalBytes);
    EXPECT_FALSE(result.devices[0].totalPhysicalBytes);
    physical[0].modules[1].propertiesResult = ZE_RESULT_ERROR_DEVICE_LOST;
    result = collectGpuMemoryFromFakeSysman();
    EXPECT_EQ(result.devices[0].status, GpuMemoryStatus::ERROR);
    EXPECT_NE(result.devices[0].reason.find(std::to_string(static_cast<uint32_t>(ZE_RESULT_ERROR_DEVICE_LOST))), std::string::npos);
    EXPECT_FALSE(result.devices[0].availablePhysicalBytes);
    EXPECT_FALSE(result.devices[0].totalPhysicalBytes);
    physical[0].modules = {MemoryModule{}, MemoryModule{}, MemoryModule{}, MemoryModule{}};
    physical[0].modules[0].propertiesResult = ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
    physical[0].modules[2].tile = true;
    physical[0].modules[3].stateResult = ZE_RESULT_ERROR_DEVICE_LOST;
    result = collectGpuMemoryFromFakeSysman();
    EXPECT_EQ(result.devices[0].status, GpuMemoryStatus::ERROR);
    EXPECT_NE(result.devices[0].reason.find(std::to_string(static_cast<uint32_t>(ZE_RESULT_ERROR_DEVICE_LOST))), std::string::npos);
    EXPECT_FALSE(result.devices[0].availablePhysicalBytes);
    EXPECT_FALSE(result.devices[0].totalPhysicalBytes);
}

TEST_F(GpuMemoryInfoTest, UsesDriverValuesAsReported) {
    physical[0].modules[0].free = 1025;
    auto result = collectGpuMemoryFromFakeSysman();
    EXPECT_EQ(result.devices[0].status, GpuMemoryStatus::AVAILABLE);
    EXPECT_EQ(result.devices[0].availablePhysicalBytes, 1025);
    physical[0].modules[0].size = 0;
    physical[0].modules[0].free = 769;
    result = collectGpuMemoryFromFakeSysman();
    EXPECT_EQ(result.devices[0].status, GpuMemoryStatus::AVAILABLE);
    EXPECT_EQ(result.devices[0].availablePhysicalBytes, 769);
}

TEST_F(GpuMemoryInfoTest, RejectsOverflowingCounters) {
    physical[0].modules = {MemoryModule{}, MemoryModule{}};
    physical[0].modules[0].size = std::numeric_limits<uint64_t>::max();
    EXPECT_EQ(collectGpuMemoryFromFakeSysman().devices[0].status, GpuMemoryStatus::ERROR);
}

TEST_F(GpuMemoryInfoTest, NoMemoryModulesAreUnavailableRatherThanZeroFree) {
    physical[0].modules.clear();
    const auto result = collectGpuMemoryFromFakeSysman();
    EXPECT_EQ(result.devices[0].status, GpuMemoryStatus::UNAVAILABLE);
    EXPECT_FALSE(result.devices[0].availablePhysicalBytes);
}
}  // namespace

TEST(SystemInfo, GpuMemoryHardware) {
    if (!gpuTestsRequested())
        GTEST_SKIP() << "Set RUN_GPU_TESTS=1 to query real GPU hardware";
    const char* requireTelemetry = std::getenv("REQUIRE_GPU_MEMORY_TELEMETRY");
    const bool strictTelemetry = requireTelemetry && std::string(requireTelemetry) == "1";
    ov::Core core;
    const auto result = ovms::getGpuMemoryInfo(core);
    std::cout << "GPU enumeration status: " << static_cast<int>(result.status) << " " << result.reason << std::endl;
    ASSERT_NE(result.status, GpuMemoryStatus::ERROR) << result.reason;
    ASSERT_FALSE(result.devices.empty()) << "No OpenVINO GPUs discovered";
    for (const auto& info : result.devices) {
        std::cout << info.deviceId << " " << info.deviceName << " shared=" << info.sharedMemory
                  << " status=" << static_cast<int>(info.status)
                  << " total=" << (info.totalPhysicalBytes ? std::to_string(*info.totalPhysicalBytes) : "unavailable")
                  << " free=" << (info.availablePhysicalBytes ? std::to_string(*info.availablePhysicalBytes) : "unavailable")
                  << " reason=" << info.reason << std::endl;
        if (info.availablePhysicalBytes && info.totalPhysicalBytes) {
            EXPECT_LE(*info.availablePhysicalBytes, *info.totalPhysicalBytes);
        }
        EXPECT_NE(info.status, GpuMemoryStatus::ERROR) << info.reason;
        if (info.status == GpuMemoryStatus::AVAILABLE) {
            EXPECT_TRUE(info.availablePhysicalBytes);
        } else {
            EXPECT_FALSE(info.availablePhysicalBytes);
        }
    }
    if (strictTelemetry) {
        EXPECT_TRUE(std::any_of(result.devices.begin(), result.devices.end(), [](const auto& info) {
            return info.availablePhysicalBytes.has_value();
        })) << "No GPU exposes a free-memory reading";
    }
    const auto checkSnapshot = [&](const ovms::GpuMemoryInfoResult& snapshot) {
        EXPECT_NE(snapshot.status, GpuMemoryStatus::ERROR) << snapshot.reason;
        for (const auto& initial : result.devices) {
            const auto device = std::find_if(snapshot.devices.begin(), snapshot.devices.end(), [&](const auto& info) {
                return info.deviceId == initial.deviceId;
            });
            ASSERT_NE(device, snapshot.devices.end()) << initial.deviceId;
            EXPECT_NE(device->status, GpuMemoryStatus::ERROR) << device->reason;
            EXPECT_EQ(device->status == GpuMemoryStatus::AVAILABLE, device->availablePhysicalBytes.has_value()) << device->reason;
            if (strictTelemetry && initial.availablePhysicalBytes) {
                EXPECT_TRUE(device->availablePhysicalBytes) << device->reason;
            }
        }
    };
    std::vector<std::thread> workers;
    for (size_t index = 0; index < 4; ++index) {
        workers.emplace_back([&]() {
            const auto snapshot = ovms::getGpuMemoryInfo(core);
            checkSnapshot(snapshot);
        });
    }
    for (auto& worker : workers)
        worker.join();
    const auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1});
    const auto output = std::make_shared<ov::op::v0::Result>(parameter);
    const auto model = std::make_shared<ov::Model>(ov::ResultVector{output}, ov::ParameterVector{parameter});
    for (const auto& info : result.devices) {
        auto compiled = core.compile_model(model, info.deviceId);
        auto request = compiled.create_infer_request();
        request.get_input_tensor().data<float>()[0] = 3.0f;
        request.infer();
        EXPECT_FLOAT_EQ(request.get_output_tensor().data<float>()[0], 3.0f);
        const auto snapshot = ovms::getGpuMemoryInfo(core);
        checkSnapshot(snapshot);
    }
}
