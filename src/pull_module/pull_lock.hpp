//*****************************************************************************
// Copyright 2026 Intel Corporation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//*****************************************************************************
#pragma once

#include <string>

#include "src/status.hpp"

namespace ovms {

class PullLock {
public:
    explicit PullLock(const std::string& destination);
    PullLock(const PullLock&) = delete;
    PullLock& operator=(const PullLock&) = delete;
    ~PullLock();

    Status acquire();

private:
    std::string lockPath;
#ifdef _WIN32
    void* handle = nullptr;
#else
    int descriptor = -1;
#endif
};

}  // namespace ovms
