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

#include <filesystem>
#include <string>

#include "src/status.hpp"

namespace ovms {

class PullTransaction {
public:
    explicit PullTransaction(const std::string& destination);

    Status begin();
    Status commit();
    Status recover();

private:
    std::filesystem::path destination;
    std::filesystem::path journalPath;
};

}  // namespace ovms
