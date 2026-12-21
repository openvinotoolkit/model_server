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

#include "model_downloader.hpp"

namespace ovms {

class OciDownloader : public IModelDownloader {
public:
    OciDownloader(const std::string& sourceReference,
        const std::string& downloadPath,
        bool overwriteModels);

    Status downloadModel() override;

private:
    std::string sourceReference;
};

}  // namespace ovms
