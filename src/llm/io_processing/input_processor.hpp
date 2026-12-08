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

#include "absl/status/statusor.h"

#include "absl/status/status.h"

#include "input_processing_config.hpp"
#include "input_processor_context.hpp"
#include "input_request.hpp"

namespace ovms {

// Orchestrates the input processing chain.
// The constructor selects concrete processors based on InputProcessorContext
// and the selected task request. The chain writes backend-ready data separately.
class InputProcessor {
public:
    explicit InputProcessor(InputProcessorContext& context);

    absl::StatusOr<PipelineInput> process(TextGenerationRequest request);
    absl::StatusOr<PipelineInput> process(SpeechToTextRequest request);

private:
    InputProcessorContext& context;
};

}  // namespace ovms
