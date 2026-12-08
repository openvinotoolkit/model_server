//*****************************************************************************
// Copyright 2025 Intel Corporation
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

#include "generation_config_builder.hpp"

namespace ovms {

void Hermes3GenerationConfigBuilder::applyToolGuidance(const TextGenerationOptions& requestOptions, const ModelGenerationContext& generationContext) {
    setTaggedToolGrammar(requestOptions, {"<tool_call>", "<tool_call>\n{\"name\": ", ", \"arguments\": ", "}\n</tool_call>", true}, generationContext);
}

}  // namespace ovms
