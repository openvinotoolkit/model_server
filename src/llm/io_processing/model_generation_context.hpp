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
#include <string_view>

namespace ovms {

struct ModelGenerationContext {
    struct ReasoningState {
        std::string begin;
        std::string end;
        bool implicitStart = false;
        bool completedInPrompt = false;
        std::optional<bool> tagsAreSpecialTokens;
    };
    struct ToolState {
        // Set at pipeline initialization; nullopt means not detected.
        std::optional<bool> tagsAreSpecialTokens;
    };

    // Non-owning input view; the rendered prompt must outlive this context.
    std::string_view renderedPrompt;
    ReasoningState reasoning;
    ToolState tool;
};

}  // namespace ovms
