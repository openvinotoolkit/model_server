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
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace ovms {

// Logprob of a single generated token, shared by unary and streaming serialization.
struct TokenLogprob {
    int64_t tokenId;
    float logprob;
    // Offset of the token's text within the text it is reported with (streamed chunk or whole choice).
    size_t byteOffset = 0;
    // Raw token bytes when they cannot be derived by decoding the token alone (split multibyte characters).
    std::optional<std::string> bytes{};
};

}  // namespace ovms
