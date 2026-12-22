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

#include <cctype>
#include <string>
#include <vector>

#include "src/port/rapidjson_document.hpp"
#include "src/port/rapidjson_stringbuffer.hpp"
#include "src/port/rapidjson_writer.hpp"
#include "partial_json_builder.hpp"

using namespace rapidjson;
namespace ovms {
namespace {

enum class PartialNumberFix {
    NONE,
    REPLACE_WITH_NULL,
    ROLLBACK_TO_SEPARATOR,
    ERASE_TAIL
};

struct PartialNumberResolution {
    PartialNumberFix fix = PartialNumberFix::NONE;
    size_t offset = 0;
};

bool isJsonDelimiterOrSpace(char c) {
    return std::isspace(static_cast<unsigned char>(c)) != 0 ||
           c == ':' || c == ',' || c == '[' || c == '{' || c == '}' || c == ']' || c == '"';
}

// Inspect the trailing number token and return how to turn a valid incomplete JSON number
// prefix ("-", "12.", "1e", "1e-", "1e+", etc.) into valid partial JSON before closing brackets.
PartialNumberResolution analyzeIncompleteNumber(const std::string& input) {
    if (input.empty()) {
        return {};
    }
    const char lastChar = input.back();
    if (lastChar != '-' && lastChar != '+' && lastChar != '.' && lastChar != 'e' && lastChar != 'E') {
        return {};
    }

    const size_t end = input.size();
    size_t tokenStart = end;
    while (tokenStart > 0 && !isJsonDelimiterOrSpace(input[tokenStart - 1])) {
        --tokenStart;
    }

    size_t pos = tokenStart;
    if (input[pos] == '-') {
        ++pos;
        if (pos == end) {
            // Bare '-' with no digits yet: recover according to the enclosing delimiter.
            size_t ctx = tokenStart;
            while (ctx > 0 && std::isspace(static_cast<unsigned char>(input[ctx - 1])) != 0) {
                --ctx;
            }
            if (ctx > 0) {
                const char prev = input[ctx - 1];
                if (prev == ':') {
                    return {PartialNumberFix::REPLACE_WITH_NULL, tokenStart};
                }
                if (prev == '[') {
                    return {PartialNumberFix::ERASE_TAIL, tokenStart};
                }
                if (prev == ',') {
                    return {PartialNumberFix::ROLLBACK_TO_SEPARATOR, 0};
                }
            }
            return {};
        }
    }

    // RFC 8259 int: "0" or ([1-9][0-9]*).
    if (!std::isdigit(static_cast<unsigned char>(input[pos]))) {
        return {};
    }
    if (input[pos] == '0') {
        ++pos;
        if (pos < end && std::isdigit(static_cast<unsigned char>(input[pos]))) {
            return {};
        }
    } else {
        while (pos < end && std::isdigit(static_cast<unsigned char>(input[pos]))) {
            ++pos;
        }
    }

    // Optional fraction: "." followed by one or more digits.
    if (pos < end && input[pos] == '.') {
        ++pos;
        if (pos == end) {
            return {PartialNumberFix::ERASE_TAIL, pos - 1};
        }
        if (!std::isdigit(static_cast<unsigned char>(input[pos]))) {
            return {};
        }
        while (pos < end && std::isdigit(static_cast<unsigned char>(input[pos]))) {
            ++pos;
        }
    }

    // Optional exponent: ("e" | "E") ["+" | "-"] followed by digits.
    if (pos < end && (input[pos] == 'e' || input[pos] == 'E')) {
        const size_t expPos = pos;
        ++pos;
        if (pos == end) {
            return {PartialNumberFix::ERASE_TAIL, expPos};
        }
        if (input[pos] == '+' || input[pos] == '-') {
            ++pos;
            if (pos == end) {
                return {PartialNumberFix::ERASE_TAIL, expPos};
            }
        }
    }

    return {};
}

}  // namespace

Document computeDeltaImpl(const Value::ConstObject& previous, const Value::ConstObject& current) {
    Document delta;
    delta.SetObject();

    for (const auto& m : current) {
        if (!previous.HasMember(m.name) || previous[m.name].IsNull()) {
            Value copiedValue;
            copiedValue.CopyFrom(m.value, delta.GetAllocator());
            Value key;
            key.CopyFrom(m.name, delta.GetAllocator());
            delta.AddMember(key, copiedValue, delta.GetAllocator());
        } else if (m.value.IsObject() && previous[m.name].IsObject()) {
            Document nestedDelta = computeDeltaImpl(previous[m.name].GetObject(), m.value.GetObject());
            if (!nestedDelta.ObjectEmpty()) {
                Value nestedDeltaValue;
                nestedDeltaValue.CopyFrom(nestedDelta, delta.GetAllocator());
                Value key;
                key.CopyFrom(m.name, delta.GetAllocator());
                delta.AddMember(key, nestedDeltaValue, delta.GetAllocator());
            }
        } else if (m.value.IsArray() && previous[m.name].IsArray()) {
            const auto& currArray = m.value.GetArray();
            const auto& prevArray = previous[m.name].GetArray();
            if (currArray.Size() > prevArray.Size()) {
                Value diffArray(kArrayType);
                for (SizeType i = prevArray.Size(); i < currArray.Size(); ++i) {
                    Value copiedElement;
                    copiedElement.CopyFrom(currArray[i], delta.GetAllocator());
                    diffArray.PushBack(copiedElement, delta.GetAllocator());
                }
                Value key;
                key.CopyFrom(m.name, delta.GetAllocator());
                delta.AddMember(key, diffArray, delta.GetAllocator());
            }
            // Supporting modifications only for string values
        } else if (previous[m.name] != m.value && (m.value.IsString() && previous[m.name].IsString())) {
            std::string prevStr = previous[m.name].GetString();
            std::string currStr = m.value.GetString();
            if (currStr.size() > prevStr.size()) {
                std::string diffStr = currStr.substr(prevStr.size());
                Value diffValue;
                diffValue.SetString(diffStr.c_str(), diffStr.size(), delta.GetAllocator());
                Value key;
                key.CopyFrom(m.name, delta.GetAllocator());
                delta.AddMember(key, diffValue, delta.GetAllocator());
            }
        }
    }
    return delta;
}

Document PartialJsonBuilder::computeDelta(const Document& previous, const Document& current) {
    return computeDeltaImpl(previous.GetObject(), current.GetObject());
}

void PartialJsonBuilder::clear() {
    buffer.clear();
    currentPosition = 0;
    state = IteratorState::BEGIN;
    lastSeparator = {0, IteratorState::BEGIN};
    openCloseStack.clear();
}

Document PartialJsonBuilder::add(const std::string& chunk) {
    bool finishedWithEscapeCharacter = false;

    // Adding chunk to buffer
    buffer += chunk;

    // Process only the new part of the buffer
    auto beginIt = buffer.begin() + currentPosition;
    auto endIt = buffer.end();

    for (auto it = beginIt; it != endIt && state != IteratorState::END; ++it, ++currentPosition) {
        finishedWithEscapeCharacter = false;
        char c = *it;

        if (state != IteratorState::PROCESSING_STRING && state != IteratorState::PROCESSING_KEY) {
            // Ignore whitespace characters outside of strings and keys
            if (std::isspace(static_cast<unsigned char>(c))) {
                continue;
            }

            // Check for valid characters based on the current state
            if (state == IteratorState::BEGIN && c != '{' && c != '[') {
                throw std::runtime_error("Invalid JSON: Expected '{' or '[' at the beginning.");
            } else if (state == IteratorState::AWAITING_KEY && c != '"' && c != '}') {
                throw std::runtime_error("Invalid JSON: Expected key to start with a quote or a proper object closure.");
            } else if (state == IteratorState::AWAITING_COLON && c != ':') {
                throw std::runtime_error("Invalid JSON: Expected ':' after key.");
            } else if (state == IteratorState::AWAITING_VALUE && c != '{' && c != '[' && c != '"' && !std::isdigit(static_cast<unsigned char>(c)) &&
                       c != '-' && c != 't' && c != 'f' && c != 'n') {
                throw std::runtime_error("Invalid JSON: Expected value to start with '{', '[', '\"', digit, '-', 't', 'f', or 'n'.");
            }

            if (state == IteratorState::AWAITING_VALUE || state == IteratorState::AWAITING_ARRAY_ELEMENT || state == IteratorState::PROCESSING_ARRAY) {
                // We either start a dict value, start a new array or continue processing an array
                if (c == 't' || c == 'f' || c == 'n') {
                    state = IteratorState::PROCESSING_KEYWORD;
                } else {
                    state = IteratorState::PROCESSING_NUMBER;
                }
            }

            if (c == '{') {
                openCloseStack.emplace_back(c, currentPosition);
                state = IteratorState::AWAITING_KEY;
            } else if (c == '[') {
                openCloseStack.emplace_back(c, currentPosition);
                state = IteratorState::PROCESSING_ARRAY;
            } else if (c == '}') {
                if (!openCloseStack.empty() && openCloseStack.back().first == '{') {
                    openCloseStack.pop_back();
                    if (!openCloseStack.empty()) {
                        if (openCloseStack.back().first == '{') {
                            state = IteratorState::PROCESSING_OBJECT;
                        } else if (openCloseStack.back().first == '[') {
                            state = IteratorState::PROCESSING_ARRAY;
                        }
                    } else {
                        state = IteratorState::END;
                    }
                }
            } else if (c == ']') {
                if (!openCloseStack.empty() && openCloseStack.back().first == '[') {
                    openCloseStack.pop_back();
                    if (!openCloseStack.empty()) {
                        if (openCloseStack.back().first == '{') {
                            state = IteratorState::PROCESSING_OBJECT;
                        } else if (openCloseStack.back().first == '[') {
                            state = IteratorState::PROCESSING_ARRAY;
                        }
                    } else {
                        state = IteratorState::END;
                    }
                }
            } else if (c == ':') {
                state = IteratorState::AWAITING_VALUE;
            } else if (c == ',') {
                lastSeparator = {currentPosition, state};
                if (!openCloseStack.empty() && openCloseStack.back().first == '{') {
                    state = IteratorState::AWAITING_KEY;
                } else if (!openCloseStack.empty() && openCloseStack.back().first == '[') {
                    state = IteratorState::AWAITING_ARRAY_ELEMENT;
                }
            } else if (c == '"') {
                if (state == IteratorState::AWAITING_KEY) {
                    state = IteratorState::PROCESSING_KEY;
                } else {
                    state = IteratorState::PROCESSING_STRING;
                    // We want to close incomplete strings in values
                    openCloseStack.emplace_back('"', currentPosition);
                }
            }
        } else {
            if (c == '"') {
                // Count consecutive backslashes before the quote to determine if the quote is escaped
                int backslashCount = 0;
                auto tmpIt = it;
                while (tmpIt != buffer.begin()) {
                    --tmpIt;
                    if (*tmpIt == '\\') {
                        ++backslashCount;
                    } else {
                        break;
                    }
                }
                if (backslashCount % 2 == 1) {
                    continue;  // Quote is escaped, we can move on
                } else {
                    // Quote is not escaped, so we close the string/key
                    if (state == IteratorState::PROCESSING_KEY) {
                        // We processed a key, now we expect a colon
                        state = IteratorState::AWAITING_COLON;
                    } else if (state == IteratorState::PROCESSING_STRING) {
                        assert(!openCloseStack.empty() && openCloseStack.back().first == '"');
                        openCloseStack.pop_back();
                        if (!openCloseStack.empty() && openCloseStack.back().first == '[') {
                            state = IteratorState::PROCESSING_ARRAY;
                        } else if (!openCloseStack.empty() && openCloseStack.back().first == '{') {
                            state = IteratorState::PROCESSING_OBJECT;
                        }
                    }
                }
            } else if (c == '\\') {
                // Count consecutive backslashes before current position
                auto backslashIt = it;
                // Start with 1 since we found one backslash already
                int backslashCount = 1;
                while (backslashIt != buffer.begin() && *(backslashIt - 1) == '\\') {
                    --backslashIt;
                    ++backslashCount;
                }
                if (backslashCount % 2 != 0) {
                    // Odd number of backslashes finishing the buffer: current backslash is escaping the next character
                    finishedWithEscapeCharacter = true;
                }
            }
        }
    }

    Document doc;
    if (state == IteratorState::END && openCloseStack.empty()) {
        if (currentPosition == buffer.size()) {
            doc.Parse(buffer.c_str());
        } else {
            doc.Parse(buffer.c_str(), currentPosition);
        }

        if (doc.HasParseError()) {
            throw std::runtime_error("Invalid JSON. Content:\n" + buffer);
        }
        return doc;
    } else if (state == IteratorState::BEGIN) {
        doc.SetObject();
        return doc;
    }

    // Change is required so we need a copy of the buffer
    std::string closedInput = buffer;

    auto rollbackToLastSeparator = [&]() {
        if (lastSeparator.position != std::string::npos && lastSeparator.position < closedInput.size()) {
            while (!openCloseStack.empty() && openCloseStack.back().second >= lastSeparator.position) {
                openCloseStack.pop_back();
            }
            closedInput.erase(lastSeparator.position);
            // Reset current position and state to the last separator, so we parse rejected part again with new chunk
            currentPosition = lastSeparator.position;
            state = lastSeparator.state;
        }
    };

    if (state == IteratorState::AWAITING_VALUE) {
        closedInput += "null";
    } else if (state == IteratorState::AWAITING_KEY || state == IteratorState::PROCESSING_KEY || state == IteratorState::AWAITING_COLON ||
               state == IteratorState::AWAITING_ARRAY_ELEMENT || state == IteratorState::PROCESSING_KEYWORD) {
        rollbackToLastSeparator();
    } else if (state == IteratorState::PROCESSING_STRING && finishedWithEscapeCharacter) {
        // If we are processing a string value and we finished with an escape character, we need to remove, so we can close the string properly
        closedInput.erase(closedInput.size() - 1);
    } else if (state == IteratorState::PROCESSING_NUMBER) {
        const auto resolution = analyzeIncompleteNumber(closedInput);
        switch (resolution.fix) {
        case PartialNumberFix::REPLACE_WITH_NULL:
            closedInput.erase(resolution.offset);
            closedInput += "null";
            break;
        case PartialNumberFix::ROLLBACK_TO_SEPARATOR:
            rollbackToLastSeparator();
            break;
        case PartialNumberFix::ERASE_TAIL:
            closedInput.erase(resolution.offset);
            break;
        case PartialNumberFix::NONE:
            break;
        }
    }

    for (auto it = openCloseStack.rbegin(); it != openCloseStack.rend(); ++it) {
        if (it->first == '{') {
            closedInput += '}';
        } else if (it->first == '[') {
            closedInput += ']';
        } else if (it->first == '"') {
            closedInput += '"';
        }
    }

    if (closedInput.empty()) {
        doc.SetObject();
        return doc;
    }
    doc.Parse(closedInput.c_str());
    if (doc.HasParseError()) {
        throw std::runtime_error("Invalid JSON. Content with closure attempt:\n" + closedInput + "\nOriginal content:\n" + buffer);
    }
    return doc;
}

bool PartialJsonBuilder::isComplete() const {
    return state == IteratorState::END;
}

std::string PartialJsonBuilder::getUnprocessedBuffer() const {
    if (currentPosition < buffer.size()) {
        return buffer.substr(currentPosition);
    }
    return "";
}

}  // namespace ovms
