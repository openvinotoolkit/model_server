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
#include "model_source.hpp"

#include <algorithm>
#include <cctype>

namespace ovms {

namespace {

bool startsWith(const std::string& value, const std::string& prefix) {
    return value.size() >= prefix.size() && value.compare(0, prefix.size(), prefix) == 0;
}

std::string lowercase(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
        [](unsigned char character) { return static_cast<char>(std::tolower(character)); });
    return value;
}

bool globMatch(const std::string& text, const std::string& pattern, size_t textIndex, size_t patternIndex) {
    if (patternIndex == pattern.size()) {
        return textIndex == text.size();
    }

    if (pattern[patternIndex] == '*') {
        if (patternIndex + 1 < pattern.size() && pattern[patternIndex + 1] == '*') {
            size_t nextPatternIndex = patternIndex + 2;
            if (nextPatternIndex < pattern.size() && pattern[nextPatternIndex] == '/') {
                ++nextPatternIndex;
            }
            if (globMatch(text, pattern, textIndex, nextPatternIndex)) {
                return true;
            }
            return textIndex < text.size() && globMatch(text, pattern, textIndex + 1, patternIndex);
        }
        if (globMatch(text, pattern, textIndex, patternIndex + 1)) {
            return true;
        }
        return textIndex < text.size() && text[textIndex] != '/' &&
               globMatch(text, pattern, textIndex + 1, patternIndex);
    }

    if (pattern[patternIndex] == '?') {
        return textIndex < text.size() && text[textIndex] != '/' &&
               globMatch(text, pattern, textIndex + 1, patternIndex + 1);
    }

    return textIndex < text.size() && text[textIndex] == pattern[patternIndex] &&
           globMatch(text, pattern, textIndex + 1, patternIndex + 1);
}

}  // namespace

ModelSourceReference parseModelSourceReference(const std::string& source, const std::string& hfEndpoint) {
    if (startsWith(lowercase(source), "oci://")) {
        std::string reference = source.substr(6);
        std::string revision = "latest";
        const size_t slash = reference.find('/');
        const size_t digest = reference.rfind('@');
        if (digest != std::string::npos) {
            revision = reference.substr(digest + 1);
            reference.erase(digest);
        } else {
            const size_t tag = reference.rfind(':');
            if (tag != std::string::npos && (slash == std::string::npos || tag > slash)) {
                revision = reference.substr(tag + 1);
                reference.erase(tag);
            }
        }

        std::string registry;
        std::string repository;
        const size_t registrySeparator = reference.find('/');
        const bool hasRegistry = registrySeparator != std::string::npos &&
                                 (reference.find('.', 0) < registrySeparator || reference.find(':', 0) < registrySeparator);
        if (hasRegistry) {
            registry = reference.substr(0, registrySeparator);
            repository = reference.substr(registrySeparator + 1);
        } else if (registrySeparator != std::string::npos && startsWith(reference, "localhost")) {
            registry = reference.substr(0, registrySeparator);
            repository = reference.substr(registrySeparator + 1);
        } else {
            registry = "docker.io";
            repository = reference;
            if (repository.find('/') == std::string::npos) {
                repository = "library/" + repository;
            }
        }
        return {ModelSourceKind::OCI, registry, repository, revision};
    }

    const std::string endpoint = lowercase(hfEndpoint);
    if (endpoint.find("modelscope") != std::string::npos) {
        return {ModelSourceKind::MODELSCOPE, hfEndpoint, source, "master"};
    }
    return {ModelSourceKind::HUGGING_FACE, hfEndpoint, source, "main"};
}

bool matchesRepositoryGlob(const std::string& path, const std::string& pattern) {
    if (pattern.empty()) {
        return false;
    }
    return globMatch(path, pattern, 0, 0);
}

std::string extractBearerParameter(const std::string& headers, const std::string& parameter) {
    const size_t challengePos = headers.find("Www-Authenticate:");
    if (challengePos == std::string::npos) {
        const size_t lowerPos = headers.find("www-authenticate:");
        if (lowerPos == std::string::npos) {
            return "";
        }
    }
    const size_t pos = headers.find(parameter + "=");
    if (pos == std::string::npos) {
        return "";
    }
    size_t start = pos + parameter.size() + 1;
    if (start < headers.size() && headers[start] == '\"') {
        ++start;
        const size_t end = headers.find('\"', start);
        return end == std::string::npos ? "" : headers.substr(start, end - start);
    }
    const size_t end = headers.find_first_of(" ,\r\n", start);
    return headers.substr(start, end == std::string::npos ? std::string::npos : end - start);
}

std::string extractBearerRealm(const std::string& headers) {
    return extractBearerParameter(headers, "realm");
}

std::string extractBearerService(const std::string& headers) {
    return extractBearerParameter(headers, "service");
}

std::string extractNextLinkUrl(const std::string& headers) {
    const size_t linkPos = headers.find("Link:");
    if (linkPos == std::string::npos) {
        return "";
    }
    const size_t headerEnd = headers.find("\n", linkPos);
    const std::string linkHeader = headers.substr(linkPos, headerEnd == std::string::npos ? std::string::npos : headerEnd - linkPos);
    const size_t start = linkHeader.find('<');
    const size_t end = linkHeader.find('>', start);
    if (start == std::string::npos || end == std::string::npos) {
        return "";
    }
    return linkHeader.substr(start + 1, end - start - 1);
}

bool isRepositoryPathSelected(const std::string& path,
    const std::vector<std::string>& includePatterns,
    const std::vector<std::string>& excludePatterns) {
    bool selected = includePatterns.empty();
    for (const auto& pattern : includePatterns) {
        if (matchesRepositoryGlob(path, pattern)) {
            selected = true;
            break;
        }
    }
    if (!selected) {
        return false;
    }
    for (const auto& pattern : excludePatterns) {
        if (matchesRepositoryGlob(path, pattern)) {
            return false;
        }
    }
    return true;
}

}  // namespace ovms
