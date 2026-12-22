#!/bin/bash
#
# Copyright (c) 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

# Reports changed Markdown pages and the nearest README for changed demo files.
# Usage: git diff --name-only BASE HEAD | ./check_md_code_changes.sh <platform>
#   platform: "linux" or "windows"
#   changed paths are read from standard input

set -euo pipefail

PLATFORM="${1:-linux}"

case "$PLATFORM" in
    linux|windows) ;;
    *)       echo "Error: platform must be 'linux' or 'windows'" >&2; exit 1 ;;
esac

declare -A seen=()
while IFS= read -r file || [[ -n "$file" ]]; do
    file=${file%$'\r'}
    page=""
    case "$file" in
        *.md)
            if [ -f "$file" ]; then
                page="$file"
            fi
            ;;
        demos/*)
            directory=${file%/*}
            while [[ "$directory" == demos/* ]]; do
                if [ -f "$directory/README.md" ]; then
                    page="$directory/README.md"
                    break
                fi
                directory=${directory%/*}
            done
            ;;
    esac
    if [[ -n "$page" && -z "${seen[$page]+present}" ]]; then
        seen["$page"]=1
        printf '%s\n' "$page"
    fi
done
