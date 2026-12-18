#
# Copyright (c) 2022 Intel Corporation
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

cmake_minimum_required(VERSION 3.17)

project(kserve-client-samples LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

list(APPEND CMAKE_PREFIX_PATH
    "${TRITON_CLIENT_INSTALL_PREFIX}"
    "${TRITON_THIRD_PARTY_INSTALL_PREFIX}/protobuf"
    "${TRITON_THIRD_PARTY_INSTALL_PREFIX}/absl"
    "${TRITON_THIRD_PARTY_INSTALL_PREFIX}/grpc"
    "${TRITON_THIRD_PARTY_INSTALL_PREFIX}/re2"
    "${TRITON_THIRD_PARTY_INSTALL_PREFIX}/c-ares"
    "${TRITON_THIRD_PARTY_INSTALL_PREFIX}/curl")
find_package(Threads REQUIRED)
find_package(Protobuf CONFIG REQUIRED)
find_package(gRPC CONFIG REQUIRED)
find_package(CURL REQUIRED)
find_package(TritonCommon CONFIG REQUIRED)
find_package(TritonClient CONFIG REQUIRED)
include_directories("${CXXOPTS_INCLUDE_DIR}")

function(sample sample_name)
    add_executable(grpc_${sample_name} grpc_${sample_name}.cpp)
    target_link_libraries(grpc_${sample_name} TritonClient::grpcclient_static)

    add_executable(http_${sample_name} http_${sample_name}.cpp)
    target_link_libraries(http_${sample_name} TritonClient::httpclient)
endfunction()

sample(infer_dummy)
sample(infer_resnet)
sample(async_infer_resnet)
sample(server_live)
sample(server_ready)
sample(server_metadata)
sample(model_ready)
sample(model_metadata)
