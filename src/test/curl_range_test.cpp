//*****************************************************************************
// Copyright 2026 Intel Corporation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//*****************************************************************************
#include <gtest/gtest.h>
#include <httplib.h>

#include <fstream>
#include <sstream>
#include <thread>

#include "src/pull_module/curl_downloader.hpp"
#include "src/status.hpp"

#include "test_with_temp_dir.hpp"
#include "src/utils/env_guard.hpp"

namespace ovms {

TEST_F(TestWithTempDir, ResumableTransferReturns206AndCompletes) {
    EnvGuard envGuard;
    envGuard.unset("http_proxy");
    envGuard.unset("https_proxy");
    envGuard.unset("HTTP_PROXY");
    envGuard.unset("HTTPS_PROXY");

    const std::string body = "abcdefghijklmnopqrstuvwxyz";
    httplib::Server server;
    size_t observedOffset = 0;
    server.Get("/range", [&body, &observedOffset](const httplib::Request& request, httplib::Response& res) {
        const std::string range = request.get_header_value("Range");
        size_t offset = 0;
        if (range.rfind("bytes=", 0) == 0) {
            const size_t dash = range.find('-', 6);
            if (dash == std::string::npos) {
                res.status = 416;
                return;
            }
            try {
                offset = static_cast<size_t>(std::stoull(range.substr(6, dash - 6)));
                observedOffset = offset;
            } catch (...) {
                res.status = 416;
                return;
            }
            if (offset >= body.size()) {
                res.status = 416;
                return;
            }
            res.status = 206;
            res.set_header("Content-Range", "bytes " + std::to_string(offset) + "-" + std::to_string(body.size() - 1) + "/" + std::to_string(body.size()));
            res.set_content(body.substr(offset), "application/octet-stream");
            return;
        }
        res.set_content(body, "application/octet-stream");
    });

    const int port = server.bind_to_any_port("127.0.0.1");
    ASSERT_GT(port, 0);
    std::thread serverThread([&server]() { server.listen_after_bind(); });
    server.wait_until_ready();

    const std::string outputPath = directoryPath + "/range.bin";
    const std::string partPath = outputPath + ".ovms_part";
    std::filesystem::remove(outputPath);
    std::filesystem::remove(partPath);
    std::ofstream part(partPath, std::ios::binary);
    part.close();

    const Status status = downloadFileWithCurlResumable(
        "http://127.0.0.1:" + std::to_string(port) + "/range", outputPath, "");

    server.stop();
    serverThread.join();

    EXPECT_EQ(observedOffset, 0);
    ASSERT_EQ(status, StatusCode::OK);
    std::ifstream output(outputPath, std::ios::binary);
    std::ostringstream content;
    content << output.rdbuf();
    EXPECT_EQ(content.str(), body);
}

TEST_F(TestWithTempDir, ResumableTransferAppendsAtNonzeroOffset206) {
    EnvGuard envGuard;
    envGuard.unset("http_proxy");
    envGuard.unset("https_proxy");
    envGuard.unset("HTTP_PROXY");
    envGuard.unset("HTTPS_PROXY");

    const std::string prefix = "existing-prefix:";
    const std::string suffix = "remaining-body";
    const std::string fullBody = prefix + suffix;
    std::string observedRange;
    httplib::Server server;
    server.Get("/range", [&fullBody, &observedRange](const httplib::Request& request, httplib::Response& response) {
        observedRange = request.get_header_value("Range");
        response.set_content(fullBody, "application/octet-stream");
    });

    const int port = server.bind_to_any_port("127.0.0.1");
    ASSERT_GT(port, 0);
    std::thread serverThread([&server]() { server.listen_after_bind(); });
    server.wait_until_ready();

    const std::string outputPath = directoryPath + "/range-nonzero.bin";
    const std::string partPath = outputPath + ".ovms_part";
    std::filesystem::remove(outputPath);
    std::filesystem::remove(partPath);
    std::ofstream part(partPath, std::ios::binary);
    part.write(prefix.data(), static_cast<std::streamsize>(prefix.size()));
    part.close();

    const Status status = downloadFileWithCurlResumable(
        "http://127.0.0.1:" + std::to_string(port) + "/range", outputPath, "");

    server.stop();
    serverThread.join();

    EXPECT_EQ(observedRange, "bytes=" + std::to_string(prefix.size()) + "-");
    ASSERT_EQ(status, StatusCode::OK);
    std::ifstream output(outputPath, std::ios::binary);
    std::ostringstream content;
    content << output.rdbuf();
    EXPECT_EQ(content.str(), prefix + suffix);
}

TEST_F(TestWithTempDir, ResumableTransferIgnoresRangeWith200) {
    EnvGuard envGuard;
    envGuard.unset("http_proxy");
    envGuard.unset("https_proxy");
    envGuard.unset("HTTP_PROXY");
    envGuard.unset("HTTPS_PROXY");

    const std::string body = "complete-body";
    httplib::Server server;
    server.Get("/range", [&body](const httplib::Request&, httplib::Response& res) {
        res.status = 200;
        res.set_content(body, "application/octet-stream");
    });

    const int port = server.bind_to_any_port("127.0.0.1");
    ASSERT_GT(port, 0);
    std::thread serverThread([&server]() { server.listen_after_bind(); });
    server.wait_until_ready();

    const std::string outputPath = directoryPath + "/range-ignored.bin";
    const std::string partPath = outputPath + ".ovms_part";
    std::filesystem::remove(outputPath);
    std::filesystem::remove(partPath);
    std::ofstream part(partPath, std::ios::binary);
    part.write("partial", 7);
    part.close();

    const Status status = downloadFileWithCurlResumable(
        "http://127.0.0.1:" + std::to_string(port) + "/range", outputPath, "");

    server.stop();
    serverThread.join();

    ASSERT_EQ(status, StatusCode::OK);
    std::ifstream output(outputPath, std::ios::binary);
    std::ostringstream content;
    content << output.rdbuf();
    EXPECT_EQ(content.str(), body);
}

}  // namespace ovms
