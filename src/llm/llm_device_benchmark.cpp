// Copyright (c) 2026 Intel Corporation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <openvino/genai/continuous_batching_pipeline.hpp>

namespace {

using Clock = std::chrono::steady_clock;

enum class Mode {
    INDEPENDENT,
    SHARED,
    ALONE_A,
    ALONE_B,
    SERIALIZED,
};

constexpr std::array<Mode, 5> MODES = {
    Mode::INDEPENDENT,
    Mode::SHARED,
    Mode::ALONE_A,
    Mode::ALONE_B,
    Mode::SERIALIZED,
};

const char* modeName(Mode mode) {
    switch (mode) {
    case Mode::INDEPENDENT:
        return "independent";
    case Mode::SHARED:
        return "shared_1_1";
    case Mode::ALONE_A:
        return "alone_a";
    case Mode::ALONE_B:
        return "alone_b";
    case Mode::SERIALIZED:
        return "serialized";
    }
    throw std::logic_error("Unknown benchmark mode");
}

struct ModelResult {
    size_t tokens = 0;
    size_t steps = 0;
    size_t prefillSteps = 0;
    size_t decodeSteps = 0;
    double tokensPerSecond = 0.0;
    double requestLatencySeconds = 0.0;
    double ttftMilliseconds = 0.0;
    double tpotMilliseconds = 0.0;
    double meanPrefillStepMilliseconds = 0.0;
    double firstTokenStepMilliseconds = 0.0;
    double meanDecodeStepMilliseconds = 0.0;
};

struct RunResult {
    Mode mode;
    size_t repetition = 0;
    double makespanSeconds = 0.0;
    double aggregateTokensPerSecond = 0.0;
    std::array<ModelResult, 2> models;
};

struct Benchmark {
    std::array<std::shared_ptr<ov::genai::ContinuousBatchingPipeline>, 2> pipelines;
    ov::genai::GenerationConfig generationConfig;
    std::string prompt;
    size_t inputTokenCount = 0;
    uint64_t requestId = 0;

    Benchmark(const std::string& modelA, const std::string& modelB, const std::string& device, uint32_t maxNewTokens, size_t promptRepeats, size_t maxNumBatchedTokens) {
        ov::genai::SchedulerConfig schedulerConfig;
        schedulerConfig.max_num_batched_tokens = maxNumBatchedTokens;
        schedulerConfig.cache_size = 1;
        schedulerConfig.dynamic_split_fuse = true;
        schedulerConfig.max_num_seqs = 1;

        ov::AnyMap pluginConfig;
        pluginConfig[ov::num_streams.name()] = ov::streams::Num{1};
        pipelines[0] = std::make_shared<ov::genai::ContinuousBatchingPipeline>(modelA, schedulerConfig, device, pluginConfig);
        pipelines[1] = std::make_shared<ov::genai::ContinuousBatchingPipeline>(modelB, schedulerConfig, device, pluginConfig);
        generationConfig.max_new_tokens = maxNewTokens;
        generationConfig.do_sample = false;

        constexpr const char* PROMPT_FRAGMENT = "Explain how a computer processes a short instruction. ";
        for (size_t index = 0; index < promptRepeats; ++index) {
            prompt += PROMPT_FRAGMENT;
        }
        inputTokenCount = pipelines[0]->get_tokenizer().encode(prompt).input_ids.get_size();
    }

    RunResult run(Mode mode, size_t repetition) {
        const bool activeA = mode != Mode::ALONE_B;
        const bool activeB = mode != Mode::ALONE_A;
        std::array<ov::genai::GenerationHandle, 2> handles;
        const Clock::time_point start = Clock::now();

        if (activeA) {
            handles[0] = pipelines[0]->add_request(requestId++, prompt, generationConfig);
        }
        if (activeB) {
            handles[1] = pipelines[1]->add_request(requestId++, prompt, generationConfig);
        }

        std::array<Clock::time_point, 2> completedAt{};
        std::array<size_t, 2> stepCounts{};
        std::array<size_t, 2> generatedTokens{};
        std::array<size_t, 2> prefillSteps{};
        std::array<size_t, 2> decodeSteps{};
        std::array<double, 2> prefillMilliseconds{};
        std::array<double, 2> firstTokenStepMilliseconds{};
        std::array<double, 2> decodeMilliseconds{};
        std::array<bool, 2> firstTokenSeen{};
        const auto stepModel = [this, &completedAt, &stepCounts, &handles, &generatedTokens,
                                   &prefillSteps, &decodeSteps, &prefillMilliseconds,
                                   &firstTokenStepMilliseconds, &decodeMilliseconds, &firstTokenSeen](size_t index) {
            const Clock::time_point stepStart = Clock::now();
            pipelines[index]->step();
            const double stepDurationMilliseconds = std::chrono::duration<double, std::milli>(Clock::now() - stepStart).count();
            ++stepCounts[index];
            size_t tokensThisStep = 0;
            while (handles[index]->can_read()) {
                const ov::genai::GenerationOutputs outputs = handles[index]->read();
                for (const auto& output : outputs) {
                    tokensThisStep += output.second.generated_ids.size();
                }
            }
            generatedTokens[index] += tokensThisStep;
            if (!firstTokenSeen[index]) {
                if (tokensThisStep == 0) {
                    ++prefillSteps[index];
                    prefillMilliseconds[index] += stepDurationMilliseconds;
                } else {
                    firstTokenSeen[index] = true;
                    firstTokenStepMilliseconds[index] = stepDurationMilliseconds;
                }
            } else {
                ++decodeSteps[index];
                decodeMilliseconds[index] += stepDurationMilliseconds;
            }
            if (!pipelines[index]->has_non_finished_requests()) {
                completedAt[index] = Clock::now();
            }
        };
        const auto runModel = [this, &completedAt, &stepModel](size_t index) {
            while (pipelines[index]->has_non_finished_requests()) {
                stepModel(index);
            }
            if (completedAt[index] == Clock::time_point{}) {
                completedAt[index] = Clock::now();
            }
        };

        if (mode == Mode::INDEPENDENT) {
            std::array<std::exception_ptr, 2> errors{};
            std::mutex startMutex;
            std::condition_variable startCondition;
            size_t readyWorkers = 0;
            bool startWorkers = false;
            const auto waitForStart = [&] {
                std::unique_lock<std::mutex> lock(startMutex);
                ++readyWorkers;
                startCondition.notify_all();
                startCondition.wait(lock, [&] { return startWorkers; });
            };
            std::thread workerA([&] {
                try {
                    waitForStart();
                    runModel(0);
                } catch (...) {
                    errors[0] = std::current_exception();
                }
            });
            std::thread workerB([&] {
                try {
                    waitForStart();
                    runModel(1);
                } catch (...) {
                    errors[1] = std::current_exception();
                }
            });
            {
                std::unique_lock<std::mutex> lock(startMutex);
                startCondition.wait(lock, [&] { return readyWorkers == 2; });
                startWorkers = true;
            }
            startCondition.notify_all();
            workerA.join();
            workerB.join();
            if (errors[0]) {
                std::rethrow_exception(errors[0]);
            }
            if (errors[1]) {
                std::rethrow_exception(errors[1]);
            }
        } else if (mode == Mode::SHARED) {
            bool turnA = true;
            while (pipelines[0]->has_non_finished_requests() || pipelines[1]->has_non_finished_requests()) {
                const size_t index = turnA ? 0 : 1;
                if (pipelines[index]->has_non_finished_requests()) {
                    stepModel(index);
                }
                turnA = !turnA;
            }
        } else if (mode == Mode::SERIALIZED) {
            runModel(0);
            runModel(1);
        } else if (mode == Mode::ALONE_A) {
            runModel(0);
        } else {
            runModel(1);
        }

        const Clock::time_point end = Clock::now();
        RunResult result{mode, repetition, 0.0, 0.0, {}};
        result.makespanSeconds = std::chrono::duration<double>(end - start).count();
        size_t aggregateTokens = 0;
        for (size_t index = 0; index < handles.size(); ++index) {
            if (!handles[index]) {
                continue;
            }
            ModelResult& modelResult = result.models[index];
            modelResult.steps = stepCounts[index];
            modelResult.tokens = generatedTokens[index];
            modelResult.prefillSteps = prefillSteps[index];
            modelResult.decodeSteps = decodeSteps[index];
            modelResult.meanPrefillStepMilliseconds = prefillSteps[index] == 0 ? 0.0 : prefillMilliseconds[index] / prefillSteps[index];
            modelResult.firstTokenStepMilliseconds = firstTokenStepMilliseconds[index];
            modelResult.meanDecodeStepMilliseconds = decodeSteps[index] == 0 ? 0.0 : decodeMilliseconds[index] / decodeSteps[index];
            ov::genai::PerfMetrics metrics = handles[index]->get_perf_metrics();
            modelResult.requestLatencySeconds = std::chrono::duration<double>(completedAt[index] - start).count();
            modelResult.tokensPerSecond = modelResult.tokens / modelResult.requestLatencySeconds;
            modelResult.ttftMilliseconds = metrics.get_ttft().mean;
            modelResult.tpotMilliseconds = metrics.get_tpot().mean;
            aggregateTokens += modelResult.tokens;
        }
        result.aggregateTokensPerSecond = aggregateTokens / result.makespanSeconds;
        return result;
    }
};

double confidenceMultiplier(size_t sampleCount) {
    static constexpr std::array<double, 30> STUDENT_T_975 = {
        0.0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262,
        2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093,
        2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045};
    if (sampleCount < 2) {
        return 0.0;
    }
    if (sampleCount <= STUDENT_T_975.size()) {
        return STUDENT_T_975[sampleCount - 1];
    }
    return 1.96;
}

void printConfidenceInterval(const std::vector<double>& values) {
    if (values.empty()) {
        std::cout << ",,,0";
        return;
    }
    const double mean = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
    double squaredDifferenceSum = 0.0;
    for (double value : values) {
        squaredDifferenceSum += (value - mean) * (value - mean);
    }
    const double standardError = values.size() > 1 ? std::sqrt(squaredDifferenceSum / (values.size() - 1) / values.size()) : 0.0;
    const double margin = confidenceMultiplier(values.size()) * standardError;
    std::cout << ',' << mean << ',' << mean - margin << ',' << mean + margin << ',' << values.size();
}

void printSummary(const std::vector<RunResult>& results, Mode mode) {
    std::vector<double> makespans;
    std::vector<double> aggregateRates;
    std::array<std::vector<double>, 2> modelRates;
    std::array<std::vector<double>, 2> modelSteps;
    std::array<std::vector<double>, 2> prefillStepCounts;
    std::array<std::vector<double>, 2> decodeStepCounts;
    std::array<std::vector<double>, 2> prefillStepMilliseconds;
    std::array<std::vector<double>, 2> firstTokenStepMilliseconds;
    std::array<std::vector<double>, 2> decodeStepMilliseconds;
    std::array<std::vector<double>, 2> latencies;
    std::array<std::vector<double>, 2> ttfts;
    std::array<std::vector<double>, 2> tpots;
    for (const RunResult& result : results) {
        if (result.mode != mode) {
            continue;
        }
        makespans.push_back(result.makespanSeconds);
        aggregateRates.push_back(result.aggregateTokensPerSecond);
        for (size_t index = 0; index < result.models.size(); ++index) {
            const ModelResult& model = result.models[index];
            if (model.requestLatencySeconds == 0.0) {
                continue;
            }
            modelRates[index].push_back(model.tokensPerSecond);
            modelSteps[index].push_back(static_cast<double>(model.steps));
            prefillStepCounts[index].push_back(static_cast<double>(model.prefillSteps));
            decodeStepCounts[index].push_back(static_cast<double>(model.decodeSteps));
            prefillStepMilliseconds[index].push_back(model.meanPrefillStepMilliseconds);
            firstTokenStepMilliseconds[index].push_back(model.firstTokenStepMilliseconds);
            decodeStepMilliseconds[index].push_back(model.meanDecodeStepMilliseconds);
            latencies[index].push_back(model.requestLatencySeconds);
            ttfts[index].push_back(model.ttftMilliseconds);
            tpots[index].push_back(model.tpotMilliseconds);
        }
    }

    const auto printMetric = [mode](const char* metric, const std::vector<double>& values) {
        std::cout << "summary,," << modeName(mode) << ',' << metric;
        printConfidenceInterval(values);
        std::cout << '\n';
    };
    printMetric("makespan_seconds", makespans);
    printMetric("aggregate_tokens_per_second", aggregateRates);
    printMetric("model_a_tokens_per_second", modelRates[0]);
    printMetric("model_a_steps", modelSteps[0]);
    printMetric("model_a_prefill_steps", prefillStepCounts[0]);
    printMetric("model_a_mean_prefill_step_ms", prefillStepMilliseconds[0]);
    printMetric("model_a_first_token_step_ms", firstTokenStepMilliseconds[0]);
    printMetric("model_a_decode_steps", decodeStepCounts[0]);
    printMetric("model_a_mean_decode_step_ms", decodeStepMilliseconds[0]);
    printMetric("model_a_request_latency_seconds", latencies[0]);
    printMetric("model_a_ttft_ms", ttfts[0]);
    printMetric("model_a_tpot_ms", tpots[0]);
    printMetric("model_b_tokens_per_second", modelRates[1]);
    printMetric("model_b_steps", modelSteps[1]);
    printMetric("model_b_prefill_steps", prefillStepCounts[1]);
    printMetric("model_b_mean_prefill_step_ms", prefillStepMilliseconds[1]);
    printMetric("model_b_first_token_step_ms", firstTokenStepMilliseconds[1]);
    printMetric("model_b_decode_steps", decodeStepCounts[1]);
    printMetric("model_b_mean_decode_step_ms", decodeStepMilliseconds[1]);
    printMetric("model_b_request_latency_seconds", latencies[1]);
    printMetric("model_b_ttft_ms", ttfts[1]);
    printMetric("model_b_tpot_ms", tpots[1]);
}

enum class PairedMetric {
    MAKESPAN,
    AGGREGATE_RATE,
    MODEL_A_RATE,
    MODEL_A_LATENCY,
    MODEL_A_TTFT,
    MODEL_A_TPOT,
    MODEL_B_RATE,
    MODEL_B_LATENCY,
    MODEL_B_TTFT,
    MODEL_B_TPOT,
};

double metricValue(const RunResult& result, PairedMetric metric) {
    switch (metric) {
    case PairedMetric::MAKESPAN:
        return result.makespanSeconds;
    case PairedMetric::AGGREGATE_RATE:
        return result.aggregateTokensPerSecond;
    case PairedMetric::MODEL_A_RATE:
        return result.models[0].tokensPerSecond;
    case PairedMetric::MODEL_A_LATENCY:
        return result.models[0].requestLatencySeconds;
    case PairedMetric::MODEL_A_TTFT:
        return result.models[0].ttftMilliseconds;
    case PairedMetric::MODEL_A_TPOT:
        return result.models[0].tpotMilliseconds;
    case PairedMetric::MODEL_B_RATE:
        return result.models[1].tokensPerSecond;
    case PairedMetric::MODEL_B_LATENCY:
        return result.models[1].requestLatencySeconds;
    case PairedMetric::MODEL_B_TTFT:
        return result.models[1].ttftMilliseconds;
    case PairedMetric::MODEL_B_TPOT:
        return result.models[1].tpotMilliseconds;
    }
    throw std::logic_error("Unknown paired metric");
}

void printPairedDifference(const std::vector<RunResult>& results, size_t repetitions, const char* name, PairedMetric metric) {
    std::vector<double> differences;
    for (size_t repetition = 0; repetition < repetitions; ++repetition) {
        const RunResult* independent = nullptr;
        const RunResult* shared = nullptr;
        for (const RunResult& result : results) {
            if (result.repetition != repetition) {
                continue;
            }
            if (result.mode == Mode::INDEPENDENT) {
                independent = &result;
            } else if (result.mode == Mode::SHARED) {
                shared = &result;
            }
        }
        if (independent != nullptr && shared != nullptr) {
            differences.push_back(metricValue(*shared, metric) - metricValue(*independent, metric));
        }
    }
    std::cout << "paired_delta,,shared_minus_independent," << name;
    printConfidenceInterval(differences);
    std::cout << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4 || argc > 10) {
        std::cerr << "Usage: llm_device_benchmark MODEL_A MODEL_B DEVICE [REPETITIONS=10] [WARMUPS=2] [MAX_NEW_TOKENS=128] [SEED=1] [PROMPT_REPEATS=1] [MAX_NUM_BATCHED_TOKENS=512]\n";
        return 2;
    }

    try {
        const size_t repetitions = argc > 4 ? std::stoul(argv[4]) : 10;
        const size_t warmups = argc > 5 ? std::stoul(argv[5]) : 2;
        const uint32_t maxNewTokens = argc > 6 ? static_cast<uint32_t>(std::stoul(argv[6])) : 128;
        const uint32_t seed = argc > 7 ? static_cast<uint32_t>(std::stoul(argv[7])) : 1;
        const size_t promptRepeats = argc > 8 ? std::stoul(argv[8]) : 1;
        const size_t maxNumBatchedTokens = argc > 9 ? std::stoul(argv[9]) : 512;
        if (repetitions == 0 || maxNewTokens == 0 || promptRepeats == 0 || maxNumBatchedTokens == 0) {
            throw std::invalid_argument("Repetitions, max new tokens, prompt repeats, and max batched tokens must be positive");
        }

        std::cout << std::fixed << std::setprecision(4);
        std::cerr << "Loading both resident models on " << argv[3] << "; startup is excluded from measurements.\n";
        Benchmark benchmark(argv[1], argv[2], argv[3], maxNewTokens, promptRepeats, maxNumBatchedTokens);
        std::cerr << "Each pipeline uses one OpenVINO stream; prompt length is " << benchmark.inputTokenCount
              << " tokens and max_num_batched_tokens is " << maxNumBatchedTokens << ".\n";
        std::mt19937 random(seed);
        std::array<Mode, MODES.size()> order = MODES;

        for (size_t warmup = 0; warmup < warmups; ++warmup) {
            std::shuffle(order.begin(), order.end(), random);
            for (Mode mode : order) {
                benchmark.run(mode, warmup);
            }
        }

        std::cout << "record,repetition,mode,metric,value,ci95_low,ci95_high,n\n";
        std::vector<RunResult> results;
        results.reserve(repetitions * MODES.size());
        for (size_t repetition = 0; repetition < repetitions; ++repetition) {
            std::shuffle(order.begin(), order.end(), random);
            for (Mode mode : order) {
                results.push_back(benchmark.run(mode, repetition));
                const RunResult& result = results.back();
                const auto printRunMetric = [&result, repetition](const char* metric, double value) {
                    std::cout << "run," << repetition << ',' << modeName(result.mode) << ',' << metric << ',' << value << ",,,1\n";
                };
                printRunMetric("makespan_seconds", result.makespanSeconds);
                printRunMetric("aggregate_tokens_per_second", result.aggregateTokensPerSecond);
                for (size_t index = 0; index < result.models.size(); ++index) {
                    const std::string prefix = index == 0 ? "model_a_" : "model_b_";
                    const ModelResult& model = result.models[index];
                    if (model.requestLatencySeconds == 0.0) {
                        continue;
                    }
                    printRunMetric((prefix + "tokens").c_str(), static_cast<double>(model.tokens));
                    printRunMetric((prefix + "steps").c_str(), static_cast<double>(model.steps));
                    printRunMetric((prefix + "prefill_steps").c_str(), static_cast<double>(model.prefillSteps));
                    printRunMetric((prefix + "mean_prefill_step_ms").c_str(), model.meanPrefillStepMilliseconds);
                    printRunMetric((prefix + "first_token_step_ms").c_str(), model.firstTokenStepMilliseconds);
                    printRunMetric((prefix + "decode_steps").c_str(), static_cast<double>(model.decodeSteps));
                    printRunMetric((prefix + "mean_decode_step_ms").c_str(), model.meanDecodeStepMilliseconds);
                    printRunMetric((prefix + "tokens_per_second").c_str(), model.tokensPerSecond);
                    printRunMetric((prefix + "request_latency_seconds").c_str(), model.requestLatencySeconds);
                    printRunMetric((prefix + "ttft_ms").c_str(), model.ttftMilliseconds);
                    printRunMetric((prefix + "tpot_ms").c_str(), model.tpotMilliseconds);
                }
            }
        }
        for (Mode mode : MODES) {
            printSummary(results, mode);
        }
        printPairedDifference(results, repetitions, "makespan_seconds", PairedMetric::MAKESPAN);
        printPairedDifference(results, repetitions, "aggregate_tokens_per_second", PairedMetric::AGGREGATE_RATE);
        printPairedDifference(results, repetitions, "model_a_tokens_per_second", PairedMetric::MODEL_A_RATE);
        printPairedDifference(results, repetitions, "model_a_request_latency_seconds", PairedMetric::MODEL_A_LATENCY);
        printPairedDifference(results, repetitions, "model_a_ttft_ms", PairedMetric::MODEL_A_TTFT);
        printPairedDifference(results, repetitions, "model_a_tpot_ms", PairedMetric::MODEL_A_TPOT);
        printPairedDifference(results, repetitions, "model_b_tokens_per_second", PairedMetric::MODEL_B_RATE);
        printPairedDifference(results, repetitions, "model_b_request_latency_seconds", PairedMetric::MODEL_B_LATENCY);
        printPairedDifference(results, repetitions, "model_b_ttft_ms", PairedMetric::MODEL_B_TTFT);
        printPairedDifference(results, repetitions, "model_b_tpot_ms", PairedMetric::MODEL_B_TPOT);
    } catch (const std::exception& error) {
        std::cerr << "Benchmark failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}