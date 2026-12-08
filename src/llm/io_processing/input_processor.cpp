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

#include "input_processor.hpp"

#include <chrono>
#include <memory>
#include <typeinfo>
#include <utility>
#include <variant>
#include <vector>

#include "../../config.hpp"
#include "../../logging.hpp"
#include "base_input_processor.hpp"
#include "input_processors/chat_template_processor.hpp"
#include "input_processors/empty_content_array_normalization_processor.hpp"
#include "input_processors/empty_tool_calls_array_removing_processor.hpp"
#include "input_processors/image_decoding_processor.hpp"
#include "input_processors/video_frames_processor.hpp"
#include "input_processors/audio_decoding_processor.hpp"
#include "input_processors/chat_template_adapter.hpp"
#include "input_processors/raw_prompt_extractor.hpp"
#include "input_processors/speech_to_text_prompt_to_chat_history_processor.hpp"
#include "input_processors/text_content_normalization_processor.hpp"
#include "input_processors/tokenization_processor.hpp"

namespace ovms {

InputProcessor::InputProcessor(InputProcessorContext& context) :
    context(context) {}

absl::StatusOr<PipelineInput> InputProcessor::process(TextGenerationRequest request) {
    PipelineInput pipelineInput;
    std::vector<std::unique_ptr<BaseInputProcessor>> processors;
    const bool isChatPath = std::holds_alternative<ov::genai::ChatHistory>(request.input);
    // Chat template already adds special tokens; completions path needs them added by the tokenizer.
    const bool addSpecialTokens = !isChatPath;

    if (isChatPath) {
        // Normalize empty content arrays to null before any content-aware processor runs.
        processors.emplace_back(std::make_unique<EmptyContentArrayNormalizationProcessor>());

        // Remove empty tool_calls arrays to avoid adding empty tool calls to the input prompt.
        processors.emplace_back(std::make_unique<EmptyToolCallsArrayRemovingProcessor>());

        if (context.config.visionInputConfig.has_value()) {
            const auto& settings = Config::instance().getServerSettings();
            processors.emplace_back(std::make_unique<ImageDecodingProcessor>(
                settings.allowedLocalMediaPath,
                settings.allowedMediaDomains));
            processors.emplace_back(std::make_unique<VideoFramesProcessor>(
                settings.allowedLocalMediaPath,
                settings.allowedMediaDomains,
                context.config.visionInputConfig->videoFps,
                context.config.visionInputConfig->videoMaxFrames));
        }

        if (context.config.audioInputConfig.has_value()) {
            processors.emplace_back(std::make_unique<AudioDecodingProcessor>(
                context.config.audioInputConfig->resamplingRequired));
        }
        processors.emplace_back(std::make_unique<TextContentNormalizationProcessor>());

        if (context.chatTemplateCaps.needsWorkarounds()) {
            processors.emplace_back(std::make_unique<ChatTemplateAdapter>(context.chatTemplateCaps));
        }

        processors.emplace_back(std::make_unique<ChatTemplateProcessor>(
            context.tokenizer,
            context.templateProcessor));
    } else {
        processors.emplace_back(std::make_unique<RawPromptExtractor>());
    }

    // TokenizationProcessor runs for all paths:
    // - LM: provides inputIds for inference.
    // - VLM: provides inputIds for usage statistics and max-length checks
    //   (the VLM pipeline tokenizes internally; inputIds is not passed to it).
    if (!context.config.visionInputConfig.has_value() || isChatPath) {
        processors.emplace_back(std::make_unique<TokenizationProcessor>(
            context.tokenizer, addSpecialTokens));
    }

    for (auto& processor : processors) {
        if (llm_calculator_logger->should_log(spdlog::level::trace)) {
            SPDLOG_LOGGER_TRACE(llm_calculator_logger, "InputProcessor: executing {}", typeid(*processor).name());
        }
        if (llm_calculator_logger->should_log(spdlog::level::debug)) {
            const auto start = std::chrono::steady_clock::now();
            auto status = processor->process(request, pipelineInput);
            const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - start);
            SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "InputProcessor: {} took {} us",
                typeid(*processor).name(), elapsed.count());
            if (!status.ok()) {
                return status;
            }
        } else {
            auto status = processor->process(request, pipelineInput);
            if (!status.ok()) {
                return status;
            }
        }
    }
    return pipelineInput;
}

absl::StatusOr<PipelineInput> InputProcessor::process(SpeechToTextRequest request) {
    if (!context.config.audioInputConfig.has_value()) {
        return absl::InvalidArgumentError("This servable does not support audio input");
    }

    PipelineInput pipelineInput;
    // Keep this endpoint-specific chain explicit; revisit shared preparation in a follow-up PR.
    std::vector<std::unique_ptr<BaseSpeechToTextInputProcessor>> processors;
    processors.emplace_back(std::make_unique<SpeechToTextPromptToChatHistoryProcessor>());
    processors.emplace_back(std::make_unique<AudioDecodingProcessor>(context.config.audioInputConfig->resamplingRequired));
    processors.emplace_back(std::make_unique<ChatTemplateProcessor>(context.tokenizer, context.templateProcessor));
    processors.emplace_back(std::make_unique<TokenizationProcessor>(context.tokenizer, false));

    for (auto& processor : processors) {
        if (llm_calculator_logger->should_log(spdlog::level::trace)) {
            SPDLOG_LOGGER_TRACE(llm_calculator_logger, "InputProcessor: executing {}", typeid(*processor).name());
        }
        if (llm_calculator_logger->should_log(spdlog::level::debug)) {
            const auto start = std::chrono::steady_clock::now();
            auto status = processor->process(request, pipelineInput);
            const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - start);
            SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "InputProcessor: {} took {} us",
                typeid(*processor).name(), elapsed.count());
            if (!status.ok()) {
                return status;
            }
        } else {
            auto status = processor->process(request, pipelineInput);
            if (!status.ok()) {
                return status;
            }
        }
    }
    return pipelineInput;
}

}  // namespace ovms
