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
#include "ovms_text_streamer.hpp"

#include <algorithm>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>

#include <openvino/core/except.hpp>

#include "../logging.hpp"

namespace {
// Matches GenAI's is_incomplete() in text_streamer.cpp.
// The tokenizer outputs U+FFFD (\xef\xbf\xbd) as a 3-byte replacement
// character when the token cache ends with an incomplete multibyte sequence.
bool is_incomplete(const std::string& text) {
    constexpr char replacement[] = "\xef\xbf\xbd";
    return text.size() >= 3 && text.compare(text.size() - 3, 3, replacement) == 0;
}
}  // namespace

namespace ovms {

void GeneratedTokensBuffer::push(int64_t tokenId, std::optional<float> logprob) {
    tokenIds.push_back(tokenId);
    decodedLengths.push_back(-1);
    if (logprob.has_value()) {
        if (!logprobs.has_value())
            logprobs.emplace();
        logprobs->push_back(*logprob);
    }
}

void GeneratedTokensBuffer::setLastDecodedLength(int64_t decodedLength) {
    decodedLengths.back() = decodedLength;
}

GeneratedTokensBuffer GeneratedTokensBuffer::splitAt(size_t index) {
    const auto offset = static_cast<std::ptrdiff_t>(index);
    GeneratedTokensBuffer tail;
    tail.tokenIds.assign(tokenIds.begin() + offset, tokenIds.end());
    tail.decodedLengths.assign(decodedLengths.begin() + offset, decodedLengths.end());
    tokenIds.resize(index);
    decodedLengths.resize(index);
    if (logprobs.has_value()) {
        tail.logprobs.emplace(logprobs->begin() + offset, logprobs->end());
        logprobs->resize(index);
    }
    return tail;
}

void GeneratedTokensBuffer::clear() {
    tokenIds.clear();
    decodedLengths.clear();
    if (logprobs.has_value())
        logprobs->clear();
}

std::optional<float> GeneratedTokensBuffer::logprob(size_t index) const {
    if (!logprobs.has_value())
        return std::nullopt;
    return (*logprobs)[index];
}

size_t GeneratedTokensBuffer::countThrough(size_t textLength) const {
    if (textLength == 0)
        return 0;
    // Complete decoded lengths are non-decreasing; scanning from the back stays short
    // because only the delayed and incomplete-UTF-8 tail exceeds the printed length.
    for (size_t count = decodedLengths.size(); count > 0; --count) {
        const int64_t decodedLength = decodedLengths[count - 1];
        if (decodedLength < 0 || static_cast<size_t>(decodedLength) > textLength)
            continue;
        // Step back over tokens that added no text to the one that produced this length.
        while (count > 1 && decodedLengths[count - 2] == decodedLength)
            --count;
        return count;
    }
    return 0;
}

// No-op callback passed to the base TextStreamer constructor.
// OVMSTextStreamer overrides write(int64_t) and end() completely, so the base
// callback is never invoked through the normal TextStreamer code path.
static ov::genai::StreamingStatus noop_string_callback(std::string) {
    return ov::genai::StreamingStatus::RUNNING;
}

OVMSTextStreamer::OVMSTextStreamer(
    const ov::genai::Tokenizer& tokenizer,
    std::shared_ptr<OutputParser> output_parser,
    bool tools_available,
    Callback callback,
    const ov::AnyMap& decode_params) :
    ov::genai::TextStreamer(tokenizer, noop_string_callback, decode_params),
    m_output_parser(output_parser),
    m_tools_available(tools_available),
    m_callback(std::move(callback)) {
    // Extract user's skip_special_tokens preference from decode_params.
    // The OV any-map stores it as a bool under the canonical key name.
    auto it = decode_params.find(ov::genai::skip_special_tokens.name());
    if (it != decode_params.end()) {
        try {
            // skip_special_tokens=true means we DON'T want special tokens.
            const bool skip_special = it->second.as<bool>();
            m_user_wants_special = !skip_special;
        } catch (...) {
        }
    }
    // Sync m_additional_detokenization_params with the parser's initial phase requirements.
    apply_decode_params(m_output_parser
                            ? m_output_parser->needSpecialTokensForCurrentDecode(m_user_wants_special)
                            : m_user_wants_special);
}

void OVMSTextStreamer::apply_decode_params(bool decode_special_tokens) {
    m_additional_detokenization_params[ov::genai::skip_special_tokens.name()] = !decode_special_tokens;
    m_decode_special_tokens = decode_special_tokens;
}

void OVMSTextStreamer::reset_buffer(const std::string& buffer_text) {
    if (m_buffer.hasLogprobs()) {
        auto unflushed = collect_chunk_logprobs(buffer_text, m_printed_len, /*include_all_tokens=*/true);
        m_unattached_logprobs.insert(m_unattached_logprobs.end(), std::make_move_iterator(unflushed.begin()), std::make_move_iterator(unflushed.end()));
    }
    m_buffer.clear();
    m_printed_len = 0;
}

std::optional<ov::genai::StreamingStatus> OVMSTextStreamer::handle_decoding_params_change(int64_t token, std::optional<float> logprob) {
    if (m_output_parser && !m_decode_special_tokens) {
        const std::string startTag = m_output_parser->getPhaseStartTagForToken(token, m_tools_available);
        if (!startTag.empty()) {
            // Flush pending text with the current mode, then immediately flush the start
            // tag so the phase switches before the next token's mode check fires.
            std::string pending;
            if (!m_buffer.empty()) {
                pending = m_tokenizer.decode(m_buffer.getTokenIds(), m_additional_detokenization_params);
                if (pending.size() > m_printed_len) {
                    const auto s = flush_chunk(pending, pending.size(), ov::genai::GenerationFinishReason::NONE);
                    if (s != ov::genai::StreamingStatus::RUNNING)
                        return s;
                }
            }
            reset_buffer(pending);
            m_buffer.push(token, logprob);
            m_buffer.setLastDecodedLength(static_cast<int64_t>(startTag.size()));
            const auto s = flush_chunk(startTag, startTag.size(), ov::genai::GenerationFinishReason::NONE);
            reset_buffer(startTag);
            apply_decode_params(m_output_parser->needSpecialTokensForCurrentDecode(m_user_wants_special));
            if (s != ov::genai::StreamingStatus::RUNNING)
                return s;
            return ov::genai::StreamingStatus::RUNNING;
        }
    }

    if (m_output_parser) {
        const bool decode_with_special_tokens = m_output_parser->needSpecialTokensForCurrentDecode(m_user_wants_special);
        if (decode_with_special_tokens != m_decode_special_tokens) {
            std::string text;
            if (!m_buffer.empty()) {
                text = m_tokenizer.decode(m_buffer.getTokenIds(), m_additional_detokenization_params);
                if (text.size() > m_printed_len) {
                    const auto s = flush_chunk(text, text.size(), ov::genai::GenerationFinishReason::NONE);
                    if (s != ov::genai::StreamingStatus::RUNNING)
                        return s;
                }
            }
            reset_buffer(text);
            apply_decode_params(decode_with_special_tokens);
        }
    }

    return std::nullopt;
}

ov::genai::StreamingStatus OVMSTextStreamer::write(int64_t token) {
    if (llm_calculator_logger->should_log(spdlog::level::trace))
        m_all_tokens.push_back(token);

    return write(token, /*immediate_flush=*/false, std::nullopt);
}

ov::genai::StreamingStatus OVMSTextStreamer::write(const std::vector<int64_t>& tokens) {
    ov::genai::StreamingStatus status = ov::genai::StreamingStatus::RUNNING;
    for (const int64_t token : tokens) {
        status = write(token);
        if (status != ov::genai::StreamingStatus::RUNNING) {
            return status;
        }
    }
    return status;
}

ov::genai::StreamingStatus OVMSTextStreamer::write(const std::vector<int64_t>& tokens, const std::vector<float>& logprobs) {
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (llm_calculator_logger->should_log(spdlog::level::trace))
            m_all_tokens.push_back(tokens[i]);
        const auto status = write(tokens[i], /*immediate_flush=*/false, logprobs[i]);
        if (status != ov::genai::StreamingStatus::RUNNING) {
            return status;
        }
    }
    return ov::genai::StreamingStatus::RUNNING;
}

ov::genai::StreamingStatus OVMSTextStreamer::write(int64_t token, bool immediate_flush, std::optional<float> logprob) {
    if (const auto status = handle_decoding_params_change(token, logprob))
        return *status;

    m_buffer.push(token, logprob);
    const std::string text = m_tokenizer.decode(m_buffer.getTokenIds(), m_additional_detokenization_params);
    m_buffer.setLastDecodedLength(static_cast<int64_t>(text.size()));

    // 1. Newline flush: emit everything and reset.
    if (!text.empty() && text.back() == '\n' && text.size() > m_printed_len) {
        const auto status = flush_chunk(text, text.size(), ov::genai::GenerationFinishReason::NONE);
        reset_buffer(text);
        return status;
    }

    // 2. Incomplete UTF-8: decoded text ends with the Unicode replacement character
    //    (U+FFFD, \xef\xbf\xbd) — the tokenizer's signal for a partial multibyte
    //    sequence. Mark this slot as -1 so the delay check skips it.
    if (is_incomplete(text)) {
        m_buffer.setLastDecodedLength(-1);
        return ov::genai::StreamingStatus::RUNNING;
    }

    if (immediate_flush) {
        // Flush this token's contribution immediately (no delay).
        if (text.size() > m_printed_len) {
            return flush_chunk(text, text.size(), ov::genai::GenerationFinishReason::NONE);
        }
        return ov::genai::StreamingStatus::RUNNING;
    }

    // 3. Delay buffer: need at least DELAY_N_TOKENS entries before flushing.
    const size_t n = m_buffer.size();
    if (n < DELAY_N_TOKENS) {
        return ov::genai::StreamingStatus::RUNNING;
    }

    // Flush up to the decoded length DELAY_N_TOKENS positions from the end.
    const int64_t print_until_len = m_buffer.getDecodedLengths()[n - DELAY_N_TOKENS];
    if (print_until_len <= 0 || static_cast<size_t>(print_until_len) <= m_printed_len) {
        return ov::genai::StreamingStatus::RUNNING;
    }

    return flush_chunk(text, static_cast<size_t>(print_until_len),
        ov::genai::GenerationFinishReason::NONE);
}

void OVMSTextStreamer::end() {
    if (llm_calculator_logger->should_log(spdlog::level::trace) && !m_all_tokens.empty()) {
        const ov::AnyMap no_skip_params{{ov::genai::skip_special_tokens.name(), false}};
        const std::string full_decode = m_tokenizer.decode(m_all_tokens, no_skip_params);
        std::string token_ids;
        token_ids.reserve(m_all_tokens.size() * 7);
        for (size_t i = 0; i < m_all_tokens.size(); ++i) {
            if (i > 0)
                token_ids += ", ";
            token_ids += std::to_string(m_all_tokens[i]);
        }
        SPDLOG_LOGGER_TRACE(llm_calculator_logger,
            "OVMSTextStreamer: {} tokens generated; full decode (skip_special=false): \"{}\"; ids: [{}]",
            m_all_tokens.size(), full_decode, token_ids);
    }

    // Tokens through the one that completed m_printed_len were flushed by write(); they stay in
    // the buffer as BPE decode context for the remaining tokens replayed below.
    GeneratedTokensBuffer unprinted = m_buffer.splitAt(m_buffer.countThrough(m_printed_len));
    // m_printed_len is intentionally kept as-is: it points to the end of the
    // already-printed portion of the current buffer so the replay flush starts
    // at the right offset.

    for (size_t i = 0; i < unprinted.size(); ++i) {
        const auto status = write(unprinted.getTokenIds()[i], /*immediate_flush=*/true, unprinted.logprob(i));
        if (status != ov::genai::StreamingStatus::RUNNING) {
            break;  // cancelled mid-drain; still deliver the STOP signal below
        }
    }

    // Always deliver the STOP signal so parsers that rely on finishReason==STOP
    // for cleanup receive it (e.g. hasPendingState flush in Lfm2ToolParser,
    // argument string finalisation in Hermes3ToolParser).
    const std::string final_text = m_buffer.empty()
                                       ? std::string{}
                                       : m_tokenizer.decode(m_buffer.getTokenIds(), m_additional_detokenization_params);
    flush_chunk(final_text, m_printed_len, ov::genai::GenerationFinishReason::STOP);

    m_buffer.clear();
    m_unattached_logprobs.clear();
    m_printed_len = 0;
}

// -----------------------------------------------------------------------------
// flush_chunk — compute token slice, call OutputParser::parseChunk, fire callback
//
// Token slice computation mirrors ov::genai::TextParserStreamer::write(string):
//   first_idx = upper_bound(decoded lengths, m_printed_len)
//   last_idx  = upper_bound(decoded lengths, chunk_end)
//
// The resulting tokens sub-vector is passed to OutputParser::parseChunk alongside
// the decoded text chunk.
//
// Callback is always fired when:
//   - parseChunk returns a non-nullopt Document, OR
//   - finish_reason != NONE (ensures finish_reason chunk is always emitted even
//     when the parser produces no final delta, e.g. after a completed tool call).
// When no Document is available for a STOP flush, an empty Document{} is passed.
// -----------------------------------------------------------------------------
ov::genai::StreamingStatus OVMSTextStreamer::flush_chunk(
    const std::string& buffer_text,
    size_t chunk_end,
    ov::genai::GenerationFinishReason finish_reason) {
    const std::string chunk{buffer_text.data() + m_printed_len, chunk_end - m_printed_len};
    const bool isLast = (finish_reason != ov::genai::GenerationFinishReason::NONE);
    if (m_buffer.hasLogprobs()) {
        auto chunkLogprobs = collect_chunk_logprobs(buffer_text, chunk_end, isLast);
        m_unattached_logprobs.insert(m_unattached_logprobs.end(), std::make_move_iterator(chunkLogprobs.begin()), std::make_move_iterator(chunkLogprobs.end()));
    }

    // Token slice: tokens whose decoded positions fall in (m_printed_len, chunk_end].
    std::vector<int64_t> tokens;
    if (m_output_parser) {
        const auto& decoded_lengths = m_buffer.getDecodedLengths();
        const auto first_it = std::upper_bound(
            decoded_lengths.begin(), decoded_lengths.end(),
            static_cast<int64_t>(m_printed_len));
        const auto last_it = std::upper_bound(
            decoded_lengths.begin(), decoded_lengths.end(),
            static_cast<int64_t>(chunk_end));
        const auto first_idx = first_it - decoded_lengths.begin();
        const auto last_idx = last_it - decoded_lengths.begin();
        tokens.assign(m_buffer.getTokenIds().begin() + first_idx, m_buffer.getTokenIds().begin() + last_idx);
    }

    m_printed_len = chunk_end;

    std::optional<Delta> delta;
    if (m_output_parser != nullptr) {
        try {
            delta = m_output_parser->parseChunk(chunk, tokens, m_tools_available, finish_reason);
        } catch (const std::exception& e) {
            SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Output parser failed, cancelling generation: {}", e.what());
            if (!m_had_parser_error) {
                m_had_parser_error = true;
                m_parser_error_message = e.what();
            }
            m_callback(FinishDelta{}, true);
            return ov::genai::StreamingStatus::CANCEL;
        }
    } else if (!chunk.empty()) {
        delta = ContentDelta{chunk};
    }

    // Logprobs accumulated while the parser produced no delta travel with the next delta of any
    // kind; the final flush emits leftovers in a text-less ContentDelta.
    if (!delta.has_value() && isLast && !m_unattached_logprobs.empty())
        delta = ContentDelta{};
    if (delta.has_value() && !m_unattached_logprobs.empty()) {
        if (auto* deltaLogprobs = getDeltaLogprobs(*delta)) {
            // Parsers rewrite text, so token offsets cannot be mapped into the delta text.
            if (m_output_parser) {
                for (auto& entry : m_unattached_logprobs)
                    entry.byteOffset = 0;
            }
            *deltaLogprobs = std::move(m_unattached_logprobs);
            m_unattached_logprobs.clear();
        }
    }

    if (delta.has_value()) {
        return m_callback(std::move(*delta), isLast);
    }
    if (isLast) {
        // Parser produced no delta for the final flush (e.g. generation ended on a
        // special token the parser absorbed). Fire the callback with FinishDelta so
        // the caller can emit the finish_reason chunk.
        return m_callback(FinishDelta{}, true);
    }
    return ov::genai::StreamingStatus::RUNNING;
}

// Emits logprobs of tokens flushed in this chunk: from the token after the one that completed
// m_printed_len through the one that completes chunk_end. Tokens adding no text (e.g. skipped
// special tokens) are emitted with the next text; trailing ones only with include_all_tokens.
//
// Tokens are processed in groups. A group is the shortest run of tokens that decodes to
// complete UTF-8 text: usually a single token, but a multibyte character split across
// tokens forms one group (preceding tokens are marked with decoded length -1).
// All tokens of a group share the group's byte offset.
std::vector<TokenLogprob> OVMSTextStreamer::collect_chunk_logprobs(const std::string& buffer_text, size_t chunk_end, bool include_all_tokens) const {
    std::vector<TokenLogprob> chunkLogprobs;
    const auto& decodedLengths = m_buffer.getDecodedLengths();
    const size_t chunkTokensEnd = include_all_tokens ? m_buffer.size() : m_buffer.countThrough(chunk_end);
    size_t groupBegin = m_buffer.countThrough(m_printed_len);
    size_t groupTextBegin = m_printed_len;
    auto appendGroup = [&](size_t groupEnd, size_t groupTextEnd) {
        const std::string_view groupText{buffer_text.data() + groupTextBegin, groupTextEnd - groupTextBegin};
        auto groupLogprobs = create_group_logprobs(groupBegin, groupEnd, groupText, groupTextBegin - m_printed_len);
        chunkLogprobs.insert(chunkLogprobs.end(), std::make_move_iterator(groupLogprobs.begin()), std::make_move_iterator(groupLogprobs.end()));
        groupBegin = groupEnd;
        groupTextBegin = groupTextEnd;
    };
    for (size_t groupLast = groupBegin; groupLast < chunkTokensEnd; ++groupLast) {
        if (decodedLengths[groupLast] < 0)
            continue;  // incomplete UTF-8: the group continues with the next token
        appendGroup(groupLast + 1, std::clamp(static_cast<size_t>(decodedLengths[groupLast]), groupTextBegin, chunk_end));
    }
    // Only with include_all_tokens: tokens left in an incomplete UTF-8 sequence, whose text is never emitted.
    if (groupBegin < chunkTokensEnd)
        appendGroup(chunkTokensEnd, groupTextBegin);
    return chunkLogprobs;
}

// Returns one entry per token in [groupBegin, groupEnd).
std::vector<TokenLogprob> OVMSTextStreamer::create_group_logprobs(size_t groupBegin, size_t groupEnd,
    std::string_view groupText, size_t byteOffset) const {
    std::vector<TokenLogprob> groupLogprobs;
    groupLogprobs.reserve(groupEnd - groupBegin);
    std::vector<std::string> tokenBytes;
    if (groupEnd - groupBegin > 1 && !groupText.empty())
        tokenBytes = recover_group_token_bytes(groupBegin, groupEnd, groupText);
    for (size_t index = groupBegin; index < groupEnd; ++index) {
        TokenLogprob entry{m_buffer.getTokenIds()[index], *m_buffer.logprob(index), byteOffset};
        if (!tokenBytes.empty())
            entry.bytes = std::move(tokenBytes[index - groupBegin]);
        groupLogprobs.push_back(std::move(entry));
    }
    return groupLogprobs;
}

// Tokens of a split multibyte character cannot be decoded individually, so their raw bytes
// are taken from the vocabulary. Returns one entry per token, or empty when the vocabulary
// bytes do not concatenate to groupText.
std::vector<std::string> OVMSTextStreamer::recover_group_token_bytes(size_t groupBegin, size_t groupEnd, std::string_view groupText) const {
    try {
        const auto& vocab = m_tokenizer.get_vocab_vector();
        std::vector<std::string> tokenBytes;
        std::string concatenated;
        for (size_t index = groupBegin; index < groupEnd; ++index) {
            const int64_t tokenId = m_buffer.getTokenIds()[index];
            if (tokenId < 0 || static_cast<size_t>(tokenId) >= vocab.size()) {
                SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Cannot recover bytes for streamed logprobs: token {} outside vocabulary", tokenId);
                return {};
            }
            tokenBytes.push_back(vocab[static_cast<size_t>(tokenId)]);
            concatenated += tokenBytes.back();
        }
        if (concatenated != groupText) {
            SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Cannot align streamed token bytes with decoded text");
            return {};
        }
        return tokenBytes;
    } catch (const ov::Exception& e) {
        SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Cannot recover bytes for streamed logprobs: {}", e.what());
        return {};
    }
}

}  // namespace ovms
