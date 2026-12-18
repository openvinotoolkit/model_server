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
#include <gtest/gtest.h>
#include <string>

#include "src/llm/io_processing/utils.hpp"

using namespace ovms;

// ── basic hit / miss ─────────────────────────────────────────────────────────

TEST(FindInStringTest, FindsTargetOutsideAllQuoting) {
    EXPECT_EQ(findInStringRespectingSpecialChars("a, b, c", ",", 0), 1u);
}

TEST(FindInStringTest, ReturnsNposWhenNotFound) {
    EXPECT_EQ(findInStringRespectingSpecialChars("abc", ",", 0), std::string::npos);
}

TEST(FindInStringTest, RespectsStartPos) {
    EXPECT_EQ(findInStringRespectingSpecialChars("a, b, c", ",", 2), 4u);
}

// ── double-quote depth ───────────────────────────────────────────────────────

TEST(FindInStringTest, SkipsTargetInsideDoubleQuotes) {
    EXPECT_EQ(findInStringRespectingSpecialChars(R"("a, b", c)", ",", 0), 6u);
}

TEST(FindInStringTest, FindsTargetAfterClosingDoubleQuote) {
    EXPECT_EQ(findInStringRespectingSpecialChars(R"("abc", x)", ",", 0), 5u);
}

TEST(FindInStringTest, EscapedDoubleQuoteDoesNotCloseQuoting) {
    // \" inside a double-quoted string must not close it; comma is at 6.
    EXPECT_EQ(findInStringRespectingSpecialChars(R"("a\"b", c)", ",", 0), 6u);
}

TEST(FindInStringTest, EscapedBackslashBeforeQuoteClosesQuoting) {
    EXPECT_EQ(findInStringRespectingSpecialChars(R"("a\\", c)", ",", 0), 5u);
    EXPECT_EQ(findInStringRespectingSpecialChars(R"("a\\\"", c)", ",", 0), 7u);
}

TEST(FindInStringTest, SingleQuoteInsideDoubleQuoteIsIgnored) {
    // Single quotes inside "..." must not affect singleQuoteDepth; comma at 6.
    EXPECT_EQ(findInStringRespectingSpecialChars(R"("it's", b)", ",", 0), 6u);
}

// ── brace / bracket depth ────────────────────────────────────────────────────

TEST(FindInStringTest, SkipsTargetInsideBraces) {
    EXPECT_EQ(findInStringRespectingSpecialChars("{a, b}, c", ",", 0), 6u);
}

TEST(FindInStringTest, SkipsTargetInsideBrackets) {
    EXPECT_EQ(findInStringRespectingSpecialChars("[a, b], c", ",", 0), 6u);
}

TEST(FindInStringTest, SkipsNestedDepth) {
    // Comma inside inner [] still hidden; outer comma is the first one found.
    EXPECT_EQ(findInStringRespectingSpecialChars("[a, [b, c], d], e", ",", 0), 14u);
}

TEST(FindInStringTest, MixedBraceAndBracket) {
    EXPECT_EQ(findInStringRespectingSpecialChars("{[a, b]}, c", ",", 0), 8u);
}

// ── single-quote depth: opening ──────────────────────────────────────────────

TEST(FindInStringTest, SingleQuoteAtStringStartOpens) {
    // i == 0 → prevIsWord = false → quote opens; comma at 5.
    EXPECT_EQ(findInStringRespectingSpecialChars("'abc', 'def'", ",", 0), 5u);
}

TEST(FindInStringTest, SingleQuoteAfterNonWordOpens) {
    // Non-word char before the quote → opens; comma at 6 (starting at 1).
    EXPECT_EQ(findInStringRespectingSpecialChars("['abc', 'x']", ",", 1), 6u);
}

TEST(FindInStringTest, ApostropheInWordDoesNotOpen) {
    // Single quote between two word chars (it's) → not treated as opening quote.
    EXPECT_EQ(findInStringRespectingSpecialChars("it's a test, b", ",", 0), 11u);
}

// ── single-quote depth: closing ──────────────────────────────────────────────

TEST(FindInStringTest, SingleQuoteClosedBeforeDelimiter) {
    // Closing quote immediately followed by comma → singleQuoteDepth = 0.
    std::string input = "['hello', 'world']";
    size_t pos = findInStringRespectingSpecialChars(input, ",", 1);
    ASSERT_NE(pos, std::string::npos);
    EXPECT_EQ(input[pos], ',');
    EXPECT_EQ(pos, 8u);
}

TEST(FindInStringTest, SingleQuoteClosedBeforeColon) {
    // Closing quote followed by colon → closes; first comma is at 13.
    EXPECT_EQ(findInStringRespectingSpecialChars("{'key': 'val', 'k2': 'v2'}", ",", 1), 13u);
}

TEST(FindInStringTest, SingleQuoteClosedAtEndOfString) {
    // j == str.size() branch: quote closes but target is absent → npos.
    EXPECT_EQ(findInStringRespectingSpecialChars("'abc'", ",", 0), std::string::npos);
}

TEST(FindInStringTest, SingleQuoteNotClosedBeforeNonDelimiter) {
    // Closing quote followed by a regular letter → does NOT close; comma hidden.
    EXPECT_EQ(findInStringRespectingSpecialChars("'abc' z, b", ",", 0), std::string::npos);
}

TEST(FindInStringTest, ApostropheInWordNotClosingSingleQuote) {
    // prevIsWord && nextIsWord → treated as plain char inside quoted string.
    std::string input = "['it's the day', 'next']";
    size_t pos = findInStringRespectingSpecialChars(input, ",", 1);
    EXPECT_NE(pos, std::string::npos);
    EXPECT_GT(pos, 14u) << "comma found inside the single-quoted string";
}

TEST(FindInStringTest, PossessiveApostropheInWordNotClosingSingleQuote) {
    // Word char before apostrophe, non-word non-delimiter after → does not close.
    std::string input = "['Johns' car', 'other']";
    size_t pos = findInStringRespectingSpecialChars(input, ",", 1);
    EXPECT_NE(pos, std::string::npos);
    EXPECT_GT(pos, 12u) << "comma found inside the single-quoted string";
}

TEST(FindInStringTest, SingleQuoteClosedWithSpaceBeforeDelimiter) {
    // j skips whitespace before checking for delimiter; quote still closes.
    std::string input = "['abc'  , 'def']";
    size_t pos = findInStringRespectingSpecialChars(input, ",", 1);
    EXPECT_NE(pos, std::string::npos);
    EXPECT_EQ(input[pos], ',');
}

TEST(FindInStringTest, LeadingLetterApostropheValueDoesNotOpenOnClosingQuote) {
    EXPECT_EQ(findInStringRespectingSpecialChars("ignitionMode:s'START'}", "}", 0), 21u);
}

TEST(FindInStringTest, EqualsSignOpensSingleQuote) {
    // LFM2's key=value syntax: '=' must open a quote span too, so a comma inside the
    // value isn't mistaken for the argument separator.
    EXPECT_EQ(findInStringRespectingSpecialChars("location='Paris, France',unit='celsius'", ",", 0), 24u);
}

TEST(FindInStringTest, OpenParenOpensSingleQuoteFindsTrueBraceMatch) {
    // '(' must open a quote span too (closing already accepts ')'), protecting a brace inside
    // a function-call-style value so the true terminator - not the inner one - is found.
    EXPECT_EQ(findInStringRespectingSpecialChars("code:fn('a}b')}", "}", 0), 14u);
}

TEST(FindInStringTest, BraceInsideDoubleQuotesDoesNotDesyncTracking) {
    // A brace inside "..." must not affect braceDepth; comma after the closing quote is found.
    EXPECT_EQ(findInStringRespectingSpecialChars(R"("a}b", c)", ",", 0), 5u);
}

TEST(FindInStringTest, DoubleQuoteInsideSingleQuoteDoesNotDesyncTracking) {
    // A '"' inside a single-quoted value must not toggle quoteDepth; the true closing '}' is
    // found, not the one hidden inside the embedded "..." text.
    EXPECT_EQ(findInStringRespectingSpecialChars(R"(key:'say "hi}" now',next:1})", "}", 0), 26u);
}

TEST(FindInStringTest, WhitespacePrecedingSingleQuoteOpensSpan) {
    // A single quote preceded by whitespace (not one of the explicit boundary chars) must
    // still open - e.g. a Python code snippet's `return 'a,b'` - so the comma inside stays
    // protected and only the true argument-separating comma after it is found.
    EXPECT_EQ(findInStringRespectingSpecialChars("code:return 'a,b',next:1", ",", 0), 17u);
}

TEST(FindInStringTest, OperatorPrecedingSingleQuoteOpensSpan) {
    // Any non-word predecessor opens the span, not just a fixed punctuation whitelist - e.g. a
    // Python operator like '+' in x+'a,b' - so the comma inside stays protected.
    EXPECT_EQ(findInStringRespectingSpecialChars("code:x+'a,b',next:1", ",", 0), 12u);
}

TEST(FindInStringTest, OperatorFollowingClosingSingleQuoteClosesSpan) {
    // Any non-word follower closes the span, not just a fixed delimiter whitelist - e.g. a
    // Python operator like '+' right after 'a,b' in 'a,b'+y - so the real separating comma
    // after it is found, instead of the quote staying stuck open.
    EXPECT_EQ(findInStringRespectingSpecialChars("code:x+'a,b'+y,next:1", ",", 0), 14u);
}

// ── trimSurroundingQuotes: tag-attribute quote normalization (issue #4487) ───

TEST(TrimSurroundingQuotesTest, RemovesWrappingDoubleQuotes) {
    std::string name = R"("command")";
    trimSurroundingQuotes(name);
    EXPECT_EQ(name, "command");
}

TEST(TrimSurroundingQuotesTest, RemovesWrappingSingleQuotes) {
    std::string name = "'command'";
    trimSurroundingQuotes(name);
    EXPECT_EQ(name, "command");
}

TEST(TrimSurroundingQuotesTest, LeavesUnquotedNameByteIdentical) {
    std::string name = "command";
    trimSurroundingQuotes(name);
    EXPECT_EQ(name, "command");
}

TEST(TrimSurroundingQuotesTest, RemovesOnlyOneLevelOfQuoting) {
    // The inner pair is part of the value, so there is no unambiguous delimiter pair.
    std::string name = R"(""command"")";
    trimSurroundingQuotes(name);
    EXPECT_EQ(name, R"(""command"")");
}

TEST(TrimSurroundingQuotesTest, KeepsOtherQuoteCharacterInsideThePair) {
    std::string name = R"("it's")";
    trimSurroundingQuotes(name);
    EXPECT_EQ(name, "it's");
}

TEST(TrimSurroundingQuotesTest, LeavesInternalQuoteUntouched) {
    // A quote between the ends is a regular character, not a delimiter.
    std::string name = R"(arg"1)";
    trimSurroundingQuotes(name);
    EXPECT_EQ(name, R"(arg"1)");
}

TEST(TrimSurroundingQuotesTest, DoesNotJoinTwoSeparatelyQuotedTokens) {
    // Stripping here would silently merge two quoted tokens into one value.
    std::string name = R"("a" "b")";
    trimSurroundingQuotes(name);
    EXPECT_EQ(name, R"("a" "b")");
}

TEST(TrimSurroundingQuotesTest, LeavesUnmatchedLeadingQuote) {
    // Deliberately out of scope: an unpaired quote is not a delimiter pair, and the parser
    // cannot tell a dropped closing quote from a value that starts with a quote.
    std::string name = R"("command)";
    trimSurroundingQuotes(name);
    EXPECT_EQ(name, R"("command)");
}

TEST(TrimSurroundingQuotesTest, LeavesUnmatchedTrailingQuote) {
    std::string name = R"(command")";
    trimSurroundingQuotes(name);
    EXPECT_EQ(name, R"(command")");
}

TEST(TrimSurroundingQuotesTest, LeavesMismatchedQuoteCharacters) {
    std::string name = R"("command')";
    trimSurroundingQuotes(name);
    EXPECT_EQ(name, R"("command')");
}

TEST(TrimSurroundingQuotesTest, LeavesEmptyAndSingleCharacterInputUntouched) {
    std::string empty;
    trimSurroundingQuotes(empty);
    EXPECT_EQ(empty, "");
    std::string lone = R"(")";
    trimSurroundingQuotes(lone);
    EXPECT_EQ(lone, R"(")");
}

TEST(TrimSurroundingQuotesTest, EmptyQuotedValueBecomesEmpty) {
    // Matches what an unquoted empty attribute (<parameter=>) already yields today.
    std::string name = R"("")";
    trimSurroundingQuotes(name);
    EXPECT_EQ(name, "");
}
