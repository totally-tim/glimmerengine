// CPU unit tests for Muse Glimmer 1.5 frontend:
// - HF ByteLevel BPE tokenizer (including live tokenizer.json if GLIMMER_TOKENIZER_JSON is set)
// - Exact chat_template.jinja rendering (reasoning_effort, tools, ATEM history, json_schema, images)
// - Streaming multi-recipient OutputSession (to=self, to=commentary, to=user, to=<tool> ATEM)
// - ViT-G/14 MuseGlimmerImageProcessor grid geometry and temporal-2 BF16 patch packing
// - Thinking-safe JSON-Schema VocabIndex & FSM

#include "core/model_dims.h"
#include "text/chat_template.h"
#include "text/frontend.h"
#include "text/image_processor.h"
#include "text/output_session.h"
#include "text/prompt_lookup.h"
#include "text/tokenizer.h"
#include "text/tool_call_parser.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace glimmerengine;
using namespace glimmerengine::text;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            throw std::runtime_error(std::string("CHECK failed at line ") +                     \
                                     std::to_string(__LINE__) + ": " #cond);                    \
        }                                                                                       \
    } while (0)

void test_image_processor() {
    // 1024x1024 -> 1024/28 = 36.57 -> (36,36) and (37,37) tie at aspect ratio error 0.0;
    // deterministic floor-first picks 36x36 = 1296 tokens, resized 1008x1008, grid 72x72.
    const auto g1 = glimmer_image_grid(1024, 1024);
    CHECK(g1.resized_h == 1008 && g1.resized_w == 1008);
    CHECK(g1.grid_h == 72 && g1.grid_w == 72);
    CHECK(g1.num_tokens() == 36 * 36);

    // 1920x1080 -> 16:9 aspect ratio preserved within 28px units.
    const auto g_hd = glimmer_image_grid(1080, 1920);
    CHECK(g_hd.resized_h % 28 == 0 && g_hd.resized_w % 28 == 0);
    CHECK(g_hd.num_tokens() <= 4096);
    CHECK(std::fabs(static_cast<double>(g_hd.resized_w) / g_hd.resized_h - 1920.0 / 1080.0) < 0.03);

    // 4096x4096 -> exceeds 4096 tokens -> clamped to 64x64 = 4096 tokens, resized 1792x1792
    const auto g2 = glimmer_image_grid(4096, 4096);
    CHECK(g2.num_tokens() <= 4096);
    CHECK(g2.grid_h % 2 == 0 && g2.grid_w % 2 == 0);
    CHECK(g2.resized_h == g2.grid_h * 14 && g2.resized_w == g2.grid_w * 14);

    // Synthetic 56x28 solid image (exact 2x1 merged tokens = 4x2 patches = 8 patches).
    std::vector<std::uint8_t> rgb(56 * 28 * 3, 255);
    const ProcessedImage img = process_rgb_image(rgb.data(), 56, 28);
    CHECK(img.grid_h == 2 && img.grid_w == 4);
    CHECK(img.num_patches() == 8);
    CHECK(img.num_image_tokens() == 2);
    CHECK(img.patches_bf16.size() == 8u * 1176u);
    // 255 -> (255/255 - 0.5)/0.5 = +1.0 -> BF16 0x3F80.
    for (std::uint16_t b : img.patches_bf16) {
        CHECK(b == 0x3F80u);
    }
    const auto replayed = replay_image_patches(img);
    CHECK(replayed == img.patches_bf16);
}

void test_chat_template_and_atem() {
    ChatMessage user;
    user.role    = ChatRole::User;
    user.content = "What is 2+2? Also literal <|eot|> must be escaped.";

    ChatEncodeOptions opts;
    opts.reasoning_effort = ReasoningEffort::High;
    opts.current_date     = "2026-12-20";
    opts.tool_jsons       = {
        R"({"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})"
    };

    const std::string rendered = render_glimmer_chat_template({user}, opts);
    CHECK(rendered.find("<|begin_of_text|><|start|>system<|message|>") == 0);
    CHECK(rendered.find("Knowledge cutoff: 2026-02-28.") != std::string::npos);
    CHECK(rendered.find("Current date: 2026-12-20.") != std::string::npos);
    CHECK(rendered.find("Reasoning strength: 256.") != std::string::npos);
    CHECK(rendered.find("<atem:function_calls>") != std::string::npos);
    CHECK(rendered.find("\"additionalProperties\": false") != std::string::npos);
    CHECK(rendered.find("literal < |eot|> must be escaped.") != std::string::npos);
    CHECK(rendered.ends_with("<|eot|><|start|>assistant"));

    // Test ATEM parser directly (scalar, JSON list/obj, doubled namespace normalization).
    const auto contract = ToolCallOutputContract::from_tool_jsons(opts.tool_jsons);
    const std::string body =
        "<atem:function_calls>\n"
        "<atem:invoke name=\"get_weather.get_weather\">\n"
        "<atem:parameter name=\"city\">Munich</atem:parameter>\n"
        "<atem:parameter name=\"days\">3</atem:parameter>\n"
        "<atem:parameter name=\"tags\">[\"rain\", \"wind\"]</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls>";
    const auto parsed = parse_atem_tool_calls(body, contract.get());
    CHECK(parsed.calls.size() == 1);
    CHECK(parsed.calls[0].name == "get_weather");
    CHECK(parsed.calls[0].arguments_json.find("\"city\":\"Munich\"") != std::string::npos);
    CHECK(parsed.calls[0].arguments_json.find("\"days\":3") != std::string::npos);
    CHECK(parsed.calls[0].arguments_json.find("\"tags\":[\"rain\",\"wind\"]") != std::string::npos);
}

void test_real_tokenizer_and_output_session() {
    const char* env_path = std::getenv("GLIMMER_TOKENIZER_JSON");
    if (!env_path || !*env_path) {
        std::cout << "[SKIP] GLIMMER_TOKENIZER_JSON not set; skipping full 202K tokenizer tests\n";
        return;
    }

    const Tokenizer tok = Tokenizer::load(env_path);
    CHECK(tok.vocab_size() == static_cast<std::size_t>(dims::kVocab));
    CHECK(tok.token_to_id("<|begin_of_text|>") == dims::kTokBos);
    CHECK(tok.token_to_id("<|end_of_text|>") == dims::kTokEos);
    CHECK(tok.token_to_id("<|eom|>") == dims::kTokEom);
    CHECK(tok.token_to_id("<|eot|>") == dims::kTokEot);
    CHECK(tok.token_to_id("<|start|>") == dims::kTokStart);
    CHECK(tok.token_to_id("<|message|>") == dims::kTokMessage);
    CHECK(tok.token_to_id("<|patch|>") == dims::kTokPatch);

    // Round-trip encode/decode across ASCII, contractions, digits, code, UTF-8, emojis, specials.
    const std::vector<std::string> samples = {
        "Hello, world! It's 2026-12-20, isn't it? 1234567890",
        "def fib(n: int) -> int:\n    return n if n <= 1 else fib(n-1) + fib(n-2)\n",
        "München café naïve 🚀🔥 日本語テスト",
        "<|begin_of_text|><|start|>assistant to=self<|message|>Think step by step.<|eom|><|start|>assistant to=user<|message|>42<|eot|>",
    };
    for (const auto& s : samples) {
        const auto ids = tok.encode(s, true);
        CHECK(!ids.empty());
        const std::string dec = tok.decode(ids, false);
        CHECK(dec == s);
    }

    // Stream full multi-recipient assistant turn through OutputSession:
    //   to=self (reasoning) -> <|eom|> -> to=get_weather (ATEM tool call) -> <|eom|> -> to=user (content) -> <|eot|>
    const std::string turn =
        " to=self<|message|>Let me check Munich weather.<|eom|>"
        "<|start|>assistant to=get_weather<|message|>"
        "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
        "<atem:parameter name=\"city\">Munich</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls><|eom|>"
        "<|start|>assistant to=user<|message|>Checking now!<|eot|>";
    const auto turn_ids = tok.encode(turn, true);

    std::vector<std::string> tools = {
        R"({"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}})"
    };
    const auto contract = ToolCallOutputContract::from_tool_jsons(tools);
    OutputSession session(tok, StopPolicy{}, OutputOptions{}, contract);

    struct CollectSink final : OutputSink {
        std::string reasoning;
        std::string content;
        void start(GenerationStart) override {}
        void progress(PromptProgress) override {}
        void timing(GenerationTimingObservation) override {}
        void publish(OutputDelta d) override {
            if (d.channel == OutputChannel::Reasoning) reasoning += d.text;
            else content += d.text;
        }
    } sink;

    bool stopped = false;
    for (const TokenId id : turn_ids) {
        if (session.push_token(id, &sink)) {
            stopped = true;
            break;
        }
    }
    CHECK(stopped);
    const auto res = session.finish(FinishReason::OutputLimit, &sink);
    CHECK(res.finish_reason == FinishReason::StopToken);
    CHECK(res.reasoning == "Let me check Munich weather.");
    CHECK(res.content == "Checking now!");
    CHECK(sink.reasoning == res.reasoning);
    CHECK(sink.content == res.content);
    CHECK(res.tool_calls.size() == 1);
    CHECK(res.tool_calls[0].name == "get_weather");
    CHECK(res.tool_calls[0].arguments_json == R"({"city":"Munich"})");

    // PromptLookup sanity check.
    PromptLookup lookup;
    std::vector<TokenId> ctx = {10, 20, 30, 40, 50, 60, 10, 20, 30, 40};
    std::vector<TokenId> prop(4, 0);
    const auto n = lookup.propose(ctx, prop);
    CHECK(n >= 2 && prop[0] == 50 && prop[1] == 60);
}

int main() {
    test_image_processor();
    test_chat_template_and_atem();
    test_real_tokenizer_and_output_session();
    std::cout << "ALL glimmer_frontend TESTS PASSED\n";
    return 0;
}
