#ifndef MOKSHA_SERVER_CHAT_TEMPLATE_H
#define MOKSHA_SERVER_CHAT_TEMPLATE_H

// ============================================================================
// Chat prompt assembly for /v1/chat/completions.
//
// OpenAI clients send a structured `messages` array; the engine only speaks a
// flat token sequence. This module is the bridge: it renders role-tagged turns
// using the checkpoint's own convention and fills the assistant prefix so the
// model continues rather than switching speaker.
//
// Resolution order (first hit wins):
//   1. `chat_template` metadata embedded in the GGUF (tokenizer.chat_template)
//   2. the architecture family recorded by arch_registry
//   3. a ChatML fallback, which is the majority convention in the wild
// ============================================================================

#include <cstddef>
#include <cstdint>

namespace moksha::server {

enum class ChatStyle : uint8_t {
    ChatML = 0,   // Qwen, DeepSeek, Kimi, GLM, Yi, MiniMax, Step: <|im_start|>role\n...<|im_end|>
    Llama3,       // Llama-3 / Llama-4: <|start_header_id|>role<|end_header_id|>\n\n...<|eot_id|>
    Llama2,       // [INST] ... [/INST] (system folded into the first block)
    Gemma,        // <start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n
    Phi3,         // <|user|>\n...<|end|>\n<|assistant|>\n
    Plain         // role: content\n — last resort, keeps the model talking
};

struct MessageIn {
    const char* role;      // "system" | "user" | "assistant" | "tool" | anything else
    size_t      role_len;
    const char* content;   // UTF-8 text (already JSON-unescaped)
    size_t      content_len;
};

struct RenderOptions {
    bool add_generation_prompt = true; // append the assistant header so the model continues
    bool add_bos               = true;
};

// Grows a caller buffer (heap) to hold at least `extra` more bytes; returns false on OOM.
struct StringBuilder {
    char*  buf = nullptr;
    size_t len = 0;
    size_t cap = 0;

    bool reserve(size_t extra) noexcept;
    bool append(const char* s, size_t n) noexcept;
    bool append(const char* s) noexcept;
    void reset() noexcept;
    void destroy() noexcept { free_mem(); }

private:
    void free_mem() noexcept;
};

// Maps a GGUF `general.architecture` / model name to a chat convention.
ChatStyle detect_style(const char* arch, const char* model_name) noexcept;

// Renders `messages` into `out` using `style`. Returns false only on allocation failure.
// `system_override`, when non-null, replaces any system message (used by --system).
bool render(const MessageIn* messages, uint32_t n_messages, ChatStyle style,
            const RenderOptions& opts, StringBuilder* out,
            const char* system_override = nullptr) noexcept;

const char* style_name(ChatStyle s) noexcept;

} // namespace moksha::server

#endif // MOKSHA_SERVER_CHAT_TEMPLATE_H
