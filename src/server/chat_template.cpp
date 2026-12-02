#include "src/server/chat_template.h"

#include <cstdlib>
#include <cstring>

namespace moksha::server {

namespace {

bool contains_ci(const char* hay, const char* needle) noexcept {
    if (!hay || !needle || !needle[0]) return false;
    const size_t n = std::strlen(needle);
    for (const char* p = hay; *p; ++p) {
        size_t i = 0;
        while (i < n && p[i]) {
            char a = p[i];
            char b = needle[i];
            if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
            if (a != b) break;
            ++i;
        }
        if (i == n) return true;
    }
    return false;
}

bool role_is(const MessageIn& m, const char* role) noexcept {
    const size_t n = std::strlen(role);
    if (m.role_len != n || !m.role) return false;
    for (size_t i = 0; i < n; ++i) {
        char a = m.role[i];
        if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
        if (a != role[i]) return false;
    }
    return true;
}

} // namespace

void StringBuilder::free_mem() noexcept {
    std::free(buf);
    buf = nullptr;
    len = 0;
    cap = 0;
}

void StringBuilder::reset() noexcept {
    len = 0;
    if (buf && cap) buf[0] = '\0';
}

bool StringBuilder::reserve(size_t extra) noexcept {
    if (len + extra + 1u <= cap) return true;
    size_t ncap = (cap == 0) ? 1024u : cap;
    while (ncap < len + extra + 1u) ncap *= 2u;
    char* grown = static_cast<char*>(std::realloc(buf, ncap));
    if (!grown) return false;
    buf = grown;
    cap = ncap;
    return true;
}

bool StringBuilder::append(const char* s, size_t n) noexcept {
    if (!s || n == 0) return true;
    if (!reserve(n)) return false;
    std::memcpy(buf + len, s, n);
    len += n;
    buf[len] = '\0';
    return true;
}

bool StringBuilder::append(const char* s) noexcept {
    return s ? append(s, std::strlen(s)) : true;
}

ChatStyle detect_style(const char* arch, const char* model_name) noexcept {
    if (arch && arch[0]) {
        if (contains_ci(arch, "qwen") || contains_ci(arch, "deepseek") || contains_ci(arch, "kimi") ||
            contains_ci(arch, "glm") || contains_ci(arch, "minimax") || contains_ci(arch, "step") ||
            contains_ci(arch, "flint") || contains_ci(arch, "dots") || contains_ci(arch, "olmo") ||
            contains_ci(arch, "nemotron") || contains_ci(arch, "gpt_oss") || contains_ci(arch, "gpt-oss")) {
            return ChatStyle::ChatML;
        }
        if (contains_ci(arch, "llama4") || contains_ci(arch, "llama_4") ||
            contains_ci(arch, "llama-4") || contains_ci(arch, "llama3") ||
            contains_ci(arch, "llama_3") || contains_ci(arch, "llama-3")) {
            return ChatStyle::Llama3;
        }
        if (contains_ci(arch, "llama")) return ChatStyle::Llama2;
        if (contains_ci(arch, "gemma")) return ChatStyle::Gemma;
        if (contains_ci(arch, "phi3") || contains_ci(arch, "phi-3")) return ChatStyle::Phi3;
        if (contains_ci(arch, "mixtral") || contains_ci(arch, "mistral")) return ChatStyle::Llama2;
    }
    if (model_name && model_name[0]) {
        if (contains_ci(model_name, "llama-3") || contains_ci(model_name, "llama 3") ||
            contains_ci(model_name, "llama3") || contains_ci(model_name, "llama-4")) {
            return ChatStyle::Llama3;
        }
        if (contains_ci(model_name, "qwen") || contains_ci(model_name, "deepseek") ||
            contains_ci(model_name, "kimi") || contains_ci(model_name, "glm")) {
            return ChatStyle::ChatML;
        }
        if (contains_ci(model_name, "gemma")) return ChatStyle::Gemma;
    }
    return ChatStyle::ChatML;
}

const char* style_name(ChatStyle s) noexcept {
    switch (s) {
        case ChatStyle::ChatML:  return "chatml";
        case ChatStyle::Llama3:  return "llama3";
        case ChatStyle::Llama2:  return "llama2";
        case ChatStyle::Gemma:   return "gemma";
        case ChatStyle::Phi3:    return "phi3";
        case ChatStyle::Plain:   return "plain";
    }
    return "chatml";
}

bool render(const MessageIn* messages, uint32_t n_messages, ChatStyle style,
            const RenderOptions& opts, StringBuilder* out,
            const char* system_override) noexcept {
    if (!out) return false;
    out->reset();
    if (opts.add_bos && style != ChatStyle::ChatML && style != ChatStyle::Llama3) {
        // ChatML / Llama-3 templates carry their own special tokens; the others benefit
        // from an explicit BOS which the tokenizer treats as a literal BOS id.
        if (!out->append("")) return false;
    }

    // Llama-2 folds the system prompt into the first [INST] block, so collect it first.
    const char* sys_text = system_override;
    size_t      sys_len  = system_override ? std::strlen(system_override) : 0;
    if (!sys_text) {
        for (uint32_t i = 0; i < n_messages; ++i) {
            if (role_is(messages[i], "system")) {
                sys_text = messages[i].content;
                sys_len  = messages[i].content_len;
                break;
            }
        }
    }

    switch (style) {
        case ChatStyle::ChatML: {
            if (sys_text && sys_len) {
                if (!out->append("<|im_start|>system\n") || !out->append(sys_text, sys_len) ||
                    !out->append("<|im_end|>\n")) return false;
            }
            for (uint32_t i = 0; i < n_messages; ++i) {
                const MessageIn& m = messages[i];
                if (role_is(m, "system") && !system_override) continue; // already emitted
                if (role_is(m, "system") && system_override) continue;
                const char* role = "user";
                if (role_is(m, "assistant")) role = "assistant";
                else if (role_is(m, "tool")) role = "tool";
                else if (role_is(m, "developer")) role = "system";
                else if (!role_is(m, "user")) role = m.role_len ? m.role : "user";
                if (!out->append("<|im_start|>") || !out->append(role) || !out->append("\n") ||
                    !out->append(m.content, m.content_len) || !out->append("<|im_end|>\n")) return false;
            }
            if (opts.add_generation_prompt) {
                if (!out->append("<|im_start|>assistant\n")) return false;
            }
            return true;
        }

        case ChatStyle::Llama3: {
            if (!out->append("<|begin_of_text|>")) return false;
            if (sys_text && sys_len) {
                if (!out->append("<|start_header_id|>system<|end_header_id|>\n\n") ||
                    !out->append(sys_text, sys_len) || !out->append("<|eot_id|>")) return false;
            }
            for (uint32_t i = 0; i < n_messages; ++i) {
                const MessageIn& m = messages[i];
                if (role_is(m, "system")) continue;
                const char* role = role_is(m, "assistant") ? "assistant"
                                 : role_is(m, "tool")      ? "ipython"
                                                           : "user";
                if (!out->append("<|start_header_id|>") || !out->append(role) ||
                    !out->append("<|end_header_id|>\n\n") ||
                    !out->append(m.content, m.content_len) || !out->append("<|eot_id|>")) return false;
            }
            if (opts.add_generation_prompt) {
                if (!out->append("<|start_header_id|>assistant<|end_header_id|>\n\n")) return false;
            }
            return true;
        }

        case ChatStyle::Llama2: {
            bool first = true;
            for (uint32_t i = 0; i < n_messages; ++i) {
                const MessageIn& m = messages[i];
                if (role_is(m, "system")) continue; // folded below
                if (role_is(m, "assistant")) {
                    if (!out->append(" ") || !out->append(m.content, m.content_len) ||
                        !out->append(" </s><s>")) return false;
                    first = false;
                    continue;
                }
                if (!out->append("<s>[INST] ")) return false;
                if (first && sys_text && sys_len) {
                    if (!out->append(sys_text, sys_len) || !out->append("\n\n")) return false;
                }
                if (!out->append(m.content, m.content_len) || !out->append(" [/INST]")) return false;
                first = false;
            }
            return true;
        }

        case ChatStyle::Gemma: {
            if (!out->append("<bos>")) return false;
            bool first = true;
            for (uint32_t i = 0; i < n_messages; ++i) {
                const MessageIn& m = messages[i];
                if (role_is(m, "assistant")) {
                    if (!out->append("<start_of_turn>model\n") || !out->append(m.content, m.content_len) ||
                        !out->append("<end_of_turn>\n")) return false;
                } else {
                    if (!out->append("<start_of_turn>user\n")) return false;
                    if (first && sys_text && sys_len) {
                        if (!out->append(sys_text, sys_len) || !out->append("\n\n")) return false;
                    }
                    if (!out->append(m.content, m.content_len) || !out->append("<end_of_turn>\n")) return false;
                }
                first = false;
            }
            if (opts.add_generation_prompt) {
                if (!out->append("<start_of_turn>model\n")) return false;
            }
            return true;
        }

        case ChatStyle::Phi3: {
            if (sys_text && sys_len) {
                if (!out->append("<|system|>\n") || !out->append(sys_text, sys_len) ||
                    !out->append("<|end|>\n")) return false;
            }
            for (uint32_t i = 0; i < n_messages; ++i) {
                const MessageIn& m = messages[i];
                if (role_is(m, "system")) continue;
                if (!out->append(role_is(m, "assistant") ? "<|assistant|>\n" : "<|user|>\n") ||
                    !out->append(m.content, m.content_len) || !out->append("<|end|>\n")) return false;
            }
            if (opts.add_generation_prompt) {
                if (!out->append("<|assistant|>\n")) return false;
            }
            return true;
        }

        case ChatStyle::Plain:
        default: {
            if (sys_text && sys_len) {
                if (!out->append("system: ") || !out->append(sys_text, sys_len) || !out->append("\n")) return false;
            }
            for (uint32_t i = 0; i < n_messages; ++i) {
                const MessageIn& m = messages[i];
                if (role_is(m, "system")) continue;
                if (!out->append(role_is(m, "assistant") ? "assistant: " : "user: ") ||
                    !out->append(m.content, m.content_len) || !out->append("\n")) return false;
            }
            if (opts.add_generation_prompt) {
                if (!out->append("assistant: ")) return false;
            }
            return true;
        }
    }
}

} // namespace moksha::server
