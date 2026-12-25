// autumn-engine: the byte-level BPE tokenizer of the Qwen and DeepSeek models, read from the GGUF (tokenizer.ggml.*).
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ae {

class Model;

class Tokenizer {
public:
    explicit Tokenizer(const Model& m);
    // control tokens (<|im_start|>, <think>, ...) written in the text are matched as single tokens
    std::vector<int> encode(const std::string& text) const;
    // the text as data: control-token strings in it are ordinary text (no prompt injection of <|im_start|> and such);
    // user-defined added tokens (type 4: Qwen3.8's <think>, <tool_call>) are still matched, as Hugging Face does
    std::vector<int> encode_plain(const std::string& text) const;
    void encode_plain(const std::string& text, std::vector<int>& out) const;
    bool is_special(int id) const { return id >= 0 && id < (int) types_.size() && (types_[id] == 3 || types_[id] == 4); }
    // the bytes of one token: byte-level BPE undone for normal tokens, the text itself for control tokens
    std::string piece(int id) const;
    int id_of(const std::string& tok) const;   // -1 if absent
    // the first control or user-defined token written in text[from, to) (the longest one at its place)
    struct Special { size_t at = 0, len = 0; int id = -1; };
    bool next_special(const std::string& text, size_t from, size_t to, Special& out) const;
    int eos = -1;                              // tokenizer.ggml.eos_token_id
    int n_vocab() const { return (int) tokens_.size(); }
    bool is_control(int id) const { return id >= 0 && id < (int) types_.size() && types_[id] == 3; }

private:
    std::vector<std::string> tokens_;
    std::vector<int> types_;
    std::unordered_map<std::string, int> ids_;
    std::unordered_map<std::string, int> ranks_;          // "a b" -> merge rank
    std::vector<std::pair<std::string, int>> specials_;   // longest first
    std::vector<int> special_by_[256];                    // their places in specials_ by the first byte, longest first
    std::string byte_to_utf8_[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;
    bool deepseek_ = false;                               // DeepSeek's pre-split
    void bpe(const std::string& word, std::vector<int>& out) const;
};

}  // namespace ae
