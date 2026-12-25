// Constrained output: the text must stay a prefix of one tool call,
//   {"tool": "<one of the tools>", "args": {...any JSON object...}}
// The state advances byte by byte and is cheap to copy, so a candidate token can be
// tried and thrown away.
#pragma once
#include <cstring>
#include <string>
#include <vector>

class ToolCallGrammar {
public:
    explicit ToolCallGrammar(const std::vector<std::string>* tools) : tools_(tools) {}

    // False if the byte cannot continue a valid call. The state is then unusable: advance a copy.
    bool feed(unsigned char c) {
        if (done_) return false;
        const bool space = c == ' ' || c == '\n' || c == '\t' || c == '\r';
        if (space && in_string_ == 0 && literal_.empty()) {
            if (part_ == Part::Args && expect_ == Expect::Number) return end_number() && feed(c);
            return ++spaces_ <= 2;  // a model must not pad forever
        }
        spaces_ = 0;
        switch (part_) {
            case Part::Head: return fixed(c, "{\"tool\":\"", Part::Name);
            case Part::Name: return name(c);
            case Part::Middle: return fixed(c, ",\"args\":", Part::Args);
            case Part::Args: return json(c);
            case Part::Close:
                if (c != '}') return false;
                done_ = true;
                return true;
        }
        return false;
    }
    bool feed(const std::string& text) {
        for (unsigned char c : text)
            if (!feed(c)) return false;
        return true;
    }
    bool done() const { return done_; }

private:
    enum class Part { Head, Name, Middle, Args, Close };
    enum class Expect { Object, ValueOrClose, Value, KeyOrClose, Key, Colon, CommaOrClose, Number };
    static const int kMaxDepth = 8;

    // Matches a template, allowing the optional spaces handled above between its symbols.
    bool fixed(unsigned char c, const char* want, Part next) {
        if (c != (unsigned char)want[at_]) return false;
        // Inside the quoted words "tool" and "args" no space may appear.
        in_string_ = (c == '"') ? !in_string_ : in_string_;
        if (!want[++at_]) {
            part_ = next;
            at_ = 0;
            in_string_ = next == Part::Name;
        }
        return true;
    }
    bool name(unsigned char c) {
        if (c == '"') {
            for (const auto& t : *tools_)
                if (t == name_) {
                    part_ = Part::Middle;
                    in_string_ = 0;
                    return true;
                }
            return false;
        }
        name_ += (char)c;
        for (const auto& t : *tools_)
            if (t.compare(0, name_.size(), name_) == 0) return true;
        return false;
    }

    bool json(unsigned char c) {
        if (in_string_) return in_string(c);
        if (!literal_.empty()) {  // true, false, null
            if (c != (unsigned char)literal_[0]) return false;
            literal_.erase(0, 1);
            if (literal_.empty()) expect_ = Expect::CommaOrClose;
            return true;
        }
        if (expect_ == Expect::Number) {
            if (number(c)) return true;
            return end_number() && json(c);
        }
        switch (expect_) {
            case Expect::Object: return c == '{' && open('{');
            case Expect::ValueOrClose:
                if (c == ']') return close('[');
                return value(c);
            case Expect::Value: return value(c);
            case Expect::KeyOrClose:
                if (c == '}') return close('{');
                return key(c);
            case Expect::Key: return key(c);
            case Expect::Colon:
                if (c != ':') return false;
                expect_ = Expect::Value;
                return true;
            case Expect::CommaOrClose:
                if (c == ',') {
                    expect_ = stack_.back() == '{' ? Expect::Key : Expect::Value;
                    return true;
                }
                if (c == '}') return close('{');
                if (c == ']') return close('[');
                return false;
            case Expect::Number: return false;
        }
        return false;
    }
    bool value(unsigned char c) {
        if (c == '{' || c == '[') return open((char)c);
        if (c == '"') {
            in_string_ = 1;
            is_key_ = false;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            expect_ = Expect::Number;
            number_ = c == '-' ? 0 : c == '0' ? 2 : 1;
            return true;
        }
        for (const char* word : {"true", "false", "null"})
            if (c == (unsigned char)word[0]) {
                literal_ = word + 1;
                return true;
            }
        return false;
    }
    bool key(unsigned char c) {
        if (c != '"') return false;
        in_string_ = 1;
        is_key_ = true;
        return true;
    }
    bool in_string(unsigned char c) {
        if (hex_ > 0) {
            if (!std::strchr("0123456789abcdefABCDEF", c) || !c) return false;
            hex_--;
            return true;
        }
        if (escaped_) {
            escaped_ = false;
            if (c == 'u') hex_ = 4;
            return c && std::strchr("\"\\/bfnrtu", c);
        }
        if (c == '\\') escaped_ = true;
        else if (c == '"') {
            in_string_ = 0;
            expect_ = is_key_ ? Expect::Colon : Expect::CommaOrClose;
        } else if (c < 0x20) return false;
        return true;
    }
    // States: 0 after '-', 1 integer digits, 2 a leading zero, 3 after '.', 4 fraction,
    // 5 after 'e', 6 after its sign, 7 exponent digits.
    bool number(unsigned char c) {
        const bool digit = c >= '0' && c <= '9';
        const bool e = c == 'e' || c == 'E';
        switch (number_) {
            case 0: if (digit) { number_ = c == '0' ? 2 : 1; return true; } return false;
            case 1: if (digit) return true; [[fallthrough]];
            case 2: if (c == '.') { number_ = 3; return true; } if (e) { number_ = 5; return true; } return false;
            case 3: if (digit) { number_ = 4; return true; } return false;
            case 4: if (digit) return true; if (e) { number_ = 5; return true; } return false;
            case 5: if (c == '+' || c == '-') { number_ = 6; return true; } [[fallthrough]];
            case 6: if (digit) { number_ = 7; return true; } return false;
            default: return digit;
        }
    }
    bool end_number() {
        if (number_ == 0 || number_ == 3 || number_ == 5 || number_ == 6) return false;
        expect_ = Expect::CommaOrClose;
        return true;
    }
    bool open(char kind) {
        if ((int)stack_.size() >= kMaxDepth) return false;
        stack_ += kind;
        expect_ = kind == '{' ? Expect::KeyOrClose : Expect::ValueOrClose;
        return true;
    }
    bool close(char kind) {
        if (stack_.empty() || stack_.back() != kind) return false;
        stack_.pop_back();
        expect_ = Expect::CommaOrClose;
        if (stack_.empty()) part_ = Part::Close;
        return true;
    }

    const std::vector<std::string>* tools_;
    Part part_ = Part::Head;
    Expect expect_ = Expect::Object;
    std::string stack_, name_, literal_;
    size_t at_ = 0;
    int spaces_ = 0, number_ = 0, hex_ = 0, in_string_ = 0;
    bool escaped_ = false, is_key_ = false, done_ = false;
};
