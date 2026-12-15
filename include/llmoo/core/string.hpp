#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>

namespace llmoo {

class String {
public:
    String() : data_(nullptr), len_(0), cap_(0) {
        reserve(16);
        data_[0] = '\0';
    }

    explicit String(const char* s) : data_(nullptr), len_(0), cap_(0) {
        if (!s) {
            reserve(16);
            data_[0] = '\0';
        } else {
            const size_t n = std::strlen(s);
            reserve(n + 1);
            std::memcpy(data_, s, n + 1);
            len_ = n;
        }
    }

    explicit String(std::string_view sv) : data_(nullptr), len_(0), cap_(0) {
        reserve(sv.size() + 1);
        if (!sv.empty()) {
            std::memcpy(data_, sv.data(), sv.size());
        }
        len_       = sv.size();
        data_[len_] = '\0';
    }

    String(const String& other) : data_(nullptr), len_(0), cap_(0) {
        reserve(other.len_ + 1);
        std::memcpy(data_, other.c_str(), other.len_ + 1);
        len_ = other.len_;
    }

    String(String&& other) noexcept
        : data_(other.data_), len_(other.len_), cap_(other.cap_) {
        other.data_ = nullptr;
        other.len_  = 0;
        other.cap_  = 0;
    }

    String& operator=(const String& other) {
        if (this != &other) {
            reserve(other.len_ + 1);
            std::memcpy(data_, other.c_str(), other.len_ + 1);
            len_ = other.len_;
        }
        return *this;
    }

    String& operator=(String&& other) noexcept {
        if (this != &other) {
            std::free(data_);
            data_       = other.data_;
            len_        = other.len_;
            cap_        = other.cap_;
            other.data_ = nullptr;
            other.len_  = 0;
            other.cap_  = 0;
        }
        return *this;
    }

    ~String() { std::free(data_); }

    const char*      c_str() const noexcept { return data_ ? data_ : ""; }
    size_t           size() const noexcept { return len_; }
    bool             empty() const noexcept { return len_ == 0; }
    std::string_view view() const noexcept { return std::string_view(c_str(), len_); }
    std::string      to_std_string() const { return std::string(c_str(), len_); }

    void clear() noexcept {
        len_ = 0;
        if (data_) data_[0] = '\0';
    }

    void reserve(size_t new_cap) {
        if (new_cap <= cap_) return;
        size_t alloc_cap = cap_ == 0 ? 16 : cap_;
        while (alloc_cap < new_cap) alloc_cap *= 2;
        char* p = static_cast<char*>(std::realloc(data_, alloc_cap));
        if (!p) {
            std::fprintf(stderr, "[llmoo] String realloc failed\n");
            std::exit(EXIT_FAILURE);
        }
        data_ = p;
        cap_  = alloc_cap;
    }

    void append(const char* s, size_t n) {
        if (!s || n == 0) return;
        reserve(len_ + n + 1);
        std::memcpy(data_ + len_, s, n);
        len_ += n;
        data_[len_] = '\0';
    }

    void append(const char* s) {
        if (!s) return;
        append(s, std::strlen(s));
    }

    void append(std::string_view sv) {
        append(sv.data(), sv.size());
    }

    bool operator==(const String& other) const noexcept {
        return len_ == other.len_ && std::memcmp(c_str(), other.c_str(), len_) == 0;
    }

    bool operator!=(const String& other) const noexcept { return !(*this == other); }

private:
    char*  data_;
    size_t len_;
    size_t cap_;
};

} // namespace llmoo
