#include "llmoo/oom/lsp_session.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

bool read_lsp_message(std::string& out_body) {
    size_t content_length = 0;
    std::string header_line;
    while (std::getline(std::cin, header_line)) {
        if (!header_line.empty() && header_line.back() == '\r') {
            header_line.pop_back();
        }
        if (header_line.empty()) break;
        const std::string key = "Content-Length:";
        if (header_line.size() >= key.size() &&
            std::equal(key.begin(), key.end(), header_line.begin(),
                       [](char a, char b) {
                           return std::tolower(static_cast<unsigned char>(a)) ==
                                  std::tolower(static_cast<unsigned char>(b));
                       })) {
            content_length = static_cast<size_t>(std::strtoull(header_line.c_str() + key.size(), nullptr, 10));
        }
    }
    if (std::cin.eof() && content_length == 0) return false;
    if (content_length == 0) return !std::cin.eof();

    out_body.resize(content_length);
    std::cin.read(out_body.data(), static_cast<std::streamsize>(content_length));
    return static_cast<size_t>(std::cin.gcount()) == content_length;
}

void write_lsp_message(const std::string& body) {
    std::cout << "Content-Length: " << body.size() << "\r\n\r\n" << body << std::flush;
}

} // namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    llmoo::oom::OomLspSession session;
    while (true) {
        std::string body;
        if (!read_lsp_message(body)) break;
        if (body.empty()) continue;

        std::vector<std::string> notifications;
        auto response = session.handle_message(body, notifications);
        for (const auto& notif : notifications) {
            write_lsp_message(notif);
        }
        if (response.has_value()) {
            write_lsp_message(*response);
        }
        if (session.should_exit()) break;
    }
    return 0;
}
