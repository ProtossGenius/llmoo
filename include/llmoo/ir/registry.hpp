#pragma once

#include "llmoo/core/types.hpp"
#include "llmoo/ir/graph.hpp"
#include <functional>
#include <string>
#include <unordered_map>
#include <utility>

namespace llmoo {

class ArchRegistry {
public:
    using BuilderFn = std::function<ModelIR(const ModelConfig& cfg)>;

    static ArchRegistry& instance() {
        static ArchRegistry reg;
        return reg;
    }

    void register_arch(std::string arch_name, BuilderFn fn) {
        builders_[std::move(arch_name)] = std::move(fn);
    }

    bool has_arch(const std::string& arch_name) const {
        return builders_.find(arch_name) != builders_.end();
    }

    bool build(const std::string& arch_name, const ModelConfig& cfg, ModelIR& out_ir) const {
        auto it = builders_.find(arch_name);
        if (it == builders_.end()) return false;
        out_ir = it->second(cfg);
        return true;
    }

private:
    std::unordered_map<std::string, BuilderFn> builders_;
};

struct ArchRegistrar {
    ArchRegistrar(const char* arch_name, ArchRegistry::BuilderFn fn) {
        ArchRegistry::instance().register_arch(arch_name, std::move(fn));
    }
};

#define LLMOO_CONCAT_IMPL(a, b) a##b
#define LLMOO_CONCAT(a, b) LLMOO_CONCAT_IMPL(a, b)
#define LLMOO_REGISTER_ARCH(ARCH_NAME, BUILDER_FN) \
    static ::llmoo::ArchRegistrar LLMOO_CONCAT(_llmoo_arch_reg_, __LINE__)(ARCH_NAME, BUILDER_FN)

} // namespace llmoo
