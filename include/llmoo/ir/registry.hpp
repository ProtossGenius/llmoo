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
    using BuilderFn           = std::function<ModelIR(const ModelConfig& cfg)>;
    using DataDrivenBuilderFn = std::function<ModelIR(const ModelConfig& cfg, const TensorShapeMap& shapes)>;

    static ArchRegistry& instance() {
        static ArchRegistry reg;
        return reg;
    }

    void register_arch(std::string arch_name, BuilderFn fn) {
        builders_[std::move(arch_name)] = std::move(fn);
    }

    void register_arch_with_shapes(std::string arch_name, DataDrivenBuilderFn fn) {
        data_driven_builders_[std::move(arch_name)] = std::move(fn);
    }

    bool has_arch(const std::string& arch_name) const {
        return data_driven_builders_.find(arch_name) != data_driven_builders_.end() ||
               builders_.find(arch_name) != builders_.end();
    }

    bool build(const std::string&    arch_name,
               const ModelConfig&    cfg,
               const TensorShapeMap& shapes,
               ModelIR&              out_ir) const {
        auto dit = data_driven_builders_.find(arch_name);
        if (dit != data_driven_builders_.end()) {
            out_ir = dit->second(cfg, shapes);
            return true;
        }
        auto it = builders_.find(arch_name);
        if (it == builders_.end()) return false;
        out_ir = it->second(cfg);
        return true;
    }

    bool build(const std::string& arch_name, const ModelConfig& cfg, ModelIR& out_ir) const {
        static const TensorShapeMap kEmptyShapes;
        return build(arch_name, cfg, kEmptyShapes, out_ir);
    }

private:
    std::unordered_map<std::string, BuilderFn>           builders_;
    std::unordered_map<std::string, DataDrivenBuilderFn> data_driven_builders_;
};

struct ArchRegistrar {
    ArchRegistrar(const char* arch_name, ArchRegistry::BuilderFn fn) {
        ArchRegistry::instance().register_arch(arch_name, std::move(fn));
    }
};

struct DataDrivenArchRegistrar {
    DataDrivenArchRegistrar(const char* arch_name, ArchRegistry::DataDrivenBuilderFn fn) {
        ArchRegistry::instance().register_arch_with_shapes(arch_name, std::move(fn));
    }
};

#define LLMOO_CONCAT_IMPL(a, b) a##b
#define LLMOO_CONCAT(a, b) LLMOO_CONCAT_IMPL(a, b)
#define LLMOO_REGISTER_ARCH(ARCH_NAME, BUILDER_FN) \
    static ::llmoo::ArchRegistrar LLMOO_CONCAT(_llmoo_arch_reg_, __LINE__)(ARCH_NAME, BUILDER_FN)
#define LLMOO_REGISTER_ARCH_WITH_SHAPES(ARCH_NAME, BUILDER_FN) \
    static ::llmoo::DataDrivenArchRegistrar LLMOO_CONCAT(_llmoo_arch_dd_reg_, __LINE__)(ARCH_NAME, BUILDER_FN)

} // namespace llmoo
