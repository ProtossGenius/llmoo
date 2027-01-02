#pragma once

#include "llmoo/core/types.hpp"
#include "llmoo/ir/graph.hpp"
#include "llmoo/oom/compiler.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace llmoo {

class ArchRegistry;

// Generated at build time from `arch/*.oom` by `cmake/embed_oom.py`
void register_builtin_oom_archs(ArchRegistry& reg);

struct PipelineEntry {
    std::string              rel_path;
    std::string              source;
    std::string              base_dir;
    std::vector<std::string> names;
    std::string              service_kind;
    std::string              endpoint;
    std::vector<std::string> bundle_globs;
};

class ArchRegistry {
public:
    using BuilderFn           = std::function<ModelIR(const ModelConfig& cfg)>;
    using DataDrivenBuilderFn = std::function<ModelIR(const ModelConfig& cfg, const TensorShapeMap& shapes)>;

    static ArchRegistry& instance() {
        static ArchRegistry reg = []() {
            ArchRegistry r;
            register_builtin_oom_archs(r);
            return r;
        }();
        return reg;
    }

    void register_oom_pipeline(std::string              rel_path,
                               std::string              oom_source,
                               std::vector<std::string> names,
                               std::string              service_kind  = "",
                               std::string              endpoint      = "",
                               std::vector<std::string> bundle_globs  = {},
                               std::string              base_dir      = "") {
        PipelineEntry e;
        e.rel_path     = std::move(rel_path);
        e.source       = std::move(oom_source);
        e.base_dir     = std::move(base_dir);
        e.names        = std::move(names);
        e.service_kind = std::move(service_kind);
        e.endpoint     = std::move(endpoint);
        e.bundle_globs = std::move(bundle_globs);
        for (auto& existing : pipelines_) {
            if (!e.rel_path.empty() && existing.rel_path == e.rel_path) {
                existing = std::move(e);
                return;
            }
        }
        pipelines_.push_back(std::move(e));
    }

    const PipelineEntry* find_pipeline(const std::string& name) const {
        for (const auto& p : pipelines_) {
            for (const auto& n : p.names) {
                if (n == name) return &p;
            }
            if (p.rel_path == name) return &p;
        }
        return nullptr;
    }

    const std::vector<PipelineEntry>& list_pipelines() const noexcept {
        return pipelines_;
    }

    void register_oom_arch(std::string arch_name, std::string oom_source, std::string base_dir = "") {
        oom_sources_[arch_name] = std::move(oom_source);
        if (!base_dir.empty()) {
            oom_base_dirs_[std::move(arch_name)] = std::move(base_dir);
        } else {
            oom_base_dirs_.erase(arch_name);
        }
    }

    bool register_oom_file(const std::string& file_path, std::string* out_err = nullptr) {
        std::ifstream ifs(file_path);
        if (!ifs.is_open()) {
            if (out_err) *out_err = "Failed to open .oom file: " + file_path;
            return false;
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        const std::string src = oss.str();

        oom::OomModule mod;
        std::vector<oom::Diagnostic> diags;
        if (!oom::parse_oom(src, mod, diags)) {
            if (out_err && !diags.empty()) *out_err = diags.front().message;
            return false;
        }
        if (mod.arch_names.empty()) {
            if (out_err) *out_err = "Missing @arch(\"...\") attribute in " + file_path;
            return false;
        }
        const std::string base_dir = std::filesystem::path(file_path).parent_path().string();
        for (const auto& name : mod.arch_names) {
            register_oom_arch(name, src, base_dir);
        }
        return true;
    }

    const std::string* get_oom_source(const std::string& arch_name) const {
        auto it = oom_sources_.find(arch_name);
        return (it != oom_sources_.end()) ? &it->second : nullptr;
    }

    std::vector<std::string> list_archs() const {
        std::vector<std::string> names;
        names.reserve(oom_sources_.size());
        for (const auto& kv : oom_sources_) names.push_back(kv.first);
        return names;
    }

    std::vector<std::string> get_llm_end_flags(const std::string& arch_name) const {
        auto it = oom_sources_.find(arch_name);
        if (it == oom_sources_.end()) return {};
        oom::OomModule mod;
        std::vector<oom::Diagnostic> diags;
        (void)oom::parse_oom(it->second, mod, diags);
        return mod.llm_end_flags;
    }

    static void apply_ir_config(const ModelIR& ir, ModelConfig& cfg) {
        if (!ir.llm_end_flags.empty()) {
            cfg.set("llm_end_flags", ir.llm_end_flags);
        }
        if (!ir.encoder_plugin.empty()) {
            cfg.set("encoder_plugin", ir.encoder_plugin);
        }
        if (!ir.decoder_plugin.empty()) {
            cfg.set("decoder_plugin", ir.decoder_plugin);
        }
    }

    // Optional programmatic overrides for unit tests
    void register_arch(std::string arch_name, BuilderFn fn) {
        builders_[std::move(arch_name)] = std::move(fn);
    }

    void register_arch_with_shapes(std::string arch_name, DataDrivenBuilderFn fn) {
        data_driven_builders_[std::move(arch_name)] = std::move(fn);
    }

    bool has_arch(const std::string& arch_name) const {
        return oom_sources_.find(arch_name) != oom_sources_.end() ||
               data_driven_builders_.find(arch_name) != data_driven_builders_.end() ||
               builders_.find(arch_name) != builders_.end();
    }

    bool extract_param_specs(const std::string&      arch_name,
                             const ModelConfig&      cfg,
                             std::vector<ParamSpec>& out_params,
                             std::string*            out_err = nullptr) const {
        auto it = oom_sources_.find(arch_name);
        if (it == oom_sources_.end()) {
            if (out_err) *out_err = "No .oom script registered for arch '" + arch_name + "'";
            return false;
        }
        auto bit = oom_base_dirs_.find(arch_name);
        const std::string base_dir = (bit != oom_base_dirs_.end()) ? bit->second : "";
        return oom::extract_oom_param_specs(it->second, cfg, out_params, out_err, base_dir);
    }

    bool build(const std::string&    arch_name,
               const ModelConfig&    cfg,
               const TensorShapeMap& shapes,
               ModelIR&              out_ir) const {
        auto oit = oom_sources_.find(arch_name);
        if (oit != oom_sources_.end()) {
            std::string err;
            auto bit = oom_base_dirs_.find(arch_name);
            const std::string base_dir = (bit != oom_base_dirs_.end()) ? bit->second : "";
            if (!oom::compile_oom_to_ir(oit->second, cfg, shapes, out_ir, &err, base_dir)) {
                std::fprintf(stderr, "[llmoo] Failed to compile .oom script for arch '%s': %s\n",
                             arch_name.c_str(), err.c_str());
                return false;
            }
            return true;
        }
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
    std::unordered_map<std::string, std::string>         oom_sources_;
    std::unordered_map<std::string, std::string>         oom_base_dirs_;
    std::vector<PipelineEntry>                           pipelines_;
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
