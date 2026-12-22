#pragma once

#include "llmoo/core/types.hpp"
#include "llmoo/ir/graph.hpp"
#include "llmoo/oom/ast.hpp"
#include "llmoo/oom/typechecker.hpp"

#include <string>
#include <vector>

namespace llmoo::oom {

// Lower a `.oom` source script into `ModelIR` given runtime `ModelConfig` and loaded `TensorShapeMap`
bool compile_oom_to_ir(const std::string&    source,
                       const ModelConfig&    cfg,
                       const TensorShapeMap& weight_shapes,
                       ModelIR&              out_ir,
                       std::string*          out_error = nullptr,
                       const std::string&    base_dir  = "");

// Lower a `.oom` source file on disk into `ModelIR`
bool compile_oom_file_to_ir(const std::string&    file_path,
                            const ModelConfig&    cfg,
                            const TensorShapeMap& weight_shapes,
                            ModelIR&              out_ir,
                            std::string*          out_error = nullptr);

// Extract resolved `ParamSpec` list from `fn arch(cfg: Config) -> Arch` (replaces manual `ModelSpec`!)
bool extract_oom_param_specs(const std::string&      source,
                             const ModelConfig&      cfg,
                             std::vector<ParamSpec>& out_params,
                             std::string*            out_error = nullptr,
                             const std::string&      base_dir  = "");

} // namespace llmoo::oom
