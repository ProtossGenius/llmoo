// FILE_PATH: /home/fakename/workspace/llmoo/src/arch/mnist_mlp.cpp
#include "llmoo/ir/graph.hpp"
#include "llmoo/ir/registry.hpp"

namespace llmoo {
namespace {

ModelIR build_mnist_mlp(const ModelConfig& /*cfg*/) {
    GraphBuilder g("mnist_mlp");

    g.inputs >> linear("fc1.weight", "fc1.bias") >> relu()
             >> linear("fc2.weight", "fc2.bias") >> relu()
             >> linear("fc3.weight", "fc3.bias") >> g.logits;

    return g.build();
}

LLMOO_REGISTER_ARCH("mnist_mlp", build_mnist_mlp);

} // namespace
} // namespace llmoo
