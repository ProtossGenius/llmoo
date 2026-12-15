#include "llmoo/ir/graph.hpp"
#include "llmoo/ir/registry.hpp"

namespace llmoo {
namespace {

ModelIR build_mnist_mlp(const ModelConfig& cfg) {
    GraphBuilder g("mnist_mlp");

    const int in_dim  = cfg.input_dim > 0 ? cfg.input_dim : 784;
    const int hidden1 = cfg.n_embd    > 0 ? cfg.n_embd    : 256;
    const int hidden2 = cfg.n_ff      > 0 ? cfg.n_ff      : 128;
    const int n_cls   = cfg.n_vocab   > 0 ? cfg.n_vocab   : 10;

    g.param("fc1.weight", {in_dim,  hidden1}, InitType::HeNormal);
    g.param("fc1.bias",   {hidden1},          InitType::Zeros);
    g.param("fc2.weight", {hidden1, hidden2}, InitType::HeNormal);
    g.param("fc2.bias",   {hidden2},          InitType::Zeros);
    g.param("fc3.weight", {hidden2, n_cls},   InitType::XavierUniform);
    g.param("fc3.bias",   {n_cls},            InitType::Zeros);

    auto h1 = g.var("h1");
    auto h2 = g.var("h2");

    g.inputs >> linear("fc1.weight", "fc1.bias") >> relu() >> h1;
    h1       >> linear("fc2.weight", "fc2.bias") >> relu() >> h2;
    h2       >> linear("fc3.weight", "fc3.bias") >> g.logits;

    return g.build();
}

LLMOO_REGISTER_ARCH("mnist_mlp", build_mnist_mlp);

} // namespace
} // namespace llmoo
