#include "llmoo/backend/backend.hpp"
#include "llmoo/backend/plugin_abi.hpp"
#include "llmoo/backend/plugin_loader.hpp"
#include "llmoo/llmoo.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <memory>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace {

std::string source_path(const char* rel) {
#ifdef LLMOO_SOURCE_DIR
    return (std::filesystem::path(LLMOO_SOURCE_DIR) / rel).string();
#else
    return std::string(rel);
#endif
}

std::string binary_dir() {
#ifdef LLMOO_BINARY_DIR
    return std::string(LLMOO_BINARY_DIR);
#else
    return ".";
#endif
}

struct ScopedEnvVar {
    std::string key;
    bool        had_prev = false;
    std::string prev_val;

    ScopedEnvVar(const char* k, const char* v) : key(k) {
        if (const char* cur = std::getenv(k)) {
            had_prev = true;
            prev_val = cur;
        }
        if (v) ::setenv(k, v, 1);
        else   ::unsetenv(k);
    }

    ~ScopedEnvVar() {
        if (had_prev) ::setenv(key.c_str(), prev_val.c_str(), 1);
        else          ::unsetenv(key.c_str());
    }
};

std::vector<uint8_t> f32_to_bytes(const std::vector<float>& v) {
    std::vector<uint8_t> out(v.size() * sizeof(float));
    if (!out.empty()) std::memcpy(out.data(), v.data(), out.size());
    return out;
}

// Build a deterministic tiny 2-layer MLP/LM ParsedModel for cross-plugin parity & subgraph tests
llmoo::io::ParsedModel make_tiny_lm_model(int V = 32, int D = 16) {
    using namespace llmoo;
    io::ParsedModel pm;
    pm.format = io::ModelFileFormat::LlmooNative;
    pm.cfg.arch = "tiny_plugin_lm";
    pm.cfg.set("n_vocab", V);
    pm.cfg.set("n_embd", D);
    pm.cfg.set("n_ctx", 32);
    pm.cfg.set("rms_eps", 1e-5f);

    pm.vocab.tokens.resize(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) pm.vocab.tokens[static_cast<size_t>(i)] = "tok_" + std::to_string(i);
    pm.vocab.bos_id = 1;
    pm.vocab.eos_id = 2;

    auto make_mat = [](int rows, int cols, float seed_scale) {
        std::vector<float> data(static_cast<size_t>(rows) * static_cast<size_t>(cols));
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                data[static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c)] =
                    seed_scale * std::sin(0.31f * static_cast<float>(r * 17 + c * 7 + 1));
            }
        }
        return data;
    };

    auto emb  = make_mat(V, D, 0.25f);
    auto w1   = make_mat(D, D, 0.20f);
    auto norm = std::vector<float>(static_cast<size_t>(D), 1.0f);
    auto w2   = make_mat(D, D, 0.18f);
    auto outw = make_mat(V, D, 0.22f);

    pm.tensors.push_back({"token_embd.weight", {D, V}, DType::F32, f32_to_bytes(emb), {}});
    pm.tensors.push_back({"blk.0.proj.weight", {D, D}, DType::F32, f32_to_bytes(w1), {}});
    pm.tensors.push_back({"blk.0.norm.weight", {D},    DType::F32, f32_to_bytes(norm), {}});
    pm.tensors.push_back({"blk.1.proj.weight", {D, D}, DType::F32, f32_to_bytes(w2), {}});
    pm.tensors.push_back({"output.weight",     {D, V}, DType::F32, f32_to_bytes(outw), {}});

    for (const auto& t : pm.tensors) {
        pm.weight_shapes[t.name] = TensorShape{t.dims, t.dtype, t.bytes.size()};
    }
    return pm;
}

llmoo::ModelIR make_tiny_lm_ir(int V = 32, int D = 16) {
    using namespace llmoo;
    GraphBuilder g("tiny_plugin_lm");
    g.ir.input_feature_dim  = D;
    g.ir.output_feature_dim = V;
    Slot x = g.tokens >> embedding("token_embd.weight");
    Slot h0 = x >> linear("blk.0.proj.weight") >> silu();
    Slot r0 = h0 >> residual_add(x);
    Slot n0 = r0 >> rmsnorm("blk.0.norm.weight");
    Slot h1 = n0 >> linear("blk.1.proj.weight") >> silu();
    Slot r1 = h1 >> residual_add(n0);
    r1 >> linear("output.weight") >> g.logits;
    return g.build();
}

// ============================================================================
// Mock C99 Plugin for verifying zero-copy tensor pointers, O(1) IR caching,
// telemetry, runtime schedule, unified memory, and subgraph forwarding.
// ============================================================================
struct MockC99State {
    const uint8_t*           observed_first_ptr   = nullptr;
    size_t                   observed_tensor_cnt  = 0;
    std::vector<std::string> observed_names;
    int                      ir_json_parse_count  = 0;
    int                      greedy_call_count    = 0;
    bool                     profiling_enabled    = false;
    std::string              last_schedule_json;
    int32_t                  last_subgraph_begin  = -1;
    int32_t                  last_subgraph_end    = -1;
};

static MockC99State* g_last_mock_state = nullptr;

llmoo_backend_handle_t* mock_create(const char* opts, size_t opts_len) {
    auto* st = new MockC99State();
    if (opts && opts_len > 0) st->last_schedule_json.assign(opts, opts_len);
    g_last_mock_state = st;
    return reinterpret_cast<llmoo_backend_handle_t*>(st);
}

void mock_destroy(llmoo_backend_handle_t* h) {
    auto* st = reinterpret_cast<MockC99State*>(h);
    if (g_last_mock_state == st) g_last_mock_state = nullptr;
    delete st;
}

const char* mock_name(const llmoo_backend_handle_t*) { return "MOCK_C99"; }
int32_t mock_probe_avail(void) { return 1; }
int32_t mock_is_unified(const llmoo_backend_handle_t*) { return 1; }

int32_t mock_load_parsed(llmoo_backend_handle_t*      h,
                         int32_t                      /*format*/,
                         const char*                  cfg_json,
                         size_t                       cfg_json_len,
                         const char*                  vocab_json,
                         size_t                       vocab_json_len,
                         const llmoo_c_tensor_view_t* tensors,
                         size_t                       n_tensors,
                         const char* const*           /*allowed_weights*/,
                         size_t                       /*n_allowed_weights*/,
                         int32_t                      /*max_ctx*/,
                         llmoo_c_bytes_sink_fn        out_cfg_sink,
                         void*                        out_cfg_ctx,
                         llmoo_c_bytes_sink_fn        out_vocab_sink,
                         void*                        out_vocab_ctx,
                         llmoo_c_bytes_sink_fn        out_shapes_sink,
                         void*                        out_shapes_ctx) {
    auto* st = reinterpret_cast<MockC99State*>(h);
    st->observed_tensor_cnt = n_tensors;
    st->observed_names.clear();
    st->observed_first_ptr = (n_tensors > 0 && tensors) ? tensors[0].data : nullptr;
    nlohmann::json shapes = nlohmann::json::object();
    for (size_t i = 0; i < n_tensors; ++i) {
        st->observed_names.emplace_back(tensors[i].name);
        std::vector<int64_t> dims(tensors[i].dims, tensors[i].dims + tensors[i].n_dims);
        shapes[tensors[i].name] = {{"dims", dims}, {"dtype", tensors[i].dtype}, {"storage_bytes", tensors[i].byte_size}};
    }
    if (out_cfg_sink)   out_cfg_sink(out_cfg_ctx, cfg_json, cfg_json_len);
    if (out_vocab_sink) out_vocab_sink(out_vocab_ctx, vocab_json, vocab_json_len);
    const std::string sh = shapes.dump();
    if (out_shapes_sink) out_shapes_sink(out_shapes_ctx, sh.data(), sh.size());
    return 1;
}

int32_t mock_execute_greedy(llmoo_backend_handle_t* h,
                            uint64_t                /*ir_key*/,
                            const char*             ir_json,
                            size_t                  ir_json_len,
                            const int32_t*          tokens,
                            size_t                  n_tokens,
                            int32_t                 /*n_past*/,
                            int32_t*                out_next_token) {
    auto* st = reinterpret_cast<MockC99State*>(h);
    if (ir_json && ir_json_len > 0) st->ir_json_parse_count += 1;
    st->greedy_call_count += 1;
    *out_next_token = (tokens && n_tokens > 0) ? (tokens[n_tokens - 1] + 1) : 7;
    return 1;
}

int32_t mock_execute_subgraph(llmoo_backend_handle_t*    h,
                              uint64_t                   /*ir_key*/,
                              const char*                ir_json,
                              size_t                     ir_json_len,
                              int32_t                    op_begin,
                              int32_t                    op_end,
                              const int32_t*             /*tokens*/,
                              size_t                     /*n_tokens*/,
                              int32_t                    /*n_past*/,
                              const llmoo_c_slot_view_t* in_slots,
                              size_t                     n_in_slots,
                              llmoo_c_slot_sink_fn       out_slot_sink,
                              void*                      out_slot_ctx) {
    auto* st = reinterpret_cast<MockC99State*>(h);
    if (ir_json && ir_json_len > 0) st->ir_json_parse_count += 1;
    st->last_subgraph_begin = op_begin;
    st->last_subgraph_end   = op_end;
    std::vector<float> out_vals = {42.0f};
    if (n_in_slots > 0 && in_slots && in_slots[0].data && in_slots[0].count > 0) {
        out_vals.assign(in_slots[0].data, in_slots[0].data + in_slots[0].count);
        for (float& v : out_vals) v = v * 2.0f + 1.0f;
    }
    if (out_slot_sink) out_slot_sink(out_slot_ctx, "x", out_vals.data(), out_vals.size());
    return 1;
}

void mock_set_profiling(llmoo_backend_handle_t* h, int32_t enabled) {
    reinterpret_cast<MockC99State*>(h)->profiling_enabled = (enabled != 0);
}

int32_t mock_take_telemetry(llmoo_backend_handle_t* h, llmoo_c_bytes_sink_fn sink, void* ctx) {
    auto* st = reinterpret_cast<MockC99State*>(h);
    nlohmann::json arr = nlohmann::json::array();
    if (st->profiling_enabled) {
        arr.push_back({
            {"step_idx", 0},
            {"op_begin", 0},
            {"op_end", 3},
            {"step_kind", "FusedQKV"},
            {"weight_name", "blk.0.attn_q.weight"},
            {"planned_dtype", static_cast<int>(llmoo::DType::Q5_0)},
            {"executed_dtype", static_cast<int>(llmoo::DType::Q5_0)},
            {"used_fast_path", true},
            {"latency_us", 123.5},
            {"bytes_read", 65536},
        });
    }
    const std::string s = arr.dump();
    return sink(ctx, s.data(), s.size());
}

void mock_set_schedule(llmoo_backend_handle_t* h, const char* json, size_t len) {
    reinterpret_cast<MockC99State*>(h)->last_schedule_json.assign(json ? json : "", len);
}

} // namespace

// 1. Strict C99 ABI structural layout & direct dlopen entry validation
TEST(BackendPluginsTest, PureC99AbiLayoutAndDirectDlopenEntry) {
    static_assert(LLMOO_PLUGIN_ABI_VERSION == 1u);
    static_assert(std::is_standard_layout_v<llmoo_backend_plugin_v1>);
    static_assert(std::is_standard_layout_v<llmoo_c_tensor_view_t>);
    static_assert(std::is_trivial_v<llmoo_c_tensor_view_t>);
    static_assert(std::is_standard_layout_v<llmoo_c_train_metrics_t>);
    static_assert(std::is_standard_layout_v<llmoo_c_mtp_stats_t>);
    static_assert(std::is_standard_layout_v<llmoo_c_ragged_envelope_t>);
    static_assert(std::is_standard_layout_v<llmoo_c_paged_pool_view_t>);

#if defined(__APPLE__)
    const std::string cpu_lib = (std::filesystem::path(binary_dir()) / "libllmoo_backend_cpu.dylib").string();
#else
    const std::string cpu_lib = (std::filesystem::path(binary_dir()) / "libllmoo_backend_cpu.so").string();
#endif
    ASSERT_TRUE(std::filesystem::exists(cpu_lib)) << "Missing CPU plugin at " << cpu_lib;

    void* dl = ::dlopen(cpu_lib.c_str(), RTLD_NOW | RTLD_LOCAL);
    ASSERT_NE(dl, nullptr) << ::dlerror();
    auto entry = reinterpret_cast<llmoo_backend_plugin_entry_fn>(::dlsym(dl, LLMOO_PLUGIN_ENTRY_SYMBOL));
    ASSERT_NE(entry, nullptr) << "Missing symbol " << LLMOO_PLUGIN_ENTRY_SYMBOL;

    const llmoo_backend_plugin_v1* vt = entry();
    ASSERT_NE(vt, nullptr);
    EXPECT_EQ(vt->abi_version, LLMOO_PLUGIN_ABI_VERSION);
    EXPECT_EQ(vt->struct_size, sizeof(llmoo_backend_plugin_v1));
    EXPECT_STREQ(vt->plugin_id, "cpu");
    EXPECT_EQ(vt->priority, 10);
    EXPECT_EQ(vt->is_unified_memory, 0);
    ASSERT_NE(vt->probe_available, nullptr);
    EXPECT_EQ(vt->probe_available(), 1);
    ASSERT_NE(vt->create, nullptr);
    ASSERT_NE(vt->destroy, nullptr);
    ASSERT_NE(vt->load_parsed_model_c, nullptr);
    ASSERT_NE(vt->load_gguf_c, nullptr);
    ASSERT_NE(vt->execute_c, nullptr);
    ASSERT_NE(vt->execute_subgraph_c, nullptr);
    ASSERT_NE(vt->execute_shared_prefix_c, nullptr);
    ASSERT_NE(vt->execute_ragged_paged_c, nullptr);
    ASSERT_NE(vt->take_telemetry_json_c, nullptr);

    llmoo_backend_handle_t* h = vt->create(nullptr, 0);
    ASSERT_NE(h, nullptr);
    EXPECT_STREQ(vt->name(h), "CPU");
    vt->destroy(h);
}

// 2. Zero-copy tensor pointer preservation, O(1) CompiledIR key caching,
//    filtered load, telemetry, runtime schedule, and subgraph ABI forwarding
TEST(BackendPluginsTest, ZeroCopyWeightPointersIrCachingAndAdditiveHooks) {
    using namespace llmoo;

    llmoo_backend_plugin_v1 mock_vt{};
    mock_vt.abi_version                 = LLMOO_PLUGIN_ABI_VERSION;
    mock_vt.struct_size                 = sizeof(llmoo_backend_plugin_v1);
    mock_vt.plugin_id                   = "mock";
    mock_vt.display_name                = "Mock C99 Plugin";
    mock_vt.priority                    = 1;
    mock_vt.is_unified_memory           = 1;
    mock_vt.probe_available             = &mock_probe_avail;
    mock_vt.create                      = &mock_create;
    mock_vt.destroy                     = &mock_destroy;
    mock_vt.name                        = &mock_name;
    mock_vt.is_unified_memory_c         = &mock_is_unified;
    mock_vt.load_parsed_model_c         = &mock_load_parsed;
    mock_vt.execute_greedy_c            = &mock_execute_greedy;
    mock_vt.execute_subgraph_c          = &mock_execute_subgraph;
    mock_vt.set_profiling_c             = &mock_set_profiling;
    mock_vt.take_telemetry_json_c       = &mock_take_telemetry;
    mock_vt.set_runtime_schedule_json_c = &mock_set_schedule;

    auto be = create_backend_from_plugin_vtable(&mock_vt, "{\"initial\":true}");
    ASSERT_NE(be, nullptr);
    ASSERT_NE(g_last_mock_state, nullptr);
    EXPECT_STREQ(be->name(), "MOCK_C99");
    EXPECT_TRUE(be->is_unified_memory());
    EXPECT_EQ(g_last_mock_state->last_schedule_json, "{\"initial\":true}");

    // Zero-copy weight pointer verification!
    auto pm = make_tiny_lm_model();
    ModelConfig out_cfg;
    VocabData out_vocab;
    TensorShapeMap out_shapes;
    ASSERT_TRUE(be->load_parsed_model(pm, out_cfg, out_vocab, out_shapes));
    EXPECT_EQ(g_last_mock_state->observed_tensor_cnt, pm.tensors.size());
    EXPECT_EQ(g_last_mock_state->observed_first_ptr, pm.tensors[0].bytes.data())
        << "PluginBackendAdapter MUST pass zero-copy pointer directly into ParsedModel bytes!";

    // Filtered load only passes allowed weights (zero-copy pointer preserved!)
    std::vector<std::string> allowed = {"blk.1.proj.weight", "output.weight"};
    ASSERT_TRUE(be->load_parsed_model_filtered(pm, allowed, 64, out_cfg, out_vocab, out_shapes));
    EXPECT_EQ(g_last_mock_state->observed_tensor_cnt, 2u);
    EXPECT_EQ(g_last_mock_state->observed_names, allowed);
    EXPECT_EQ(g_last_mock_state->observed_first_ptr, pm.tensors[3].bytes.data());

    // O(1) CompiledIR key cache: 20 greedy calls serialize JSON exactly ONCE!
    auto ir = make_tiny_lm_ir();
    CompiledIR cir;
    std::string err;
    ASSERT_TRUE(compile_ir(ir, pm.cfg, pm.weight_shapes, cir, &err)) << err;
    for (int step = 0; step < 20; ++step) {
        int32_t next_tok = -1;
        ASSERT_TRUE(be->execute_greedy(cir, {step}, step, next_tok));
        EXPECT_EQ(next_tok, step + 1);
    }
    EXPECT_EQ(g_last_mock_state->greedy_call_count, 20);
    EXPECT_EQ(g_last_mock_state->ir_json_parse_count, 1)
        << "CompiledIR JSON should be serialized only ONCE across 20 cached decode steps!";

    // Telemetry + schedule + subgraph forwarding
    be->set_runtime_schedule_json("{\"prefill_chunk_size\":256}");
    EXPECT_EQ(g_last_mock_state->last_schedule_json, "{\"prefill_chunk_size\":256}");

    be->set_profiling_enabled(true);
    auto tel = be->take_step_telemetry();
    ASSERT_EQ(tel.size(), 1u);
    EXPECT_EQ(tel[0].step_kind, "FusedQKV");
    EXPECT_EQ(tel[0].weight_name, "blk.0.attn_q.weight");
    EXPECT_EQ(tel[0].planned_dtype, DType::Q5_0);
    EXPECT_EQ(tel[0].executed_dtype, DType::Q5_0);
    EXPECT_TRUE(tel[0].used_fast_path);
    EXPECT_DOUBLE_EQ(tel[0].latency_us, 123.5);
    EXPECT_EQ(tel[0].bytes_read, 65536u);

    std::unordered_map<std::string, std::vector<float>> in_slots = {{"x", {1.0f, 2.5f, -3.0f}}};
    std::unordered_map<std::string, std::vector<float>> out_slots;
    ASSERT_TRUE(be->execute_subgraph(cir, 2, 5, {}, 0, in_slots, out_slots));
    EXPECT_EQ(g_last_mock_state->last_subgraph_begin, 2);
    EXPECT_EQ(g_last_mock_state->last_subgraph_end, 5);
    ASSERT_EQ(out_slots.count("x"), 1u);
    ASSERT_EQ(out_slots["x"].size(), 3u);
    EXPECT_FLOAT_EQ(out_slots["x"][0], 3.0f);
    EXPECT_FLOAT_EQ(out_slots["x"][1], 6.0f);
    EXPECT_FLOAT_EQ(out_slots["x"][2], -5.0f);
}

// 3. Discovery, priority order, $LLMOO_BACKEND switching & multi-plugin coexistence
TEST(BackendPluginsTest, DiscoveryPriorityAndEnvBackendSwitching) {
    using namespace llmoo;

    auto plugins = list_backend_plugins();
    ASSERT_FALSE(plugins.empty());

    bool saw_cpu = false;
    for (size_t i = 0; i < plugins.size(); ++i) {
        if (i > 0) {
            EXPECT_GE(plugins[i - 1].priority, plugins[i].priority)
                << "list_backend_plugins() must be sorted descending by priority";
        }
        if (plugins[i].id == "cpu") {
            saw_cpu = true;
            EXPECT_TRUE(plugins[i].available);
            EXPECT_EQ(plugins[i].priority, 10);
            EXPECT_FALSE(plugins[i].is_unified_memory);
        }
        std::printf("[Plugin] id=%-5s priority=%3d avail=%d unified=%d hw='%s' path='%s'\n",
                    plugins[i].id.c_str(), plugins[i].priority,
                    plugins[i].available ? 1 : 0,
                    plugins[i].is_unified_memory ? 1 : 0,
                    plugins[i].hw_spec.device_name.c_str(),
                    plugins[i].library_path.c_str());
    }
    EXPECT_TRUE(saw_cpu);

    // Case-insensitive $LLMOO_BACKEND env selection
    {
        ScopedEnvVar guard("LLMOO_BACKEND", "CpU");
        auto b = create_backend();
        ASSERT_NE(b, nullptr);
        EXPECT_STREQ(b->name(), "CPU");
    }

    // Explicit create_backend("cpu") + auto highest-priority backend coexist in the SAME process!
    auto cpu_be = create_cpu_backend();
    ASSERT_NE(cpu_be, nullptr);
    EXPECT_STREQ(cpu_be->name(), "CPU");

    for (const auto& p : plugins) {
        if (!p.available) continue;
        ScopedEnvVar guard("LLMOO_BACKEND", p.id.c_str());
        auto be = create_backend();
        ASSERT_NE(be, nullptr) << "Failed to create backend via LLMOO_BACKEND=" << p.id;
        std::string nm = be->name();
        EXPECT_FALSE(nm.empty());
        auto hw = be->hardware_spec();
        EXPECT_FALSE(hw.device_name.empty());
    }
}

// 4. End-to-end numerical parity, filtered load, and subgraph execution across ALL available plugins
TEST(BackendPluginsTest, CrossPluginParityFilteredLoadAndSubgraphExecution) {
    using namespace llmoo;

    auto pm = make_tiny_lm_model(32, 16);
    auto ir = make_tiny_lm_ir(32, 16);

    auto cpu = create_cpu_backend();
    ASSERT_NE(cpu, nullptr);
    ModelConfig cpu_cfg;
    VocabData cpu_vocab;
    TensorShapeMap cpu_shapes;
    ASSERT_TRUE(cpu->load_parsed_model(pm, cpu_cfg, cpu_vocab, cpu_shapes));

    CompiledIR cpu_cir;
    std::string err;
    ASSERT_TRUE(compile_ir(ir, cpu_cfg, cpu_shapes, cpu->capabilities(), cpu_cir, &err)) << err;
    ASSERT_TRUE(cpu->init_caches(cpu_cir));

    std::vector<int32_t> prompt = {1, 5, 11, 20};
    std::vector<float> ref_logits;
    ASSERT_TRUE(cpu->execute(cpu_cir, prompt, 0, ref_logits));
    ASSERT_EQ(ref_logits.size(), 32u);

    int32_t ref_greedy = -1;
    ASSERT_TRUE(cpu->execute_greedy(cpu_cir, prompt, 0, ref_greedy));
    EXPECT_GE(ref_greedy, 0);
    EXPECT_LT(ref_greedy, 32);

    // Verify subgraph execution split across [0, cut) and [cut, N) matches full-graph logits!
    // In make_tiny_lm_ir:
    //   op 0: EMBEDDING -> x
    //   op 1: LINEAR blk.0.proj -> tmp
    //   op 2: SILU -> h0
    //   op 3: RESIDUAL_ADD(x) -> r0
    //   op 4: RMS_NORM blk.0.norm -> n0   (only n0 is live after op 4!)
    //   op 5..7: blk.1 + output -> logits
    const int cut = 5;
    std::unordered_map<std::string, std::vector<float>> stage0_out;
    ASSERT_TRUE(cpu->execute_subgraph(cpu_cir, 0, cut, {20}, 0, {}, stage0_out));
    ASSERT_EQ(stage0_out.size(), 1u);

    std::unordered_map<std::string, std::vector<float>> stage1_out;
    ASSERT_TRUE(cpu->execute_subgraph(cpu_cir, cut, static_cast<int>(cpu_cir.ir.ops.size()),
                                      {}, 0, stage0_out, stage1_out));
    ASSERT_EQ(stage1_out.count("logits"), 1u);

    std::vector<float> single_tok_ref;
    ASSERT_TRUE(cpu->execute(cpu_cir, {20}, 0, single_tok_ref));
    ASSERT_EQ(stage1_out["logits"].size(), single_tok_ref.size());
    float split_max_diff = 0.0f;
    for (size_t i = 0; i < single_tok_ref.size(); ++i) {
        split_max_diff = std::max(split_max_diff, std::fabs(stage1_out["logits"][i] - single_tok_ref[i]));
    }
    EXPECT_LT(split_max_diff, 1e-4f) << "Subgraph split execution must match full graph exactly";

    // Verify filtered weight loading only loads allowed tensors
    auto cpu_filtered = create_cpu_backend();
    ASSERT_NE(cpu_filtered, nullptr);
    ModelConfig f_cfg;
    VocabData f_vocab;
    TensorShapeMap f_shapes;
    std::vector<std::string> stage1_weights = {"blk.1.proj.weight", "output.weight"};
    ASSERT_TRUE(cpu_filtered->load_parsed_model_filtered(pm, stage1_weights, 64, f_cfg, f_vocab, f_shapes));
    EXPECT_EQ(f_shapes.size(), 2u);
    EXPECT_EQ(f_shapes.count("blk.1.proj.weight"), 1u);
    EXPECT_EQ(f_shapes.count("output.weight"), 1u);
    EXPECT_EQ(f_shapes.count("token_embd.weight"), 0u);
    EXPECT_EQ(f_cfg.get_int("n_ctx", 0), 64);

    // Stage 1 running on the filtered backend produces the EXACT same logits!
    std::unordered_map<std::string, std::vector<float>> filtered_stage1_out;
    ASSERT_TRUE(cpu_filtered->execute_subgraph(cpu_cir, cut, static_cast<int>(cpu_cir.ir.ops.size()),
                                               {}, 0, stage0_out, filtered_stage1_out));
    ASSERT_EQ(filtered_stage1_out.count("logits"), 1u);
    for (size_t i = 0; i < single_tok_ref.size(); ++i) {
        EXPECT_NEAR(filtered_stage1_out["logits"][i], single_tok_ref[i], 1e-4f);
    }

    // Verify parity across EVERY available dynamic plugin (cpu, wgpu, mlx, cuda, rocm, ...)
    for (const auto& info : list_backend_plugins()) {
        if (!info.available) continue;
        SCOPED_TRACE("Plugin=" + info.id);
        auto be = create_backend(info.id);
        ASSERT_NE(be, nullptr);

        ModelConfig oc;
        VocabData ov;
        TensorShapeMap osh;
        ASSERT_TRUE(be->load_parsed_model(pm, oc, ov, osh));
        CompiledIR cir;
        ASSERT_TRUE(compile_ir(ir, oc, osh, be->capabilities(), cir, &err)) << err;
        ASSERT_TRUE(be->init_caches(cir));

        std::vector<float> logits;
        ASSERT_TRUE(be->execute(cir, prompt, 0, logits));
        ASSERT_EQ(logits.size(), ref_logits.size());
        float max_diff = 0.0f;
        for (size_t i = 0; i < logits.size(); ++i) {
            ASSERT_TRUE(std::isfinite(logits[i]));
            max_diff = std::max(max_diff, std::fabs(logits[i] - ref_logits[i]));
        }
        EXPECT_LT(max_diff, 1e-2f) << "Parity mismatch on plugin " << info.id;

        int32_t gtok = -1;
        ASSERT_TRUE(be->execute_greedy(cir, prompt, 0, gtok));
        EXPECT_EQ(gtok, ref_greedy) << "Greedy argmax mismatch on plugin " << info.id;

        std::vector<io::ExportTensorF32> exported;
        ASSERT_TRUE(be->export_weights_f32(exported));
        EXPECT_EQ(exported.size(), pm.tensors.size());
    }
}

// 5. Real stories260K.bin end-to-end Model inference parity across all available plugins
TEST(BackendPluginsTest, RealStories260KParityAcrossAllAvailablePlugins) {
    using namespace llmoo;
    const std::string model_path = source_path("web/assets/llama2c/stories260K.bin");
    if (!std::filesystem::exists(model_path)) {
        GTEST_SKIP() << "Missing fixture: " << model_path;
    }

    ScopedEnvVar no_proxy("LLMOO_NO_SERVER_PROXY", "1");
    set_disable_server_proxy(true);

    Model cpu_m(create_cpu_backend());
    ASSERT_TRUE(cpu_m.init(model_path.c_str(), 128));
    auto prompt_toks = cpu_m.encode(String("Once upon a time"));
    ASSERT_FALSE(prompt_toks.empty());
    std::vector<float> cpu_logits;
    cpu_m.reset_caches();
    ASSERT_TRUE(cpu_m.forward_tokens(prompt_toks, 0, cpu_logits));
    ASSERT_FALSE(cpu_logits.empty());

    String cpu_text;
    cpu_m.set_generation_params(0.0f, 16);
    cpu_m.generate(String("Once upon a time"), cpu_text);
    ASSERT_FALSE(cpu_text.empty());

    int tested = 0;
    for (const auto& info : list_backend_plugins()) {
        if (!info.available) continue;
        SCOPED_TRACE("RealModelPlugin=" + info.id);
        Model m(create_backend(info.id));
        ASSERT_TRUE(m.init(model_path.c_str(), 128));
        std::vector<float> logits;
        m.reset_caches();
        ASSERT_TRUE(m.forward_tokens(prompt_toks, 0, logits));
        ASSERT_EQ(logits.size(), cpu_logits.size());
        float max_diff = 0.0f;
        for (size_t i = 0; i < logits.size(); ++i) {
            ASSERT_TRUE(std::isfinite(logits[i]));
            max_diff = std::max(max_diff, std::fabs(logits[i] - cpu_logits[i]));
        }
        EXPECT_LT(max_diff, 5e-2f) << "Real stories260K logit mismatch on plugin " << info.id;

        String gen_text;
        m.set_generation_params(0.0f, 16);
        m.generate(String("Once upon a time"), gen_text);
        EXPECT_EQ(gen_text, cpu_text) << "Greedy generation mismatch on plugin " << info.id;
        ++tested;
    }
    EXPECT_GE(tested, 1);
}
