#pragma once

// 底层算子自动调优（Autotune）与编译期算子选择（compile_ir Pass 7）。
//
// 流程：
//   1. 后端在 capabilities().kernel_catalog 中声明候选实现；
//   2. collect_tunable_linear_shapes() 从编译后的执行计划中收集真实出现的 (dtype, K, N)；
//   3. autotune_linear_kernels() 在 scratch 后端上用合成权重、经生产执行路径（Backend::execute）
//      对「默认启发式」与每个候选实现在 M ∈ m_points 上计时，写入 KernelTuneCache（持久化 JSON）；
//   4. select_kernels_from_cache() 为每个 step、每个 M 桶写入 argmin（仅当比默认快 >= min_gain）。
//
// 零回退原则：缓存缺失/测量失败/收益不足时 kernel_choices 保持为空，后端沿用原有默认启发式。

#include "llmoo/backend/backend.hpp"
#include "llmoo/ir/kernel_catalog.hpp"
#include "llmoo/ir/pass.hpp"

#include <cstddef>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace llmoo {

enum class KernelAutotuneMode : uint8_t {
    Off       = 0, // 不调优、不选择（完全沿用后端默认启发式）
    CacheOnly = 1, // 只读取已有调优缓存，不做新测量
    Auto      = 2, // 读取缓存；缺失的形状自动调优一次并持久化（默认）
    Force     = 3, // 忽略缓存，重新测量全部形状
};

// LLMOO_AUTOTUNE: "0"/"off"/"false" -> Off, "cache" -> CacheOnly, "force" -> Force, 其余/未设置 -> Auto
KernelAutotuneMode kernel_autotune_mode_from_env() noexcept;
const char*        kernel_autotune_mode_name(KernelAutotuneMode m) noexcept;

struct KernelTuneOptions {
    std::vector<int> m_points         = {1, 16, 128, 512}; // 计时的 token 行数测量点（升序，首项必须为 1）
    double           min_gain         = 0.05;              // 候选需比默认启发式快 >= 5% 才被采用（高于测量噪声）
    size_t           max_weight_bytes = 96ULL << 20;       // 单步合成权重字节上限（按分支均分，超出时按 N 截断以保峰值 <= 96 MiB）
    size_t           rep_budget_bytes = 96ULL << 20;       // 每个形状的重复副本总字节预算（放大内核信号、摊薄调用开销）
    int              max_reps         = 32;                // 单次调用内同形状 LINEAR 的最大重复次数（各用独立权重副本）
    double           max_call_ms      = 150.0;             // 预计单次调用超过该耗时的更大 M 测量点将被跳过
    double           target_ms        = 40.0;              // 每个候选的累计计时目标
    int              min_iters        = 4;
    int              max_iters        = 30;
    bool             verbose          = false;
};

// 可调优的 step 形状：Linear 为单个 N；GateUp 为 gate/up 共同的 N；QKV 为 {Nq, Nk, Nv}
// 异构量化融合（如 Q4_K_M 中 Q/K=Q4_K, V=Q6_K）时 part_dtypes 记录各分支精确格式；同构时为空（均等于 dtype）
struct LinearShapeKey {
    KernelOpClass      op_class = KernelOpClass::Linear;
    DType              dtype    = DType::UNKNOWN;
    int                K        = 0;
    std::vector<int>   N;
    std::vector<DType> part_dtypes;

    int total_n() const noexcept {
        int t = 0;
        for (int n : N) t += n;
        return t;
    }
    std::string dtype_tag() const;
    std::string tag() const; // "linear|Q8_0|K|N[,N2,N3]" 或 "qkv|Q4_K+Q4_K+Q6_K|K|Nq,Nk,Nv"

    bool operator==(const LinearShapeKey& o) const noexcept {
        return op_class == o.op_class && dtype == o.dtype && K == o.K && N == o.N && part_dtypes == o.part_dtypes;
    }
};

// 持久化调优缓存：key = "<id>|<op_class>|<dtype>|<K>|<N...>|M=<M>" -> 每次 step 执行微秒（负值表示「已尝试但不可用/被跳过」）
class KernelTuneCache {
public:
    static constexpr const char* kDefaultId = "default";

    static std::string default_dir();
    static std::string device_fingerprint(const std::string&        backend_id,
                                          const TargetCapabilities& caps,
                                          const HardwareSpec&       hw);
    static std::string path_for(const std::string& backend_id, const std::string& fingerprint);
    static std::string make_key(const std::string& id, const LinearShapeKey& shape, int M);

    bool load(const std::string& path);
    bool save(const std::string& path) const;

    void                  put(const std::string& id, const LinearShapeKey& shape, int M, double us);
    std::optional<double> get(const std::string& id, const LinearShapeKey& shape, int M) const;
    bool                  has(const std::string& id, const LinearShapeKey& shape, int M) const;

    size_t size() const noexcept { return entries.size(); }

    std::string                             fingerprint;
    std::unordered_map<std::string, double> entries;
};

// 目录 <-> JSON（插件 ABI caps、硬件探测缓存共用）
nlohmann::json                 kernel_catalog_to_json(const std::vector<KernelVariantDesc>& catalog);
std::vector<KernelVariantDesc> kernel_catalog_from_json(const nlohmann::json& j);
nlohmann::json                 kernel_choices_to_json(const std::vector<KernelChoice>& choices);
std::vector<KernelChoice>      kernel_choices_from_json(const nlohmann::json& j);

// 解析 step 的可选择类别与形状；不可选择时返回 false
bool kernel_shape_for_step(const CompiledIR& compiled, const FusedExecStep& step, LinearShapeKey& out_shape);

// 收集执行计划中目录可覆盖的全部 step 形状
std::vector<LinearShapeKey> collect_tunable_linear_shapes(const CompiledIR&                     compiled,
                                                          const std::vector<KernelVariantDesc>& catalog);

// Pass 7：依据调优缓存为每个 step 写入 kernel_choices，返回被标注的 step 数
int select_kernels_from_cache(CompiledIR&                           compiled,
                              const std::vector<KernelVariantDesc>& catalog,
                              const KernelTuneCache&                cache,
                              const KernelTuneOptions&              opts = {});

// 在 scratch 后端上经生产路径（Backend::execute）测量各形状下「默认启发式」与每个候选实现，返回写入条目数
int autotune_linear_kernels(Backend&                              scratch,
                            const std::vector<LinearShapeKey>&    shapes,
                            const std::vector<KernelVariantDesc>& catalog,
                            KernelTuneCache&                      cache,
                            const KernelTuneOptions&              opts = {},
                            std::string*                          out_log = nullptr);

struct KernelSelectReport {
    int         candidate_shapes = 0;
    int         tuned_shapes     = 0;
    int         measurements     = 0;
    int         annotated_steps  = 0;
    double      tune_ms          = 0.0;
    std::string cache_path;
    std::string log;
};

// 一站式集成（Model JIT 路径使用）：读取缓存 ->（按模式）用 scratch 后端调优缺失形状 -> 选择并标注
KernelSelectReport apply_kernel_selection(Backend&                 backend,
                                          CompiledIR&              compiled,
                                          KernelAutotuneMode       mode = kernel_autotune_mode_from_env(),
                                          const KernelTuneOptions& opts = {});

// AOT/DP 路径使用：只读缓存（按设备指纹）为编译结果标注选择
int apply_kernel_selection_from_cache(CompiledIR&               compiled,
                                      const std::string&        backend_id,
                                      const TargetCapabilities& caps,
                                      const HardwareSpec&       hw,
                                      const KernelTuneOptions&  opts = {});

// 测试/工具：读取（进程内记忆化）指定后端设备的缓存
KernelTuneCache load_kernel_tune_cache(const std::string&        backend_id,
                                       const TargetCapabilities& caps,
                                       const HardwareSpec&       hw);

} // namespace llmoo
