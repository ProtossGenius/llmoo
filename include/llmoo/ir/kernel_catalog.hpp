#pragma once

// 底层算子目录（Kernel Catalog）与编译期算子选择结果。
//
// 设计目标：每个后端（平台）在 TargetCapabilities::kernel_catalog 中声明自己具备的「底层算子」
// （同一逻辑运算的多种实现，如 GEMV/GEMM 的不同分块、Split-K、整数点积 vs FP32 FMA）。
// 编译器（compile_ir Pass 7 / AOT DP）依据本机实测的调优缓存（kernel_tuner.hpp）为执行计划中的
// 每个 step、每个 token 数区间写入最优算子 id（FusedExecStep::kernel_choices）。后端分派时：
//   - 若 step 携带了 id 且该实现适用当前形状 -> 直接使用；
//   - 否则 -> 回退到后端原有的默认启发式（保证零回退与向后兼容）。

#include "llmoo/core/types.hpp"

#include <climits>
#include <cstdint>
#include <string>
#include <vector>

#define LLMOO_HAS_KERNEL_CATALOG 1

namespace llmoo {

// 可被选择实现的 step 类别（与 FusedStepKind 的对应关系见 kernel_op_class_for_step）
enum class KernelOpClass : uint8_t {
    Linear    = 0, // SingleOp LINEAR / FusedLinearResidual
    GateUp    = 1, // FusedGateUpSwiGLU / FusedGateUpGeGLU
    QKV       = 2, // FusedQKV / FusedParallelLinear
    Attention = 3, // SingleOp BIDIR_ATTENTION / CROSS_ATTENTION
};

constexpr uint32_t kernel_op_class_bit(KernelOpClass c) noexcept {
    return 1u << static_cast<uint32_t>(c);
}

inline const char* kernel_op_class_name(KernelOpClass c) noexcept {
    switch (c) {
        case KernelOpClass::Linear:    return "linear";
        case KernelOpClass::GateUp:    return "gate_up";
        case KernelOpClass::QKV:       return "qkv";
        case KernelOpClass::Attention: return "attention";
    }
    return "linear";
}

// 后端声明的一个底层算子实现
struct KernelVariantDesc {
    std::string id;                                                    // 全局唯一 id，如 "cpu.q8dot"
    uint32_t    op_class_mask = kernel_op_class_bit(KernelOpClass::Linear);
    uint32_t    dtype_mask    = 0;                                     // dtype_bit() 之或；0 表示任意
    int         m_min         = 1;                                     // 适用的最小 token 行数
    int         m_max         = INT_MAX;                               // 适用的最大 token 行数
    int         k_align       = 1;                                     // K（输入特征维）对齐要求

    bool applies(KernelOpClass oc, DType dt, int M, int K) const noexcept {
        if ((op_class_mask & kernel_op_class_bit(oc)) == 0u) return false;
        if (dtype_mask != 0u && (dt == DType::UNKNOWN || (dtype_mask & dtype_bit(dt)) == 0u)) return false;
        if (M < m_min || M > m_max) return false;
        if (k_align > 1 && (K <= 0 || (K % k_align) != 0)) return false;
        return true;
    }
};

// 编译期选择结果：当 M <= m_max 时使用 id（按 m_max 升序排列；id 为空表示使用后端默认启发式）
struct KernelChoice {
    int         m_max = INT_MAX;
    std::string id;

    bool operator==(const KernelChoice& o) const noexcept {
        return m_max == o.m_max && id == o.id;
    }
};

// 依据实际 token 行数 M 查找选择；返回 nullptr 表示使用后端默认启发式
inline const std::string* select_kernel_choice(const std::vector<KernelChoice>& choices, int M) noexcept {
    for (const auto& c : choices) {
        if (M <= c.m_max) return c.id.empty() ? nullptr : &c.id;
    }
    return nullptr;
}

// 判断目录中是否存在适用于某类别的任意实现
inline bool catalog_has_op_class(const std::vector<KernelVariantDesc>& catalog, KernelOpClass oc) noexcept {
    for (const auto& d : catalog) {
        if ((d.op_class_mask & kernel_op_class_bit(oc)) != 0u) return true;
    }
    return false;
}

} // namespace llmoo
