<!-- FILE_PATH: docs/edit_agent_spec.md -->
# `llmoo_edit_client` 结构化编辑加速与自举编译器测试规格

## 1. 目标与边界

在 `llmoo` 中新增一个**独立、非侵入式**的结构化代码编辑交互客户端（`llmoo_edit_client`），结合：
- **低碰撞 ASCII/XML 协议标签**（不使用希腊文，不依赖 LSP）
- **状态机受限解码（FSM Logit Mask）+ 单分支 Fast-Forward（跳步 Prefill）**
- **`<@@SEARCH>` 原文滑动窗口投机验证**与 **`<@@TO>` 原文 Diff 投机（N-gram Prompt Lookup）**
- **常驻任务树驱动的多轮自动推进** + **AI 自主上下文管理（按需读段 / 精简卸载）** + **用户 `<@@SELECT>` 交互块**
- **双口径 Token 吞吐统计**（含 Prefill 与不含 Prefill）

并通过**在受限沙箱内开发并验证一门定制语法类 C 语言的 x86_64 编译器（目标支持自举）**作为端到端压测与验收基准。

---

## 2. 架构设计（与现有 `llmoo` 兼容隔离）

- **不破坏已有结构**：现有 `Model` / `Backend` / `bench_llmoo` / `server` 行为保持 100% 不变。
- **`Model` 层最小兼容扩展**（仅新增接口，不改旧签名）：
  - `forward_tokens_logits(tokens, n_past, out_logits)`（供 FSM Logit Mask 使用）
  - `verify_draft_tokens(draft_tokens, n_past, out_accepted, out_next_token)`（复用现有 MTP / Prefill 批量验证路径）
  - `prefill_fast_forward(forced_tokens, n_past)`（单分支确定性跳步，直接批量更新 KV Cache）
  - 支持 KV Cache 回滚到指定 `n_past`（用于投机回退与多轮前缀复用）
- **独立模块目录规划**：
  - `include/llmoo/edit/` & `src/edit/`：协议解析器、FSM 约束器、文件路径 Trie、原文 Diff 投机草案器、任务树管理器、上下文管理器、速度统计器。
  - `apps/llmoo_edit_client.cpp`：独立交互式 CLI 客户端（支持交互输入、`<@@SELECT>` 菜单、命令执行确认/沙箱自动执行、实时统计打印）。

---

## 3. 输出协议规范

采用低碰撞 ASCII 边界前缀 `@@`，全部标签成对闭合，避免与 C/C++ 尖括号语法冲突且保持短 token 长度。

### 3.1 顶层允许块（初始状态机候选）

| 块标签 | 语义 | 约束与加速方式 |
| --- | --- | --- |
| `<@@DESC>...</@@DESC>` | 简要说明思路或回复用户 | 自由生成 |
| `<@@REPLACE>...</@@REPLACE>` | 精确编辑文件 | `<@@FILE>` 走路径 Trie + Fast-Forward；`<@@SEARCH>` 走原文滑动窗口投机；`<@@TO>` 走原文 Diff 投机 |
| `<@@CREATE>...</@@CREATE>` | 新建文件（仅限可写目录） | `<@@FILE>` + `<@@CONTENT>` |
| `<@@READ>...</@@READ>` | 读取文件或局部行段到上下文 | `<@@FILE>` 走路径 Trie；可选 `<@@LINES>start-end</@@LINES>` |
| `<@@DROP>...</@@DROP>` | 从上下文中卸载指定块以精简提示词 | `<@@REF>...</@@REF>` 走当前已加载上下文 ID Trie + Fast-Forward |
| `<@@TASK>...</@@TASK>` | 维护常驻任务树（新增/完成/更新/失败） | `<@@OP>` 仅允许 `add`/`done`/`update`/`fail`；`<@@PARENT>` 走已有任务 ID Trie |
| `<@@EXEC>...</@@EXEC>` | 在沙箱工作区执行 Shell 命令 | 命令 stdout/stderr 自动作为可管理上下文块返回 |
| `<@@SELECT>...</@@SELECT>` | 向用户发起选择或自定义输入 | 客户端暂停并展示交互菜单，用户选择后回填下一轮 Prompt |

### 3.2 关键块格式示例

```xml
<@@DESC>先读取词法分析器段并新增 defer 关键字处理。</@@DESC>

<@@READ>
<@@FILE>compiler.cpp</@@FILE>
<@@LINES>1-120</@@LINES>
</@@READ>

<@@REPLACE>
<@@FILE>compiler.cpp</@@FILE>
<@@SEARCH>
// 原文唯一片段
</@@SEARCH>
<@@TO>
// 替换后的新代码
</@@TO>
</@@REPLACE>

<@@TASK>
<@@OP>add</@@OP>
<@@ID>T2.1</@@ID>
<@@PARENT>T2</@@PARENT>
<@@TITLE>实现多返回值解析与代码生成</@@TITLE>
<@@DESC>支持 func name(params...) (ret1, ret2) 语法及解构赋值。</@@DESC>
</@@TASK>

<@@TASK>
<@@OP>done</@@OP>
<@@ID>T1.2</@@ID>
<@@PARENT>T1</@@PARENT>
<@@DESC>已完成词法分析与单元测试。</@@DESC>
</@@TASK>

<@@DROP>
<@@REF>file:compiler.cpp:1-120</@@REF>
</@@DROP>

<@@SELECT>
<@@QUESTION>Stage 1 编译器字符串表采用哪种存储策略？</@@QUESTION>
<@@OPT>固定容量线性数组 + 溢出报错（实现最简）</@@OPT>
<@@OPT>动态 realloc 数组（支持任意规模源码）</@@OPT>
</@@SELECT>

<@@EXEC>g++ -O2 compiler.cpp -o stage0 && ./stage0 test.cm -o out.s</@@EXEC>
```

> 所有标签均采用低碰撞成对 ASCII 标签 `<@@TAG>...</@@TAG>`，不使用希腊文，也不引入 LSP。`<@@EXEC>` 在受限沙箱内自动执行并回传输出，**仅在出现 `<@@SELECT>` 时暂停等待用户选择或自定义输入**。

---

## 4. 解码加速机制（FSM + Fast-Forward + 原文 Diff 投机）

### 4.1 状态机受限解码（FSM Logit Mask）与单分支 Fast-Forward

1. **顶层与结构标签约束**：在块边界仅允许合法顶层开标签（`<@@DESC>`, `<@@REPLACE>`, `<@@CREATE>`, `<@@READ>`, `<@@DROP>`, `<@@TASK>`, `<@@EXEC>`, `<@@SELECT>`）与 EOS；进入块内后按状态机约束子标签顺序。
2. **动态 Token Trie 约束**：
   - `<@@FILE>`：基于工作区文件列表构建 Token Trie；
   - `<@@REF>`：基于当前常驻上下文块 ID 列表构建 Token Trie；
   - `<@@PARENT>`：基于当前任务树已有节点 ID 构建 Token Trie；
   - `<@@OP>`：仅允许 `add` / `done` / `update` / `fail`。
3. **单分支确定性 Fast-Forward**：当 FSM 或 Trie 当前位置仅剩唯一合法 token 序列（如确定闭合标签 `</@@REPLACE>`、唯一匹配文件路径后缀、唯一上下文 ID 后缀）时，跳过逐 token 采样，直接调用 `prefill_fast_forward(forced_tokens, n_past)` 一次性批量推进 KV Cache。

### 4.2 `<@@SEARCH>` 原文滑动窗口投机验证

- 模型输出 `<@@FILE>` 后立即加载目标文件并缓存其 token 序列。
- 当模型在 `<@@SEARCH>` 内生成首行或前 $K$ 个锚点 token 并在原文中定位到候选行区间时，直接提取原文后续 $M$ 个 token 作为草案，调用 `verify_draft_tokens` 批量验证，将逐字抄写原文转化为批量 Prefill 验证。

### 4.3 `<@@TO>` 原文 Diff 投机（N-gram Prompt Lookup）

- 在进入 `<@@TO>` 前，将对应 `<@@SEARCH>` 原文片段（以及上下文中已加载的同文件片段）构建 N-gram（如 3~5 token）查找表。
- 生成 `<@@TO>` 时，若最近输出的 N-gram 命中索引，立即向后提取最多 $M$ 个连续原文 token 作为草案并调用 `verify_draft_tokens` 批量验证；仅在真正发生代码改动的局部位置退回常规自回归采样。

---

## 5. Prompt 稳定性分层与 AI 自主上下文管理

### 5.1 四层稳定性排布（最大化 KV Cache 前缀复用）

Prompt 严格按变更频率从低到高分层拼接：

```text
[1. 固定系统协议]             ← 永不变更，全程 KV Cache 100% 复用
[2. 常驻文件/片段区]          ← 尽量尾部追加新读入的 <@@READ>/<@@EXEC> 块，减少前缀失效
[3. 常驻任务树（强制常驻）]    ← 不可被 <@@DROP> 删除，始终反映最新任务进度
[4. 本轮输出 / 用户选择]       ← 当前活跃任务指令或用户对 <@@SELECT> 的回复
```

### 5.2 单文件分区索引与按需读写

- 单文件源码（`compiler.cpp`、`compiler.cm`）统一约定分区注释标记：
  `// === SECTION: lexer ===`、`// === SECTION: parser ===`、`// === SECTION: codegen ===` 等。
- 客户端在上下文中可维护轻量分区目录（分区名与起止行号），引导模型使用 `<@@READ>` + `<@@LINES>start-end</@@LINES>` 精准读取目标段，编辑完成后主动通过 `<@@DROP><@@REF>...</@@REF></@@DROP>` 卸载过时文件片段与历史命令输出，控制上下文长度。

### 5.3 任务树自动推进与用户交互

- 模型通过 `<@@TASK>`（含 `<@@PARENT>`）拆解与维护树状任务。
- 当一个任务被标记为 `done` 且本轮无 `<@@SELECT>` 时，客户端自动从任务树中按深度优先顺序选取下一个 `pending` 叶子节点，将其标题与描述拼装为下一轮 Prompt 自动提交，形成持续推进闭环。
- 仅当模型输出 `<@@SELECT>` 时，客户端暂停自动循环，向终端打印选项列表并支持用户按编号选择或输入自定义文本。

---

## 6. 双口径 Token 速度与加速指标统计

每轮生成结束及会话汇总时，同时输出以下指标：

- **不含 Prefill 解码速度（Decode-only）**：`generated_tokens / decode_elapsed_sec`（tok/s）
- **含 Prefill 端到端速度（End-to-End）**：`generated_tokens / (prefill_elapsed_sec + decode_elapsed_sec)`（tok/s）
- **加速归因指标**：
  - Prefill 总 token 数与 KV Cache 前缀复用命中率；
  - Fast-Forward 跳过步数及节省的 forward 次数；
  - `<@@SEARCH>` 滑窗投机与 `<@@TO>` Diff 投机的草案接受率及平均每步接受 token 数。

---

## 7. 定制类 C 语言（C-Mod / `.cm`）最小自举规范

目标是实现一门足够编写自身编译器并完成自举的精简类 C 语言，直接生成本机 Linux `x86_64` 汇编（AT&T 语法，使用宿主 `gcc -no-pie` 汇编并链接 `libc`），不追求兼容任意标准 C 代码。

### 7.1 明确裁剪（不支持的特性）

- **不支持**预处理器与宏（`#define`、`#include`、`#ifdef` 等）
- **不支持**浮点数（`float`、`double`）
- **不支持** `switch`、`do-while`、`goto`、`enum`、`union`、`typedef`、三目运算符 `?:`、可变参数 `...`、位域、`const`/`volatile` 限定符

### 7.2 词法与类型系统

- **基本类型**：
  - `int`：64 位有符号整数（8 字节，统一标量槽宽以简化栈帧与对齐）
  - `char`：8 位字符/字节（用于字符串与字节数组）
  - `void`：仅用于无返回值或通用指针 `void*`
- **复合类型**：
  - 指针 `T*`（支持多级指针如 `char**`）
  - 定长一维数组 `T[N]`（局部/全局均可）
  - 结构体 `struct Name { T1 f1; T2 f2; };`（支持成员访问 `.` 与 `->`）
- **字面量与注释**：十进制/十六进制整数字面量、字符字面量（支持 `\n`, `\t`, `\r`, `\0`, `\\`, `\'`, `\"`）、字符串字面量、`//` 与 `/* ... */` 注释。
- **外部函数声明**：通过 `extern func` 直接声明所需 `libc` 函数，例如：
  ```c
  extern func malloc(int size) (void*);
  extern func realloc(void* ptr, int size) (void*);
  extern func free(void* ptr) ();
  extern func fopen(char* path, char* mode) (void*);
  extern func fclose(void* fp) (int);
  extern func fread(void* buf, int size, int n, void* fp) (int);
  extern func fwrite(void* buf, int size, int n, void* fp) (int);
  extern func strcmp(char* a, char* b) (int);
  extern func strlen(char* s) (int);
  extern func exit(int code) ();
  ```

### 7.3 函数定义、多返回值语法与 ABI

- **函数声明与定义**：
  ```c
  func divmod(int a, int b) (int, int) {
      return a / b, a % b;
  }

  func print_ok() () {
      // 无返回值时返回列表为空 ()
  }
  ```
- **多返回值调用与解构**：
  ```c
  int q, int r = divmod(17, 5);   // 声明并解构
  q, r = divmod(20, 6);           // 已有变量解构赋值
  int q2, _ = divmod(17, 5);      // 使用 _ 丢弃不需要的返回值
  ```
- **底层调用约定（x86_64）**：
  - **0 或 1 个返回值**：完全遵循 System V AMD64 ABI（前 6 个参数 `rdi, rsi, rdx, rcx, r8, r9`，其余右到左压栈；返回值通过 `rax` 返回），可直接零胶水调用所有 `libc` 函数。
  - **≥ 2 个返回值（设共 $N$ 个）**：统一采用**调用者预留栈槽隐藏指针**——调用方在自身栈帧中预先分配 $N \times 8$ 字节连续栈槽，将该栈槽起始地址作为隐藏第 0 参数通过 `rdi` 传入被调函数（显式参数顺延至 `rsi, rdx, rcx, r8, r9` 及栈）；被调函数在 `return e_0, e_1, ..., e_{N-1};` 时直接将各返回值依次写入调用方栈槽内存 `[hidden_ptr + 0]`、`[hidden_ptr + 8]`、...、`[hidden_ptr + (N-1)*8]` 后返回。

### 7.4 `defer` 语法与静态内联展开语义

- **语法**：`defer { stmt1; stmt2; ... }`，可出现在任意词法块 `{ ... }` 内。
- **静态内联展开规则（LIFO 后进先出）**：
  - 编译器在代码生成前维护当前词法作用域栈的 `defer` 列表，**无需运行时回调链表或函数指针**，直接在每个作用域出口静态内联展开对应语句：
    1. **正常执行到块尾 `}`**：按注册逆序展开当前块的 `defer`。
    2. **`break` / `continue`**：由内向外逆序展开直至目标循环体范围内的所有已注册 `defer`。
    3. **`return exprs...;`**：**先求值并将返回值写入 `rax`（单返回值）或调用方预留栈槽（多返回值）**，再按 LIFO 逆序展开当前函数内所有活跃外层词法块的 `defer`，最后执行 `ret`。
  - **约束**：`defer` 块内禁止包含 `return`、`break`、`continue`。

### 7.5 表达式与控制流

- 控制流：`if (...) { ... } else if (...) { ... } else { ... }`、`while (...) { ... }`、`for (init; cond; step) { ... }`、`break;`、`continue;`、`return ...;`。
- 运算符：算术 `+ - * / %`、比较 `== != < <= > >=`、短路逻辑 `&& || !`、位运算 `& | ^ ~ << >>`、赋值 `= += -=`、取址/解引用/成员/下标 `& * -> . []`、`sizeof(T)`。

---

## 8. 两阶段测试与受限沙箱自举方案

### 8.1 第一阶段：编辑引擎与加速单元测试（宿主机）

先不启动自举，在常规测试目录下验证 `llmoo_edit_client` 核心能力：
1. 成对 `<@@...>` 协议解析与非法标签拦截；
2. FSM Logit Mask + 文件路径/`<@@REF>`/`<@@PARENT>` Trie 与 Fast-Forward 正确性；
3. `<@@SEARCH>` 滑窗投机与 `<@@TO>` Diff 投机与纯自回归输出逐 token 等价性校验；
4. 任务树自动推进、`<@@READ>`/`<@@DROP>` 分层 Prompt 组装、`<@@SELECT>` 用户交互与双口径速度统计输出。

### 8.2 第二阶段：受限沙箱自举脚本（用户手动执行）

提供独立脚本 `scripts/run_cmod_bootstrap_sandbox.sh`（**由用户手动运行，不由助手自动启动**），基于 `bubblewrap` (`bwrap`) 实现最小写权限隔离：
- **文件系统权限**：全盘 `/` 只读挂载（`--ro-bind / /`），仅允许在指定工作目录 `$SANDBOX_DIR` 内创建、修改与删除文件（`--bind "$SANDBOX_DIR" "$SANDBOX_DIR"`），临时目录隔离（`--tmpfs /tmp`）；
- **GPU 访问**：只读/设备绑定 `/dev/nvidia*` 与 `/dev/dri`（按需存在时挂载），确保 CUDA/GGML 后端正常运行；
- **执行模式**：传入 `--auto-exec`，`<@@EXEC>` 在沙箱内自动执行，仅 `<@@SELECT>` 触发终端交互。

示例启动命令形态（具体脚本将在实现阶段生成）：
```bash
bwrap \
  --ro-bind / / \
  --dev /dev \
  --dev-bind-try /dev/nvidia0 /dev/nvidia0 \
  --dev-bind-try /dev/nvidiactl /dev/nvidiactl \
  --dev-bind-try /dev/nvidia-uvm /dev/nvidia-uvm \
  --proc /proc \
  --tmpfs /tmp \
  --bind "$SANDBOX_DIR" "$SANDBOX_DIR" \
  --chdir "$SANDBOX_DIR" \
  /home/fakename/workspace/llmoo/build_cuda/llmoo_edit_client \
    --model /home/fakename/workspace/llmoo/models/gemma-4-E2B-it-Q8_0.gguf \
    --workspace "$SANDBOX_DIR" \
    --auto-exec
```

**自举验证流水线（均在 `$SANDBOX_DIR` 内完成）**：
1. **Stage 0**：编写单文件 `compiler.cpp`（按 `// === SECTION: ... ===` 分区），用宿主 `g++ -O2 compiler.cpp -o stage0` 编译。
2. **Stage 1**：用 C-Mod 语言编写单文件 `compiler.cm`，执行 `./stage0 compiler.cm -o stage1.s && gcc -no-pie stage1.s -o stage1`。
3. **Stage 2 → Stage 3 自举验收**：
   - `./stage1 compiler.cm -o stage2.s && gcc -no-pie stage2.s -o stage2`
   - `./stage2 compiler.cm -o stage3.s`
   - 验收标准：`diff -u stage2.s stage3.s` 输出为空（二进制/汇编不动点一致），且 `stage2` 能正确编译运行包含多返回值与 `defer` 的测试程序。

---

## 9. 实施顺序（待确认后启动，当前仅定稿规格）

1. 检查 `Model` 及后端前向/KV 回滚接口，新增最小非侵入式兼容方法；
2. 实现 `src/edit/` 核心模块（协议解析、FSM/Trie/Fast-Forward、`<@@SEARCH>`/`<@@TO>` 投机、4 层上下文与任务树管理、双口径测速）；
3. 实现独立 CLI 客户端 `apps/llmoo_edit_client.cpp` 与 CMake 目标；
4. 编写第一阶段单元测试并在 `cpu-release` / `ggml-release` / `cuda-release` 验证；
5. 生成 `scripts/run_cmod_bootstrap_sandbox.sh` 供手动运行第二阶段自举测试。
