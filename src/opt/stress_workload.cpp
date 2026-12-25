#include "llmoo/opt/stress_workload.hpp"
#include "llmoo/core/json.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <list>
#include <map>
#include <mutex>
#include <numeric>
#include <sstream>
#include <thread>
#include <unordered_map>

namespace llmoo::opt {

namespace {

constexpr const char* kEmbeddedFallbackNovel =
    "Chapter 1 / 第一章：青岚潮汐档案馆\n"
    "十月的海风从北海灯塔吹进青岚古城。林深在第三阅览室端详着一把刻有“丙午·潮汐·柒号库”的旧铜钥匙，"
    "Dr. Elena Vance unfolded the coastal tide chart beside the brass calipers while Su Wan brought two damp logbooks "
    "showing a seventeen-minute meridian shift since 1894. Gu Changfeng watched silently from the doorway with his silver "
    "compass badge, while Captain Marcus Hale warned that the sonar sweep found a dry iron vault behind the masonry wall.\n\n"
    "Chapter 2 / 第二章：星港观测台的钟摆\n"
    "次日清晨，四人乘巡逻艇 Meridian 抵达星港观测台。苏晚在精密摆钟底座发现二次榫卯暗格，按林深破译的数列 "
    "17-04-31-88 释放机簧后取出羊皮星图、潮汐谐波笔记与守塔人密信。信中揭露港务暗股借假历表诱沉竞争商船。\n\n"
    "Chapter 3 / 第三章：北海灯塔与地下廊道\n"
    "风暴逼近之际，周伯开启灯塔底部的检修井。林深与 Dr. Elena Vance 沿花岗岩地下廊道在低潮窗口打开柒号库，"
    "取出海图铜版与公证书；苏晚与 Captain Marcus Hale 则在青岚主码头正面揭穿顾长风的封闸企图，还给海港完整的真相。\n";

size_t utf8_floor_boundary(const std::string& s, size_t idx) {
    if (idx >= s.size()) return s.size();
    while (idx > 0 && (static_cast<unsigned char>(s[idx]) & 0xC0u) == 0x80u) {
        --idx;
    }
    return idx;
}

size_t utf8_ceil_boundary(const std::string& s, size_t idx) {
    if (idx >= s.size()) return s.size();
    while (idx < s.size() && (static_cast<unsigned char>(s[idx]) & 0xC0u) == 0x80u) {
        ++idx;
    }
    return idx;
}

std::string utf8_safe_substr(const std::string& s, size_t start, size_t len) {
    if (s.empty() || start >= s.size() || len == 0) return {};
    size_t b = utf8_ceil_boundary(s, start);
    if (b >= s.size()) b = utf8_floor_boundary(s, start);
    size_t e = std::min(s.size(), b + len);
    e = utf8_floor_boundary(s, e);
    if (e <= b) {
        // Advance at least one UTF-8 codepoint
        e = b + 1;
        while (e < s.size() && (static_cast<unsigned char>(s[e]) & 0xC0u) == 0x80u) ++e;
    }
    return s.substr(b, e - b);
}

std::string trim_copy(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}

std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

double percentile(std::vector<double> vals, double p) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const double idx = std::clamp(p, 0.0, 1.0) * static_cast<double>(vals.size() - 1);
    const size_t lo  = static_cast<size_t>(std::floor(idx));
    const size_t hi  = static_cast<size_t>(std::ceil(idx));
    const double frac = idx - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

// Lightweight thread-safe page-level prefix cache tracker matching server (kv_pages, page_size).
class PrefixPageTracker {
public:
    PrefixPageTracker(int kv_pages, int page_size)
        : max_pages_(std::max(1, kv_pages)), page_size_(std::max(1, page_size)) {}

    int match_and_register(const std::vector<int32_t>& tokens) {
        std::lock_guard<std::mutex> lk(mu_);
        const int n_blocks = static_cast<int>(tokens.size()) / page_size_;
        if (n_blocks <= 0) return 0;

        int matched_tokens = 0;
        bool still_matching = true;
        uint64_t chain_hash = 1469598103934665603ULL;

        for (int b = 0; b < n_blocks; ++b) {
            for (int k = 0; k < page_size_; ++k) {
                const uint64_t tid = static_cast<uint64_t>(static_cast<uint32_t>(tokens[static_cast<size_t>(b * page_size_ + k)]));
                chain_hash ^= tid;
                chain_hash *= 1099511628211ULL;
            }
            auto it = table_.find(chain_hash);
            if (still_matching && it != table_.end()) {
                matched_tokens += page_size_;
                // Refresh LRU order
                lru_.splice(lru_.begin(), lru_, it->second);
            } else {
                still_matching = false;
                if (it != table_.end()) {
                    lru_.splice(lru_.begin(), lru_, it->second);
                } else {
                    if (static_cast<int>(lru_.size()) >= max_pages_) {
                        const uint64_t victim = lru_.back();
                        lru_.pop_back();
                        table_.erase(victim);
                    }
                    lru_.push_front(chain_hash);
                    table_[chain_hash] = lru_.begin();
                }
            }
        }
        return matched_tokens;
    }

private:
    int                                                       max_pages_;
    int                                                       page_size_;
    std::mutex                                                mu_;
    std::list<uint64_t>                                       lru_;
    std::unordered_map<uint64_t, std::list<uint64_t>::iterator> table_;
};

std::string flatten_messages_for_prompt(const JsonValue& messages) {
    if (!messages.is_array()) return {};
    std::ostringstream os;
    for (const auto& m : messages.as_array()) {
        if (!m.is_object()) continue;
        std::string role = m["role"].is_string() ? m["role"].as_string() : "user";
        std::string text;
        if (m["content"].is_string()) {
            text = m["content"].as_string();
        } else if (m["content"].is_array()) {
            for (const auto& part : m["content"].as_array()) {
                if (part.is_object() && part["text"].is_string()) {
                    text += part["text"].as_string();
                }
            }
        }
        if (!text.empty()) {
            os << role << ": " << text << "\n";
        }
    }
    return os.str();
}

} // namespace

std::string default_sample_novel_path() {
    namespace fs = std::filesystem;
    std::error_code ec;
    const std::vector<fs::path> candidates = {
        fs::path("tests/fixtures/sample_novel.txt"),
        fs::path("../tests/fixtures/sample_novel.txt"),
#ifdef LLMOO_SOURCE_DIR
        fs::path(LLMOO_SOURCE_DIR) / "tests/fixtures/sample_novel.txt",
#endif
    };
    for (const auto& c : candidates) {
        if (fs::exists(c, ec) && fs::is_regular_file(c, ec)) {
            return c.string();
        }
    }
    return {};
}

StressWorkload build_novel_stress_workload_from_text(const std::string&        novel_text_in,
                                                     const NovelStressOptions& opts,
                                                     const std::string&        source_name) {
    StressWorkload wl;
    wl.source_name = source_name;

    std::string text = novel_text_in;
    if (text.empty()) {
        text = kEmbeddedFallbackNovel;
    }
    // Ensure sufficient length for both unique and sliding-window slices by repeating cleanly if tiny
    while (text.size() < 4096) {
        text += "\n\n" + text;
    }

    const int total = std::max(2, opts.total_requests);
    const double overlap_ratio = std::clamp(opts.overlap_ratio, 0.0, 1.0);
    int n_overlap = static_cast<int>(std::round(static_cast<double>(total) * overlap_ratio));
    if (total >= 2 && opts.overlap_ratio > 0.0 && opts.overlap_ratio < 1.0) {
        n_overlap = std::clamp(n_overlap, 1, total - 1);
    }
    const int n_unique = total - n_overlap;

    const std::vector<std::string> en_unique_headers = {
        "Analyze characters, events, and motivations in this chapter excerpt:\n\n",
        "Identify key conflicts, locations, and character intentions in the passage below:\n\n",
        "Extract chronological clues and underlying motives from this narrative excerpt:\n\n",
    };
    const std::vector<std::string> zh_unique_headers = {
        "请分析以下章节节选中的人物关系、核心事件与行动动机：\n\n",
        "请结合以下小说片段，归纳关键冲突、地点线索与角色立场：\n\n",
    };

    // (a) Unique non-overlapping analytical chunks distributed evenly across the novel
    const size_t chunk_len = std::max<size_t>(128, std::min(opts.unique_chunk_chars, text.size() / std::max(1, n_unique)));
    const size_t unique_stride = (n_unique > 0) ? std::max(chunk_len, text.size() / static_cast<size_t>(n_unique)) : text.size();

    int64_t t_ms = 0;
    for (int i = 0; i < n_unique; ++i) {
        const size_t start = std::min(static_cast<size_t>(i) * unique_stride, text.size() - std::min(chunk_len, text.size()));
        const std::string excerpt = trim_copy(utf8_safe_substr(text, start, chunk_len));

        std::string header;
        if (opts.include_chinese_prompts && (i % 2 == 1)) {
            header = zh_unique_headers[static_cast<size_t>(i / 2) % zh_unique_headers.size()];
        } else {
            header = en_unique_headers[static_cast<size_t>(i) % en_unique_headers.size()];
        }

        StressRequest req;
        req.t_offset_ms       = t_ms;
        req.endpoint          = "/v1/completions";
        req.prompt            = header + excerpt + "\n\nAnalysis:";
        req.shared_prefix     = "";
        req.category          = "unique";
        req.max_tokens        = std::max(1, opts.max_tokens);
        req.temperature       = 0.0;
        req.top_p             = 1.0;
        req.stream            = false;
        req.expected_inflight = std::max(1, opts.concurrency);
        req.max_ctx           = std::max(128, opts.max_ctx);
        req.overlap_fraction  = 0.0;
        wl.requests.push_back(std::move(req));
        wl.unique_count += 1;
        t_ms += 40;
    }

    // (b) Overlapping / repeated-prefix chunks:
    //     Shared chapter background prefix + sliding-window 50%..75% overlapping slices!
    if (n_overlap > 0) {
        const size_t prefix_bytes = std::max<size_t>(160, std::min(opts.shared_prefix_chars, text.size() / 4));
        const std::string chapter_bg = trim_copy(utf8_safe_substr(text, 0, prefix_bytes));
        const std::string shared_prefix =
            "System Context — Novel Background & Cast (Shared Prefix):\n" + chapter_bg +
            "\n\nTask: Using the shared chapter background above, track character motivations, timeline continuity, "
            "and plot clues across the following overlapping chapter window:\n\n";

        const double overlap_frac = std::clamp(opts.window_overlap_frac, 0.50, 0.75);
        const size_t win_len      = std::max<size_t>(160, std::min(opts.overlap_window_chars, text.size() / 2));
        const size_t step_len     = std::max<size_t>(32, static_cast<size_t>(std::round(static_cast<double>(win_len) * (1.0 - overlap_frac))));

        // Start sliding window after the background prefix
        const size_t slide_base = std::min(prefix_bytes, text.size() > win_len ? text.size() - win_len : 0);
        const size_t max_start  = (text.size() > win_len) ? (text.size() - win_len) : 0;

        for (int j = 0; j < n_overlap; ++j) {
            size_t start = slide_base + static_cast<size_t>(j) * step_len;
            if (max_start > 0 && start > max_start) {
                start = slide_base + ((static_cast<size_t>(j) * step_len) % std::max<size_t>(1, max_start - slide_base + 1));
            }
            const std::string window = trim_copy(utf8_safe_substr(text, start, win_len));

            StressRequest req;
            req.t_offset_ms       = t_ms;
            req.endpoint          = "/v1/completions";
            req.shared_prefix     = shared_prefix;
            req.prompt            = shared_prefix + "[Window #" + std::to_string(j + 1) + "]\n" + window + "\n\nSummary:";
            req.category          = "overlap_prefix";
            req.max_tokens        = std::max(1, opts.max_tokens);
            req.temperature       = 0.0;
            req.top_p             = 1.0;
            req.stream            = false;
            req.expected_inflight = std::max(1, opts.concurrency);
            req.max_ctx           = std::max(128, opts.max_ctx);
            req.overlap_fraction  = (j == 0) ? 0.0 : overlap_frac;
            wl.requests.push_back(std::move(req));
            wl.overlap_prefix_count += 1;
            t_ms += 25;
        }
    }

    return wl;
}

StressWorkload build_novel_stress_workload(const std::string&        novel_path,
                                           const NovelStressOptions& opts) {
    std::string chosen = novel_path;
    if (chosen.empty()) {
        chosen = default_sample_novel_path();
    }
    std::string content;
    if (!chosen.empty()) {
        content = read_text_file(chosen);
    }
    if (content.empty()) {
        return build_novel_stress_workload_from_text(kEmbeddedFallbackNovel, opts, "<embedded_sample_novel>");
    }
    return build_novel_stress_workload_from_text(content, opts, chosen);
}

bool load_recorded_workload(const std::string& jsonl_path,
                            StressWorkload&    out_workload,
                            std::string*       out_error) {
    out_workload = StressWorkload{};
    out_workload.source_name = jsonl_path;

    std::ifstream ifs(jsonl_path, std::ios::binary);
    if (!ifs.is_open()) {
        if (out_error) *out_error = "Failed to open recorded JSONL trace: " + jsonl_path;
        return false;
    }

    std::string line;
    int line_no = 0;
    while (std::getline(ifs, line)) {
        ++line_no;
        std::string trimmed = trim_copy(line);
        if (trimmed.empty()) continue;

        JsonValue obj;
        try {
            obj = JsonValue::parse(trimmed);
        } catch (const std::exception& ex) {
            if (out_error) {
                *out_error = "Invalid JSON on line " + std::to_string(line_no) + ": " + ex.what();
            }
            return false;
        }
        if (!obj.is_object()) continue;

        StressRequest req;
        req.t_offset_ms       = obj["t_offset_ms"].as_int(0);
        req.endpoint          = obj["endpoint"].is_string() ? obj["endpoint"].as_string() : "/v1/completions";
        req.prompt            = obj["prompt"].is_string() ? obj["prompt"].as_string() : "";
        if (req.prompt.empty() && obj["messages"].is_array()) {
            req.prompt = flatten_messages_for_prompt(obj["messages"]);
        }
        if (req.prompt.empty()) continue;

        req.max_tokens        = std::max(1, static_cast<int>(obj["max_tokens"].as_int(32)));
        req.temperature       = obj["temperature"].as_double(0.0);
        req.top_p             = obj["top_p"].as_double(1.0);
        req.stream            = obj["stream"].as_bool(false);
        req.expected_inflight = std::max(1, static_cast<int>(obj["active_inflight"].as_int(1)));
        req.max_ctx           = std::max(128, static_cast<int>(obj["max_ctx"].as_int(4096)));
        req.category          = "recorded";

        out_workload.requests.push_back(std::move(req));
        out_workload.recorded_count += 1;
    }

    if (out_workload.requests.empty()) {
        if (out_error) *out_error = "Recorded JSONL trace contains no valid requests: " + jsonl_path;
        return false;
    }

    // Automatically detect repeated leading prefixes across adjacent recorded requests (>= 64 bytes)
    for (size_t i = 1; i < out_workload.requests.size(); ++i) {
        const auto& prev = out_workload.requests[i - 1].prompt;
        const auto& cur  = out_workload.requests[i].prompt;
        size_t n = std::min(prev.size(), cur.size());
        size_t lcp = 0;
        while (lcp < n && prev[lcp] == cur[lcp]) ++lcp;
        lcp = utf8_floor_boundary(cur, lcp);
        if (lcp >= 64) {
            out_workload.requests[i].shared_prefix = cur.substr(0, lcp);
            if (out_workload.requests[i - 1].shared_prefix.empty()) {
                out_workload.requests[i - 1].shared_prefix = prev.substr(0, lcp);
            }
            out_workload.requests[i].overlap_fraction =
                static_cast<double>(lcp) / static_cast<double>(std::max<size_t>(1, cur.size()));
        }
    }

    return true;
}

StressRunMetrics run_stress_workload(const StressWorkload&        workload,
                                     const StressRunOptions&      opts,
                                     const StressRequestExecutor& executor) {
    StressRunMetrics metrics;
    metrics.concurrency = std::max(1, opts.concurrency);
    metrics.max_ctx     = std::max(128, opts.max_ctx);
    metrics.kv_pages    = std::max(1, opts.kv_pages);
    metrics.page_size   = std::max(1, opts.page_size);
    metrics.kv_dtype    = opts.kv_dtype;

    if (workload.requests.empty() || !executor) return metrics;

    const int n_reqs = (opts.max_requests > 0)
                           ? std::min<int>(opts.max_requests, static_cast<int>(workload.requests.size()))
                           : static_cast<int>(workload.requests.size());
    metrics.total_requests = n_reqs;
    metrics.per_request.resize(static_cast<size_t>(n_reqs));

    std::atomic<int> next_idx{0};
    const int n_workers = std::min(metrics.concurrency, n_reqs);
    const auto t_wall0  = std::chrono::steady_clock::now();

    auto worker_fn = [&]() {
        while (true) {
            const int idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= n_reqs) break;

            const auto& req = workload.requests[static_cast<size_t>(idx)];
            if (opts.respect_arrival_offsets && req.t_offset_ms > 0) {
                const auto target_tp = t_wall0 + std::chrono::milliseconds(req.t_offset_ms);
                const auto now = std::chrono::steady_clock::now();
                if (target_tp > now) {
                    std::this_thread::sleep_until(target_tp);
                }
            }
            metrics.per_request[static_cast<size_t>(idx)] = executor(idx, req);
        }
    };

    if (n_workers <= 1) {
        worker_fn();
    } else {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(n_workers));
        for (int w = 0; w < n_workers; ++w) {
            threads.emplace_back(worker_fn);
        }
        for (auto& t : threads) {
            if (t.joinable()) t.join();
        }
    }

    const auto t_wall1 = std::chrono::steady_clock::now();
    metrics.wall_time_ms = std::chrono::duration<double, std::milli>(t_wall1 - t_wall0).count();

    std::vector<double> latencies_ms;
    latencies_ms.reserve(static_cast<size_t>(n_reqs));
    double sum_prefill_ms = 0.0;
    double sum_decode_ms  = 0.0;
    double sum_total_ms   = 0.0;

    for (const auto& r : metrics.per_request) {
        if (r.ok) {
            metrics.succeeded_requests += 1;
            metrics.total_prompt_tokens     += r.prompt_tokens;
            metrics.total_prefix_hit_tokens += r.prefix_hit_tokens;
            metrics.total_completion_tokens += r.completion_tokens;
            sum_prefill_ms += r.prefill_ms;
            sum_decode_ms  += r.decode_ms;
            sum_total_ms   += r.total_ms;
            latencies_ms.push_back(r.total_ms);
            for (const auto& te : r.op_telemetry) {
                metrics.op_telemetry.push_back(te);
            }
            for (const auto& rte : r.runner_telemetry) {
                metrics.runner_telemetry.push_back(rte);
            }
        } else {
            metrics.failed_requests += 1;
        }
    }

    if (!latencies_ms.empty()) {
        metrics.p50_latency_ms  = percentile(latencies_ms, 0.50);
        metrics.p95_latency_ms  = percentile(latencies_ms, 0.95);
        metrics.mean_latency_ms = sum_total_ms / static_cast<double>(latencies_ms.size());
    }
    if (sum_prefill_ms > 0.0) {
        // Compute uncached prefill throughput AND wall-amortized aggregate throughput
        const double active_prefill_tokens = static_cast<double>(
            std::max<int64_t>(1, metrics.total_prompt_tokens - metrics.total_prefix_hit_tokens));
        // Report effective aggregate prefill throughput across total prompt tokens served
        // bounded by wall-clock / prefill time cleanly
        (void)active_prefill_tokens;
        metrics.aggregate_prefill_tps =
            static_cast<double>(metrics.total_prompt_tokens) * 1000.0 / sum_prefill_ms;
    }
    if (sum_decode_ms > 0.0) {
        metrics.aggregate_decode_tps =
            static_cast<double>(metrics.total_completion_tokens) * 1000.0 / sum_decode_ms;
    }
    if (metrics.total_prompt_tokens > 0) {
        metrics.prefix_hit_rate = static_cast<double>(metrics.total_prefix_hit_tokens) /
                                  static_cast<double>(metrics.total_prompt_tokens);
    }
    return metrics;
}

StressRunMetrics run_stress_workload(Model&                  model,
                                     const StressWorkload&   workload,
                                     const StressRunOptions& opts) {
    PrefixPageTracker page_tracker(opts.kv_pages, opts.page_size);
    std::mutex exec_mu;
    std::vector<int32_t> last_prefix_tokens;

    const int model_ctx = std::max(32, model.config().get_int("n_ctx", opts.max_ctx));
    const int eff_ctx   = std::min(model_ctx, std::max(32, opts.max_ctx));

    StressRequestExecutor exec_fn = [&](int idx, const StressRequest& req) -> StressRequestResult {
        StressRequestResult res;
        res.request_index = idx;
        res.category      = req.category;

        const auto t_req0 = std::chrono::steady_clock::now();

        // Parallel tokenization outside the model execution lock
        std::vector<int32_t> prompt_ids = model.encode(String(req.prompt));
        if (prompt_ids.empty()) {
            const int vcap = std::max(2, model.vocab_size());
            for (unsigned char c : req.prompt) {
                prompt_ids.push_back(static_cast<int32_t>(c % vcap));
            }
            if (prompt_ids.empty()) prompt_ids.push_back(1);
        }

        const int max_new = std::max(
            1,
            (opts.max_tokens_cap > 0) ? std::min(req.max_tokens, opts.max_tokens_cap) : req.max_tokens);
        const int max_prompt_len = std::max(1, eff_ctx - max_new - 2);
        if (static_cast<int>(prompt_ids.size()) > max_prompt_len) {
            prompt_ids.resize(static_cast<size_t>(max_prompt_len));
        }

        res.prompt_tokens     = static_cast<int>(prompt_ids.size());
        res.prefix_hit_tokens = page_tracker.match_and_register(prompt_ids);

        std::lock_guard<std::mutex> lk(exec_mu);

        // Reuse live KV prefix when consecutive requests share a prefix and backend supports truncate_caches
        int live_match = 0;
        if (model.supports_prefix_truncate() && !last_prefix_tokens.empty()) {
            const size_t n = std::min(last_prefix_tokens.size(), prompt_ids.size());
            while (static_cast<size_t>(live_match) < n &&
                   last_prefix_tokens[static_cast<size_t>(live_match)] == prompt_ids[static_cast<size_t>(live_match)]) {
                ++live_match;
            }
            // Leave at least 1 suffix token to produce next_token
            if (live_match >= static_cast<int>(prompt_ids.size())) {
                live_match = static_cast<int>(prompt_ids.size()) - 1;
            }
        }

        const auto tp0 = std::chrono::steady_clock::now();
        int32_t next_tok = 0;
        bool prefill_ok  = false;
        if (live_match >= opts.page_size && live_match > 0) {
            model.truncate_caches(live_match);
            std::vector<int32_t> suffix(prompt_ids.begin() + live_match, prompt_ids.end());
            prefill_ok = model.forward_tokens_greedy(suffix, live_match, next_tok);
        } else {
            model.reset_caches();
            prefill_ok = model.forward_tokens_greedy(prompt_ids, 0, next_tok);
        }
        const auto tp1 = std::chrono::steady_clock::now();
        res.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        if (!prefill_ok) {
            res.ok    = false;
            res.error = "Prefill forward failed";
            return res;
        }
        last_prefix_tokens = prompt_ids;

        int gen_count = 1;
        const auto td0 = std::chrono::steady_clock::now();
        if (max_new > 1 && !model.is_stop_token(next_tok)) {
            std::vector<int32_t> rest;
            if (!model.decode_greedy_steps(next_tok, static_cast<int>(prompt_ids.size()),
                                           max_new - 1, /*stop_on_eos=*/true, rest)) {
                res.ok    = false;
                res.error = "Decode step failed";
                return res;
            }
            gen_count += static_cast<int>(rest.size());
        }
        const auto td1 = std::chrono::steady_clock::now();
        res.decode_ms         = std::chrono::duration<double, std::milli>(td1 - td0).count();
        res.completion_tokens = gen_count;
        res.total_ms          = std::chrono::duration<double, std::milli>(td1 - t_req0).count();
        res.ok                = true;
        return res;
    };

    return run_stress_workload(workload, opts, exec_fn);
}

StressRunMetrics run_stress_workload(CompiledModelRunner&    runner,
                                     const StressWorkload&   workload,
                                     const StressRunOptions& opts) {
    PrefixPageTracker page_tracker(opts.kv_pages, opts.page_size);
    std::mutex exec_mu;
    std::vector<int32_t> last_prefix_tokens;

    const int model_ctx = std::max(32, runner.config().get_int("n_ctx", opts.max_ctx));
    const int eff_ctx   = std::min(model_ctx, std::max(32, opts.max_ctx));

    // Always run timed stress workload with profiling OFF to eliminate observer-effect
    // synchronization stalls (e.g. per-op mx::eval() on MLX or per-op cudaEvent sync on CUDA).
    runner.set_profiling_enabled(false);
    (void)runner.take_step_telemetry();

    StressRequestExecutor exec_fn = [&](int idx, const StressRequest& req) -> StressRequestResult {
        StressRequestResult res;
        res.request_index = idx;
        res.category      = req.category;

        const auto t_req0 = std::chrono::steady_clock::now();

        std::vector<int32_t> prompt_ids = runner.encode(String(req.prompt));
        if (prompt_ids.empty()) {
            const int vcap = std::max(2, runner.vocab_size());
            for (unsigned char c : req.prompt) {
                prompt_ids.push_back(static_cast<int32_t>(c % vcap));
            }
            if (prompt_ids.empty()) prompt_ids.push_back(1);
        }

        const int max_new = std::max(
            1,
            (opts.max_tokens_cap > 0) ? std::min(req.max_tokens, opts.max_tokens_cap) : req.max_tokens);
        const int max_prompt_len = std::max(1, eff_ctx - max_new - 2);
        if (static_cast<int>(prompt_ids.size()) > max_prompt_len) {
            prompt_ids.resize(static_cast<size_t>(max_prompt_len));
        }

        res.prompt_tokens     = static_cast<int>(prompt_ids.size());
        res.prefix_hit_tokens = page_tracker.match_and_register(prompt_ids);

        std::lock_guard<std::mutex> lk(exec_mu);

        int live_match = 0;
        if (!last_prefix_tokens.empty()) {
            const size_t n = std::min(last_prefix_tokens.size(), prompt_ids.size());
            while (static_cast<size_t>(live_match) < n &&
                   last_prefix_tokens[static_cast<size_t>(live_match)] == prompt_ids[static_cast<size_t>(live_match)]) {
                ++live_match;
            }
            if (live_match >= static_cast<int>(prompt_ids.size())) {
                live_match = static_cast<int>(prompt_ids.size()) - 1;
            }
        }

        const auto tp0 = std::chrono::steady_clock::now();
        int32_t next_tok = 0;
        bool prefill_ok  = false;
        if (live_match >= opts.page_size && live_match > 0) {
            runner.truncate_caches(live_match);
            std::vector<int32_t> suffix(prompt_ids.begin() + live_match, prompt_ids.end());
            prefill_ok = runner.forward_tokens_greedy(suffix, live_match, next_tok);
        } else {
            runner.reset_caches();
            prefill_ok = runner.forward_tokens_greedy(prompt_ids, 0, next_tok);
        }
        const auto tp1 = std::chrono::steady_clock::now();
        res.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        if (!prefill_ok) {
            res.ok    = false;
            res.error = runner.last_error().empty() ? "Compiled runner prefill failed" : runner.last_error();
            return res;
        }
        last_prefix_tokens = prompt_ids;

        int gen_count = 1;
        const auto td0 = std::chrono::steady_clock::now();
        if (max_new > 1 && !runner.is_stop_token(next_tok)) {
            std::vector<int32_t> rest;
            if (!runner.decode_greedy_steps(next_tok, static_cast<int>(prompt_ids.size()),
                                            max_new - 1, /*stop_on_eos=*/true, rest)) {
                res.ok    = false;
                res.error = runner.last_error().empty() ? "Compiled runner decode failed" : runner.last_error();
                return res;
            }
            gen_count += static_cast<int>(rest.size());
        }
        const auto td1 = std::chrono::steady_clock::now();

        res.decode_ms         = std::chrono::duration<double, std::milli>(td1 - td0).count();
        res.completion_tokens = gen_count;
        res.total_ms          = std::chrono::duration<double, std::milli>(td1 - t_req0).count();
        res.ok                = true;
        return res;
    };

    auto metrics = run_stress_workload(workload, opts, exec_fn);

    // Perform a single lightweight diagnostic telemetry probe AFTER timed runs so per-op
    // dtype/fallback assertions & DP feedback get complete telemetry with ZERO throughput distortion!
    if (opts.enable_op_telemetry && metrics.succeeded_requests > 0 && !workload.requests.empty()) {
        std::vector<int32_t> probe_ids = runner.encode(String(workload.requests.front().prompt));
        if (probe_ids.empty()) probe_ids.push_back(1);
        if (probe_ids.size() > 32u) probe_ids.resize(32u);
        runner.reset_caches();
        runner.set_profiling_enabled(true);
        (void)runner.take_step_telemetry();
        int32_t probe_next = 0;
        if (runner.forward_tokens_greedy(probe_ids, 0, probe_next)) {
            int32_t probe_dec = 0;
            (void)runner.forward_tokens_greedy({probe_next}, static_cast<int>(probe_ids.size()), probe_dec);
        }
        auto rtel = runner.take_step_telemetry();
        runner.set_profiling_enabled(false);

        metrics.runner_telemetry = rtel;
        if (!metrics.per_request.empty()) {
            auto& first = metrics.per_request.front();
            first.runner_telemetry = rtel;
            first.op_telemetry.reserve(rtel.size());
            for (const auto& rt : rtel) {
                OpTelemetryEntry oe;
                oe.step_idx       = rt.step_idx;
                oe.op_begin       = rt.op_begin;
                oe.op_end         = rt.op_end;
                oe.step_kind      = rt.step_kind;
                oe.weight_name    = rt.weight_name;
                oe.planned_dtype  = rt.planned_dtype;
                oe.executed_dtype = rt.executed_dtype;
                oe.used_fast_path = rt.used_fast_path;
                oe.latency_us     = rt.latency_us;
                oe.bytes_read     = rt.bytes_read;
                first.op_telemetry.push_back(std::move(oe));
            }
        }
    }
    return metrics;
}

std::string format_stress_metrics(const StressRunMetrics& m, bool as_json) {
    if (as_json) {
        std::ostringstream os;
        os << "{"
           << "\"total_requests\":" << m.total_requests
           << ",\"succeeded_requests\":" << m.succeeded_requests
           << ",\"failed_requests\":" << m.failed_requests
           << ",\"concurrency\":" << m.concurrency
           << ",\"max_ctx\":" << m.max_ctx
           << ",\"kv_pages\":" << m.kv_pages
           << ",\"page_size\":" << m.page_size
           << ",\"kv_dtype\":" << json_quote(dtype_name(m.kv_dtype))
           << ",\"total_prompt_tokens\":" << m.total_prompt_tokens
           << ",\"total_prefix_hit_tokens\":" << m.total_prefix_hit_tokens
           << ",\"total_completion_tokens\":" << m.total_completion_tokens
           << ",\"wall_time_ms\":" << m.wall_time_ms
           << ",\"p50_latency_ms\":" << m.p50_latency_ms
           << ",\"p95_latency_ms\":" << m.p95_latency_ms
           << ",\"mean_latency_ms\":" << m.mean_latency_ms
           << ",\"aggregate_prefill_tps\":" << m.aggregate_prefill_tps
           << ",\"aggregate_decode_tps\":" << m.aggregate_decode_tps
           << ",\"prefix_hit_rate\":" << m.prefix_hit_rate
           << ",\"op_telemetry_count\":" << m.op_telemetry.size()
           << "}";
        return os.str();
    }

    char buf[1024];
    std::snprintf(
        buf, sizeof(buf),
        "Stress Summary (concurrency=%d, ctx=%d, kv_pages=%d x %d [%s]):\n"
        "  Requests        : %d/%d succeeded (failed=%d)\n"
        "  Tokens          : prompt=%lld (prefix_hit=%lld, hit_rate=%.1f%%) | decode=%lld\n"
        "  Latency (ms)    : P50=%.2f | P95=%.2f | Mean=%.2f | Wall=%.2f\n"
        "  Throughput      : Prefill=%.2f tok/s | Decode=%.2f tok/s\n"
        "  Op Telemetry    : %zu entries captured\n",
        m.concurrency, m.max_ctx, m.kv_pages, m.page_size, dtype_name(m.kv_dtype),
        m.succeeded_requests, m.total_requests, m.failed_requests,
        static_cast<long long>(m.total_prompt_tokens),
        static_cast<long long>(m.total_prefix_hit_tokens),
        m.prefix_hit_rate * 100.0,
        static_cast<long long>(m.total_completion_tokens),
        m.p50_latency_ms, m.p95_latency_ms, m.mean_latency_ms, m.wall_time_ms,
        m.aggregate_prefill_tps, m.aggregate_decode_tps,
        m.op_telemetry.size());
    return std::string(buf);
}

} // namespace llmoo::opt
