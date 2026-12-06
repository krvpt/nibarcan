#include <array>
#include "bpe_tokenizer.hpp"
#include "dflash2_mtp.h"
#include "engine.hpp"
#include "server.hpp"
#include "sparse_global.h"
#include "vision_encoder.hpp"
#include "kernels_moe_dec2.h"
namespace inkling {
void launch_moe_nvfp4_ship_fused192_cpf(
    const SoaNVFP4Experts & gate_up, const SoaNVFP4Experts & down,
    const float * x_norm, const int32_t * topk_ids, const float * topk_w,
    float * tmp_act, float * out, hipStream_t stream,
    const float * post_conv_w, float * post_sconv_h, const float * post_res_add,
    float * scratch, int cpf);
void launch_moe_nvfp4_ship_fused192_ts(
    const SoaNVFP4Experts & gate_up, const SoaNVFP4Experts & down,
    const float * x_norm, const int32_t * topk_ids, const float * topk_w,
    float * tmp_act, float * out, hipStream_t stream,
    const float * post_conv_w, float * post_sconv_h, const float * post_res_add,
    float * scratch, unsigned long long * ts);
bool nib_direct_policy(int m, const char * spec);   // EXPERIMENT (engine.cpp, nib_direct.h)
}
#include "kernels_step7h_fused.h"
#include "kernels_decode_fused.h"
#include "kernels_step7j_fdot2.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <functional>
#include <iterator>
#include <numeric>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

using namespace inkling;

// Step 7F A/B switch parser: off/-1 = shipped kernel, auto/0 = MOE_V3_AUTO,
// alt/1 = MOE_V3_ALT, alt2/2 = MOE_V3_ALT2 (wo only).
static bool parse_v3_variant(const std::string & v, bool allow_alt2, bool allow_ship, int32_t * out) {
    if (v == "off"   || v == "-1") { *out = -1; return true; }
    if (v == "auto"  || v == "0")  { *out =  0; return true; }
    if (v == "alt"   || v == "1")  { *out =  1; return true; }
    if (allow_alt2 && (v == "alt2" || v == "2")) { *out = 2; return true; }
    if (v == "cache" || v == "3")  { *out =  3; return true; }
    if (allow_ship && (v == "ship"  || v == "4")) { *out = 4; return true; }
    if (allow_ship && (v == "ship3" || v == "5")) { *out = 5; return true; }
    return false;
}

static bool parse_v1v2v3(const std::string & v, int32_t * out) {
    if (v == "v1" || v == "0") { *out = 0; return true; }
    if (v == "v2" || v == "1") { *out = 1; return true; }
    if (v == "v3" || v == "2") { *out = 2; return true; }
    if (v == "v4" || v == "3") { *out = 3; return true; }
    if (v == "def" || v == "-1") { *out = -1; return true; }
    return false;
}

static bool parse_meta_fmt(const std::string & v, int32_t * out) {
    if (v == "q8") { *out = 0; return true; }
    if (v == "q4") { *out = 1; return true; }
    return false;
}

// --fp8-prefill / INKLING_FP8_PREFILL: off|0 = FP16 WMMA prefill, moe|1 = NVFP4 MoE on FP8 WMMA.
static bool parse_fp8_prefill(const std::string & v, int32_t * out) {
    if (v == "off" || v == "0") { *out = FP8_PREFILL_OFF; return true; }
    if (v == "moe" || v == "1") { *out = FP8_PREFILL_MOE; return true; }
    return false;
}

// INKLING_FP8_MIN_M: FP8 prefill engages for micro-batches with M > min_m (0 .. FP8_MAX_UBATCH).
static bool parse_fp8_min_m(const char * v, int32_t * out) {
    char * end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || x < 0 || x > FP8_MAX_UBATCH) return false;
    *out = (int32_t)x;
    return true;
}

// --ubatch / INKLING_UBATCH: prefill micro-batch size (512 default; 1024 / 2048 opt-in, FP8 path <= 1024).
static bool parse_ubatch(const char * v, int32_t * out) {
    char * end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (end == v || *end != '\0') return false;
    if (x != MAX_UBATCH && x != 1024 && x != PREFILL_MAX_UBATCH) return false;
    *out = (int32_t)x;
    return true;
}

static std::vector<int32_t> load_token_ids_file(const std::string & path) {
    std::ifstream f(path);
    std::vector<int32_t> ids;
    int32_t x;
    while (f >> x) ids.push_back(x);
    return ids;
}

static int ppl_chunk_tokens() {
    const char * e = std::getenv("NIB_PPL_CHUNK");
    const int v = (e && e[0]) ? std::atoi(e) : 512;
    return (v >= 64 && v % 2 == 0) ? v : 512;
}

static double compute_nll_from_logits(
        const float * logits, int n_tokens, const int32_t * target_ids, int start_pos, int count) {
    double nll = 0.0;
    for (int i = start_pos; i < start_pos + count; ++i) {
        const float * row = logits + (size_t)i * VOCAB_UNPADDED;
        float maxv = row[0];
        for (int v = 1; v < VOCAB_UNPADDED; ++v) {
            if (row[v] > maxv) maxv = row[v];
        }
        double sum_exp = 0.0;
        for (int v = 0; v < VOCAB_UNPADDED; ++v) {
            sum_exp += std::exp((double)(row[v] - maxv));
        }
        const int32_t tgt = target_ids[i + 1];
        double log_prob = (double)(row[tgt] - maxv) - std::log(sum_exp);
        nll -= log_prob;
    }
    return nll;
}

#ifndef NIB_VERSION
#define NIB_VERSION "0.4.0"
#endif
#ifndef NIB_GIT_SHA
#define NIB_GIT_SHA "unknown"
#endif
#ifndef NIB_GPU_TARGET
#define NIB_GPU_TARGET "gfx1100"
#endif

static void print_usage(const char * argv0) {
    std::fprintf(stderr,
        "Nib v%s (%s)\n"
        "Usage: %s <mode> [options]\n"
        "Modes:\n"
        "  bench    -m <gguf> [-c <max_ctx=262144>] [-d 0,8192,32768] [-p 512] [-n 128] [-r 3] [--kv-type q8_0|q4_1|q4_0] [--sparse-pages 0|112|192|224] [--sparse-meta q8|q4] [--no-graph]\n"
        "           [--wo-v3 off|auto|alt2|cache] [--moe-gu-v3 off|auto|alt|cache|ship|ship3] [--moe-dn-v3 off|auto|alt|cache] [--moe-fused-v3 off|auto|cache]\n"
        "  ppl      -m <gguf> -t <token_ids.txt> [-c 512] [--kv-type q8_0|q4_1|q4_0] [--sparse-pages 0|112|192|224] [--sparse-meta q8|q4] [--decode-ub1] [--no-graph]\n"
        "  oracle   -m <gguf> -t <token_ids.txt> -o <out_logits.bin> [--kv-type q8_0|q4_1|q4_0] [--sparse-pages 0|112|192|224] [--sparse-meta q8|q4] [--decode-ub1]\n"
        "  gen      -m <gguf> --prompt-file <text.txt> [-n 32] [-c 262144] [--kv-type q8_0|q4_1|q4_0] [--sparse-pages 0|112|192|224] [--sparse-meta q8|q4] [--no-graph]\n"
        "           [--mtp models/mtp.safetensors] [--spec-threshold 0.8] [--draft-ctx 8192] [--no-verify-batch]\n"
        "  vision   -m <gguf> --mmproj <mmproj.gguf> --image <img.png> [--prompt <text>] [-c 262144] [-d 0] [-n 256] [--kv-type q8_0|q4_1|q4_0] [--sparse-pages 0|112|192|224] [--sparse-meta q8|q4] [--bench-vision 5] [--dump-embeds <path>] [--no-graph]\n"
        "  serve    -m <gguf> [--host 127.0.0.1] [--port 4444] [--model-name inkling-2-mini] [--slots 4] [-c 262848] [--strict-slot-ctx] [--max-slot-ctx N] [--kv-type q8_0|q4_1|q4_0] [--sparse-pages 0|112|192|224] [--sparse-meta q8|q4]\n"
        "           [--default-temp 1.0] [--default-top-p 1.0] [--default-top-k 0] [--default-min-p 0.0] [--mtp models/mtp.safetensors] [--spec-threshold 0.8] [--draft-ctx 8192] [--mmproj <mmproj.gguf> | --no-vision] [--no-graph]\n"
        "  selftest -m <gguf> [--kv-type q8_0|q4_1|q4_0] [--sparse-pages 0|112|192|224] [--sparse-meta q8|q4] [--mtp models/mtp.safetensors] [--bench-mtp] [--cpu-embd] [--fp8-prefill]\n"
        "  --version  Print Nib version and target GPU architecture\n"
        "VRAM options (bench / gen / vision / serve):\n"
        "  --cpu-embd | --no-cpu-embd   token_embd.weight (~469 MiB) in pinned GPU-mapped host RAM instead of VRAM\n"
        "                               (off by default; on < 22 GiB GPUs it is auto-enabled with --mtp + vision;\n"
        "                               selftest / ppl / oracle honour it only when given explicitly)\n"
        "  --vision-keep-scratch        keep the ViT workspace resident between images (default: freed after each encode)\n"
        "  On GPUs with < 22 GiB VRAM, an unset --kv-type defaults to q4_1 and an unset -c is capped to keep\n"
        "  >= 768 MiB (>= ~1 GiB with vision) VRAM free; explicit flags are always respected.\n"
        "FP8 prefill & ubatch (every mode):\n"
        "  --ubatch <512|1024|2048>     prefill micro-batch size (default 512; env INKLING_UBATCH=512|1024|2048;\n"
        "                               1024 raises arithmetic intensity on RDNA4 FP8 at +~239 MiB VRAM)\n"
        "  --fp8-prefill [off|moe] | --no-fp8-prefill\n"
        "                               RDNA4 gfx1200/gfx1201 only: NVFP4 MoE GEMMs of prefill micro-batches\n"
        "                               with M > 256 tokens on FP8 WMMA (default off; env INKLING_FP8_PREFILL,\n"
        "                               INKLING_FP8_MIN_M=0..1024; CLI wins).  selftest --fp8-prefill gates\n"
        "                               a ubatch-sized FP8 vs FP16 prefill.\n",
        NIB_VERSION, NIB_GPU_TARGET, argv0);
}


// ============================================================================
// VRAM-aware defaults for tight (< 22 GiB) RDNA3/RDNA4 cards (e.g. 20 GB RX 7900 XT)
// ============================================================================
// On >= 22 GiB GPUs nothing changes except an explicit --cpu-embd.  Below that,
// and only for flags the user did not pass explicitly:
//   * --kv-type      -> q4_1
//   * --cpu-embd     -> on when both MTP and vision are loaded, or when the
//                       projected free VRAM after load is < 1 GiB
//   * -c / --ctx-size -> largest ctx (multiple of 1024 per slot) whose projected
//                       footprint leaves >= kHeadroom free (more with vision: the
//                       worst-case transient ViT workspace + 512 MiB)
// Footprint = weights (GGUF size, minus tok_embd if on host) + MTP (file + 96 MiB)
// + mmproj weights + engine KV/scratch (InklingEngine::estimate_state_bytes) +
// ~0.42 GiB HIP runtime / code objects / graphs (measured ~0.41 GiB on RX 7900 XT).
namespace {

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
constexpr double kMiB = 1024.0 * 1024.0;

static size_t file_size_or_zero(const std::string & p) {
    struct stat st;
    if (p.empty() || ::stat(p.c_str(), &st) != 0 || st.st_size <= 0) return 0;
    return (size_t)st.st_size;
}

struct VramProfileIn {
    std::string mode;
    std::string model_path;
    std::string mtp_path;
    std::string mmproj_path;
    bool        vision_on     = false;
    bool        explicit_ctx  = false;
    bool        explicit_kv   = false;
    int         cpu_embd_flag = -1;  // -1 unset, 0 --no-cpu-embd, 1 --cpu-embd
};

static const char * kv_name_of(KVType t) {
    return (t == KV_Q4_1) ? "q4_1" : (t == KV_Q4_0) ? "q4_0" : "q8_0";
}

static void apply_vram_profile(EngineConfig & cfg, const VramProfileIn & in) {
    if (in.cpu_embd_flag >= 0) cfg.cpu_embd = (in.cpu_embd_flag == 1);

    size_t dev_free = 0, dev_total = 0;
    if (hipSetDevice(0) != hipSuccess || hipMemGetInfo(&dev_free, &dev_total) != hipSuccess || dev_total == 0) {
        (void)hipGetLastError();
        return;
    }
    const size_t kTightBelow = (size_t)22 * 1024 * 1024 * 1024;
    if (dev_total >= kTightBelow) return;   // 24 GB XTX / 32 GB R9700 & up: zero behavioural change

    std::printf("[vram] tight GPU: %.2f GiB total, %.2f GiB free -> VRAM-aware defaults for unset flags\n",
                (double)dev_total / kGiB, (double)dev_free / kGiB);
    cfg.report_state_estimate = true;

    if (!in.explicit_kv && cfg.kv_type != KV_Q4_1) {
        cfg.kv_type = KV_Q4_1;
        std::printf("[vram]   --kv-type not set -> q4_1 (5.0 bits/val, ~40%% of q8_0 KV bytes; PPL-neutral on this model)\n");
    }

    const bool   mtp_on       = !in.mtp_path.empty();
    const size_t file_b       = file_size_or_zero(in.model_path);
    if (file_b == 0) {
        std::printf("[vram]   cannot stat model '%s'; keeping -c %d\n", in.model_path.c_str(), cfg.max_ctx);
        return;
    }
    const size_t tok_embd_b   = (size_t)VOCAB_PADDED * N_EMBD + (size_t)VOCAB_PADDED * (N_EMBD / 32) * sizeof(__half);
    const size_t est_gpu_full = estimate_gguf_gpu_weight_bytes(in.model_path, false);
    const size_t est_gpu_host = estimate_gguf_gpu_weight_bytes(in.model_path, true);
    const size_t model_b      = (est_gpu_full > 0) ? est_gpu_full : file_b;
    const size_t model_b_host = (est_gpu_host > 0) ? est_gpu_host : (model_b > tok_embd_b ? model_b - tok_embd_b : 0);
    if (model_b > dev_total) {
        std::printf("[vram]   WARNING: model weights (%.2f GiB) exceed total GPU VRAM (%.2f GiB) — "
                    "a >=20 GiB GPU (e.g. Radeon AI PRO R9700 32 GB / RX 7900 XT 20 GB / XTX 24 GB) is required "
                    "for full resident weights.\n",
                    (double)model_b / kGiB, (double)dev_total / kGiB);
    }
    const size_t mtp_b      = mtp_on
        ? (DFlash2Drafter::is_dflash2_checkpoint(in.mtp_path)
               ? DFlash2Drafter::estimate_vram_bytes()
               : file_size_or_zero(in.mtp_path) + (size_t)96 * 1024 * 1024)
        : 0;
    const size_t vis_w_b    = in.vision_on ? file_size_or_zero(in.mmproj_path) : 0;
    const size_t vis_ws_b   = in.vision_on ? VisionEncoder().estimate_max_encode_bytes() : 0;
    const size_t runtime_b  = (size_t)(0.42 * kGiB);   // measured ~0.41 GiB on RX 7900 XT / WSL2 (MTP + vision + graphs)
    const size_t headroom_b = in.vision_on
        ? std::max((size_t)768 * 1024 * 1024, vis_ws_b + (size_t)512 * 1024 * 1024)
        : (size_t)768 * 1024 * 1024;

    // Free VRAM projected after loading everything with `c` and `host_embd`.
    auto projected_free = [&](const EngineConfig & c, bool host_embd) -> double {
        const double used = (double)(host_embd ? model_b_host : model_b) + (double)mtp_b + (double)vis_w_b
                          + (double)runtime_b + (double)InklingEngine::estimate_state_bytes(c, mtp_on);
        return (double)dev_free - used;
    };

    if (in.cpu_embd_flag < 0 && mtp_on && in.vision_on && !cfg.cpu_embd) {
        cfg.cpu_embd = true;
        std::printf("[vram]   --cpu-embd not set, MTP + vision both loaded -> tok_embd in pinned host RAM (+%.1f MiB VRAM)\n",
                    (double)tok_embd_b / kMiB);
    }

    const int     n_slots = std::max(1, std::min(cfg.n_slots, (int)MAX_CONCURRENT_SLOTS));
    const int32_t step    = 1024 * n_slots;          // slot_ctx stays a multiple of 1024 (16 KV pages)
    const int32_t floor_c = std::max(step, 8192);

    if (!in.explicit_ctx) {
        auto fit_ctx = [&](bool host_embd) -> int32_t {
            EngineConfig c = cfg;
            const int32_t hi = (cfg.max_ctx / step) * step;
            for (int32_t ctx = hi; ctx >= floor_c; ctx -= step) {
                c.max_ctx = ctx;
                if (projected_free(c, host_embd) >= (double)headroom_b) return ctx;
            }
            return 0;
        };
        int32_t ctx = fit_ctx(cfg.cpu_embd);
        if (ctx == 0 && !cfg.cpu_embd && in.cpu_embd_flag < 0) {
            cfg.cpu_embd = true;
            std::printf("[vram]   even -c %d does not keep %.0f MiB free -> --cpu-embd auto-enabled\n",
                        floor_c, (double)headroom_b / kMiB);
            ctx = fit_ctx(true);
        }
        if (ctx == 0) {
            ctx = floor_c;
            std::printf("[vram]   WARNING: projected footprint exceeds VRAM even at -c %d; expect OOM or GTT spill "
                        "(drop --mtp / vision, or free VRAM held by other processes)\n", ctx);
        }
        if (ctx != cfg.max_ctx) {
            std::printf("[vram]   -c not set -> auto -c %d (%d slot%s x %d)\n",
                        ctx, n_slots, n_slots > 1 ? "s" : "", n_slots > 1 ? ctx / n_slots : ctx);
            cfg.max_ctx = ctx;
        }
    } else {
        double pf = projected_free(cfg, cfg.cpu_embd);
        if (pf < 1024.0 * kMiB && !cfg.cpu_embd && in.cpu_embd_flag < 0) {
            cfg.cpu_embd = true;
            std::printf("[vram]   explicit -c %d leaves only ~%.0f MiB free -> --cpu-embd auto-enabled (+%.1f MiB)\n",
                        cfg.max_ctx, pf / kMiB, (double)tok_embd_b / kMiB);
            pf = projected_free(cfg, true);
        }
        if (pf < (double)headroom_b) {
            std::printf("[vram]   WARNING: explicit -c %d projects only ~%.0f MiB free VRAM (< %.0f MiB target); "
                        "risk of OOM / PCIe GTT spill\n", cfg.max_ctx, pf / kMiB, (double)headroom_b / kMiB);
        }
    }

    std::printf("[vram]   profile: -c %d | kv=%s | cpu_embd=%s | mtp=%s | vision=%s | projected free after load ~%.0f MiB "
                "(target >= %.0f MiB%s)\n",
                cfg.max_ctx, kv_name_of(cfg.kv_type), cfg.cpu_embd ? "on" : "off",
                mtp_on ? "on" : "off", in.vision_on ? "on" : "off",
                projected_free(cfg, cfg.cpu_embd) / kMiB, (double)headroom_b / kMiB,
                in.vision_on ? ", incl. worst-case ViT workspace" : "");
    std::fflush(stdout);
}

} // namespace

// ============================================================================
// Step 8A: DSpark MTP speculative generation loop
// ============================================================================
namespace {

struct MtpSession {
    InklingEngine * eng = nullptr;
    SpecDrafter   * drafter = nullptr;
    float           threshold = 0.8f;
    bool            active = false;

    // telemetry
    long   rounds = 0;
    long   accepted = 0;
    long   m_sum = 0;
    long   m_hist[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};   // verify widths seen (index = m)
    long   tokens = 0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    long   draft_calls = 0;
    long   verify_calls = 0;

    double tok_per_round() const {
        return rounds > 0 ? (1.0 + (double)accepted / (double)rounds) : 0.0;
    }
    double avg_accepted() const { return rounds > 0 ? (double)accepted / (double)rounds : 0.0; }
    double avg_m() const { return rounds > 0 ? (double)m_sum / (double)rounds : 0.0; }
};

bool mtp_session_init(MtpSession & s, const std::string & mtp_path, InklingEngine & eng,
                      float threshold, bool verbose,
                      int draft_ctx = DSparkDrafter::DEFAULT_DRAFT_CTX) {
    static SpecDrafter holder;  // one drafter per process (see mtp_session_init callers)
    s.eng = &eng;
    s.threshold = threshold;
    s.drafter = &holder;
    int vocab = VOCAB_UNPADDED;
    if (!s.drafter->init(mtp_path, eng.weights(), eng.max_ctx(), vocab, eng.stream(), draft_ctx)) {
        return false;
    }
    if (!eng.enable_mtp_io()) return false;
    eng.set_tap_window(std::getenv("NIB_MTP_COMMIT_ALL") ? 0 : s.drafter->commit_window());
    eng.set_tap_hook([&s](const uint16_t * taps, const int32_t * toks, int n, int start) {
        if (start + n <= s.eng->tap_skip_below()) s.drafter->skip_commit(n, start);
        else s.drafter->commit(taps, n, start);
        if (toks != nullptr) s.drafter->note_tokens(toks, n);
    });
    s.active = true;
    if (verbose) {
        const double mtp_gib = (double)s.drafter->vram_bytes() / (1024.0 * 1024.0 * 1024.0);
        const double tot_gib = (double)(eng.total_vram_bytes() + s.drafter->vram_bytes()) / (1024.0 * 1024.0 * 1024.0);
        std::printf("[mtp] %s drafter online (threshold=%.2f, ctx=%d, head=%d rows, mtp=%.2f GiB, vram=%.2f GiB total)\n",
                    s.drafter->kind_name(), threshold, s.drafter->ctx(), s.drafter->short_rows(), mtp_gib, tot_gib);
        std::fflush(stdout);
    }
    return true;
}

// Greedy speculative generation of `n_gen` tokens from `anchor` at position
// eng.current_pos().  Appends emissions to `out` (and streams them via `emit`).
bool mtp_generate(MtpSession & s, int32_t anchor, int n_gen, std::vector<int32_t> & out,
                  const std::function<void(int32_t)> & emit, double * gen_ms) {
    InklingEngine & eng = *s.eng;
    hipEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr;
    (void)hipEventCreate(&ev0);
    (void)hipEventCreate(&ev1);
    (void)hipEventCreate(&ev2);
    int emitted = 0;
    std::vector<int32_t> round_tokens(8);
    auto t_start = std::chrono::steady_clock::now();
    while (emitted < n_gen) {
        const int32_t cur_anchor = anchor;
        if (emit) emit(cur_anchor);
        out.push_back(cur_anchor);
        ++emitted;
        if (emitted >= n_gen) break;
        s.drafter->note_tokens(&cur_anchor, 1);

        const int P = eng.current_pos();
        // ---- draft --------------------------------------------------------
        (void)hipEventRecord(ev0, eng.stream());
        DSparkDraft d = s.drafter->draft(cur_anchor, P);
        (void)hipEventRecord(ev1, eng.stream());
        (void)hipStreamSynchronize(eng.stream());
        float draft_ms = 0.0f;
        (void)hipEventElapsedTime(&draft_ms, ev0, ev1);
        s.draft_ms += draft_ms;
        ++s.draft_calls;

        int32_t drafts[8] = {0};
        float conf_f[7] = {0.0f};
        (void)hipMemcpy(conf_f, d.conf, sizeof(float) * 7, hipMemcpyDeviceToHost);
        (void)hipMemcpy(drafts, d.tokens, sizeof(int32_t) * 7, hipMemcpyDeviceToHost);

        // ---- confidence-gated exact verify width (m in 2..8) --------------
        int lead = 0;
        while (lead < 7 && conf_f[lead] > s.threshold) ++lead;
        const int m = std::max(2, std::min(8, lead + 1));
        round_tokens[0] = cur_anchor;
        for (int r = 1; r < m; ++r) round_tokens[(size_t)r] = drafts[r - 1];

        // ---- target verify ------------------------------------------------
        (void)hipEventRecord(ev1, eng.stream());
        if (!eng.verify_step(round_tokens.data(), m, P)) {
            (void)hipEventDestroy(ev0);
            (void)hipEventDestroy(ev1);
            (void)hipEventDestroy(ev2);
            return false;
        }
        (void)hipEventRecord(ev2, eng.stream());
        (void)hipStreamSynchronize(eng.stream());
        float verify_ms = 0.0f;
        (void)hipEventElapsedTime(&verify_ms, ev1, ev2);
        s.verify_ms += verify_ms;
        ++s.verify_calls;

        const int32_t * target = eng.host_target_ids();
        if (std::getenv("INKLING_MTP_DEBUG") != nullptr && s.rounds < 4) {
            {
                const int ck = s.drafter->cand_k();
                std::vector<int32_t> cand((size_t)7 * ck);
                std::vector<float> cval((size_t)7 * ck);
                (void)hipMemcpy(cand.data(), s.drafter->debug_cand_idx(), cand.size() * 4, hipMemcpyDeviceToHost);
                (void)hipMemcpy(cval.data(), s.drafter->debug_cand_val(), cval.size() * 4, hipMemcpyDeviceToHost);
                int in0 = -1, in1 = -1;
                for (int k = 0; k < ck; ++k) {
                    if (cand[(size_t)k] == target[0]) in0 = k;
                    if (cand[(size_t)ck + k] == target[1]) in1 = k;
                }
                std::printf("  [mtp-dbg] target0=%d in_cands=%d (val %.3f) | target1=%d in_cands=%d | base_max0=%.3f\n",
                            target[0], in0, in0 >= 0 ? cval[(size_t)in0] : 0.0f, target[1], in1,
                            *std::max_element(cval.begin(), cval.begin() + ck));
            }
            std::printf("  [mtp-dbg] P=%d m=%d conf=[", P, m);
            for (int i = 0; i < 7; ++i) std::printf("%.3f%s", conf_f[i], i < 6 ? " " : "");
            std::printf("] drafts=[");
            for (int i = 0; i < 7; ++i) std::printf("%d%s", drafts[i], i < 6 ? " " : "");
            std::printf("] target=[");
            for (int i = 0; i < m; ++i) std::printf("%d%s", target[i], i < m - 1 ? " " : "");
            std::printf("]\n");
            std::fflush(stdout);
        }
        int acc = 0;
        while (acc < m - 1 && target[acc] == drafts[acc]) ++acc;
        const int32_t next = target[acc];
        const int commit = acc + 1;
        eng.verify_rollback(P, commit, m);
        s.drafter->commit(eng.taps(), commit, P);

        for (int r = 0; r < acc; ++r) {
            if (emitted >= n_gen) break;
            if (emit) emit(drafts[r]);
            out.push_back(drafts[r]);
            ++emitted;
            s.drafter->note_tokens(&drafts[r], 1);
        }
        ++s.rounds;
        s.accepted += acc;
        s.m_sum += m; if ((m) >= 0 && (m) <= 8) ++s.m_hist[m];
        s.tokens += commit;
        anchor = next;
    }
    auto t_end = std::chrono::steady_clock::now();
    if (gen_ms) *gen_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    (void)hipEventDestroy(ev0);
    (void)hipEventDestroy(ev1);
    (void)hipEventDestroy(ev2);
    return true;
}

void mtp_print_stats(const MtpSession & s, int n_tokens, double ms) {
    if (s.rounds == 0) return;
    const double tps = (ms > 0.0) ? (double)n_tokens / (ms / 1000.0) : 0.0;
    std::printf("[mtp] %d tokens in %.2f ms = %.2f tok/s | rounds=%ld avg_accepted=%.2f tok/round=%.2f avg_m=%.2f\n",
                n_tokens, ms, tps, s.rounds, s.avg_accepted(), s.tok_per_round(), s.avg_m());
    std::printf("[mtp] per round: draft=%.2f ms verify=%.2f ms (%.2f ms/tok wall) | verify m: %ld calls\n",
                s.draft_ms / (double)s.draft_calls, s.verify_ms / (double)s.verify_calls,
                (ms > 0.0 && n_tokens > 0) ? ms / (double)n_tokens : 0.0, s.verify_calls);
    std::printf("[mtp] verify width histogram:");
    for (int m = 1; m <= 8; ++m) {
        if (s.m_hist[m]) std::printf(" m%d:%ld(%.0f%%)", m, s.m_hist[m], 100.0 * (double)s.m_hist[m] / (double)s.rounds);
    }
    std::printf("\n");
    std::fflush(stdout);
}

} // namespace


// ============================================================================
// Step 8A selftest: exactness of the speculative verify / rollback / generation
// ============================================================================
namespace {

struct SelftestResult {
    int failures = 0;
};

void st_fail(SelftestResult & r, const char * what) {
    std::printf("  [FAIL] %s\n", what);
    ++r.failures;
}

int32_t st_argmax(const float * logits, int n) {
    int32_t best = 0;
    for (int i = 1; i < n; ++i) {
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}

bool st_logits_equal(const std::vector<float> & a, const std::vector<float> & b, double * maxdiff) {
    if (a.size() != b.size()) return false;
    double md = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs((double)a[i] - (double)b[i]);
        if (d > md) md = d;
    }
    if (maxdiff) *maxdiff = md;
    return md == 0.0;
}

// Prefill the fixture prompt on a fresh state (and a fresh drafter context).
bool st_prefill_fixture(InklingEngine & eng, SpecDrafter * dr, const std::vector<int32_t> & prompt,
                        std::vector<float> * logits) {
    eng.reset_state();
    if (dr) dr->reset();
    return eng.prefill(prompt, false, logits);
}

// Issue #4: the exact GPU full-vocab sampler against the analytic distribution
// of the same logit row (row 0 of the engine's logits buffer = `logits`, the
// softcapped row the last decode step produced).  Fixed seeds -> deterministic.
//   * Z, p(excl) and the kept set must match the host's double-precision softmax.
//   * N bonus draws (no exclusion) must follow p:            chi-square gate.
//   * N residual draws (excl = argmax) must never return the excluded token and
//     must follow p(x) / (1 - p(argmax)), x != argmax:     chi-square gate.
//   * a min_p run must never leave { x : p(x) >= min_p * p_max }.
int run_selftest_sampler(InklingEngine & eng, const std::vector<float> & logits) {
    const int V = VOCAB_UNPADDED;
    if ((int)logits.size() < V) return 1;
    int failures = 0;
    const int32_t amax = (int32_t)(std::max_element(logits.begin(), logits.begin() + V) - logits.begin());

    // T = 1.5 flattens the row so the tail actually gets exercised.
    const float temp = 1.5f;
    const float inv_t = 1.0f / temp;
    const double mx = (double)logits[(size_t)amax];
    std::vector<double> p((size_t)V);
    double z = 0.0;
    for (int x = 0; x < V; ++x) {
        p[(size_t)x] = std::exp(((double)logits[(size_t)x] - mx) * (double)inv_t);
        z += p[(size_t)x];
    }
    for (double & v : p) v /= z;

    auto chi_square = [&](const std::vector<int> & cnt, int n, int32_t excl, double & chi, int & dof) {
        // Bins: every token with expected count >= 5, plus one pooled tail bin.
        const double pe = (excl >= 0) ? p[(size_t)excl] : 0.0;
        const double norm = 1.0 / (1.0 - pe);
        chi = 0.0;
        dof = -1;
        double tail_e = 0.0;
        long long tail_o = 0;
        for (int x = 0; x < V; ++x) {
            if (x == excl) continue;
            const double e = (double)n * p[(size_t)x] * norm;
            if (e >= 5.0) {
                const double d = (double)cnt[(size_t)x] - e;
                chi += d * d / e;
                ++dof;
            } else {
                tail_e += e;
                tail_o += cnt[(size_t)x];
            }
        }
        if (tail_e >= 5.0) {
            const double d = (double)tail_o - tail_e;
            chi += d * d / tail_e;
            ++dof;
        }
    };

    const int n_draw = 20000;
    for (int mode = 0; mode < 2; ++mode) {
        const int32_t excl = (mode == 0) ? -1 : amax;
        std::vector<int> cnt((size_t)V, 0);
        int bad = 0;
        double z_rel = 0.0, pd_err = 0.0;
        for (int i = 0; i < n_draw; ++i) {
            int32_t tok = -1;
            float st[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            const uint64_t seed = 0x9E3779B97F4A7C15ull * (uint64_t)(i + 1) + (uint64_t)mode;
            if (!eng.sample_rows_full_to_host(1, inv_t, 0.0f, &excl, seed, &tok, st)) { ++bad; break; }
            if (tok < 0 || tok >= V || tok == excl) { ++bad; continue; }
            ++cnt[(size_t)tok];
            if (i == 0) {
                z_rel = std::fabs((double)st[1] / z - 1.0);
                if (excl >= 0) pd_err = std::fabs((double)st[2] / (double)st[1] - p[(size_t)excl]);
            }
        }
        double chi = 0.0;
        int dof = 0;
        chi_square(cnt, n_draw, excl, chi, dof);
        // ~6 sigma above the chi-square mean (dof) for a deterministic, non-flaky gate.
        const double lim = (double)dof + 6.0 * std::sqrt(2.0 * (double)std::max(dof, 1));
        const bool ok = (bad == 0) && (chi <= lim) && (z_rel < 1e-4) && (pd_err < 1e-5);
        std::printf("[selftest] sampler %-8s T=%.1f: %d draws, bad=%d, chi2=%.1f (dof=%d, gate %.1f), |Z/Z_ref-1|=%.2e, |p(excl)-ref|=%.2e, p(argmax)=%.4f -> %s\n",
                    (mode == 0) ? "bonus" : "residual", temp, n_draw, bad, chi, dof, lim, z_rel, pd_err,
                    p[(size_t)amax], ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    }

    // min_p: no draw may fall outside the kept set.
    {
        const float min_p = 0.05f;
        int out_of_set = 0, bad = 0;
        for (int i = 0; i < 4000; ++i) {
            int32_t tok = -1;
            float st[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            const int32_t excl = -1;
            if (!eng.sample_rows_full_to_host(1, inv_t, min_p, &excl, 0xA5A5ull + (uint64_t)i, &tok, st) ||
                tok < 0 || tok >= V) { ++bad; continue; }
            if (p[(size_t)tok] < (double)min_p * p[(size_t)amax] * (1.0 - 1e-5)) ++out_of_set;
        }
        const bool ok = (bad == 0 && out_of_set == 0);
        std::printf("[selftest] sampler min_p=%.2f: 4000 draws, bad=%d, outside kept set=%d -> %s\n",
                    min_p, bad, out_of_set, ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    }

    // Heterogeneous batch sampler: 4 items with distinct (inv_t, min_p, seed) must
    // match 4 independent solo draws bit-for-bit (batch-invariance of seeded sampling).
    {
        const int32_t  rows[4]  = { 0, 0, 0, 0 };
        const float    invts[4] = { 1.0f / 0.6f, 1.0f / 1.0f, 1.0f / 1.5f, 1.0f / 2.0f };
        const float    minps[4] = { 0.0f, 0.05f, 0.0f, 0.10f };
        const uint64_t seeds[4] = { 0x1111222233334444ull, 0x5555666677778888ull,
                                    0x9999AAAABBBBCCCCull, 0xDDDDEEEEFFFF0001ull };
        int32_t b_tok[4] = { -1, -1, -1, -1 };
        float   b_st[16] = {};
        int mismatches = 0;
        bool ok = eng.sample_batch_rows_full_to_host(4, rows, invts, minps, seeds, b_tok, b_st);
        if (ok) {
            for (int k = 0; k < 4; ++k) {
                int32_t s_tok = -1;
                float   s_st[4] = {};
                const int32_t excl = -1;
                if (!eng.sample_rows_full_to_host(1, invts[k], minps[k], &excl, seeds[k], &s_tok, s_st) ||
                    s_tok != b_tok[k] || s_st[1] != b_st[4 * k + 1]) {
                    ++mismatches;
                }
            }
        }
        ok = ok && (mismatches == 0);
        std::printf("[selftest] sampler batch(4x heterogeneous): mismatches=%d -> %s\n",
                    mismatches, ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    }
    std::fflush(stdout);
    return failures;
}

// FP8 prefill gate (selftest --fp8-prefill): one ubatch-sized text prompt prefilled with every GEMM on
// FP16 WMMA and with the NVFP4 MoE on FP8 WMMA; the last-row logits must agree (cos >= 0.997,
// identical argmax, all finite — E4M3's 3-bit mantissa across 24 MoE layers yields cos ~0.9985 on
// NVFP4-All, matching Test 11's single-layer 0.9984 budget while catching any scale/layout defect).
// Leaves the engine with FP8 prefill enabled.
int run_selftest_fp8_prefill(InklingEngine & eng, int32_t min_m) {
    const int M = eng.prefill_ubatch();
    if (!rdna4_fp8_prefill_supported()) {
        std::printf("[selftest] FP8 prefill gate: SKIP (needs an RDNA4 GPU and a gfx1200/gfx1201 build)\n");
        return 0;
    }
    if (min_m >= M) {
        std::printf("[selftest] FP8 prefill gate: SKIP (INKLING_FP8_MIN_M=%d: FP8 never engages at M=%d)\n", min_m, M);
        return 0;
    }
    static const char * kText =
        "The lighthouse keeper climbed the spiral stairs at dusk, counting the iron steps as his father had "
        "taught him. Below, the harbour emptied of fishing boats one by one, their lanterns swinging like "
        "slow pendulums. He trimmed the wick, polished the great lens, and wrote the weather in the log: wind "
        "from the north-east, falling barometer, a long swell rolling in from the open sea.\n\n"
        "In the coastal observatory across the bay, three surveyors compared tide tables from the previous "
        "decade against the copper gauge bolted to the granite jetty. Autumn storms had shifted the sandbar "
        "forty yards south, narrowing the eastern channel that merchant steamers relied on before winter fogs "
        "settled over the estuary. Every Tuesday a clerk sent updated soundings to the harbour master by "
        "telegraph, along with notes on driftwood, buoys that had slipped their moorings, and the migration "
        "of grey seals onto the outer skerries.\n\n"
        "Farther inland, the railway line followed an old Roman road through limestone valleys where apple "
        "orchards bordered terraced pastures. The morning freight carried crates of cider, slate tiles from "
        "the quarry near Penrith, and sacks of winter wheat bound for the granaries in Bristol. At each small "
        "station the fireman stepped down with a long-spouted oil can while the guard exchanged mail pouches "
        "with the postmaster and checked the brass pressure gauge on the brake van.\n\n"
        "During the late nineteenth century, advances in marine chronometers transformed navigation across "
        "open oceans. Watchmakers balanced brass and steel rims to cancel thermal expansion, while jewel "
        "bearings cut friction in the escapement so that a ship six weeks out of port could still determine "
        "its longitude within a couple of nautical miles. Naval hydrographers paired those instruments with "
        "sextant observations at local noon, compiling charts whose depth contours remained accurate for "
        "generations of captains.\n\n"
        "Meanwhile, botanists cataloguing alpine meadows documented how snowmelt timing governs the sequence "
        "of spring blooms. Saxifrages and gentians emerge within days of bare ground appearing along south-"
        "facing ridges, whereas north-facing hollows hold packed drifts well into July. Pollinators track "
        "that moving wave of nectar up the mountainside, linking lowland orchards to high scree slopes in a "
        "seasonal circuit that depends heavily on night-time frost frequency.\n\n"
        "In the municipal archive, librarians restored nineteenth-century architectural drawings on linen "
        "paper using wheat-starch paste and fine Japanese tissue. The folios showed proposed bridges, water "
        "pumping stations, public markets, and cast-iron conservatories—half of them built and still standing, "
        "the other half abandoned after council debates over municipal bonds. Marginalia in faint graphite "
        "recorded the engineers' second thoughts about masonry foundations on clay riverbanks.\n\n"
        "Modern radio telescopes detect faint hydrogen emission lines from galaxies billions of light-years "
        "away by linking dozens of parabolic dishes across continents into a single virtual aperture. Atomic "
        "clocks stamp every waveform with picosecond precision so correlators can align signals recorded in "
        "Chile, South Africa, and northern Europe. When astronomers reconstruct the interference pattern, they "
        "obtain angular resolution fine enough to map cold gas clouds orbiting active galactic nuclei.\n\n"
        "Back in the kitchen of the dockside bakery, the night shift weighed rye flour, warm water, and "
        "sourdough starter into oak troughs before midnight. By four in the morning the brick ovens had been "
        "raked clear of ash, and loaves scored with diagonal slashes went in on long wooden peels. Steam "
        "hissed through the damper vents, turning the crusts mahogany brown just as the first ferry whistle "
        "echoed across the water.\n\n"
        "Geologists drilling sediment cores from the floor of an ancient glacial lake read past climates in "
        "millimetre-thin varves: pale silt layers deposited during summer meltwater surges alternating with "
        "dark organic bands laid down under winter ice. Trapped pollen grains reveal when birch and pine gave "
        "way to oak woodland, and microscopic volcanic glass shards pin down exact eruption dates across "
        "distant basins. Each core tube is split lengthwise, photographed under polarized light, and sampled "
        "at intervals corresponding to single decades.\n\n"
        "Along the shipyard slipway, apprentices steamed oak planks in a long cedar box until the timber "
        "bent smoothly around the curved frames of a thirty-foot cutter. Copper rivets were driven through "
        "pre-drilled holes and peened over roves while the wood was still hot, locking the strakes tight "
        "before the caulking mallet drove spun cotton and pine pitch into the seams. When the hull finally "
        "slid down tallowed timbers into the tide, not a drop seeped into the bilge.\n\n"
        "In computational fluid dynamics, simulating turbulent flow over an airfoil requires balancing mesh "
        "resolution against memory bandwidth. Boundary layers near the leading edge demand thin prismatic "
        "cells to capture shear stress accurately, while the wake far downstream can use coarser hexahedral "
        "blocks. Adaptive refinement schemes monitor vorticity gradients between timesteps, subdividing cells "
        "only where eddies form and coarsening regions where the flow returns to laminar equilibrium.\n\n"
        "By sunrise the wind had veered west and the clouds broke into silver bands above the headland. The "
        "keeper extinguished the lamp, drew the linen curtains across the glass to shield the Fresnel prisms "
        "from direct sun, and descended to the stone courtyard where the supply boat was already tying up "
        "beside the crane with fresh coal, salt pork, and a bundle of newspapers from the mainland.\n";
    BpeTokenizer bpe;
    bpe.init(eng.tokenizer());
    const std::vector<int32_t> para = bpe.encode(kText, /*parse_special=*/false);
    if (para.empty()) {
        std::printf("[selftest] FP8 prefill gate: FAIL (tokenizer produced no tokens)\n");
        return 1;
    }
    std::vector<int32_t> prompt;
    prompt.reserve(M);
    while ((int)prompt.size() < M) {
        prompt.insert(prompt.end(), para.begin(), para.end());
    }
    prompt.resize(M);

    std::vector<float> l16, l8;
    eng.set_fp8_prefill(FP8_PREFILL_OFF);
    eng.reset_state();
    const bool ok16 = eng.prefill(prompt, false, &l16);
    eng.set_fp8_prefill(FP8_PREFILL_MOE);
    eng.reset_state();
    const bool ok8 = eng.prefill(prompt, false, &l8);
    eng.reset_state();
    if (!ok16 || !ok8 || (int)l16.size() < VOCAB_UNPADDED || (int)l8.size() < VOCAB_UNPADDED) {
        std::printf("[selftest] FP8 prefill gate: FAIL (prefill failed)\n");
        return 1;
    }
    int nonfinite = 0;
    double dot = 0.0, n16 = 0.0, n8 = 0.0, max_diff = 0.0;
    for (int v = 0; v < VOCAB_UNPADDED; ++v) {
        if (!std::isfinite(l16[v]) || !std::isfinite(l8[v])) {
            ++nonfinite;
            continue;
        }
        dot += (double)l16[v] * l8[v];
        n16 += (double)l16[v] * l16[v];
        n8  += (double)l8[v] * l8[v];
        max_diff = std::max(max_diff, std::fabs((double)l16[v] - (double)l8[v]));
    }
    const double cos_sim = dot / (std::sqrt(n16 * n8) + 1e-12);
    const int32_t a16 = st_argmax(l16.data(), VOCAB_UNPADDED);
    const int32_t a8  = st_argmax(l8.data(), VOCAB_UNPADDED);
    const bool pass = nonfinite == 0 && cos_sim >= 0.997 && a16 == a8;
    std::printf("[SELFTEST] FP8 vs FP16 prefill (M=%d, min_m=%d): argmax fp16=%d fp8=%d | max_diff=%.5f | "
                "cos_sim=%.7f | non-finite=%d -> %s\n",
                M, min_m, a16, a8, max_diff, cos_sim, nonfinite, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

SelftestResult run_selftest_mtp(InklingEngine & eng, SpecDrafter & dr, float threshold, bool bench) {
    SelftestResult res;
    const std::vector<int32_t> prompt = { 1, 100, 200, 300, 400 };
    const int32_t probe = 77;
    const int32_t tok[8] = { 11, 22, 33, 44, 55, 66, 77, 88 };

    // ---- (0) drafter GEMV differential ------------------------------------
    (void)dr.debug_gemv_check();
    (void)dr.debug_shortlist_check();
    {
        // anchor sensitivity: the block input must depend on the anchor token
        std::vector<float> l0(N_EMBD);
        const size_t ncand = (size_t)7 * (size_t)dr.cand_k();
        std::vector<float> b0(ncand), b1(ncand);
        (void)hipStreamSynchronize(eng.stream());
        (void)dr.draft(100, 5);
        (void)dr.debug_base_copy(b0.data());
        (void)dr.draft(101, 5);
        (void)dr.debug_base_copy(b1.data());
        double md = 0.0;
        for (size_t i = 0; i < b0.size(); ++i) md = std::max(md, (double)std::fabs((double)b0[i] - (double)b1[i]));
        (void)l0;
        std::printf("[selftest] draft anchor sensitivity (100 vs 101): max |d(logit)| = %.6g\n", md);
        // context sensitivity: same anchor, empty vs populated draft context
        (void)dr.draft(100, 5);
        (void)dr.debug_base_copy(b0.data());
        dr.reset();
        (void)dr.draft(100, 5);
        (void)dr.debug_base_copy(b1.data());
        double mc = 0.0;
        for (size_t i = 0; i < b0.size(); ++i) mc = std::max(mc, (double)std::fabs((double)b0[i] - (double)b1[i]));
        std::printf("[selftest] draft context sensitivity (populated vs reset): max |d(logit)| = %.6g\n", mc);
    }
    {
        std::vector<float> tn(N_EMBD), on(N_EMBD);
        (void)hipMemcpy(tn.data(), eng.weights().tok_norm, tn.size() * 4, hipMemcpyDeviceToHost);
        (void)hipMemcpy(on.data(), eng.weights().output_norm, on.size() * 4, hipMemcpyDeviceToHost);
        double a = 0.0, b = 0.0;
        for (int i = 0; i < N_EMBD; ++i) { a += (double)tn[(size_t)i] * tn[(size_t)i]; b += (double)on[(size_t)i] * on[(size_t)i]; }
        std::printf("[selftest] tok_norm rms=%.4f  output_norm rms=%.4f\n",
                    std::sqrt(a / N_EMBD), std::sqrt(b / N_EMBD));
    }

    // ---- (A) verify(m) == m sequential decode steps ------------------------
    if (std::getenv("INKLING_ST_A1") != nullptr) {
        // debug: does the batched verify path reproduce a single decode step?
        std::vector<float> ref_logits;
        if (!st_prefill_fixture(eng, nullptr, prompt, nullptr)) { st_fail(res, "prefill"); return res; }
        const int P1 = eng.current_pos();
        const int32_t ra = eng.decode_step(tok[0], &ref_logits);
        if (!st_prefill_fixture(eng, nullptr, prompt, nullptr)) { st_fail(res, "prefill"); return res; }
        if (!eng.verify_step(tok, 1, P1)) { st_fail(res, "verify_step"); return res; }
        std::vector<float> vlog;
        eng.verify_logits_to_host(1, vlog);
        double md = 0.0;
        const bool eq = st_logits_equal(vlog, ref_logits, &md);
        std::printf("  [A1] m=1: argmax %d vs %d, max |d(logit)| = %.6g\n", eng.host_target_ids()[0], ra, md);
        (void)eq;
    }
    {
        std::printf("[selftest] A: verify(m) vs sequential decode (argmax + bit-exact logits)\n");
        for (int m : {2, 4, 8}) {
            std::vector<std::vector<float>> ref_logits((size_t)m);
            std::vector<int32_t> ref_arg((size_t)m, -1);
            if (!st_prefill_fixture(eng, nullptr, prompt, nullptr)) { st_fail(res, "prefill"); return res; }
            const int P = eng.current_pos();
            for (int r = 0; r < m; ++r) {
                ref_arg[(size_t)r] = eng.decode_step(tok[r], &ref_logits[(size_t)r]);
            }
            if (!st_prefill_fixture(eng, nullptr, prompt, nullptr)) { st_fail(res, "prefill"); return res; }
            if (!eng.verify_step(tok, m, P)) { st_fail(res, "verify_step"); return res; }
            const int32_t * tgt = eng.host_target_ids();
            std::vector<float> vlog;
            eng.verify_logits_to_host(m, vlog);
            bool ok = true;
            for (int r = 0; r < m; ++r) {
                if (tgt[r] != ref_arg[(size_t)r]) {
                    std::printf("  [FAIL] m=%d row %d: verify argmax %d != decode %d\n", m, r, tgt[r], ref_arg[(size_t)r]);
                    ok = false;
                }
                std::vector<float> row(vlog.begin() + (size_t)r * VOCAB_UNPADDED,
                                       vlog.begin() + (size_t)(r + 1) * VOCAB_UNPADDED);
                double md = 0.0;
                if (!st_logits_equal(row, ref_logits[(size_t)r], &md)) {
                    std::printf("  [FAIL] m=%d row %d: logits differ (max |d| = %.6g)\n", m, r, md);
                    ok = false;
                }
            }
            if (ok) std::printf("  [ok]   m=%d: %d rows bit-identical to sequential decode\n", m, m);
            if (!ok) ++res.failures;
        }
    }

    // ---- (B) verify_rollback(commit) == decode after `commit` tokens -------
    {
        std::printf("[selftest] B: verify_rollback(commit) vs decode (bit-exact next-step logits)\n");
        for (int m : {2, 4, 8}) {
            bool all_ok = true;
            for (int commit = 1; commit <= m; ++commit) {
                std::vector<float> ref_logits;
                std::vector<std::vector<float>> ref_hists;
                if (!st_prefill_fixture(eng, nullptr, prompt, nullptr)) { st_fail(res, "prefill"); return res; }
                const int P = eng.current_pos();
                for (int r = 0; r < commit; ++r) (void)eng.decode_step(tok[r], nullptr);
                ref_hists.resize((size_t)N_LAYER_SLOTS);
                for (int sl = 0; sl < N_LAYER_SLOTS; ++sl) eng.debug_dump_hist(sl, ref_hists[(size_t)sl]);
                (void)eng.decode_step(probe, &ref_logits);
                if (!st_prefill_fixture(eng, nullptr, prompt, nullptr)) { st_fail(res, "prefill"); return res; }
                if (!eng.verify_step(tok, m, P)) { st_fail(res, "verify_step"); return res; }
                eng.verify_rollback(P, commit, m);
                if (eng.current_pos() != P + commit) {
                    std::printf("  [FAIL] m=%d commit=%d: cur_pos %d != %d\n", m, commit, eng.current_pos(), P + commit);
                    all_ok = false;
                    continue;
                }
                std::vector<float> test_logits;
                if (std::getenv("INKLING_ST_DEBUG") != nullptr) {
                    // compare the probe's short-conv history with the reference's
                    std::vector<float> h_test;
                    int wslot = -1, wch = -1;
                    double worst = 0.0;
                    for (int sl = 0; sl < N_LAYER_SLOTS; ++sl) {
                        eng.debug_dump_hist(sl, h_test);
                        const std::vector<float> & h_ref = ref_hists[(size_t)sl];
                        for (size_t i = 0; i < h_ref.size(); ++i) {
                            const double d = std::fabs((double)h_ref[i] - (double)h_test[i]);
                            if (d > worst) { worst = d; wslot = sl; wch = (int)i; }
                        }
                    }
                    {
                        std::vector<float> ht;
                        std::string bad_slots;
                        for (int sl = 0; sl < N_LAYER_SLOTS; ++sl) {
                            eng.debug_dump_hist(sl, ht);
                            double w2 = 0.0;
                            for (size_t i = 0; i < ht.size(); ++i) {
                                w2 = std::max(w2, (double)std::fabs((double)ref_hists[(size_t)sl][i] - (double)ht[i]));
                            }
                            if (w2 > 0.0) bad_slots += " " + std::to_string(sl) + "(" + std::to_string((int)w2) + ")";
                        }
                        std::printf("           differing slots:%s\n", bad_slots.c_str());
                    }
                    const int c = wch / N_CONV_HIST;
                    std::printf("    [dbg] m=%d commit=%d PRE-PROBE hist max|d|=%.6g slot %d ch %d (tap ffn=%d)\n",
                                m, commit, worst, wslot, c,
                                c >= 2 * N_KV + N_EMBD);
                    if (wslot >= 0) {
                        eng.debug_dump_hist(wslot, h_test);
                        std::printf("           ref=[%.6f %.6f %.6f] test=[%.6f %.6f %.6f]\n",
                                    ref_hists[(size_t)wslot][c * 3 + 0], ref_hists[(size_t)wslot][c * 3 + 1],
                                    ref_hists[(size_t)wslot][c * 3 + 2], h_test[c * 3 + 0],
                                    h_test[c * 3 + 1], h_test[c * 3 + 2]);
                    }
                }
                (void)eng.decode_step(probe, &test_logits);
                double md = 0.0;
                if (!st_logits_equal(ref_logits, test_logits, &md)) {
                    std::printf("  [FAIL] m=%d commit=%d: next-step logits differ (max |d| = %.6g)\n", m, commit, md);
                    all_ok = false;
                }
            }
            if (all_ok) std::printf("  [ok]   m=%d: rollback exact for commit = 1..%d\n", m, m);
            if (!all_ok) ++res.failures;
        }
    }

    // ---- (C) 64-token greedy parity: plain decode vs MTP ------------------
    {
        std::printf("[selftest] C: 64-token greedy parity (non-MTP vs --mtp)\n");
        std::vector<float> logits;
        if (!st_prefill_fixture(eng, nullptr, prompt, &logits)) { st_fail(res, "prefill"); return res; }
        int32_t cur = st_argmax(logits.data(), VOCAB_UNPADDED);
        std::vector<int32_t> ref;
        for (int i = 0; i < 64; ++i) {
            ref.push_back(cur);
            cur = eng.decode_step(cur, nullptr);
            if (cur < 0) break;
        }
        // MTP run (the tap hook fills the drafter context during the prefill)
        MtpSession mtp;
        mtp.eng = &eng;
        mtp.drafter = &dr;
        mtp.threshold = threshold;
        mtp.active = true;
        if (!st_prefill_fixture(eng, &dr, prompt, &logits)) { st_fail(res, "prefill"); return res; }
        cur = st_argmax(logits.data(), VOCAB_UNPADDED);
        dr.reset();
        std::vector<int32_t> got;
        double gen_ms = 0.0;
        if (!mtp_generate(mtp, cur, (int)ref.size(), got, nullptr, &gen_ms)) { st_fail(res, "mtp_generate"); return res; }
        int mismatch = -1;
        for (size_t i = 0; i < ref.size() && i < got.size(); ++i) {
            if (ref[i] != got[i]) { mismatch = (int)i; break; }
        }
        if (got.size() != ref.size()) {
            std::printf("  [FAIL] token count %zu != %zu\n", got.size(), ref.size());
            ++res.failures;
        } else if (mismatch >= 0) {
            std::printf("  [FAIL] mismatch at token %d: non-MTP %d vs MTP %d\n", mismatch, ref[(size_t)mismatch],
                        got[(size_t)mismatch]);
            ++res.failures;
        } else {
            std::printf("  [ok]   all %zu tokens identical\n", ref.size());
        }
        mtp_print_stats(mtp, (int)got.size(), gen_ms);
    }

    // ---- (D) timing breakdown for Step 8B ---------------------------------
    if (bench) {
        std::printf("[selftest] D: verify(m) / draft timing breakdown\n");
        std::vector<float> logits;
        if (!st_prefill_fixture(eng, nullptr, prompt, &logits)) { st_fail(res, "prefill"); return res; }
        const int32_t tokv[8] = { 11, 22, 33, 44, 55, 66, 77, 88 };
        for (int m : {1, 2, 4, 8}) {
            const int reps = (m == 1) ? 16 : (m == 2 ? 8 : 4);
            (void)eng.verify_step(tokv, m, eng.current_pos()); // warm
            hipEvent_t e0, e1;
            (void)hipEventCreate(&e0);
            (void)hipEventCreate(&e1);
            (void)hipEventRecord(e0, eng.stream());
            for (int i = 0; i < reps; ++i) {
                (void)eng.verify_step(tokv, m, eng.current_pos());
            }
            (void)hipEventRecord(e1, eng.stream());
            (void)hipStreamSynchronize(eng.stream());
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, e0, e1);
            std::printf("  verify m=%d: %.3f ms/call (%.3f ms per row)\n", m, ms / reps, ms / reps / m);
            (void)hipEventDestroy(e0);
            (void)hipEventDestroy(e1);
        }
        {
            const int reps = 8;
            (void)dr.draft(1000, eng.current_pos());
            hipEvent_t e0, e1;
            (void)hipEventCreate(&e0);
            (void)hipEventCreate(&e1);
            (void)hipEventRecord(e0, eng.stream());
            for (int i = 0; i < reps; ++i) (void)dr.draft(1000 + i, eng.current_pos());
            (void)hipEventRecord(e1, eng.stream());
            (void)hipStreamSynchronize(eng.stream());
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, e0, e1);
            std::printf("  draft: %.3f ms/call (ctx=%d)\n", ms / reps, dr.ctx());
            (void)hipEventDestroy(e0);
            (void)hipEventDestroy(e1);
        }
    }
    return res;
}

} // namespace

// ============================================================================
// moebench: isolated decode-MoE timing on real weights (one NVFP4 layer). Each variant is captured as a
// HIP graph of 64 calls cycling 16 disjoint top-8 expert sets (all 128 experts, ~573 MB, > 96 MB MALL),
// then replayed; reports us/call and GB/s over the 35.83 MB a call must stream.
// ============================================================================
namespace inkling {
void launch_moe_nvfp4_gate_up_ship(const SoaNVFP4Experts & gate_up, const float * x_norm,
                                   const int32_t * topk_ids, float * act, hipStream_t stream);
void launch_moe_nvfp4_down_ship(const SoaNVFP4Experts & down, const float * act, const int32_t * topk_ids,
                                const float * topk_w, float * out, hipStream_t stream,
                                const float * post_conv_w, float * post_sconv_h, const float * post_res_add,
                                float * raw_out);
}
#define MB_CHECK(x) do { hipError_t mb_e_ = (x); if (mb_e_ != hipSuccess) { \
    std::fprintf(stderr, "HIP error %d (%s) at %s:%d: %s\n", (int)mb_e_, hipGetErrorString(mb_e_), __FILE__, __LINE__, #x); \
    std::abort(); } } while (0)
static int moebench_run(InklingEngine & eng) {
    const char * le = std::getenv("MOEB_LAYER");
    const int phys = (le && le[0]) ? std::atoi(le) : 6;
    const PhysLayerWeights & L = eng.weights().layers[phys];
    if (!L.is_nvfp4) { std::fprintf(stderr, "moebench: layer %d is not NVFP4\n", phys); return 1; }
    hipStream_t st = eng.stream();
    constexpr int NSETS = 16, NCALL = 64, REPS = 10;   // (lm_head test: 64 x ~0.5 ms per graph)
    std::vector<int32_t> perm(N_EXPERT);
    for (int i = 0; i < N_EXPERT; ++i) perm[i] = i;
    std::mt19937 rng(1234);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int32_t> ids(perm.begin(), perm.end());               // NSETS x TOP_K disjoint sets
    std::vector<float> tw((size_t)NSETS * TOP_K, 1.0f / TOP_K);
    std::vector<float> x(N_EMBD);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto & v : x) v = nd(rng);
    int32_t * d_ids = nullptr; float * d_tw = nullptr, * d_x = nullptr, * d_act = nullptr, * d_out = nullptr;
    float * d_res = nullptr, * d_hist = nullptr, * d_scr = nullptr; unsigned * d_sink = nullptr;
    MB_CHECK(hipMalloc(&d_ids, ids.size() * 4)); MB_CHECK(hipMalloc(&d_tw, tw.size() * 4));
    MB_CHECK(hipMalloc(&d_x, N_EMBD * 4)); MB_CHECK(hipMalloc(&d_act, (size_t)TOP_K * N_FF_EXP * 4));
    MB_CHECK(hipMalloc(&d_out, N_EMBD * 4)); MB_CHECK(hipMalloc(&d_res, N_EMBD * 4));
    MB_CHECK(hipMalloc(&d_hist, (size_t)N_EMBD * N_CONV_HIST * 4)); MB_CHECK(hipMalloc(&d_scr, 1024 * 4));
    MB_CHECK(hipMalloc(&d_sink, (size_t)(1 << 20) * 4));
    MB_CHECK(hipMemcpy(d_ids, ids.data(), ids.size() * 4, hipMemcpyHostToDevice));
    MB_CHECK(hipMemcpy(d_tw, tw.data(), tw.size() * 4, hipMemcpyHostToDevice));
    MB_CHECK(hipMemcpy(d_x, x.data(), N_EMBD * 4, hipMemcpyHostToDevice));
    MB_CHECK(hipMemset(d_res, 0, N_EMBD * 4)); MB_CHECK(hipMemset(d_hist, 0, (size_t)N_EMBD * N_CONV_HIST * 4));
    MB_CHECK(hipMemset(d_scr, 0, 1024 * 4));
    const double bytes = 35831808.0;
    std::printf("[moebench] layer %d (NVFP4), %d calls/graph x %d reps, 16 disjoint expert sets\n", phys, NCALL, REPS);
    auto time_graph = [&](const char * name, const std::function<void(int)> & launch_one) {
        MB_CHECK(hipStreamSynchronize(st));
        hipGraph_t g = nullptr; hipGraphExec_t ge = nullptr;
        MB_CHECK(hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal));
        for (int i = 0; i < NCALL; ++i) launch_one(i % NSETS);
        MB_CHECK(hipStreamEndCapture(st, &g));
        MB_CHECK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        for (int r = 0; r < 3; ++r) MB_CHECK(hipGraphLaunch(ge, st));
        MB_CHECK(hipStreamSynchronize(st));
        hipEvent_t e0, e1; MB_CHECK(hipEventCreate(&e0)); MB_CHECK(hipEventCreate(&e1));
        MB_CHECK(hipEventRecord(e0, st));
        for (int r = 0; r < REPS; ++r) MB_CHECK(hipGraphLaunch(ge, st));
        MB_CHECK(hipEventRecord(e1, st));
        MB_CHECK(hipEventSynchronize(e1));
        float ms = 0.0f; MB_CHECK(hipEventElapsedTime(&ms, e0, e1));
        const double us = 1000.0 * ms / (REPS * NCALL);
        std::printf("  %-44s %8.2f us/call  %7.1f GB/s\n", name, us, bytes / (us * 1e3));
        std::fflush(stdout);
        (void)hipEventDestroy(e0); (void)hipEventDestroy(e1);
        (void)hipGraphExecDestroy(ge); (void)hipGraphDestroy(g);
    };
    time_graph("fused192 (shipped default, 1 launch)", [&](int s) {
        launch_moe_nvfp4_ship_fused192(L.gate_up_nvfp4, L.down_nvfp4, d_x, d_ids + s * TOP_K, d_tw + s * TOP_K,
                                       d_act, d_out, st, L.ffn_post_conv, d_hist, d_res, d_scr, nullptr);
    });
    time_graph("fused192_dp (down weights prefetched)", [&](int s) {
        launch_moe_nvfp4_ship_fused192_dp(L.gate_up_nvfp4, L.down_nvfp4, d_x, d_ids + s * TOP_K, d_tw + s * TOP_K,
                                          d_act, d_out, st, L.ffn_post_conv, d_hist, d_res, d_scr, nullptr);
    });
    time_graph("two-launch (gate_up_ship + down_ship)", [&](int s) {
        launch_moe_nvfp4_gate_up_ship(L.gate_up_nvfp4, d_x, d_ids + s * TOP_K, d_act, st);
        launch_moe_nvfp4_down_ship(L.down_nvfp4, d_act, d_ids + s * TOP_K, d_tw + s * TOP_K, d_out, st,
                                   L.ffn_post_conv, d_hist, d_res, nullptr);
    });
    time_graph("gate_up_ship only (2/3 of bytes)", [&](int s) {
        launch_moe_nvfp4_gate_up_ship(L.gate_up_nvfp4, d_x, d_ids + s * TOP_K, d_act, st);
    });
    time_graph("down_ship only (1/3 of bytes)", [&](int s) {
        launch_moe_nvfp4_down_ship(L.down_nvfp4, d_act, d_ids + s * TOP_K, d_tw + s * TOP_K, d_out, st,
                                   L.ffn_post_conv, d_hist, d_res, nullptr);
    });
    // Context experiments: what does the MoE kernel cost when another kernel runs between calls?
    // cost(MoE in context) = graph[other, MoE] - graph[other]  (both per call)
    const PhysLayerWeights & L2 = eng.weights().layers[phys + 1];
    auto other_stream = [&](int s) {      // a different layer's 35.8 MB, NT streaming (like QKV / wo traffic)
        launch_moe_bw_probe(L2.gate_up_nvfp4, L2.down_nvfp4, d_ids + ((s + 5) % NSETS) * TOP_K, d_sink, 192, st);
    };
    auto other_tiny = [&](int s) {        // a 1-block latency-bound kernel (like the small mix/norm kernels)
        launch_moe_bw_probe(L2.gate_up_nvfp4, L2.down_nvfp4, d_ids + ((s + 5) % NSETS) * TOP_K, d_sink, 1, st);
    };
    (void)other_tiny;   // kept for ad-hoc context experiments
    // Cold-code context: a ~64 KB straight-line kernel between calls evicts the instruction cache,
    // like the ~7 other decode kernels between two MoE visits.
    auto other_flush = [&](int) { launch_icache_flush(d_x, reinterpret_cast<float *>(d_sink), 192, st); };
    time_graph("ctx: [icache flush] only", [&](int s) { other_flush(s); });
    time_graph("ctx: [icache flush, fused192]", [&](int s) {
        other_flush(s);
        launch_moe_nvfp4_ship_fused192(L.gate_up_nvfp4, L.down_nvfp4, d_x, d_ids + s * TOP_K, d_tw + s * TOP_K,
                                       d_act, d_out, st, L.ffn_post_conv, d_hist, d_res, d_scr, nullptr);
    });
    time_graph("ctx: [icache flush, two-launch]", [&](int s) {
        other_flush(s);
        launch_moe_nvfp4_gate_up_ship(L.gate_up_nvfp4, d_x, d_ids + s * TOP_K, d_act, st);
        launch_moe_nvfp4_down_ship(L.down_nvfp4, d_act, d_ids + s * TOP_K, d_tw + s * TOP_K, d_out, st,
                                   L.ffn_post_conv, d_hist, d_res, nullptr);
    });
    time_graph("ctx: [icache flush, probe]", [&](int s) {
        other_flush(s);
        launch_moe_bw_probe(L.gate_up_nvfp4, L.down_nvfp4, d_ids + s * TOP_K, d_sink + (1 << 19), 192, st);
    });
    if (const char * mp = std::getenv("MOEB_PREFILL")) {
        // MOEB_PREFILL=<M>: grouped prefill MoE timing on one NVFP4 and one Q8 layer (random routing).
        const int M = std::max(64, std::atoi(mp));
        const int reps = std::getenv("MOEB_REPS") ? std::max(1, std::atoi(std::getenv("MOEB_REPS"))) : 20;
        eng.moe_prefill_bench(6, M, reps);
        eng.moe_prefill_bench(21, M, reps);
        return 0;
    }
    if (std::getenv("MOEB_LMHEAD")) {
        // LM head (Q8_0, ~490 MB) for m = 1..8 rows: launch_soa_q8_gemv_fdot2_mrows, in isolation.
        const SoaQ8Matrix & LH = eng.weights().lm_head;
        float * d_xr = nullptr; float * d_yr = nullptr;
        MB_CHECK(hipMalloc(&d_xr, (size_t)8 * N_EMBD * 4)); MB_CHECK(hipMalloc(&d_yr, (size_t)8 * LH.rows * 4));
        std::vector<float> hx((size_t)8 * N_EMBD); for (auto & v : hx) v = nd(rng);
        MB_CHECK(hipMemcpy(d_xr, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
        std::printf("[moebench] lm_head rows=%d K=%d (%.1f MB)\n", LH.rows, LH.K, (double)LH.rows * LH.K * 1.0625 / 1e6);
        for (int m = 1; m <= 8; ++m) {
            char nm[64]; std::snprintf(nm, sizeof nm, "lm_head mrows m=%d", m);
            time_graph(nm, [&, m](int) { launch_soa_q8_gemv_fdot2_mrows(LH, d_xr, d_yr, m, st, 0); });
        }
        return 0;
    }
    if (std::getenv("MOEB_MALL")) {
        // Does pulling a layer's wo weights into L2 / Infinity Cache (normal loads) speed up the wo GEMV, whose
        // weight loads are non-temporal (slc dlc = no MALL allocation)? 16 layers cycle (120 MB > 96 MB MALL).
        float * d_fa = nullptr, * d_ch = nullptr, * d_r2 = nullptr, * d_o2 = nullptr; void * d_other = nullptr;
        MB_CHECK(hipMalloc(&d_fa, 3072 * 4)); MB_CHECK(hipMalloc(&d_ch, (size_t)N_EMBD * 3 * 4));
        MB_CHECK(hipMalloc(&d_r2, N_EMBD * 4)); MB_CHECK(hipMalloc(&d_o2, N_EMBD * 4));
        const size_t other_bytes = (size_t)8 << 20;
        MB_CHECK(hipMalloc(&d_other, other_bytes)); MB_CHECK(hipMemset(d_other, 2, other_bytes));
        std::vector<float> hf(3072); for (auto & v : hf) v = nd(rng);
        MB_CHECK(hipMemcpy(d_fa, hf.data(), 3072 * 4, hipMemcpyHostToDevice));
        MB_CHECK(hipMemset(d_ch, 0, (size_t)N_EMBD * 3 * 4)); MB_CHECK(hipMemset(d_r2, 0, N_EMBD * 4));
        auto LW = [&](int s) -> const PhysLayerWeights & { return eng.weights().layers[s % N_LAYER_PHYS]; };
        auto wo_call = [&](int s) { const auto & LL = LW(s);
            launch_soa_q8_gemv_wo_v2(LL.wo, d_fa, LL.attn_post_conv, d_ch, d_r2, d_o2, st); };
        auto pf_call = [&](int s) { const auto & LL = LW(s);
            launch_l2_thrash(LL.wo.qs, (size_t)LL.wo.rows * LL.wo.K, d_sink, st);
            launch_l2_thrash(LL.wo.d, (size_t)LL.wo.rows * (LL.wo.K / 32) * 2, d_sink, st); };
        auto ev_call = [&](int) { launch_l2_thrash(d_other, other_bytes, d_sink, st); };   // evicts L2, fits in MALL
        time_graph("A wo GEMV alone (cold: 16 layers cycle)", [&](int s) { wo_call(s); });
        time_graph("B prefetch(wo) alone", [&](int s) { pf_call(s); });
        time_graph("C prefetch(wo) -> wo", [&](int s) { pf_call(s); wo_call(s); });
        time_graph("D prefetch(wo) -> evictL2(8MB)", [&](int s) { pf_call(s); ev_call(s); });
        time_graph("E prefetch(wo) -> evictL2(8MB) -> wo", [&](int s) { pf_call(s); ev_call(s); wo_call(s); });
        time_graph("F evictL2(8MB) -> wo (no prefetch)", [&](int s) { ev_call(s); wo_call(s); });
        time_graph("G evictL2(8MB) alone", [&](int s) { ev_call(s); });
        return 0;
    }
    if (std::getenv("MOEB_TS")) {
        // Per-phase timeline of one fused192 call (median over 64 calls of per-call block min/median/max).
        unsigned long long * d_ts = nullptr; MB_CHECK(hipMalloc(&d_ts, (size_t)NCALL * 192 * 8 * 8));
        MB_CHECK(hipMemset(d_ts, 0, (size_t)NCALL * 192 * 8 * 8));
        unsigned long long * d_fts = nullptr; MB_CHECK(hipMalloc(&d_fts, (size_t)NCALL * 192 * 8));
        for (int cold = 0; cold <= 3; ++cold) {
            MB_CHECK(hipStreamSynchronize(st));
            hipGraph_t g = nullptr; hipGraphExec_t ge = nullptr;
            MB_CHECK(hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal));
            for (int i = 0; i < NCALL; ++i) {
                const int s = i % NSETS;
                // cold: 0 = back-to-back MoE, 1 = 64 KB-code kernel before, 2 = tiny kernel before, 3 = 16 KB-code kernel
                if (cold) launch_icache_flush(d_x, reinterpret_cast<float *>(d_sink), 192, st, d_fts + (size_t)i * 192,
                                              cold == 1 ? 0 : (cold == 2 ? 1 : 2));
                launch_moe_nvfp4_ship_fused192_ts(L.gate_up_nvfp4, L.down_nvfp4, d_x, d_ids + s * TOP_K, d_tw + s * TOP_K,
                                                  d_act, d_out, st, L.ffn_post_conv, d_hist, d_res, d_scr,
                                                  d_ts + (size_t)i * 192 * 8);
            }
            MB_CHECK(hipStreamEndCapture(st, &g));
            MB_CHECK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
            for (int r = 0; r < 4; ++r) MB_CHECK(hipGraphLaunch(ge, st));
            MB_CHECK(hipStreamSynchronize(st));
            std::vector<unsigned long long> h((size_t)NCALL * 192 * 8);
            MB_CHECK(hipMemcpy(h.data(), d_ts, h.size() * 8, hipMemcpyDeviceToHost));
            const int stamps[5] = {1, 2, 3, 5, 0};
            const char * nm[5] = {"x in LDS", "gate_up done", "past barrier", "end", "entry"};
            std::printf("[moebench] fused192 timeline (%s), us from first block entry: min / median / max over blocks, median over calls\n",
                        cold == 0 ? "back-to-back" : (cold == 1 ? "after 64KB-code kernel" : (cold == 2 ? "after tiny kernel" : "after 16KB-code kernel")));
            if (cold) {
                std::vector<unsigned long long> fe((size_t)NCALL * 192);
                MB_CHECK(hipMemcpy(fe.data(), d_fts, fe.size() * 8, hipMemcpyDeviceToHost));
                std::vector<double> gaps, spans;
                for (int i = 8; i < NCALL; ++i) {
                    const unsigned long long * c = h.data() + (size_t)i * 192 * 8;
                    unsigned long long t0 = ~0ull, fmax = 0ull, fmin = ~0ull;
                    for (int b = 0; b < 192; ++b) { t0 = std::min(t0, c[b * 8 + 0]); fmax = std::max(fmax, fe[(size_t)i * 192 + b]); fmin = std::min(fmin, fe[(size_t)i * 192 + b]); }
                    gaps.push_back(((double)t0 - (double)fmax) * 0.01);
                    spans.push_back(((double)fmax - (double)fmin) * 0.01);
                }
                std::sort(gaps.begin(), gaps.end()); std::sort(spans.begin(), spans.end());
                std::printf("  gap: last block end of previous kernel -> first MoE block entry: median %.2f us (min %.2f, max %.2f); prev-kernel end spread %.2f us\n",
                            gaps[gaps.size() / 2], gaps.front(), gaps.back(), spans[spans.size() / 2]);
            }
            for (int si = 0; si < 5; ++si) {
                std::vector<double> mn, md, mx;
                for (int i = 8; i < NCALL; ++i) {
                    const unsigned long long * c = h.data() + (size_t)i * 192 * 8;
                    unsigned long long t0 = ~0ull;
                    for (int b = 0; b < 192; ++b) t0 = std::min(t0, c[b * 8 + 0]);
                    std::vector<double> v(192);
                    for (int b = 0; b < 192; ++b) v[b] = (double)(c[b * 8 + stamps[si]] - t0) * 0.01;   // 100 MHz
                    std::sort(v.begin(), v.end());
                    mn.push_back(v[0]); md.push_back(v[96]); mx.push_back(v[191]);
                }
                auto med = [](std::vector<double> & a) { std::sort(a.begin(), a.end()); return a[a.size() / 2]; };
                std::printf("  %-14s %7.2f %7.2f %7.2f\n", nm[si], med(mn), med(md), med(mx));
            }
            (void)hipGraphExecDestroy(ge); (void)hipGraphDestroy(g);
        }
        (void)hipFree(d_ts); (void)hipFree(d_fts);
        return 0;
    }
    {
        void * thr = nullptr; const size_t thr_bytes = (size_t)192 << 20;
        MB_CHECK(hipMalloc(&thr, thr_bytes)); MB_CHECK(hipMemset(thr, 1, thr_bytes));
        auto cold2 = [&](int s) { other_flush(s); launch_l2_thrash(thr, thr_bytes, d_sink, st); };
        time_graph("ctx: [flush + L2/MALL thrash 192MB] only", [&](int s) { cold2(s); });
        time_graph("ctx: [flush + thrash, probe]", [&](int s) {
            cold2(s); launch_moe_bw_probe(L.gate_up_nvfp4, L.down_nvfp4, d_ids + s * TOP_K, d_sink + (1 << 19), 192, st); });
        for (int cpf = 0; cpf <= 5; ++cpf) {
            char nm[96];
            std::snprintf(nm, sizeof nm, "ctx: [flush, fused192 cpf=%d]", cpf);
            time_graph(nm, [&](int s) {
                other_flush(s);
                launch_moe_nvfp4_ship_fused192_cpf(L.gate_up_nvfp4, L.down_nvfp4, d_x, d_ids + s * TOP_K, d_tw + s * TOP_K,
                                                   d_act, d_out, st, L.ffn_post_conv, d_hist, d_res, d_scr, cpf); });
            std::snprintf(nm, sizeof nm, "ctx: [flush + thrash, fused192 cpf=%d]", cpf);
            time_graph(nm, [&](int s) {
                cold2(s);
                launch_moe_nvfp4_ship_fused192_cpf(L.gate_up_nvfp4, L.down_nvfp4, d_x, d_ids + s * TOP_K, d_tw + s * TOP_K,
                                                   d_act, d_out, st, L.ffn_post_conv, d_hist, d_res, d_scr, cpf); });
            std::snprintf(nm, sizeof nm, "warm fused192 cpf=%d", cpf);
            time_graph(nm, [&](int s) {
                launch_moe_nvfp4_ship_fused192_cpf(L.gate_up_nvfp4, L.down_nvfp4, d_x, d_ids + s * TOP_K, d_tw + s * TOP_K,
                                                   d_act, d_out, st, L.ffn_post_conv, d_hist, d_res, d_scr, cpf); });
        }
        (void)hipFree(thr);
    }
    if (std::getenv("MOEB_FLUSH_ONLY")) return 0;
    time_graph("ctx: [stream 35.8MB] only", [&](int s) { other_stream(s); });
    time_graph("ctx: [stream 35.8MB, fused192]", [&](int s) {
        other_stream(s);
        launch_moe_nvfp4_ship_fused192(L.gate_up_nvfp4, L.down_nvfp4, d_x, d_ids + s * TOP_K, d_tw + s * TOP_K,
                                       d_act, d_out, st, L.ffn_post_conv, d_hist, d_res, d_scr, nullptr);
    });
    time_graph("ctx: [stream 35.8MB, probe]", [&](int s) {
        other_stream(s);
        launch_moe_bw_probe(L.gate_up_nvfp4, L.down_nvfp4, d_ids + s * TOP_K, d_sink + (1 << 19), 192, st);
    });
    time_graph("ctx: [stream 35.8MB, two-launch]", [&](int s) {
        other_stream(s);
        launch_moe_nvfp4_gate_up_ship(L.gate_up_nvfp4, d_x, d_ids + s * TOP_K, d_act, st);
        launch_moe_nvfp4_down_ship(L.down_nvfp4, d_act, d_ids + s * TOP_K, d_tw + s * TOP_K, d_out, st,
                                   L.ffn_post_conv, d_hist, d_res, nullptr);
    });
    // Replay of REAL decode MoE calls (MOEB_DUMP = INKLING_DUMP_ROUTER file from a --no-graph decode):
    // the last decode token's 44 NVFP4 layer visits, in order, each with its own layer's weights.
    if (const char * dump = std::getenv("MOEB_DUMP")) {
        struct Rec { int slot, pos; std::vector<float> x; std::vector<int32_t> ids; std::vector<float> w; };
        std::vector<Rec> recs;
        if (FILE * fp = std::fopen(dump, "rb")) {
            int hdr[3];
            while (std::fread(hdr, 4, 3, fp) == 3) {
                Rec r; r.slot = hdr[0]; r.pos = hdr[2]; const int rows = hdr[1];
                std::vector<float> xs((size_t)rows * N_EMBD); std::vector<int32_t> is((size_t)rows * TOP_K);
                std::vector<float> ws((size_t)rows * TOP_K);
                if (std::fread(xs.data(), 4, xs.size(), fp) != xs.size()) break;
                if (std::fread(is.data(), 4, is.size(), fp) != is.size()) break;
                if (std::fread(ws.data(), 4, ws.size(), fp) != ws.size()) break;
                r.x.assign(xs.begin(), xs.begin() + N_EMBD); r.ids.assign(is.begin(), is.begin() + TOP_K);
                r.w.assign(ws.begin(), ws.begin() + TOP_K);
                recs.push_back(std::move(r));
            }
            std::fclose(fp);
        }
        const int last_pos = recs.empty() ? -1 : recs.back().pos;
        std::vector<Rec> tok;
        for (auto & r : recs) {
            if (r.pos == last_pos && eng.weights().layers[slot_to_phys(r.slot)].is_nvfp4) tok.push_back(r);
        }
        const int NR = (int)tok.size();
        std::printf("[moebench] replay: %zu records, last token pos %d -> %d NVFP4 visits\n", recs.size(), last_pos, NR);
        if (NR > 0) {
            float * r_x = nullptr; int32_t * r_ids = nullptr; float * r_w = nullptr;
            MB_CHECK(hipMalloc(&r_x, (size_t)NR * N_EMBD * 4)); MB_CHECK(hipMalloc(&r_ids, (size_t)NR * TOP_K * 4));
            MB_CHECK(hipMalloc(&r_w, (size_t)NR * TOP_K * 4));
            for (int i = 0; i < NR; ++i) {
                MB_CHECK(hipMemcpy(r_x + (size_t)i * N_EMBD, tok[i].x.data(), N_EMBD * 4, hipMemcpyHostToDevice));
                MB_CHECK(hipMemcpy(r_ids + (size_t)i * TOP_K, tok[i].ids.data(), TOP_K * 4, hipMemcpyHostToDevice));
                MB_CHECK(hipMemcpy(r_w + (size_t)i * TOP_K, tok[i].w.data(), TOP_K * 4, hipMemcpyHostToDevice));
            }
            std::printf("  ids of first visits:");
            for (int i = 0; i < std::min(NR, 3); ++i) {
                std::printf(" [s%d:", tok[i].slot);
                for (int k = 0; k < TOP_K; ++k) std::printf(" %d", tok[i].ids[k]);
                std::printf("]");
            }
            std::printf("\n");
            auto phys_of = [&](int i) -> const PhysLayerWeights & { return eng.weights().layers[slot_to_phys(tok[i].slot)]; };
            int seq = 0;   // visits in decode order, all NR of them (capture order is sequential)
            time_graph("R0 replay: real inputs + real layers, all visits in order", [&](int) {
                const int i = (seq++) % NR; const PhysLayerWeights & LL = phys_of(i);
                launch_moe_nvfp4_ship_fused192(LL.gate_up_nvfp4, LL.down_nvfp4, r_x + (size_t)i * N_EMBD, r_ids + i * TOP_K,
                                               r_w + i * TOP_K, d_act, d_out, st, LL.ffn_post_conv, d_hist, d_res, d_scr, nullptr);
            });
            seq = 0;
            time_graph("R0p probe: real ids + real layers, all visits in order", [&](int) {
                const int i = (seq++) % NR; const PhysLayerWeights & LL = phys_of(i);
                launch_moe_bw_probe(LL.gate_up_nvfp4, LL.down_nvfp4, r_ids + i * TOP_K, d_sink, 192, st);
            });
            time_graph("R1 replay: real inputs + real layers", [&](int s) {
                const int i = s % NR; const PhysLayerWeights & LL = phys_of(i);
                launch_moe_nvfp4_ship_fused192(LL.gate_up_nvfp4, LL.down_nvfp4, r_x + (size_t)i * N_EMBD, r_ids + i * TOP_K,
                                               r_w + i * TOP_K, d_act, d_out, st, LL.ffn_post_conv, d_hist, d_res, d_scr, nullptr);
            });
            time_graph("R2 replay: real inputs, layer-6 weights", [&](int s) {
                const int i = s % NR;
                launch_moe_nvfp4_ship_fused192(L.gate_up_nvfp4, L.down_nvfp4, r_x + (size_t)i * N_EMBD, r_ids + i * TOP_K,
                                               r_w + i * TOP_K, d_act, d_out, st, L.ffn_post_conv, d_hist, d_res, d_scr, nullptr);
            });
            time_graph("R3 replay: synthetic inputs, real layers", [&](int s) {
                const int i = s % NR; const PhysLayerWeights & LL = phys_of(i);
                launch_moe_nvfp4_ship_fused192(LL.gate_up_nvfp4, LL.down_nvfp4, d_x, d_ids + (s % NSETS) * TOP_K,
                                               d_tw + (s % NSETS) * TOP_K, d_act, d_out, st, LL.ffn_post_conv, d_hist, d_res, d_scr, nullptr);
            });
            time_graph("R4 probe: real ids + real layers", [&](int s) {
                const int i = s % NR; const PhysLayerWeights & LL = phys_of(i);
                launch_moe_bw_probe(LL.gate_up_nvfp4, LL.down_nvfp4, r_ids + i * TOP_K, d_sink, 192, st);
            });
            (void)hipFree(r_x); (void)hipFree(r_ids); (void)hipFree(r_w);
        }
    }
    for (int grid : {192, 384, 768, 1536, 3072}) {
        char nm[64]; std::snprintf(nm, sizeof(nm), "pure-read probe, grid %d x 256", grid);
        time_graph(nm, [&, grid](int s) {
            launch_moe_bw_probe(L.gate_up_nvfp4, L.down_nvfp4, d_ids + s * TOP_K, d_sink, grid, st);
        });
    }
    (void)hipFree(d_ids); (void)hipFree(d_tw); (void)hipFree(d_x); (void)hipFree(d_act); (void)hipFree(d_out);
    (void)hipFree(d_res); (void)hipFree(d_hist); (void)hipFree(d_scr); (void)hipFree(d_sink);
    return 0;
}

// nibarcan decode/verify defaults for gfx1100-only builds (RX 7900 XTX, where they were validated). Every switch
// below is exact: outputs are token-identical with and without it. Any variable already set in the environment
// wins, so NIB_DIRECT=0 (or NIB_X=0) restores the previous code path. Other GPU targets keep nib's defaults.
// Must run before the first HIP call: the two HIP_* / DEBUG_CLR_* variables are read when the runtime starts.
static void apply_nibarcan_defaults() {
    if (std::strcmp(NIB_GPU_TARGET, "gfx1100") != 0) return;
    static const char * const kDefaults[][2] = {
        { "NIB_DIRECT",       "2" },   // any-order launches for verify(m=2..5) instead of plain graph replay
        { "NIB_DIRECT_MPOL",  "2-3=2;4-5=2:none=verify_moe_gu_kernel,verify_moe_dn_kernel;6-8=0" },
        { "NIB_VDEDUP_TAB",   "1" },   // table-based MoE dedup in the verify routers
        { "NIB_MIXDUAL_G",    "1" },   // restructured row-flat verify mix_dual
        { "NIB_VPREP_BR16",   "1" },   // verify prep with 16-row rel-table blocks
        { "NIB_VRB",          "1" },   // batched verify rollback
        { "NIB_VFA_CACHED",   "3" },   // cached K/V loads in the m-row verify attention (Global + SWA)
        { "NIB_DSG_PF",       "1" },   // DSpark drafter: attention prefetch + fused markov loop
        { "NIB_DCF",          "1" },   // DSpark drafter: fused 3-layer commit
    };
    for (const auto & kv : kDefaults) setenv(kv[0], kv[1], 0);
    const char * direct = std::getenv("NIB_DIRECT");
    if (direct != nullptr && std::atoi(direct) > 0) {
        // Direct launches need device-side kernel arguments (gfx1100 defaults to host kernargs).
        setenv("HIP_FORCE_DEV_KERNARG", "1", 0);
        setenv("DEBUG_CLR_KERNARG_HDP_FLUSH_WA", "1", 0);
    }
}

int main(int argc, char ** argv) {
    apply_nibarcan_defaults();
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }
    std::string mode = argv[1];
    if (mode == "--version" || mode == "-V" || mode == "-v" || mode == "version") {
        const NibDeviceInfo & dev_info = nib_device_info(0);
        const bool has_gpu = (dev_info.gcn_arch[0] != '\0' && std::strcmp(dev_info.gcn_arch, "unknown") != 0);
        if (std::strcmp(NIB_GIT_SHA, "unknown") != 0 && NIB_GIT_SHA[0] != '\0') {
            if (has_gpu) {
                std::printf("nib %s (built: %s, runtime: %s [%s], git %s)\n",
                            NIB_VERSION, NIB_GPU_TARGET, dev_info.gcn_arch, dev_info.name, NIB_GIT_SHA);
            } else {
                std::printf("nib %s (%s, git %s)\n", NIB_VERSION, NIB_GPU_TARGET, NIB_GIT_SHA);
            }
        } else {
            if (has_gpu) {
                std::printf("nib %s (built: %s, runtime: %s [%s])\n",
                            NIB_VERSION, NIB_GPU_TARGET, dev_info.gcn_arch, dev_info.name);
            } else {
                std::printf("nib %s (%s)\n", NIB_VERSION, NIB_GPU_TARGET);
            }
        }
        return 0;
    }
    if (mode == "--help" || mode == "-h" || mode == "help") {
        print_usage(argv[0]);
        return 0;
    }
    if (!nib_check_runtime_device(NIB_GPU_TARGET)) {
        return 1;
    }
    const char * env_model  = std::getenv("NIB_MODEL");
    const char * env_mmproj = std::getenv("NIB_MMPROJ");
    std::string model_path  = (env_model && env_model[0])   ? env_model  : "models/Inkling-2-Mini-NVFP4-Mixed.gguf";
    std::string mmproj_path = (env_mmproj && env_mmproj[0]) ? env_mmproj : "models/mmproj-Inkling-2-Mini-Q8_0.gguf";
    std::string image_path;
    std::string prompt_text = "Describe this image in detail.";
    std::string prompt_file;
    std::string dump_embeds_path;
    std::string tokens_path;
    std::string out_path;
    std::string mtp_path;
    std::string serve_host = "127.0.0.1";
    int serve_port = 4444;
    std::string serve_model_name = "inkling-2-mini";
    bool no_vision = false;
    bool serve_strict_slot_ctx = false;
    int32_t serve_max_slot_ctx = 0;
    float serve_default_temp = 1.0f;
    float serve_default_top_p = 1.0f;
    float serve_default_min_p = 0.0f;
    int serve_default_top_k = 0;
    float spec_threshold = 0.8f;
    int draft_ctx = DSparkDrafter::DEFAULT_DRAFT_CTX;
    bool bench_mtp = false;
    bool bench_ladder = false;
    int gen_prompt_tokens = 0;
    int gen_split_tokens = 0;   // gen: time the last K prompt tokens as an appended prefill  // gen: keep only the LAST N prompt tokens
    bool explicit_no_verify_batch = false;
    bool explicit_slots = false;
    EngineConfig cfg;
    std::vector<int> depths = { 0 };
    int n_prompt     = 512;
    int n_gen        = 128;
    int n_reps       = 3;
    int bench_vision = 0;
    bool decode_ub1  = false;
    bool explicit_ctx = false;
    bool explicit_kv  = false;
    int  cpu_embd_flag = -1;          // -1 unset, 0 --no-cpu-embd, 1 --cpu-embd
    bool vision_keep_scratch = false;

    // FP8 prefill & ubatch: the environment sets the default, the command line overrides it.
    if (const char * ev = std::getenv("INKLING_FP8_PREFILL"); ev != nullptr && ev[0] != '\0') {
        if (!parse_fp8_prefill(ev, &cfg.fp8_prefill)) {
            std::fprintf(stderr, "Invalid INKLING_FP8_PREFILL='%s' (expected 0, 1, off or moe)\n", ev);
            return 1;
        }
    }
    if (const char * ev = std::getenv("INKLING_FP8_MIN_M"); ev != nullptr && ev[0] != '\0') {
        if (!parse_fp8_min_m(ev, &cfg.fp8_min_m)) {
            std::fprintf(stderr, "Invalid INKLING_FP8_MIN_M='%s' (expected an integer in 0..%d)\n", ev, FP8_MAX_UBATCH);
            return 1;
        }
    }
    if (const char * ev = std::getenv("INKLING_UBATCH"); ev != nullptr && ev[0] != '\0') {
        if (!parse_ubatch(ev, &cfg.prefill_ubatch)) {
            std::fprintf(stderr, "Invalid INKLING_UBATCH='%s' (expected %d, 1024 or %d)\n", ev, MAX_UBATCH, PREFILL_MAX_UBATCH);
            return 1;
        }
    }

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-m" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--mmproj" && i + 1 < argc) mmproj_path = argv[++i];
        else if (a == "--image" && i + 1 < argc) image_path = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) prompt_text = argv[++i];
        else if (a == "--prompt-file" && i + 1 < argc) prompt_file = argv[++i];
        else if (a == "--sparse-pages" && i + 1 < argc) {
            const char * raw = argv[++i];
            char * endp = nullptr;
            const long v = std::strtol(raw, &endp, 10);
            constexpr int kMaxSparsePages = SPARSE_MAX_SELECTED - 2; // 254 (matches sparse_clamp_pages)
            if (endp == raw || *endp != '\0' || v < 0 ||
                (v > 0 && (v < SPARSE_MIN_PAGES || v > kMaxSparsePages))) {
                std::fprintf(stderr,
                    "Invalid --sparse-pages '%s': must be 0 (dense) or between %d and %d "
                    "(SPARSE_MAX_SELECTED=%d reserves 2 sentinel slots)\n",
                    raw, SPARSE_MIN_PAGES, kMaxSparsePages, SPARSE_MAX_SELECTED);
                return 1;
            }
            cfg.sparse_pages = (int32_t)v;
        }
        else if (a == "--dump-embeds" && i + 1 < argc) dump_embeds_path = argv[++i];
        else if (a == "--bench-vision" && i + 1 < argc) bench_vision = std::atoi(argv[++i]);
        else if (a == "-t" && i + 1 < argc) tokens_path = argv[++i];
        else if (a == "-o" && i + 1 < argc) out_path = argv[++i];
        else if ((a == "-c" || a == "--ctx-size") && i + 1 < argc) { cfg.max_ctx = std::atoi(argv[++i]); explicit_ctx = true; }
        else if (a == "--cpu-embd") cpu_embd_flag = 1;
        else if (a == "--no-cpu-embd") cpu_embd_flag = 0;
        else if (a == "--vision-keep-scratch") vision_keep_scratch = true;
        else if (a == "--ubatch") {
            if (i + 1 >= argc || !parse_ubatch(argv[i + 1], &cfg.prefill_ubatch)) {
                std::fprintf(stderr, "Invalid --ubatch '%s' (expected %d, 1024 or %d)\n",
                             (i + 1 < argc) ? argv[i + 1] : "", MAX_UBATCH, PREFILL_MAX_UBATCH);
                return 1;
            }
            ++i;
        }
        else if (a == "--fp8-prefill") {
            // Optional value: a bare --fp8-prefill means moe; a non-flag argument must parse cleanly.
            cfg.fp8_prefill = FP8_PREFILL_MOE;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                if (!parse_fp8_prefill(argv[i + 1], &cfg.fp8_prefill)) {
                    std::fprintf(stderr, "Invalid --fp8-prefill '%s' (expected 0, 1, off or moe)\n", argv[i + 1]);
                    return 1;
                }
                ++i;
            }
        }
        else if (a == "--no-fp8-prefill") cfg.fp8_prefill = FP8_PREFILL_OFF;
        else if (a == "--kv-type" && i + 1 < argc) {
            explicit_kv = true;
            std::string kt = argv[++i];
            if (kt == "q8_0") cfg.kv_type = KV_Q8_0;
            else if (kt == "q4_1") cfg.kv_type = KV_Q4_1;
            else if (kt == "q4_0") cfg.kv_type = KV_Q4_0;
            else {
                std::fprintf(stderr, "Unknown --kv-type '%s' (expected q8_0, q4_1, or q4_0)\n", kt.c_str());
                return 1;
            }
        }
        else if (a == "-p" && i + 1 < argc) {
            if (mode == "vision") prompt_text = argv[++i];
            else n_prompt = std::atoi(argv[++i]);
        }
        else if (a == "-n" && i + 1 < argc) n_gen = std::atoi(argv[++i]);
        else if (a == "-r" && i + 1 < argc) n_reps = std::atoi(argv[++i]);
        else if (a == "--no-graph") cfg.use_hip_graph = false;
        else if (a == "--verify-batch") cfg.verify_batch = 1;
        else if (a == "--no-verify-batch") { cfg.verify_batch = 0; explicit_no_verify_batch = true; }
        else if (a == "--decode-ub1") decode_ub1 = true;
        else if (a == "--wo-v3" && i + 1 < argc) {
            if (!parse_v3_variant(argv[++i], /*allow_alt2=*/true, /*allow_ship=*/false, &cfg.wo_v3)) {
                std::fprintf(stderr, "Unknown --wo-v3 value '%s' (off|auto|alt2)\n", argv[i]);
                return 1;
            }
        }
        else if (a == "--moe-gu-v3" && i + 1 < argc) {
            if (!parse_v3_variant(argv[++i], /*allow_alt2=*/false, /*allow_ship=*/true, &cfg.moe_gu_v3)) {
                std::fprintf(stderr, "Unknown --moe-gu-v3 value '%s' (off|auto|alt)\n", argv[i]);
                return 1;
            }
        }
        else if (a == "--moe-dn-v3" && i + 1 < argc) {
            if (!parse_v3_variant(argv[++i], /*allow_alt2=*/false, /*allow_ship=*/false, &cfg.moe_dn_v3)) {
                std::fprintf(stderr, "Unknown --moe-dn-v3 value '%s' (off|auto|alt)\n", argv[i]);
                return 1;
            }
        }
        else if (a == "--moe-fused-v3" && i + 1 < argc) {
            if (!parse_v3_variant(argv[++i], /*allow_alt2=*/false, /*allow_ship=*/false, &cfg.moe_fused_v3)) {
                std::fprintf(stderr, "Unknown --moe-fused-v3 value '%s' (off|auto)\n", argv[i]);
                return 1;
            }
        }
        else if (a == "-d" && i + 1 < argc) {
            depths.clear();
            std::stringstream ss(argv[++i]);
            std::string item;
            while (std::getline(ss, item, ',')) {
                if (!item.empty()) depths.push_back(std::atoi(item.c_str()));
            }
        }
        else if (a == "--fa-swa" && i + 1 < argc) {
            if (!parse_v1v2v3(argv[++i], &cfg.fa_swa_v3)) {
                std::fprintf(stderr, "Unknown --fa-swa value '%s' (v1|v2|v3|v4)\n", argv[i]);
                return 1;
            }
        }
        else if (a == "--fa-select" && i + 1 < argc) {
            if (!parse_v1v2v3(argv[++i], &cfg.fa_select_v3)) {
                std::fprintf(stderr, "Unknown --fa-select value '%s' (v1|v2|v3|v4)\n", argv[i]);
                return 1;
            }
        }
        else if (a == "--fa-global" && i + 1 < argc) {
            if (!parse_v1v2v3(argv[++i], &cfg.fa_global_v3)) {
                std::fprintf(stderr, "Unknown --fa-global value '%s' (v1|v2|v3|v4)\n", argv[i]);
                return 1;
            }
        }
        else if (a == "--sparse-meta" && i + 1 < argc) {
            if (!parse_meta_fmt(argv[++i], &cfg.sparse_meta)) {
                std::fprintf(stderr, "Unknown --sparse-meta value '%s' (q8|q4)\n", argv[i]);
                return 1;
            }
        }
        else if (a == "--mtp" && i + 1 < argc) mtp_path = argv[++i];
        else if (a == "--spec-threshold" && i + 1 < argc) spec_threshold = (float)std::atof(argv[++i]);
        else if (a == "--draft-ctx" && i + 1 < argc) draft_ctx = std::atoi(argv[++i]);
        else if (a == "--bench-mtp") bench_mtp = true;
        else if (a == "--ladder") bench_ladder = true;
        else if (a == "--prompt-tokens" && i + 1 < argc) gen_prompt_tokens = std::atoi(argv[++i]);
        else if (a == "--split-tokens" && i + 1 < argc) gen_split_tokens = std::atoi(argv[++i]);
        else if (a == "--fa-q-lds" && i + 1 < argc) cfg.fa_q_lds = std::atoi(argv[++i]);
        else if (a == "--fa-cached" && i + 1 < argc) cfg.fa_cached = std::atoi(argv[++i]);
        else if (a == "--fa-swa-splits" && i + 1 < argc) cfg.fa_swa_splits = std::atoi(argv[++i]);
        else if (a == "--fa-sel-chunks" && i + 1 < argc) cfg.fa_sel_chunks = std::atoi(argv[++i]);
        else if (a == "--fa-glob-splits" && i + 1 < argc) cfg.fa_glob_splits = std::atoi(argv[++i]);
        else if (a == "--moe-ship-fused" && i + 1 < argc) cfg.moe_ship_fused = std::atoi(argv[++i]);
        else if (a == "--moe-q8-fused" && i + 1 < argc) cfg.moe_q8_fused = std::atoi(argv[++i]);
        else if (a == "--b-v3" && i + 1 < argc) cfg.b_v3 = std::atoi(argv[++i]);
        else if (a == "--mix-fast" && i + 1 < argc) cfg.mix_fast = std::atoi(argv[++i]);
        else if (a == "--qkv-grid" && i + 1 < argc) cfg.qkv_grid = std::atoi(argv[++i]);
        else if (a == "--c-v3" && i + 1 < argc) cfg.c_v3 = std::atoi(argv[++i]);
        // Step 7I-1 super-fusions (0 = shipped path, 1 = fused).
        else if (a == "--fuse-wob" && i + 1 < argc) cfg.fuse_wob = std::atoi(argv[++i]);
        else if (a == "--fuse-woc" && i + 1 < argc) cfg.fuse_woc = std::atoi(argv[++i]);
        else if (a == "--fuse-mix-qkv" && i + 1 < argc) cfg.fuse_mix_qkv = std::atoi(argv[++i]);
        else if (a == "--fuse-a-qkv" && i + 1 < argc) cfg.fuse_a_qkv = std::atoi(argv[++i]);
        else if (a == "--fuse-minmax" && i + 1 < argc) cfg.fuse_minmax = std::atoi(argv[++i]);
        // Step 7J: v_dot2_f32_f16 + __half2 LDS weight-stream kernels.
        else if (a == "--fdot2-moe" && i + 1 < argc) cfg.fdot2_moe = std::atoi(argv[++i]);
        else if (a == "--fdot2-qkv" && i + 1 < argc) cfg.fdot2_qkv = std::atoi(argv[++i]);
        else if (a == "--fdot2-wo" && i + 1 < argc) cfg.fdot2_wo = std::atoi(argv[++i]);
        else if (a == "--fdot2-wo-shape" && i + 1 < argc) cfg.fdot2_wo_shape = std::atoi(argv[++i]);
        else if (a == "--fdot2-lm" && i + 1 < argc) cfg.fdot2_lm = std::atoi(argv[++i]);
        else if (a == "--fdot2-q8moe" && i + 1 < argc) cfg.fdot2_q8moe = std::atoi(argv[++i]);
        else if (a == "--fdot2" && i + 1 < argc) {
            // Only lm_head_fdot2 wins *and* passes the PPL gate, so the
            // umbrella toggles exactly that.  --fdot2-wo / -moe / -qkv / -q8moe
            // remain individually selectable for the A/B table.
            const int v = std::atoi(argv[++i]);
            cfg.fdot2_lm = v ? 1 : 0;
            cfg.fdot2_wo = 0;
            cfg.fdot2_moe = 0;
            cfg.fdot2_qkv = 0;
            cfg.fdot2_q8moe = 0;
        }
        else if (a == "--qkv-super" && i + 1 < argc) {
            if (!parse_v1v2v3(argv[++i], &cfg.qkv_super_v3)) {
                std::fprintf(stderr, "Unknown --qkv-super value '%s' (v2|v3)\n", argv[i]);
                return 1;
            }
        }
        else if (a == "--host" && i + 1 < argc) serve_host = argv[++i];
        else if (a == "--port" && i + 1 < argc) serve_port = std::atoi(argv[++i]);
        else if (a == "--model-name" && i + 1 < argc) serve_model_name = argv[++i];
        else if (a == "--slots" && i + 1 < argc) {
            cfg.n_slots = std::atoi(argv[++i]);
            explicit_slots = true;
        }
        else if (a == "--strict-slot-ctx") serve_strict_slot_ctx = true;
        else if (a == "--max-slot-ctx" && i + 1 < argc) serve_max_slot_ctx = std::atoi(argv[++i]);
        else if (a == "--default-temp" && i + 1 < argc) serve_default_temp = (float)std::atof(argv[++i]);
        else if (a == "--default-top-p" && i + 1 < argc) serve_default_top_p = (float)std::atof(argv[++i]);
        else if (a == "--default-min-p" && i + 1 < argc) serve_default_min_p = (float)std::atof(argv[++i]);
        else if (a == "--default-top-k" && i + 1 < argc) serve_default_top_k = std::atoi(argv[++i]);
        else if (a == "--no-vision") no_vision = true;
    }

    cfg.swa_cap = std::max(cfg.swa_cap, SWA_WINDOW + cfg.prefill_ubatch);

    if (mode == "serve" && !explicit_slots) {
        cfg.n_slots = 4; // Default: 4 concurrent slots (65,536 ctx/slot when concurrent, 262k solo)
    }

    if (!mtp_path.empty() && cfg.verify_batch == 0 && !explicit_no_verify_batch) {
        cfg.verify_batch = 1;   // Step 8C: batched m-token verify is the default for MTP
    }

    if (mode == "selftest" || mode == "ppl" || mode == "oracle") {
        // explicit only: selftest checks the repack, ppl / oracle need the VRAM for all-row logits
        if (cpu_embd_flag >= 0) cfg.cpu_embd = (cpu_embd_flag == 1);
    } else if (mode == "serve" || mode == "gen" || mode == "bench" || mode == "vision") {
        VramProfileIn vin;
        vin.mode          = mode;
        vin.model_path    = model_path;
        vin.mtp_path      = mtp_path;
        vin.mmproj_path   = mmproj_path;
        vin.vision_on     = (mode == "vision") ||
                            (mode == "serve" && !no_vision && file_size_or_zero(mmproj_path) > 0);
        vin.explicit_ctx  = explicit_ctx;
        vin.explicit_kv   = explicit_kv;
        vin.cpu_embd_flag = cpu_embd_flag;
        apply_vram_profile(cfg, vin);
    }

    if (mode == "moebench") {
        cfg.max_ctx = 4096;
        if (std::getenv("MOEB_PREFILL") != nullptr) {   // prefill MoE bench: 2048-row chunks like run.sh
            cfg.prefill_ubatch = 2048;
            cfg.swa_cap = std::max(cfg.swa_cap, SWA_WINDOW + cfg.prefill_ubatch);
        }
        InklingEngine eng;
        if (!eng.init(model_path, cfg, false)) return 1;
        return moebench_run(eng);
    }

    if (mode == "selftest") {
        InklingEngine eng;
        cfg.max_ctx = 4096;
        if (!eng.init(model_path, cfg, /*verify_repack=*/true)) return 1;
        std::vector<int32_t> prompt = { 1, 100, 200, 300, 400 };
        std::vector<float> logits_pf, logits_dec;
        eng.prefill(prompt, false, &logits_pf);
        int32_t next_pf = (int32_t)(std::max_element(logits_pf.begin(), logits_pf.end()) - logits_pf.begin());

        // Compare prefill vs token-by-token decode!
        eng.reset_state();
        int32_t next_dec = 0;
        for (size_t i = 0; i < prompt.size(); ++i) {
            next_dec = eng.decode_step(prompt[i], (i + 1 == prompt.size()) ? &logits_dec : nullptr);
        }
        float max_diff = 0.0f;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int v = 0; v < VOCAB_UNPADDED; ++v) {
            float d = std::fabs(logits_pf[v] - logits_dec[v]);
            if (d > max_diff) max_diff = d;
            dot += (double)logits_pf[v] * logits_dec[v];
            na  += (double)logits_pf[v] * logits_pf[v];
            nb  += (double)logits_dec[v] * logits_dec[v];
        }
        double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
        std::printf("[SELFTEST] Prefill vs Decode (5 tokens): next_pf=%d next_dec=%d | max_diff=%.5f | cos_sim=%.7f\n",
                    next_pf, next_dec, max_diff, cos_sim);
        int failures = (cos_sim > 0.999) ? 0 : 1;
        failures += run_selftest_sampler(eng, logits_dec);
        if (cfg.fp8_prefill != FP8_PREFILL_OFF) {
            failures += run_selftest_fp8_prefill(eng, cfg.fp8_min_m);
        }
        if (!mtp_path.empty()) {
            SpecDrafter dr;
            if (!eng.enable_mtp_io()) { std::fprintf(stderr, "enable_mtp_io failed\n"); return 1; }
            if (!dr.init(mtp_path, eng.weights(), eng.max_ctx(), VOCAB_UNPADDED, eng.stream(), draft_ctx)) return 1;
            eng.set_tap_hook([&dr](const uint16_t * taps, const int32_t * toks, int n, int start) {
                dr.commit(taps, n, start);
                if (toks != nullptr) dr.note_tokens(toks, n);
            });
            SelftestResult r = run_selftest_mtp(eng, dr, spec_threshold, bench_mtp);
            failures += r.failures;
        }
        return failures > 0 ? (failures == 1 && cos_sim <= 0.999 ? 2 : 3) : 0;
    }

    if (mode == "bench") {
        int max_d = 0;
        for (int d : depths) max_d = std::max(max_d, d);
        if (cfg.max_ctx < max_d + n_prompt + n_gen + 64) {
            cfg.max_ctx = max_d + n_prompt + n_gen + 64;
        }
        InklingEngine eng;
        if (!eng.init(model_path, cfg, false)) return 1;
        MtpSession mtp;
        if (!mtp_path.empty()) {
            if (!mtp_session_init(mtp, mtp_path, eng, spec_threshold, true, draft_ctx)) return 1;
        }
        std::printf("[fuses] wo_v3=%d moe_gu_v3=%d moe_dn_v3=%d moe_fused_v3=%d | 7H: moe_ship=%d q8_fused=%d b_v3=%d c_v3=%d\n",
                    cfg.wo_v3, cfg.moe_gu_v3, cfg.moe_dn_v3, cfg.moe_fused_v3,
                    cfg.moe_ship_fused, cfg.moe_q8_fused, cfg.b_v3, cfg.c_v3);
        std::printf("[fuses] 7I-1: wob=%d woc=%d mix_qkv=%d a_qkv=%d minmax=%d\n",
                    cfg.fuse_wob, cfg.fuse_woc, cfg.fuse_mix_qkv, cfg.fuse_a_qkv, cfg.fuse_minmax);
        std::printf("[fuses] 7K: fa_swa=%d fa_global=%d fa_select=%d meta=%s q_lds=%d cached=%d\n",
                    cfg.fa_swa_v3, cfg.fa_global_v3, cfg.fa_select_v3,
                    (cfg.sparse_meta == 1) ? "q4" : "q8", cfg.fa_q_lds, cfg.fa_cached);

        // Warmup both prefill & decode paths once
        {
            std::vector<int32_t> warm(64, 42);
            eng.prefill(warm, false, nullptr);
            eng.benchmark_decode_steps(42, 8, nullptr);
            eng.reset_state();
        }


        std::sort(depths.begin(), depths.end());
        eng.reset_state();
        if (bench_ladder) {
            // Ladder: each rung is a COLD prefill of `depth` tokens through the
            // production prefill() path (timed to the logits readback), then
            // n_reps x tg<n_gen> decode steps at that depth.
            std::printf("\n| prompt | TTFT (ms) | prefill (tok/s) | tg%d (tok/s) | tg ms/tok |\n", n_gen);
            std::printf("|-------:|----------:|----------------:|-------------:|----------:|\n");
            std::fflush(stdout);
            for (int depth : depths) {
                eng.reset_state();
                std::vector<int32_t> fill((size_t)depth);
                for (int i = 0; i < depth; ++i) fill[(size_t)i] = 100 + (i % 10000);
                std::vector<float> logits;
                auto t0 = std::chrono::steady_clock::now();
                if (!eng.prefill(fill, false, &logits)) return 1;
                const double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                std::vector<double> tg_tps;
                for (int rep = 0; rep < n_reps; ++rep) {
                    eng.rewind_pos_for_bench(depth);
                    const double tg_ms = eng.benchmark_decode_steps(300, n_gen, nullptr);
                    tg_tps.push_back((double)n_gen / (tg_ms / 1000.0));
                }
                std::sort(tg_tps.begin(), tg_tps.end());
                const double tg_med = tg_tps[tg_tps.size() / 2];
                std::printf("| %6d | %9.1f | %15.1f | %12.2f | %9.3f |\n",
                            depth, pf_ms, (double)depth / (pf_ms / 1000.0), tg_med, 1000.0 / tg_med);
                std::fflush(stdout);
            }
            return 0;
        }
        std::printf("\n| depth | pp%d (tok/s) | tg%d (tok/s) |\n", n_prompt, n_gen);
        std::printf("|------:|--------------:|-------------:|\n");
        std::fflush(stdout);
        if (mtp.active) {
            // One rep per depth (the drafter's context is a sequential state, so
            // rewinding for repeated reps is not possible without a re-commit).
            std::printf("\n| depth | tg%d MTP (tok/s) | avg_acc | avg_m | draft ms | verify ms |\n", n_gen);
            std::printf("|------:|-----------------:|--------:|------:|---------:|----------:|\n");
            std::fflush(stdout);
            for (int depth : depths) {
                if (depth > eng.current_pos()) {
                    const int need = depth - eng.current_pos();
                    std::vector<int32_t> fill((size_t)need);
                    for (int i = 0; i < need; ++i) fill[(size_t)i] = 100 + ((eng.current_pos() + i) % 10000);
                    if (!eng.prefill(fill, false, nullptr)) return 1;
                }
                std::vector<float> logits;
                std::vector<int32_t> anchor_seed = {300};
                if (!eng.prefill(anchor_seed, false, &logits)) return 1;
                const int32_t anchor = (int32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());
                std::vector<int32_t> out;
                double gen_ms = 0.0;
                if (!mtp_generate(mtp, anchor, n_gen, out, nullptr, &gen_ms)) return 1;
                std::printf("| %5d | %16.2f | %7.2f | %5.2f | %8.2f | %9.2f |\n",
                            depth, (double)out.size() / (gen_ms / 1000.0),
                            mtp.avg_accepted(), mtp.avg_m(),
                            mtp.draft_ms / (double)mtp.draft_calls,
                            mtp.verify_ms / (double)mtp.verify_calls);
                std::fflush(stdout);
                mtp.rounds = 0; mtp.accepted = 0; mtp.m_sum = 0;
                mtp.draft_ms = 0.0; mtp.verify_ms = 0.0;
                mtp.draft_calls = 0; mtp.verify_calls = 0;
            }
            return 0;
        }
        for (int depth : depths) {
            if (depth > eng.current_pos()) {
                const int need = depth - eng.current_pos();
                std::vector<int32_t> fill(need);
                for (int i = 0; i < need; ++i) fill[i] = 100 + ((eng.current_pos() + i) % 10000);
                eng.prefill(fill, false, nullptr);
            }
            std::vector<double> pp_tps, tg_tps;
            for (int rep = 0; rep < n_reps; ++rep) {
                eng.rewind_pos_for_bench(depth);
                std::vector<int32_t> pchunk(n_prompt);
                for (int i = 0; i < n_prompt; ++i) pchunk[i] = 200 + (i % 10000);
                double pp_ms = (n_prompt > 0) ? eng.benchmark_prefill_chunk(pchunk) : 0.0;
                double tg_ms = eng.benchmark_decode_steps(300, n_gen, nullptr);
                if (n_prompt > 0) pp_tps.push_back((double)n_prompt / (pp_ms / 1000.0));
                tg_tps.push_back((double)n_gen    / (tg_ms / 1000.0));
            }
            eng.rewind_pos_for_bench(depth);
            auto mean_std = [](const std::vector<double> & v) {
                if (v.empty()) return std::make_pair(0.0, 0.0);
                double m = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
                double s = 0.0;
                for (double x : v) s += (x - m) * (x - m);
                s = (v.size() > 1) ? std::sqrt(s / (v.size() - 1)) : 0.0;
                return std::make_pair(m, s);
            };
            auto pp = mean_std(pp_tps);
            auto tg = mean_std(tg_tps);
            std::printf("| %5d | %8.2f ± %5.2f | %6.2f ± %4.2f |\n",
                        depth, pp.first, pp.second, tg.first, tg.second);
            std::fflush(stdout);
        }
        return 0;
    }

    if (mode == "gen") {
        const std::string & pf = prompt_file.empty() ? tokens_path : prompt_file;
        if (pf.empty()) {
            std::fprintf(stderr, "gen mode requires --prompt-file <text.txt>\n");
            return 1;
        }
        std::ifstream f(pf, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "Cannot open prompt file '%s'\n", pf.c_str());
            return 1;
        }
        const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

        InklingEngine eng;
        if (!eng.init(model_path, cfg, false)) return 1;

        BpeTokenizer bpe;
        bpe.init(eng.tokenizer());
        auto toks = bpe.encode(text);
        if (gen_prompt_tokens > 0) {
            if ((int)toks.size() < gen_prompt_tokens) {
                std::fprintf(stderr, "[gen] prompt has %zu tokens < --prompt-tokens %d\n", toks.size(), gen_prompt_tokens);
                return 1;
            }
            toks.erase(toks.begin(), toks.end() - gen_prompt_tokens);
        }
        std::printf("[gen] prompt: %zu bytes -> %zu tokens | n_gen=%d | kv=%s | sparse_pages=%d | max_ctx=%d\n",
                    text.size(), toks.size(), n_gen,
                    (cfg.kv_type == KV_Q4_1) ? "q4_1" : (cfg.kv_type == KV_Q4_0) ? "q4_0" : "q8_0",
                    cfg.sparse_pages, cfg.max_ctx);
        std::fflush(stdout);
        if (toks.size() < 1 || (int)toks.size() + n_gen + 8 > cfg.max_ctx) {
            std::fprintf(stderr, "[gen] prompt+generation (%zu + %d + 8) exceeds max_ctx=%d\n",
                         toks.size(), n_gen, cfg.max_ctx);
            return 1;
        }

        MtpSession mtp;
        if (!mtp_path.empty()) {
            if (!mtp_session_init(mtp, mtp_path, eng, spec_threshold, true, draft_ctx)) return 1;
        }
        if (mtp.active) {
            // Same warmup as `nib serve` (server.cpp warmup()): pre-capture the m=2..8
            // verify graphs + drafter graph so their one-time capture is not timed.
            std::vector<int32_t> warm = { 1, 100, 200, 300 };
            (void)eng.prefill(warm, false, nullptr);
            (void)eng.decode_step(42, nullptr);
            int32_t dummy[8] = { 10, 11, 12, 13, 14, 15, 16, 17 };
            for (int m = 2; m <= 8; ++m) {
                const int P = eng.current_pos();
                (void)eng.verify_step(dummy, m, P);
                eng.verify_rollback(P, 1, m);
            }
            (void)mtp.drafter->draft(42, eng.current_pos());
            (void)hipStreamSynchronize(eng.stream());
            eng.reset_state();
            mtp.drafter->reset();
        }

        std::vector<float> logits;
        if (gen_split_tokens > 0 && gen_split_tokens < (int)toks.size()) {
            const std::vector<int32_t> head(toks.begin(), toks.end() - gen_split_tokens);
            const std::vector<int32_t> tail(toks.end() - gen_split_tokens, toks.end());
            auto ts0 = std::chrono::steady_clock::now();
            if (!eng.prefill(head, false, nullptr)) return 1;
            const double h_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            eng.prof_reset();
            ts0 = std::chrono::steady_clock::now();
            if (!eng.prefill(tail, false, &logits)) return 1;
            const double t_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            eng.prof_report("appended prefill", (int)tail.size());
            std::printf("[gen] split prefill: cold %zu tokens in %.2f s (%.1f tok/s) | appended %zu tokens at depth %zu in %.1f ms (%.1f tok/s)\n",
                        head.size(), h_ms / 1000.0, (double)head.size() / (h_ms / 1000.0),
                        tail.size(), head.size(), t_ms, (double)tail.size() / (t_ms / 1000.0));
        }
        auto tp0 = std::chrono::steady_clock::now();
        if (gen_split_tokens <= 0 || gen_split_tokens >= (int)toks.size()) {
            if (!eng.prefill(toks, false, &logits)) return 1;
        }
        const double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        int32_t cur_tok = (int32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());
        std::printf("[gen] prefill: %zu tokens in %.2f s (%.1f tok/s) | first next token id=%d\n",
                    toks.size(), pf_ms / 1000.0, (double)toks.size() / (pf_ms / 1000.0), cur_tok);
        if (const char * rc = std::getenv("NIB_ROWCHECK")) {
            // EXPERIMENT (B0): batching-independence. Logits for position P+2 (input t2) must be bit-identical
            // whether t2 is row 0 (A), row 1 (B, after a rejected draft) or row 2 (C, one wide verify).
            const int npos = std::max(1, std::atoi(rc));
            InklingEngine::Slot0Checkpoint ck;
            std::vector<float> lg;
            auto fnv = [](const std::vector<float> & v, size_t off, size_t n) {
                uint64_t h = 1469598103934665603ull; const uint8_t * b = (const uint8_t *)(v.data() + off);
                for (size_t i = 0; i < n * sizeof(float); ++i) { h ^= b[i]; h *= 1099511628211ull; } return h; };
            const size_t V = VOCAB_UNPADDED;
            int bad = 0;
            for (int it = 0; it < npos; ++it) {
                const int32_t t0 = toks[(size_t)(it * 3 + 0) % toks.size()], t1 = toks[(size_t)(it * 3 + 1) % toks.size()];
                const int32_t t2 = toks[(size_t)(it * 3 + 2) % toks.size()], w = 11, z = 12;
                if (!eng.save_slot0_checkpoint(ck)) { std::printf("[rowcheck] save failed\n"); return 1; }
                const int P = eng.current_pos();
                // A
                { int32_t d[2] = { t0, t1 }; (void)eng.verify_step(d, 2, P); eng.verify_rollback(P, 2, 2); }
                { int32_t d[2] = { t2, z };  (void)eng.verify_step(d, 2, P + 2); eng.verify_logits_to_host(2, lg); eng.verify_rollback(P + 2, 1, 2); }
                const uint64_t hA = fnv(lg, 0, V);
                (void)eng.restore_slot0_checkpoint(ck);
                // B
                { int32_t d[2] = { t0, w };  (void)eng.verify_step(d, 2, P); eng.verify_rollback(P, 1, 2); }
                { int32_t d[2] = { t1, t2 }; (void)eng.verify_step(d, 2, P + 1); eng.verify_logits_to_host(2, lg); eng.verify_rollback(P + 1, 2, 2); }
                const uint64_t hB = fnv(lg, V, V);
                (void)eng.restore_slot0_checkpoint(ck);
                // C
                { int32_t d[3] = { t0, t1, t2 }; (void)eng.verify_step(d, 3, P); eng.verify_logits_to_host(3, lg); eng.verify_rollback(P, 3, 3); }
                const uint64_t hC = fnv(lg, 2 * V, V);
                // advance the base state by one committed token (so positions sweep page offsets), keep it
                (void)eng.restore_slot0_checkpoint(ck);
                { int32_t d[2] = { t0, w }; (void)eng.verify_step(d, 2, P); eng.verify_rollback(P, 1, 2); }
                if (hA != hB || hA != hC) {
                    ++bad;
                    std::printf("[rowcheck] P=%d (page off %d): A%s B%s C  (A=%016llx B=%016llx C=%016llx)\n", P, (P + 2) % 64,
                                hA == hB ? "==" : "!=", hB == hC ? "==" : "!=", (unsigned long long)hA, (unsigned long long)hB, (unsigned long long)hC);
                    std::fflush(stdout);
                }
            }
            std::printf("[rowcheck] depth %d..%d: %d positions, %d mismatched\n", eng.current_pos() - npos, eng.current_pos(), npos, bad);
            return 0;
        }
        if (const char * dc = std::getenv("NIB_DETCHECK")) {
            // EXPERIMENT (B0): determinism stress test. Save a slot-0 checkpoint, run a fixed script (verify m=2..8 with
            // varying commits + one appended prefill chunk), hash every output bit-exactly, restore, repeat. Any cycle
            // whose hashes differ from cycle 0 exposes a nondeterministic kernel.
            const int cycles = std::max(2, std::atoi(dc));
            const int steps = std::getenv("NIB_DETCHECK_STEPS") ? std::atoi(std::getenv("NIB_DETCHECK_STEPS")) : 24;
            const int pf_n = std::getenv("NIB_DETCHECK_PF") ? std::atoi(std::getenv("NIB_DETCHECK_PF")) : 512;
            InklingEngine::Slot0Checkpoint ck;
            if (!eng.save_slot0_checkpoint(ck)) { std::printf("[detcheck] save failed\n"); return 1; }
            auto fnv = [](const void * p, size_t n, uint64_t h) {
                const uint8_t * b = (const uint8_t *)p;
                for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
                return h; };
            std::vector<uint64_t> ref;
            int bad_cycles = 0;
            for (int c = 0; c < cycles; ++c) {
                if (c > 0 && !eng.restore_slot0_checkpoint(ck)) { std::printf("[detcheck] restore failed\n"); return 1; }
                std::vector<uint64_t> hs;
                std::vector<float> lg;
                for (int st = 0; st < steps; ++st) {
                    const int m = 2 + (st % 7);
                    int32_t d[8];
                    for (int r = 0; r < 8; ++r) d[r] = toks[(size_t)(st * 8 + r) % toks.size()];
                    const int P = eng.current_pos();
                    (void)eng.verify_step(d, m, P);
                    eng.verify_logits_to_host(m, lg);
                    hs.push_back(fnv(lg.data(), lg.size() * sizeof(float), 1469598103934665603ull));
                    eng.verify_rollback(P, 1 + (st % m), m);
                }
                if (pf_n > 0) {   // appended prefill chunk at depth
                    std::vector<int32_t> chunk(toks.begin(), toks.begin() + std::min<size_t>(pf_n, toks.size()));
                    std::vector<float> pl;
                    eng.layer_hash_reset();
                    (void)eng.prefill(chunk, false, &pl);
                    eng.layer_hash_fetch();
                    if (const char * lf = std::getenv("NIB_LHV_FILE")) {
                        static FILE * fl = std::fopen(lf, "w");
                        const auto & lh = eng.layer_hashes();
                        std::fprintf(fl, "c=%d final=%016llx", c, (unsigned long long)fnv(pl.data(), pl.size() * sizeof(float), 1469598103934665603ull));
                        for (const auto & e : lh) std::fprintf(fl, " %llu:%llu:%016llx", (unsigned long long)e[0], (unsigned long long)e[1], (unsigned long long)e[2]);
                        std::fprintf(fl, "\n"); std::fflush(fl);
                    }
                    {   // NIB_LAYER_HASH: first differing (slot, phase) vs cycle 0
                        static std::vector<std::array<uint64_t, 3>> lref;
                        const auto & lh = eng.layer_hashes();
                        if (c == 0) lref = lh;
                        else if (!lh.empty()) {
                            for (size_t i = 0; i < std::min(lh.size(), lref.size()); ++i)
                                if (lh[i][2] != lref[i][2]) {
                                    std::printf("[layerhash] cycle %d: first diff at entry %zu slot %llu phase %llu (of %zu)\n", c, i,
                                                (unsigned long long)lh[i][0], (unsigned long long)lh[i][1], lh.size());
                                    break;
                                }
                        }
                    }
                    hs.push_back(fnv(pl.data(), pl.size() * sizeof(float), 1469598103934665603ull));
                    int32_t d[8] = { chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7] };
                    const int P = eng.current_pos();
                    (void)eng.verify_step(d, 4, P);
                    eng.verify_logits_to_host(4, lg);
                    hs.push_back(fnv(lg.data(), lg.size() * sizeof(float), 1469598103934665603ull));
                    eng.verify_rollback(P, 2, 4);
                }
                if (std::getenv("NIB_DETCHECK_PRINT")) { std::printf("[dchash] c=%d", c); for (uint64_t x : hs) std::printf(" %016llx", (unsigned long long)x); std::printf("\n"); }
                if (c == 0) { ref = hs; continue; }
                int first = -1;
                for (size_t i = 0; i < hs.size(); ++i) if (hs[i] != ref[i]) { first = (int)i; break; }
                if (first >= 0) { ++bad_cycles; std::printf("[detcheck] cycle %d DIFFERS from cycle 0 at output %d (of %zu)\n", c, first, hs.size()); std::fflush(stdout); }
            }
            std::printf("[detcheck] depth %d: %d cycles x %d outputs, %d cycles differed\n", ck.pos, cycles, (int)ref.size(), bad_cycles);
            return 0;
        }
        if (const char * vb = std::getenv("NIB_VBENCH")) {
            // EXPERIMENT: time verify_step(m) + verify_rollback(commit 1) at this depth, fixed m (no generation).
            const int iters = std::max(8, std::atoi(vb));
            int32_t dummy[8] = { cur_tok, 11, 12, 13, 14, 15, 16, 17 };
            // NIB_VBENCH_REAL=1: draft rows = 7 consecutive real prompt tokens (realistic expert overlap)
            if (std::getenv("NIB_VBENCH_REAL") && toks.size() > 64)
                for (int r = 1; r < 8; ++r) dummy[r] = toks[toks.size() / 2 + r];
            if (const char * ab = std::getenv("NIB_VBENCH_AB")) {
                // EXPERIMENT (needs NIB_DIRECT=2): paired, interleaved chain-policy A/B in ONE process so clock /
                // thermal drift cancels. NIB_VBENCH_AB="0|2|2:none=verify_moe_dn_kernel" (policy 0 = baseline),
                // NIB_VBENCH = iterations per chunk, NIB_VBENCH_REPS = chunks per policy (rotated order),
                // NIB_VBENCH_MS = "2,8" (default 2..8).
                std::vector<std::string> pols;
                { std::string s(ab); size_t p = 0;
                  while (p <= s.size()) { size_t q = s.find('|', p); if (q == std::string::npos) q = s.size();
                      if (q > p) pols.push_back(s.substr(p, q - p));
                      p = q + 1; } }
                const int reps = std::max(2, std::getenv("NIB_VBENCH_REPS") ? std::atoi(std::getenv("NIB_VBENCH_REPS")) : 12);
                std::vector<int> ms;
                { const char * e = std::getenv("NIB_VBENCH_MS"); std::string s = (e && e[0]) ? e : "2,3,4,5,6,7,8";
                  size_t p = 0; while (p < s.size()) { ms.push_back(std::atoi(s.c_str() + p)); size_t q = s.find(',', p);
                      if (q == std::string::npos) break;
                      p = q + 1; } }
                const int P = (int)pols.size();
                std::printf("[vbab] depth %d, %d policies x %d reps x %d iters per m\n", eng.current_pos(), P, reps, iters);
                for (int k = 0; k < P; ++k) std::printf("[vbab]   pol%d = '%s'\n", k, pols[k].c_str());
                for (int m : ms) {
                    auto run_one = [&]() {
                        if (m == 1) { (void)eng.decode_step(cur_tok, nullptr); return; }
                        const int Pos = eng.current_pos();
                        (void)eng.verify_step(dummy, m, Pos);
                        eng.verify_rollback(Pos, 1, m);
                    };
                    for (int w = 0; w < 3; ++w) run_one();   // capture + build the replay for this m
                    if (!inkling::nib_direct_policy(m, pols[0].c_str())) {
                        std::printf("[vbab] m=%d: no direct replay (set NIB_DIRECT=2)\n", m); continue;
                    }
                    for (int k = 0; k < P; ++k) { inkling::nib_direct_policy(m, pols[k].c_str()); for (int w = 0; w < 3; ++w) run_one(); }
                    (void)hipStreamSynchronize(eng.stream());
                    std::vector<std::vector<double>> t(P);
                    for (int r = 0; r < reps; ++r) {
                        for (int j = 0; j < P; ++j) {
                            const int k = (r + j) % P;
                            inkling::nib_direct_policy(m, pols[k].c_str());
                            run_one();
                            (void)hipStreamSynchronize(eng.stream());
                            auto t0 = std::chrono::steady_clock::now();
                            for (int it = 0; it < iters; ++it) run_one();
                            (void)hipStreamSynchronize(eng.stream());
                            t[k].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters);
                        }
                    }
                    auto median = [](std::vector<double> v) { std::sort(v.begin(), v.end()); const size_t n = v.size();
                        return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]); };
                    double mean0 = 0.0; for (double x : t[0]) mean0 += x; mean0 /= reps;
                    for (int k = 0; k < P; ++k) {
                        double mean = 0.0; for (double x : t[k]) mean += x; mean /= reps;
                        std::vector<double> d; for (int r = 0; r < reps; ++r) d.push_back(t[k][r] - t[0][r]);
                        std::sort(d.begin(), d.end());
                        std::printf("[vbab] m=%d pol%d  mean %.3f ms  paired d vs pol0: median %+.3f ms (%+.2f%%)  [q1 %+.3f, q3 %+.3f]\n",
                                    m, k, mean, median(d), 100.0 * median(d) / mean0, d[reps / 4], d[(3 * reps) / 4]);
                    }
                    std::fflush(stdout);
                    inkling::nib_direct_policy(m, pols[0].c_str());
                }
                return 0;
            }
            std::printf("[vbench] depth %d, %d iterations per m (verify_step + rollback commit=1)\n", eng.current_pos(), iters);
            for (int m = 1; m <= 8; ++m) {
                auto run_one = [&]() {
                    if (m == 1) { (void)eng.decode_step(cur_tok, nullptr); return; }
                    const int P = eng.current_pos();
                    (void)eng.verify_step(dummy, m, P);
                    eng.verify_rollback(P, 1, m);
                };
                for (int w = 0; w < 3; ++w) run_one();
                (void)hipStreamSynchronize(eng.stream());
                auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < iters; ++it) run_one();
                (void)hipStreamSynchronize(eng.stream());
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
                std::printf("[vbench] m=%d  %.3f ms/step  (%.3f ms/row)\n", m, ms, ms / m);
                std::fflush(stdout);
                if (std::getenv("NIB_VBENCH_SAMPLE") && m >= 2) {   // EXPERIMENT: + T=1 GPU full sampler per step
                    int32_t excl[8], stok[8]; float sst[32];
                    for (int r = 0; r < m; ++r) excl[r] = (r < m - 1) ? dummy[r + 1] : -1;
                    for (int w = 0; w < 3; ++w) { const int P = eng.current_pos(); (void)eng.verify_step(dummy, m, P);
                        (void)eng.sample_rows_full_to_host(m, 1.0f, 0.0f, excl, 1234u + w, stok, sst); eng.verify_rollback(P, 1, m); }
                    (void)hipStreamSynchronize(eng.stream());
                    auto s0 = std::chrono::steady_clock::now();
                    for (int it = 0; it < iters; ++it) { const int P = eng.current_pos(); (void)eng.verify_step(dummy, m, P);
                        (void)eng.sample_rows_full_to_host(m, 1.0f, 0.0f, excl, 99u + it, stok, sst); eng.verify_rollback(P, 1, m); }
                    (void)hipStreamSynchronize(eng.stream());
                    const double ms2 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count() / iters;
                    std::printf("[vbench] m=%d  verify+sample %.3f ms/step (sampler +%.3f ms)\n", m, ms2, ms2 - ms);
                    std::fflush(stdout);
                }
                if (std::getenv("NIB_VUNIQ") && m >= 2) {   // EXPERIMENT: unique experts per MoE visit
                    eng.vuniq_reset(m);
                    for (int it = 0; it < iters; ++it) { const int P = eng.current_pos(); (void)eng.verify_step(dummy, m, P); eng.verify_rollback(P, 1, m); }
                    (void)hipStreamSynchronize(eng.stream());
                    eng.vuniq_report(m, iters);
                    std::fflush(stdout);
                }
                if (std::getenv("NIB_VPROF")) {   // EXPERIMENT: per-phase split of the stamped verify graph
                    eng.vprof_reset(m);
                    for (int it = 0; it < iters; ++it) {
                        const int P = eng.current_pos();
                        (void)eng.verify_step(dummy, m, P);
                        eng.vprof_accumulate(m);
                        eng.verify_rollback(P, 1, m);
                    }
                    eng.vprof_report(m, iters);
                    std::fflush(stdout);
                }
            }
            return 0;
        }
        std::printf("--- GEN OUTPUT ---\n");
        std::fflush(stdout);

        std::vector<int32_t> produced;
        auto td0 = std::chrono::steady_clock::now();
        auto emit = [&bpe](int32_t t) {
            const std::string piece = bpe.decode_token(t, /*skip_special=*/false);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
        };
        if (mtp.active) {
            double gen_ms = 0.0;
            if (!mtp_generate(mtp, cur_tok, n_gen, produced, emit, &gen_ms)) return 1;
            const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            std::printf("\n--- END (%zu tokens generated in %.2f ms | final pos=%d) ---\n",
                        produced.size(), dec_ms, eng.current_pos());
            mtp_print_stats(mtp, (int)produced.size(), gen_ms);
            std::printf("[gen] token ids:");
            for (int32_t t : produced) std::printf(" %d", t);
            std::printf("\n");
            return 0;
        }
        eng.prof_reset();
        for (int step = 0; step < n_gen; ++step) {
            produced.push_back(cur_tok);
            emit(cur_tok);
            if (step + 1 < n_gen) {
                cur_tok = eng.decode_step(cur_tok, nullptr);
                if (cur_tok < 0) break;
            }
        }
        const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        std::printf("\n--- END (%zu tokens generated in %.2f ms | final pos=%d) ---\n",
                    produced.size(), dec_ms, eng.current_pos());
        eng.prof_report("decode", (int)produced.size() - 1);
        std::printf("[gen] token ids:");
        for (int32_t t : produced) std::printf(" %d", t);
        std::printf("\n");
        return 0;
    }

    if (mode == "ppl" || mode == "oracle") {
        cfg.need_all_logits_buf = (mode == "ppl"); // oracle only scores the last row
        auto toks = load_token_ids_file(tokens_path);
        if (toks.size() < 2) {
            std::fprintf(stderr, "Need >=2 token IDs in '%s'\n", tokens_path.c_str());
            return 1;
        }
        const int min_ctx = (mode == "ppl") ? (ppl_chunk_tokens() + 64) : ((int)toks.size() + 64);
        if (cfg.max_ctx < min_ctx) cfg.max_ctx = min_ctx;
        InklingEngine eng;
        if (!eng.init(model_path, cfg, false)) return 1;

        if (mode == "oracle") {
            std::vector<float> logits;
            if (decode_ub1) {
                for (size_t i = 0; i < toks.size(); ++i) {
                    eng.decode_step(toks[i], (i + 1 == toks.size()) ? &logits : nullptr);
                }
            } else {
                eng.prefill(toks, false, &logits);
            }
            if (!out_path.empty()) {
                std::ofstream of(out_path, std::ios::binary);
                of.write((const char *)logits.data(), logits.size() * sizeof(float));
            }
            // Print top-5 tokens & logits
            std::vector<int> idx(VOCAB_UNPADDED);
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                              [&](int a, int b) { return logits[a] > logits[b]; });
            std::printf("Top-5 logits after %zu tokens (%s):\n", toks.size(), decode_ub1 ? "decode_ub1" : "prefill");
            for (int k = 0; k < 5; ++k) {
                std::printf("  #%d: id=%d logit=%.6f\n", k + 1, idx[k], logits[idx[k]]);
            }
            return 0;
        }

        // Exact llama-perplexity chunked PPL evaluation (c=512, second half of each chunk scored!)
        // NIB_PPL_CHUNK=<n> (multiple of 2, default 512) scores longer chunks, e.g. to compare --ubatch sizes.
        const int n_ctx_chunk = ppl_chunk_tokens();
        const int n_chunks = (int)toks.size() / n_ctx_chunk;
        double total_nll = 0.0;
        int total_count = 0;
        for (int c = 0; c < n_chunks; ++c) {
            eng.reset_state();
            std::vector<int32_t> chunk(toks.begin() + c * n_ctx_chunk, toks.begin() + (c + 1) * n_ctx_chunk);
            std::vector<float> logits;
            if (decode_ub1) {
                logits.resize((size_t)n_ctx_chunk * VOCAB_UNPADDED);
                std::vector<float> row;
                for (int i = 0; i < n_ctx_chunk; ++i) {
                    eng.decode_step(chunk[i], &row);
                    std::memcpy(logits.data() + (size_t)i * VOCAB_UNPADDED, row.data(), (size_t)VOCAB_UNPADDED * sizeof(float));
                }
            } else {
                eng.prefill(chunk, /*compute_all_logits=*/true, &logits);
            }
            // Match llama-perplexity: evaluate positions [n_ctx_chunk/2 .. n_ctx_chunk - 2] predicting [n_ctx_chunk/2 + 1 .. n_ctx_chunk - 1]
            const int first = n_ctx_chunk / 2;
            const int cnt   = n_ctx_chunk - 1 - first;
            double chunk_nll = compute_nll_from_logits(logits.data(), n_ctx_chunk, chunk.data(), first, cnt);
            total_nll   += chunk_nll;
            total_count += cnt;
            std::printf("[%d] PPL = %.4f (running = %.4f)\n",
                        c + 1, std::exp(chunk_nll / cnt), std::exp(total_nll / total_count));
            std::fflush(stdout);
        }
        std::printf("Final PPL (%d chunks of %d, %d tokens, %s ub%d) = %.4f  (mean NLL %.6f)\n",
                    n_chunks, n_ctx_chunk, total_count, decode_ub1 ? "decode_ub1" : "prefill", eng.prefill_ubatch(),
                    std::exp(total_nll / total_count), total_nll / total_count);
        return 0;
    }

    if (mode == "vision") {
        if (image_path.empty()) {
            std::fprintf(stderr, "vision mode requires --image <path>\n");
            return 1;
        }
        const int prefill_depth = depths.empty() ? 0 : depths[0];
        if (cfg.max_ctx < prefill_depth + n_gen + 2048) {
            cfg.max_ctx = prefill_depth + n_gen + 2048;
        }

        InklingEngine eng;
        if (!eng.init(model_path, cfg, false)) return 1;

        MtpSession mtp;
        if (!mtp_path.empty()) {
            if (!mtp_session_init(mtp, mtp_path, eng, spec_threshold, true, draft_ctx)) return 1;
        }

        VisionEncoder vision;
        if (!vision.init(mmproj_path, eng.stream())) return 1;
        vision.set_keep_scratch(vision_keep_scratch);

        BpeTokenizer bpe;
        bpe.init(eng.tokenizer());

        // Encode image (with optional benchmark repetitions)
        VisionEncodeResult vres;
        std::vector<float> host_embeds;
        const bool want_host = !dump_embeds_path.empty();

        if (!vision.encode_image_file(image_path, vres, want_host ? &host_embeds : nullptr)) {
            return 1;
        }
        const double total_vram_gib = (double)(eng.total_vram_bytes() + vision.vram_bytes()) / (1024.0 * 1024.0 * 1024.0);
        std::printf("[vision] encoded %s (%dx%d -> grid %dx%d -> %d merged tokens) | preproc=%.2f ms | gpu=%.2f ms | total_vram=%.2f GiB (llm=%.2f + vision=%.2f)\n",
                    image_path.c_str(), vres.img_w, vres.img_h, vres.grid_w, vres.grid_h, vres.n_tokens,
                    vres.preproc_ms, vres.gpu_ms, total_vram_gib,
                    (double)eng.total_vram_bytes() / (1024.0 * 1024.0 * 1024.0),
                    (double)vision.vram_bytes() / (1024.0 * 1024.0 * 1024.0));
        {
            size_t fr = 0, tot = 0;
            (void)hipMemGetInfo(&fr, &tot);
            std::printf("[vision] ViT workspace %.1f MiB (%s) | embeds out %.1f MiB | vision resident %.1f MiB | device free %.1f MiB\n",
                        (double)vision.last_workspace_bytes() / (1024.0 * 1024.0),
                        vision.keep_scratch() ? "kept resident" : "released after encode",
                        (double)vision.output_bytes() / (1024.0 * 1024.0),
                        (double)vision.vram_bytes() / (1024.0 * 1024.0),
                        (double)fr / (1024.0 * 1024.0));
        }

        if (bench_vision > 0) {
            // Synthetic microbenchmark: keep the arena resident so the loop times the
            // ViT, not hipMalloc/hipFree churn; restore the policy afterwards.
            const bool prev_keep = vision.keep_scratch();
            vision.set_keep_scratch(true);
            std::vector<double> gpu_times;
            for (int r = 0; r < bench_vision; ++r) {
                VisionEncodeResult tmp;
                if (!vision.encode_image_file(image_path, tmp, nullptr)) return 1;
                gpu_times.push_back(tmp.gpu_ms);
            }
            double mean = std::accumulate(gpu_times.begin(), gpu_times.end(), 0.0) / gpu_times.size();
            double var  = 0.0;
            for (double x : gpu_times) var += (x - mean) * (x - mean);
            double sd = (gpu_times.size() > 1) ? std::sqrt(var / (gpu_times.size() - 1)) : 0.0;
            std::printf("[vision-bench] %d reps (warmed): gpu_encode = %.2f ± %.2f ms (%.1f img/s)\n",
                        bench_vision, mean, sd, 1000.0 / mean);
            vision.set_keep_scratch(prev_keep);
        }

        if (!dump_embeds_path.empty()) {
            std::ofstream of(dump_embeds_path, std::ios::binary);
            of.write(reinterpret_cast<const char *>(host_embeds.data()), host_embeds.size() * sizeof(float));
            std::printf("[vision] dumped %zu floats ([%d, %d]) to %s\n",
                        host_embeds.size(), vres.n_tokens, N_EMBD, dump_embeds_path.c_str());
        }

        // Optional long-context depth fill BEFORE the multimodal user turn
        if (prefill_depth > 0) {
            std::vector<int32_t> fill(prefill_depth);
            for (int i = 0; i < prefill_depth; ++i) fill[i] = 100 + (i % 10000);
            auto tf0 = std::chrono::steady_clock::now();
            if (!eng.prefill(fill, false, nullptr)) return 1;
            double fill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tf0).count();
            std::printf("[vision] prefilled context depth=%d tokens in %.2f s (%.1f tok/s)\n",
                        prefill_depth, fill_s, (double)prefill_depth / fill_s);
        }

        // Exact Inkling 2 Mini multimodal chat sequence (thinking effort = 0):
        //   <|message_system|><|content_text|>Thinking effort level: 0<|end_message|>
        //   <|message_user|><|content_image|>[IMAGE_EMBEDS]<|end_message|>
        //   <|message_user|><|content_text|>{prompt}<|end_message|>
        //   <|message_model|><|content_text|>
        const std::string pre_str  = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_image|>";
        const std::string post_str = "<|end_message|><|message_user|><|content_text|>" + prompt_text + "<|end_message|><|message_model|><|content_text|>";
        auto pre_toks  = bpe.encode(pre_str);
        auto post_toks = bpe.encode(post_str);

        const int32_t id_end_sampling = bpe.token_id("<|content_model_end_sampling|>");
        const int32_t id_end_message  = bpe.token_id("<|end_message|>");
        const int32_t id_eot          = bpe.token_id("<|endoftext|>");

        auto tp0 = std::chrono::steady_clock::now();
        if (!eng.prefill(pre_toks, false, nullptr)) return 1;
        if (!eng.prefill_embeds(vres.d_embeds, vres.n_tokens, false, nullptr)) return 1;
        std::vector<float> logits;
        if (!eng.prefill(post_toks, false, &logits)) return 1;
        double mm_prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        const int total_mm_toks = (int)pre_toks.size() + vres.n_tokens + (int)post_toks.size();

        int32_t cur_tok = (int32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());

        std::printf("\n--- MODEL RESPONSE (pos=%d, mm_prefill=%d toks in %.2f ms = %.1f tok/s) ---\n",
                    eng.current_pos(), total_mm_toks, mm_prefill_ms, (double)total_mm_toks / (mm_prefill_ms / 1000.0));
        std::fflush(stdout);

        auto td0 = std::chrono::steady_clock::now();
        if (mtp.active) {
            std::vector<int32_t> produced;
            auto emit = [&](int32_t t) {
                if (t == id_end_sampling || t == id_end_message || t == id_eot) return;
                const std::string piece = bpe.decode_token(t, /*skip_special=*/false);
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
            };
            double gen_ms = 0.0;
            if (!mtp_generate(mtp, cur_tok, n_gen, produced, emit, &gen_ms)) return 1;
            const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            std::printf("\n--- END (%zu tokens generated in %.2f ms | final pos=%d) ---\n",
                        produced.size(), dec_ms, eng.current_pos());
            mtp_print_stats(mtp, (int)produced.size(), gen_ms);
            return 0;
        }
        int gen_count = 0;
        for (int step = 0; step < n_gen; ++step) {
            if (cur_tok == id_end_sampling || cur_tok == id_end_message || cur_tok == id_eot) {
                break;
            }
            std::string piece = bpe.decode_token(cur_tok, /*skip_special=*/false);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
            gen_count++;
            if (step + 1 < n_gen) {
                cur_tok = eng.decode_step(cur_tok, nullptr);
                if (cur_tok < 0) break;
            }
        }
        double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        std::printf("\n--- END (%d tokens generated in %.2f ms = %.2f tok/s | final pos=%d) ---\n",
                    gen_count, dec_ms, (gen_count > 1) ? ((double)(gen_count - 1) / (dec_ms / 1000.0)) : 0.0,
                    eng.current_pos());
        return 0;
    }

    if (mode == "serve") {
        InklingEngine eng;
        if (!eng.init(model_path, cfg, false)) return 1;

        BpeTokenizer bpe;
        bpe.init(eng.tokenizer());

        MtpSession mtp;
        SpecDrafter * drafter_ptr = nullptr;
        if (!mtp_path.empty()) {
            if (!mtp_session_init(mtp, mtp_path, eng, spec_threshold, true, draft_ctx)) return 1;
            drafter_ptr = mtp.drafter;
        }

        VisionEncoder vision;
        VisionEncoder * vision_ptr = nullptr;
        if (!no_vision && !mmproj_path.empty()) {
            std::ifstream vf(mmproj_path);
            if (vf.good()) {
                vf.close();
                if (!vision.init(mmproj_path, eng.stream())) {
                    std::fprintf(stderr, "[serve] warning: failed to init vision encoder from '%s'; continuing text-only\n",
                                 mmproj_path.c_str());
                } else {
                    vision.set_keep_scratch(vision_keep_scratch);
                    vision_ptr = &vision;
                }
            } else {
                std::fprintf(stderr, "[serve] note: mmproj '%s' not found; starting text-only\n",
                             mmproj_path.c_str());
            }
        }

        ServerConfig scfg;
        scfg.host = serve_host;
        scfg.port = serve_port;
        scfg.model_name = serve_model_name;
        scfg.spec_threshold = spec_threshold;
        scfg.mtp_enabled = (drafter_ptr != nullptr);
        scfg.vision_enabled = (vision_ptr != nullptr);
        scfg.kv_type_name = (cfg.kv_type == KV_Q4_1) ? "q4_1" : (cfg.kv_type == KV_Q4_0) ? "q4_0" : "q8_0";
        scfg.sparse_pages = cfg.sparse_pages;
        scfg.n_slots = eng.num_slots();
        scfg.strict_slot_ctx = serve_strict_slot_ctx;
        scfg.max_slot_ctx = serve_max_slot_ctx;
        scfg.default_temperature = serve_default_temp;
        scfg.default_top_p = serve_default_top_p;
        scfg.default_min_p = serve_default_min_p;
        scfg.default_top_k = serve_default_top_k;

        return run_http_server(eng, bpe, drafter_ptr, vision_ptr, scfg);
    }

    print_usage(argv[0]);
    return 1;
}
