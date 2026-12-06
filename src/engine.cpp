#include "engine.hpp"
#include "kernels_moe_dec2.h"
#include "nib_exp_graph.h"
#include "nib_direct.h"
#include "kernels_decode_fused.h"
#include "kernels_fa_decode_v2.h"
#include "kernels_fa_decode_v3.h"
#include "kernels_fa_decode_v4.h"
#include "kernels_moe_v3.h"
#include "kernels_step7h_fused.h"
#include "kernels_step7i_fused.h"
#include "kernels_step7j_fdot2.h"
#include "kernels_mtp_verify.h"
#include "kernels_verify_batch.h"
#include "kernels_iq.h"

// NIB_DIRECT=1|2 replays the decode / verify graphs as direct launches (nib_direct.h).
static inkling::DirectReplay g_direct_decode;
static inkling::DirectReplay g_direct_verify[8];   // verify(m) graphs, index m-1
static void nib_direct_report() {
    int tot = g_direct_decode.built ? g_direct_decode.errors() : 0;
    bool any = g_direct_decode.built;
    for (auto & r : g_direct_verify) if (r.built) { tot += r.errors(); any = true; }
    if (any)
        std::fprintf(stderr, "[direct] chain-wait timeouts over the run: %d%s\n", tot, tot ? "  (OUTPUT INVALID)" : "");
}
// EXPERIMENT: per-m chain policy from NIB_DIRECT_MPOL="LO[-HI]=SPEC;..." (SPEC = DirectPolicy string, e.g.
// "6-8=0;5=2:none=verify_moe_dn_kernel"); returns "" when no entry covers m.
static std::string nib_direct_mpol(int m) {
    const char * e = std::getenv("NIB_DIRECT_MPOL");
    if (!(e && e[0])) return std::string();
    const std::string s(e);
    size_t p = 0;
    while (p < s.size()) {
        size_t q = s.find(';', p);
        if (q == std::string::npos) q = s.size();
        const std::string ent = s.substr(p, q - p);
        const size_t eq = ent.find('=');
        if (eq != std::string::npos) {
            int lo = std::atoi(ent.c_str()), hi = lo;
            const size_t dash = ent.find('-');
            if (dash != std::string::npos && dash < eq) hi = std::atoi(ent.c_str() + dash + 1);
            if (m >= lo && m <= hi) return ent.substr(eq + 1);
        }
        p = q + 1;
    }
    return std::string();
}
namespace inkling {
// EXPERIMENT (vbench A/B): switch the chain policy at runtime. m = 0: every built replay; m = 1: decode;
// m = 2..8: verify(m). Returns false if no matching replay was built (NIB_DIRECT unset).
bool nib_direct_policy(int m, const char * spec) {
    const DirectPolicy pol = DirectPolicy::parse(spec);
    bool hit = false;
    if ((m == 0 || m == 1) && g_direct_decode.built) { g_direct_decode.apply(pol); hit = true; }
    for (int i = 1; i < 8; ++i)
        if ((m == 0 || m == i + 1) && g_direct_verify[i].built) { g_direct_verify[i].apply(pol); hit = true; }
    return hit;
}
}
static inline void nib_launch_decode_exec(hipGraphExec_t ge, hipStream_t st) {
    if (g_direct_decode.mode > 0) {
        g_direct_decode.launch(st);
    } else if (hipGraphLaunch(ge, st) != hipSuccess) {
        std::fprintf(stderr, "hipGraphLaunch(decode) failed\n");
        std::abort();
    }
}

// Step 7F: per-stage launchers of the shipped MoE decode (src/kernels_gemv_soa.hip),
// split out so each stage can be A/B benchmarked against its kernels_moe_v3
// counterpart in isolation.  They are the exact old two launches.
namespace inkling {
void launch_moe_nvfp4_gate_up_ship(
    const SoaNVFP4Experts & gate_up,
    const float * x_norm, const int32_t * topk_ids, float * act,
    hipStream_t stream);
void launch_moe_nvfp4_down_ship(
    const SoaNVFP4Experts & down,
    const float * act, const int32_t * topk_ids, const float * topk_w,
    float * out, hipStream_t stream,
    const float * post_conv_w, float * post_sconv_h, const float * post_res_add,
    float * raw_out = nullptr);
void launch_moe_q8_gate_up_ship(
    const SoaQ8Experts & gate_up,
    const float * x_norm, const int32_t * topk_ids, float * act,
    hipStream_t stream);
void launch_moe_q8_down_ship(
    const SoaQ8Experts & down,
    const float * act, const int32_t * topk_ids, const float * topk_w,
    float * out, hipStream_t stream,
    const float * post_conv_w, float * post_sconv_h, const float * post_res_add,
    float * raw_out = nullptr);
} // namespace inkling

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
// EXPERIMENT (NIB_VFA_CACHED=bits): verify (m-row) FA K/V load type override; bit 0 = Global, bit 1 = SWA
// (1 = cached L1/L2 loads, so the m rows reuse each other's pages; load type never changes values).
static int vfa_cached(int dflt, int bit) {
    static const int v = [] { const char * e = std::getenv("NIB_VFA_CACHED"); return (e && e[0]) ? std::atoi(e) : -1; }();
    return v < 0 ? dflt : ((v >> bit) & 1);
}

// Step 7D super-fused decode kernels: per-group switches kept so each group can
// be A/B benchmarked in isolation against the split pipeline.
namespace {
// B/C measured 2026-11-23: x_norm/out_gate differ from the split pipeline by
// <=1 ulp (FP reassociation + C's 32x72 vs 72x32 ssq partition), topk_ids are
// bit-IDENTICAL, and the 510-token PPL is 3.6139 vs 3.6159 without them (i.e.
// within the model's own FP-sensitivity band: see the note at the end of this
// block).  -72 graph nodes, -1.26 ms/32 tok of wall time.
constexpr bool FUSE_B   = true;  // B: Pass-0 pre-MoE fusion (-24 nodes)
constexpr bool FUSE_C   = true;  // C: Pass-1/2 pre-MoE fusion (-48 nodes)
constexpr bool FUSE_WO  = true;   // F: 384-block wo GEMV + sconv epilogue
constexpr bool FUSE_MOE = false; // G+H: NVFP4 MoE v2 (old split pipeline wins A/B)
constexpr bool FUSE_E   = true;  // E: QKV GEMV + qkvr_prep
constexpr bool FUSE_A   = true;  // A: dual mix + ctrl QKV3 + norm
// NOTE ON "1 ULP" SENSITIVITY (measured, not theorised): this model amplifies
// FP32 reassociation aggressively.  Changing ONLY FA_V2_SWA_SPLITS from 12 to 24
// (identical math, different split boundaries) moves the 512-token decode logits
// by 9.86 and the 510-token PPL from 3.5672 (v1 FA) to 3.6139 (v2 FA).  So a
// 1-ulp kernel difference CAN move logits by >1 and PPL by ~0.05; it is not a
// bug signal by itself.  Quality is therefore gated on determinism + eval32
// top-5 + the 258k needle, not on bit-exact PPL parity.
} // namespace

#define HIP_CHECK(expr)                                                                 \
    do {                                                                                \
        hipError_t _err = (expr);                                                       \
        if (_err != hipSuccess) {                                                       \
            std::fprintf(stderr, "HIP error %d (%s) at %s:%d: %s\n",                    \
                         (int)_err, hipGetErrorString(_err), __FILE__, __LINE__, #expr);\
            std::abort();                                                               \
        }                                                                               \
    } while (0)

namespace inkling {

InklingEngine::~InklingEngine() {
    nib_direct_report();   // EXPERIMENT (NIB_DIRECT)
    if (decode_graph_exec_) {
        (void)hipGraphExecDestroy(decode_graph_exec_);
    }
    for (int i = 0; i < MAX_VERIFY_TOKENS; ++i) {
        if (verify_graph_exec_[i]) {
            (void)hipGraphExecDestroy(verify_graph_exec_[i]);
            verify_graph_exec_[i] = nullptr;
        }
    }
    for (auto & kv : batch_graphs_) {
        if (kv.second.exec) {
            (void)hipGraphExecDestroy(kv.second.exec);
        }
    }
    batch_graphs_.clear();
    if (decode_graph_) {
        (void)hipGraphDestroy(decode_graph_);
    }
    if (cfg_.sparse_pages > 0) {
        for (int s = 0; s < N_LAYER_SLOTS; ++s) {
            sparse_global_page_meta_free(sparse_meta_[s]);
        }
        sparse_global_scratch_free(sparse_scratch_);
    }
    if (h_meta_pinned_)     { (void)hipHostFree(h_meta_pinned_); }
    if (h_argmax_pinned_)   { (void)hipHostFree(h_argmax_pinned_); }
    if (h_tok_hist_pinned_) { (void)hipHostFree(h_tok_hist_pinned_); }
    if (h_target_pinned_)   { (void)hipHostFree(h_target_pinned_); }
    if (h_verify_meta_)     { (void)hipHostFree(h_verify_meta_); }
    if (h_verify_topk_vals_){ (void)hipHostFree(h_verify_topk_vals_); }
    if (h_verify_topk_ids_) { (void)hipHostFree(h_verify_topk_ids_); }
    if (h_verify_stats_)    { (void)hipHostFree(h_verify_stats_); }
    if (h_sample_tok_)      { (void)hipHostFree(h_sample_tok_); }
    if (h_sample_stats_)    { (void)hipHostFree(h_sample_stats_); }
    h_sample_tok_ = nullptr;
    h_sample_stats_ = nullptr;
    h_verify_meta_ = nullptr;
    h_verify_topk_vals_ = nullptr;
    h_verify_topk_ids_ = nullptr;
    h_verify_stats_ = nullptr;
    h_meta_pinned_ = nullptr;
    h_argmax_pinned_ = nullptr;
    h_tok_hist_pinned_ = nullptr;
    h_target_pinned_ = nullptr;
    for (void * p : state_allocs_) {
        if (p) {
            (void)hipFree(p);
        }
    }
    state_allocs_.clear();
    weights_.destroy();
    if (stream_) {
        (void)hipStreamDestroy(stream_);
    }
}

template <typename T>
static T * alloc_gpu(size_t count, std::vector<void *> & track, size_t & total_bytes,
                     hipStream_t stream) {
    void * ptr = nullptr;
    size_t bytes = count * sizeof(T);
    // Round up to 256-byte alignment for clean coalescing
    size_t alloc_bytes = (bytes + 255) & ~size_t(255);
    HIP_CHECK(hipMalloc(&ptr, alloc_bytes));
    // Issue #1: never hand out uninitialised VRAM.  hipMalloc does not zero
    // (whether the pages come back clean depends on the kernel driver and on
    // what this process freed before, e.g. the GGUF repack staging buffers),
    // and several decode kernels read slots they then weight by exactly 0
    // (partial 8-key FA groups, padded tiles).  0 * NaN = NaN, so a garbage
    // fp16 KV scale turned into NaN logits -> argmax INT32_MAX -> an
    // out-of-bounds embedding gather on the next step (crash / GPU hang).
    // The fill is stream-ordered on the engine stream (every consumer runs on
    // it): a legacy-null-stream hipMemset here would instantiate an extra HW
    // queue for the rest of the process and measurably slows prefill (-3.5%).
    HIP_CHECK(hipMemsetAsync(ptr, 0, alloc_bytes, stream));
    track.push_back(ptr);
    total_bytes += alloc_bytes;
    return reinterpret_cast<T *>(ptr);
}

static inline size_t moe_perm_x_floats(size_t ub) {
    // FP16 MoE (kernels_wmma_prefill.hip) chunks in MAX_UBATCH=512: needs FP16 [512, N_EMBD] + tok_slots [512*TOP_K].
    // FP8  MoE (kernels_wmma_fp8_rdna4.hip) chunks in ub <= 1024:   needs E4M3 [ub,  N_EMBD] + align16(xs[ub]) + tok_slots [ub*TOP_K].
    // FP16 MoE chunks are min(ub, PREFILL_MAX_UBATCH) rows (MoePrefillScratch::fp16_rows); tok_slots follow them.
    const size_t rows   = std::min<size_t>(std::max<size_t>(ub, MAX_UBATCH), PREFILL_MAX_UBATCH);
    const size_t fp16_b = rows * N_EMBD * sizeof(_Float16)
                        + rows * TOP_K * sizeof(int32_t);
    const size_t fp8_b  = ub * N_EMBD
                        + ((ub * sizeof(float) + 15u) & ~size_t(15))
                        + ub * TOP_K * sizeof(int32_t);
    return (std::max(fp16_b, fp8_b) + sizeof(float) - 1) / sizeof(float);
}

static inline size_t moe_perm_act_floats(size_t ub) {
    // FP16 MoE writes _Float16 [<=MAX_UBATCH*TOP_K, N_FF_EXP] (9.0 MiB);
    // FP8  MoE writes uint8_t  [<=ub*TOP_K, N_FF_EXP] (4.5 MiB at 512, 9.0 MiB at 1024).
    const size_t fp16_b = std::min<size_t>(std::max<size_t>(ub, MAX_UBATCH), PREFILL_MAX_UBATCH)
                        * TOP_K * N_FF_EXP * sizeof(_Float16);
    const size_t fp8_b  = ub * TOP_K * N_FF_EXP * sizeof(uint8_t);
    return (std::max(fp16_b, fp8_b) + sizeof(float) - 1) / sizeof(float);
}

bool InklingEngine::init(const std::string & model_path, const EngineConfig & cfg, bool verify_repack) {
    cfg_ = cfg;
    if (cfg_.prefill_ubatch < 1 || cfg_.prefill_ubatch > PREFILL_MAX_UBATCH) {
        std::fprintf(stderr, "InklingEngine: invalid prefill_ubatch=%d (expected 1..%d)\n",
                     cfg_.prefill_ubatch, PREFILL_MAX_UBATCH);
        return false;
    }
    if (cfg_.swa_cap < SWA_WINDOW + cfg_.prefill_ubatch) {
        cfg_.swa_cap = SWA_WINDOW + cfg_.prefill_ubatch;
    }
    if (cfg_.n_slots < 1) cfg_.n_slots = 1;
    if (cfg_.n_slots > MAX_CONCURRENT_SLOTS) cfg_.n_slots = MAX_CONCURRENT_SLOTS;
    const int32_t pool_ctx = (cfg_.sparse_pages > 0)
        ? std::min<int32_t>(cfg_.max_ctx, SPARSE_MAX_PAGES * SPARSE_PAGE_SIZE)
        : cfg_.max_ctx;
    slot_ctx_ = (cfg_.n_slots == 1)
        ? cfg_.max_ctx
        : (((pool_ctx / cfg_.n_slots) / SPARSE_PAGE_SIZE) * SPARSE_PAGE_SIZE);
    if (slot_ctx_ < SPARSE_PAGE_SIZE * 4) {
        std::fprintf(stderr, "InklingEngine: max_ctx=%d too small for n_slots=%d\n",
                     cfg_.max_ctx, cfg_.n_slots);
        return false;
    }
    HIP_CHECK(hipSetDevice(0));
    HIP_CHECK(hipStreamCreate(&stream_));

    // Quest block-sparse Global attention: all pages that may ever be scored are
    // capped at SPARSE_MAX_PAGES; the trailing SPARSE_RECENT_PAGES pages are always
    // selected from raw KV (no min/max metadata), which sets a hard 263,680-token
    // limit for the sparse path.
    if (cfg_.sparse_pages > 0) {
        const int64_t max_pages_needed = ((int64_t)cfg_.max_ctx + SPARSE_PAGE_SIZE - 1) / SPARSE_PAGE_SIZE;
        if (max_pages_needed > (int64_t)SPARSE_MAX_PAGES + SPARSE_RECENT_PAGES) {
            std::fprintf(stderr,
                "InklingEngine: --sparse-pages supports max_ctx <= %d "
                "(requested %d = %lld pages > %d scored + %d recent)\n",
                (SPARSE_MAX_PAGES + SPARSE_RECENT_PAGES) * SPARSE_PAGE_SIZE,
                cfg_.max_ctx, (long long)max_pages_needed,
                SPARSE_MAX_PAGES, SPARSE_RECENT_PAGES);
            return false;
        }
    }

    if (!load_inkling_gguf(model_path, weights_, tok_, verify_repack, cfg_.cpu_embd)) {
        std::fprintf(stderr, "InklingEngine: failed to load GGUF '%s'\n", model_path.c_str());
        return false;
    }
    total_vram_bytes_ = weights_.total_vram_bytes;

    alloc_state_and_scratch();
    reset_state();

    // Step 7F: the fused MoE kernels cache a host occupancy query; run it now,
    // outside stream capture (it is not capture-safe).
    if (cfg_.moe_fused_v3 >= 0) {
        moe_v3_prime_occupancy();
    }
    // Step 7H: no runtime occupancy query is needed (all grids are statically
    // co-resident), but keep the hook next to the Step 7F one.
    step7h_prime_occupancy();
    // Step 7I-1: cache the blocks/CU of every fused grid before graph capture
    // (the fused launchers fall back when a grid cannot be fully co-resident).
    step7i_prime_occupancy();
    step7j_prime_occupancy();

    const char * kv_name = (cfg_.kv_type == KV_Q4_1) ? "q4_1"
                         : (cfg_.kv_type == KV_Q4_0) ? "q4_0" : "q8_0";
    // Exact verify-kernel restructures (default on for gfx1100 builds, see apply_nibarcan_defaults in main.cpp; =0 disables):
    //   NIB_VDEDUP_TAB=1 table-based MoE dedup tail in the verify routers, NIB_MIXDUAL_G=1 restructured row-flat mix_dual,
    //   NIB_VPREP_BR16=1 verify prep with 16-row rel-table blocks, NIB_VRB=1 batched verify rollback,
    //   NIB_VFA_CACHED=3 cached K/V loads in the m-row verify FA (bit 0 Global, bit 1 SWA).
    // Drafter (dspark_mtp.cpp): NIB_DSG_PF=1 attention prefetch + fused markov loop, NIB_DCF=1 fused 3-layer commit.
    if (const char * vt = std::getenv("NIB_VDEDUP_TAB"); vt && vt[0] && vt[0] != '0') {
        nib_set_vdedup_tab(1);
        std::printf("[InklingEngine] NIB_VDEDUP_TAB: table-based verify MoE dedup tail\n");
    }
    if (const char * mg = std::getenv("NIB_MIXDUAL_G"); mg && mg[0] && mg[0] != '0') {
        nib_set_mixdual_g(1);
        std::printf("[InklingEngine] NIB_MIXDUAL_G: restructured row-flat verify mix_dual (split depth mix, batched rows)\n");
    }
    if (const char * vb = std::getenv("NIB_VPREP_BR16"); vb && vb[0] == '1') {   // EXPERIMENT (exact; read in the launcher)
        std::printf("[InklingEngine] NIB_VPREP_BR16: verify prep with 16-row rel-table blocks\n");
    }
    std::printf("[InklingEngine] Ready! max_ctx=%d slots=%d slot_ctx=%d ubatch=%d swa_cap=%d kv=%s sparse_pages=%d total_vram=%.2f GiB (weights=%.2f GiB, kv+scratch=%.2f GiB)\n",
                cfg_.max_ctx, cfg_.n_slots, slot_ctx_, cfg_.prefill_ubatch, cfg_.swa_cap, kv_name, cfg_.sparse_pages,
                (double)total_vram_bytes_ / (1024.0 * 1024.0 * 1024.0),
                (double)weights_.total_vram_bytes / (1024.0 * 1024.0 * 1024.0),
                (double)(total_vram_bytes_ - weights_.total_vram_bytes) / (1024.0 * 1024.0 * 1024.0));
    if (weights_.tok_embd_on_host) {
        std::printf("[InklingEngine] tok_embd=CPU pinned (%.1f MiB saved) | lm_head in VRAM\n",
                    (double)weights_.host_pinned_bytes / (1024.0 * 1024.0));
    }
    if (cfg_.report_state_estimate) {
        const size_t est = estimate_state_bytes(cfg_, false);
        const size_t act = total_vram_bytes_ - weights_.total_vram_bytes;
        std::printf("[InklingEngine] kv+scratch estimate %.1f MiB vs actual %.1f MiB (diff %+.1f MiB)\n",
                    (double)est / 1048576.0, (double)act / 1048576.0,
                    ((double)act - (double)est) / 1048576.0);
    }
    if (cfg_.fp8_prefill != FP8_PREFILL_OFF && set_fp8_prefill(cfg_.fp8_prefill)) {
        bool any_nvfp4 = false;
        bool any_iq    = false;
        for (int il = 0; il < N_LAYER_PHYS; ++il) {
            any_nvfp4 |= weights_.layers[il].is_nvfp4;
            any_iq    |= weights_.layers[il].is_iq_moe;
        }
        const char * moe_kind = (any_nvfp4 && any_iq) ? "NVFP4+IQ" : any_iq ? "IQ" : "NVFP4";
        std::printf("[nib] prefill: FP8 WMMA %s MoE (%s, M>%d, ubatch=%d)%s\n", moe_kind,
                    nib_device_info().gcn_arch, cfg_.fp8_min_m, cfg_.prefill_ubatch,
                    (any_nvfp4 || any_iq) ? "" : " -- this model has no NVFP4/IQ expert layers: no effect");
    }
    std::fflush(stdout);
    // Step 7K: the fa_*_v4 defaults reorder the split-K combine by <= 1 ulp and
    // this model amplifies that into a MoE top-8 near-tie, so the 258k needle
    // needs the wider Quest budget (measured: exact at 112 pages for q4_1 AND
    // q8_0, truncated at 96 -- the needle spans two pages and the second one
    // falls out of K = 70).  Only a note; the run stays bit-deterministic.
    if (cfg_.sparse_pages > 0 && cfg_.sparse_pages < 112 &&
        (cfg_.fa_swa_v3 < 0 || cfg_.fa_swa_v3 == 3)) {
        std::fprintf(stderr,
            "[step7k] note: --sparse-pages %d with FA v4 passes PPL/eval32/vision but not the\n"
            "         258k needle; use --sparse-pages 112 (or --fa-swa v1 for the old default).\n",
            cfg_.sparse_pages);
    }
    return true;
}

size_t InklingEngine::estimate_state_bytes(const EngineConfig & cfg_in, bool with_mtp_io) {
    // Keep in lock-step with alloc_state_and_scratch(), alloc_batch_scratch() and
    // enable_mtp_io(): every alloc_gpu() rounds up to 256 bytes.
    const int n_slots = std::max(1, std::min(cfg_in.n_slots, (int)MAX_CONCURRENT_SLOTS));
    const size_t ub = (size_t)std::max(1, std::min(cfg_in.prefill_ubatch, PREFILL_MAX_UBATCH));
    const size_t max_ctx = (size_t)std::max(0, cfg_in.max_ctx);
    const size_t swa_cap = (size_t)std::max<int32_t>(std::max(0, cfg_in.swa_cap), SWA_WINDOW + (int32_t)ub);
    auto A = [](size_t bytes) { return (bytes + 255) & ~(size_t)255; };
    const size_t qs_bytes_per_head = (cfg_in.kv_type == KV_Q8_0) ? (size_t)HEAD_DIM : (size_t)(HEAD_DIM / 2);
    const size_t d_halves_per_head = (cfg_in.kv_type == KV_Q4_1) ? (size_t)(HEAD_DIM / 16) : (size_t)(HEAD_DIM / 32);
    auto kv_bytes = [&](size_t cap) {
        return 2 * A(cap * N_HEAD_KV * qs_bytes_per_head)
             + 2 * A(cap * N_HEAD_KV * d_halves_per_head * sizeof(__half))
             + A(cap * sizeof(int32_t));
    };
    const size_t sconv = A((size_t)N_SCONV_CHANNELS * N_CONV_HIST * sizeof(float));

    size_t t = 0;
    // 1 / 1b. KV + short-conv state
    for (int s = 0; s < N_LAYER_SLOTS; ++s) {
        t += kv_bytes(is_swa_slot(s) ? swa_cap : max_ctx) + sconv;
    }
    for (int c = 1; c < n_slots; ++c) {
        for (int s = 0; s < N_LAYER_SLOTS; ++s) {
            if (is_swa_slot(s)) t += kv_bytes(swa_cap);
            t += sconv;
        }
    }
    // 2. meta / ids
    t += A(sizeof(StepMeta)) + A(sizeof(int32_t)) + A(ub * sizeof(int32_t));
    // 3. residual buffers (5 + 2*3 + 2 + 1 = 14 x embd_buf)
    const size_t embd = A(ub * N_EMBD * sizeof(float));
    t += 14 * embd;
    // 4. layer workspace
    t += 2 * A(4 * ub * N_EMBD * sizeof(float));                         // mixed, messages
    t += 6 * embd;                                                       // ctrl[3], norm[3]
    t += A(3 * ub * LOOP_GATE_RANK * sizeof(float));
    t += A(ub * 8600 * sizeof(float));
    t += 2 * A(ub * 1056 * sizeof(float));
    t += A(ub * N_Q * sizeof(float));                                    // q_prep
    {   // rel_table: <= 8 rows unless NIB_REL_TABLE=1 (prefill RelBias on the fly), + r_prep features
        const size_t rel_rows = std::getenv("NIB_REL_TABLE") ? ub
                              : std::min<size_t>(ub, (size_t)std::max(MAX_VERIFY_TOKENS, (int)MAX_CONCURRENT_SLOTS));
        t += A(rel_rows * N_HEAD * N_REL_EXTENT * sizeof(float)) + A(ub * N_HEAD * N_REL * sizeof(float));
    }
    t += A(ub * N_Q * sizeof(float));                                    // fa_out
    t += 2 * embd;                                                       // wo_out, x_norm
    t += A(ub * TOP_K * sizeof(int32_t)) + A(ub * TOP_K * sizeof(float));
    t += A((size_t)MAX_VERIFY_TOKENS * 512 * sizeof(float));
    t += A(16384 * sizeof(float));
    t += A((size_t)TOP_K * N_FF_EXP * sizeof(float));
    t += embd;                                                           // moe_out
    const size_t fa_tmp_rows = (size_t)std::max(64, 8 * MAX_UBATCH);
    t += A(fa_tmp_rows * N_HEAD * HEAD_DIM * sizeof(float)) + A(fa_tmp_rows * N_HEAD * sizeof(float2));
    t += A(128 * sizeof(int32_t));
    const size_t logits_rows = cfg_in.need_all_logits_buf ? ub : (size_t)MAX_VERIFY_TOKENS;
    t += A(logits_rows * VOCAB_UNPADDED * sizeof(float));
    // 5. grouped MoE prefill scratch
    const size_t max_slots = ub * TOP_K;
    t += 2 * A((size_t)N_EXPERT * sizeof(int32_t)) + A(((size_t)N_EXPERT + 1) * sizeof(int32_t)); // counts, cursors, offsets
    t += A(max_slots * sizeof(int32_t)) + A(max_slots * sizeof(float));
    t += A(moe_perm_x_floats(ub) * sizeof(float)) + A(moe_perm_act_floats(ub) * sizeof(float))
       + A(max_slots * N_EMBD * sizeof(float));
    t += 2 * A((max_slots + N_EXPERT) * sizeof(int32_t)) + A(sizeof(int32_t));
    // 6. token history + tau table
    t += A((max_ctx + 2048) * sizeof(int32_t)) + A((max_ctx + 2048) * sizeof(float));
    // 7. Quest page metadata + selection scratch
    if (cfg_in.sparse_pages > 0) {
        const int32_t max_pages = std::min<int32_t>(
            (int32_t)((max_ctx + SPARSE_PAGE_SIZE - 1) / SPARSE_PAGE_SIZE), SPARSE_MAX_PAGES);
        for (int s = 0; s < N_LAYER_SLOTS; ++s) {
            if (!is_swa_slot(s)) t += sparse_global_page_meta_bytes(max_pages, cfg_in.sparse_meta);
        }
        t += sparse_global_scratch_bytes(sparse_scratch_max_qb(cfg_in.prefill_ubatch));
    }
    // 8b. sampler scratch
    t += A((size_t)MTP_SAMPLE_SCRATCH_WORDS * sizeof(float)) + A((size_t)MAX_VERIFY_TOKENS * sizeof(int32_t))
       + A((size_t)MAX_VERIFY_TOKENS * 4 * sizeof(float));
    // 9. batched decode / verify scratch
    if (n_slots > 1 || with_mtp_io) {
        t += A((size_t)MAX_VERIFY_TOKENS * sizeof(StepMeta)) + A((size_t)MAX_VERIFY_TOKENS * sizeof(int32_t));
        t += 3 * A(64 * sizeof(int32_t));                                // unique, mask, cnt
        t += 3 * A((size_t)64 * TOP_K * sizeof(int32_t));                // slot, w, list
        t += A(sizeof(int32_t));
        t += A((size_t)MAX_VERIFY_TOKENS * TOP_K * N_EMBD * sizeof(float));
        t += A((size_t)MAX_VERIFY_TOKENS * TOP_K * N_FF_EXP * sizeof(float));
        t += A((size_t)MAX_VERIFY_TOKENS * 3 * N_EMBD * sizeof(float));
        t += A((size_t)MAX_VERIFY_TOKENS * 4 * N_EMBD * sizeof(float));
        t += A((size_t)MAX_VERIFY_TOKENS * 3 * LOOP_GATE_RANK * sizeof(float));
    }
    if (with_mtp_io) {
        t += A(ub * 4 * N_EMBD * sizeof(uint16_t));
        t += A((size_t)N_LAYER_SLOTS * MAX_VERIFY_TOKENS * N_SCONV_CHANNELS * sizeof(float));
        t += A((size_t)N_LAYER_SLOTS * N_SCONV_CHANNELS * N_CONV_HIST * sizeof(float));
        t += A((size_t)N_LAYER_SLOTS * sizeof(float *));
        t += A((size_t)MAX_VERIFY_TOKENS * MTP_VERIFY_TOPK * sizeof(float))
           + A((size_t)MAX_VERIFY_TOKENS * MTP_VERIFY_TOPK * sizeof(int32_t))
           + A((size_t)MAX_VERIFY_TOKENS * 2 * sizeof(float));
    }
    return t;
}

void InklingEngine::alloc_state_and_scratch() {
    // 1. Allocate KV cache & short-conv recurrent state for all 48 virtual slots (slot 0)
    const size_t qs_bytes_per_head = (cfg_.kv_type == KV_Q8_0) ? (size_t)HEAD_DIM : (size_t)(HEAD_DIM / 2);
    const size_t d_halves_per_head = (cfg_.kv_type == KV_Q4_1) ? (size_t)(HEAD_DIM / 16) : (size_t)(HEAD_DIM / 32);
    for (int s = 0; s < N_LAYER_SLOTS; ++s) {
        const bool swa = is_swa_slot(s);
        const int32_t cap = swa ? cfg_.swa_cap : cfg_.max_ctx;
        auto & kv = kv_slots_[s];
        kv.cap     = cap;
        kv.kv_type = (int32_t)cfg_.kv_type;
        kv.is_swa  = swa;
        kv.k_qs    = alloc_gpu<int8_t>((size_t)cap * N_HEAD_KV * qs_bytes_per_head, state_allocs_, total_vram_bytes_, stream_);
        kv.k_d     = alloc_gpu<__half>((size_t)cap * N_HEAD_KV * d_halves_per_head, state_allocs_, total_vram_bytes_, stream_);
        kv.v_qs    = alloc_gpu<int8_t>((size_t)cap * N_HEAD_KV * qs_bytes_per_head, state_allocs_, total_vram_bytes_, stream_);
        kv.v_d     = alloc_gpu<__half>((size_t)cap * N_HEAD_KV * d_halves_per_head, state_allocs_, total_vram_bytes_, stream_);
        kv.k_pos   = alloc_gpu<int32_t>((size_t)cap,                                state_allocs_, total_vram_bytes_, stream_);

        sconv_slots_[s].hist = alloc_gpu<float>((size_t)N_SCONV_CHANNELS * N_CONV_HIST, state_allocs_, total_vram_bytes_, stream_);

        slot_swa_kv_[0][s] = kv;
        slot_sconv_[0][s]  = sconv_slots_[s];
    }

    // 1b. Extra per-slot SWA rings & short-conv states for concurrent slots 1..n_slots-1.
    //     Global KV is partitioned zero-copy inside slot 0's allocation (0 extra Global KV VRAM!).
    for (int c = 1; c < cfg_.n_slots; ++c) {
        for (int s = 0; s < N_LAYER_SLOTS; ++s) {
            if (is_swa_slot(s)) {
                auto & kv = slot_swa_kv_[c][s];
                kv.cap     = cfg_.swa_cap;
                kv.kv_type = (int32_t)cfg_.kv_type;
                kv.is_swa  = true;
                kv.k_qs    = alloc_gpu<int8_t>((size_t)cfg_.swa_cap * N_HEAD_KV * qs_bytes_per_head, state_allocs_, total_vram_bytes_, stream_);
                kv.k_d     = alloc_gpu<__half>((size_t)cfg_.swa_cap * N_HEAD_KV * d_halves_per_head, state_allocs_, total_vram_bytes_, stream_);
                kv.v_qs    = alloc_gpu<int8_t>((size_t)cfg_.swa_cap * N_HEAD_KV * qs_bytes_per_head, state_allocs_, total_vram_bytes_, stream_);
                kv.v_d     = alloc_gpu<__half>((size_t)cfg_.swa_cap * N_HEAD_KV * d_halves_per_head, state_allocs_, total_vram_bytes_, stream_);
                kv.k_pos   = alloc_gpu<int32_t>((size_t)cfg_.swa_cap,                                state_allocs_, total_vram_bytes_, stream_);
            }
            slot_sconv_[c][s].hist = alloc_gpu<float>((size_t)N_SCONV_CHANNELS * N_CONV_HIST, state_allocs_, total_vram_bytes_, stream_);
        }
    }

    const size_t ub = (size_t)cfg_.prefill_ubatch;

    // 2. Device metadata & token IDs
    d_meta_      = alloc_gpu<StepMeta>(1,          state_allocs_, total_vram_bytes_, stream_);
    d_argmax_id_ = alloc_gpu<int32_t>(1,           state_allocs_, total_vram_bytes_, stream_);
    d_token_ids_ = alloc_gpu<int32_t>(ub,          state_allocs_, total_vram_bytes_, stream_);

    // 3. Dedicated non-aliasing residual stream buffers ([prefill_ubatch, N_EMBD])
    const size_t embd_buf = ub * N_EMBD;
    buf_a_       = alloc_gpu<float>(embd_buf, state_allocs_, total_vram_bytes_, stream_);
    buf_b_       = alloc_gpu<float>(embd_buf, state_allocs_, total_vram_bytes_, stream_);
    buf_ffn_inp_ = alloc_gpu<float>(embd_buf, state_allocs_, total_vram_bytes_, stream_);
    buf_blk0_    = alloc_gpu<float>(embd_buf, state_allocs_, total_vram_bytes_, stream_);
    buf_prelude_ = alloc_gpu<float>(embd_buf, state_allocs_, total_vram_bytes_, stream_);
    for (int p = 0; p < 3; ++p) {
        buf_pass_b6_[p]  = alloc_gpu<float>(embd_buf, state_allocs_, total_vram_bytes_, stream_);
        buf_pass_b12_[p] = alloc_gpu<float>(embd_buf, state_allocs_, total_vram_bytes_, stream_);
    }
    for (int p = 0; p < 2; ++p) {
        buf_pass_out_[p] = alloc_gpu<float>(embd_buf, state_allocs_, total_vram_bytes_, stream_);
    }
    buf_b18_ = alloc_gpu<float>(embd_buf, state_allocs_, total_vram_bytes_, stream_);

    // 4. Layer workspace scratch
    buf_mixed_       = alloc_gpu<float>(4 * embd_buf,                       state_allocs_, total_vram_bytes_, stream_);
    buf_messages_    = alloc_gpu<float>(4 * embd_buf,                       state_allocs_, total_vram_bytes_, stream_);
    for (int j = 0; j < 3; ++j) {
        buf_ctrl_[j] = alloc_gpu<float>(embd_buf,                           state_allocs_, total_vram_bytes_, stream_);
        buf_norm_[j] = alloc_gpu<float>(embd_buf,                           state_allocs_, total_vram_bytes_, stream_);
    }
    buf_ctrl_gate_   = alloc_gpu<float>(3 * ub * LOOP_GATE_RANK,            state_allocs_, total_vram_bytes_, stream_);
    buf_proj_qkv_    = alloc_gpu<float>(ub * 8600,                          state_allocs_, total_vram_bytes_, stream_);
    buf_proj_k_      = alloc_gpu<float>(ub * 1056,                          state_allocs_, total_vram_bytes_, stream_);
    buf_proj_v_      = alloc_gpu<float>(ub * 1056,                          state_allocs_, total_vram_bytes_, stream_);
    buf_q_prep_      = alloc_gpu<float>(ub * N_Q,                           state_allocs_, total_vram_bytes_, stream_);
    // Prefill evaluates RelBias on the fly from buf_rel_prep_ (NIB_REL_TABLE=1: old full-size table path);
    // the table is then only read by decode / batched verify / multi-slot decode rows (<= 8 rows).
    rel_fly_         = (std::getenv("NIB_REL_TABLE") == nullptr);
    const size_t rel_rows = rel_fly_ ? std::min<size_t>(ub, (size_t)std::max(MAX_VERIFY_TOKENS, (int)MAX_CONCURRENT_SLOTS)) : ub;
    buf_rel_table_   = alloc_gpu<float>(rel_rows * N_HEAD * N_REL_EXTENT,   state_allocs_, total_vram_bytes_, stream_);
    buf_rel_prep_    = alloc_gpu<float>(ub * N_HEAD * N_REL,                state_allocs_, total_vram_bytes_, stream_);
    buf_fa_out_      = alloc_gpu<float>(ub * N_Q,                           state_allocs_, total_vram_bytes_, stream_);
    buf_wo_out_      = alloc_gpu<float>(embd_buf,                           state_allocs_, total_vram_bytes_, stream_);
    buf_x_norm_      = alloc_gpu<float>(embd_buf,                           state_allocs_, total_vram_bytes_, stream_);
    buf_topk_ids_    = alloc_gpu<int32_t>(ub * TOP_K,                       state_allocs_, total_vram_bytes_, stream_);
    buf_topk_w_      = alloc_gpu<float>(ub * TOP_K,                         state_allocs_, total_vram_bytes_, stream_);
    // 512 floats per verify row (Step 8C runs the A/B/C kernels with grid.y = row,
    // each row owning its own self-resetting barrier sector).
    buf_router_scratch_ = alloc_gpu<float>((size_t)MAX_VERIFY_TOKENS * 512,  state_allocs_, total_vram_bytes_, stream_);
    buf_mix_scratch_    = alloc_gpu<float>(16384,                           state_allocs_, total_vram_bytes_, stream_);
    buf_moe_act_dec_ = alloc_gpu<float>((size_t)TOP_K * N_FF_EXP,           state_allocs_, total_vram_bytes_, stream_);
    buf_moe_out_     = alloc_gpu<float>(embd_buf,                           state_allocs_, total_vram_bytes_, stream_);
    // kernels_fa_relbias.hip only enables split-K for n_tokens <= MAX_UBATCH, so 8*MAX_UBATCH suffices.
    const size_t fa_tmp_rows = (size_t)std::max(64, 8 * MAX_UBATCH);
    buf_fa_tmp_o_    = alloc_gpu<float>(fa_tmp_rows * N_HEAD * HEAD_DIM,    state_allocs_, total_vram_bytes_, stream_);
    buf_fa_tmp_m_    = alloc_gpu<float2>(fa_tmp_rows * N_HEAD,              state_allocs_, total_vram_bytes_, stream_);
    buf_fa_done_     = alloc_gpu<int32_t>(128,                              state_allocs_, total_vram_bytes_, stream_);
    // Step 8A: only ppl / oracle read every row's logits.  gen / bench / vision /
    // selftest read the last row (prefill) or a single decode row plus the 8
    // speculative verify rows, so 8 * VOCAB_UNPADDED (6.1 MiB) instead of
    // prefill_ubatch * VOCAB_UNPADDED frees >= 385 MiB of VRAM.
    const size_t logits_rows = cfg_.need_all_logits_buf ? ub : (size_t)MAX_VERIFY_TOKENS;
    buf_logits_      = alloc_gpu<float>(logits_rows * VOCAB_UNPADDED,       state_allocs_, total_vram_bytes_, stream_);

    // 5. Grouped MoE prefill scratchpad (reclaimed perm_x ~2.3 MiB, perm_act 9.0 MiB)
    const size_t max_slots = ub * TOP_K;
    moe_scratch_.exp_counts  = alloc_gpu<int32_t>(N_EXPERT,                 state_allocs_, total_vram_bytes_, stream_);
    moe_scratch_.exp_offsets = alloc_gpu<int32_t>(N_EXPERT + 1,             state_allocs_, total_vram_bytes_, stream_);
    moe_scratch_.exp_cursors = alloc_gpu<int32_t>(N_EXPERT,                 state_allocs_, total_vram_bytes_, stream_);
    moe_scratch_.perm_tok    = alloc_gpu<int32_t>(max_slots,                state_allocs_, total_vram_bytes_, stream_);
    moe_scratch_.perm_w      = alloc_gpu<float>(max_slots,                  state_allocs_, total_vram_bytes_, stream_);
    moe_scratch_.perm_x      = alloc_gpu<float>(moe_perm_x_floats(ub),      state_allocs_, total_vram_bytes_, stream_);
    moe_scratch_.perm_act    = alloc_gpu<float>(moe_perm_act_floats(ub),    state_allocs_, total_vram_bytes_, stream_);
    moe_scratch_.perm_down   = alloc_gpu<float>(max_slots * N_EMBD,         state_allocs_, total_vram_bytes_, stream_);
    moe_scratch_.tile_exp    = alloc_gpu<int32_t>(max_slots + N_EXPERT,     state_allocs_, total_vram_bytes_, stream_);
    moe_scratch_.tile_m0     = alloc_gpu<int32_t>(max_slots + N_EXPERT,     state_allocs_, total_vram_bytes_, stream_);
    moe_scratch_.d_num_tiles = alloc_gpu<int32_t>(2,                        state_allocs_, total_vram_bytes_, stream_); // [0] big, [1] small tiles
    moe_scratch_.fp16_rows   = (int32_t)std::min<size_t>(std::max<size_t>(ub, MAX_UBATCH), PREFILL_MAX_UBATCH);

    // 6. Device-side decode meta chaining (token history + exact host-built tau(pos) table)
    tok_hist_cap_ = cfg_.max_ctx + std::max(2048, PREFILL_MAX_UBATCH);
    d_tok_hist_   = alloc_gpu<int32_t>(tok_hist_cap_, state_allocs_, total_vram_bytes_, stream_);
    tau_tab_cap_  = cfg_.max_ctx + std::max(2048, PREFILL_MAX_UBATCH);
    d_tau_tab_    = alloc_gpu<float>(tau_tab_cap_, state_allocs_, total_vram_bytes_, stream_);
    {
        std::vector<float> tau((size_t)tau_tab_cap_);
        for (int32_t p = 0; p < tau_tab_cap_; ++p) {
            const float ratio = (float)(p + 1) / LOG_SCALE_FLOOR;
            tau[(size_t)p] = 1.0f + LOG_SCALE_ALPHA * std::log(ratio > 1.0f ? ratio : 1.0f);
        }
        HIP_CHECK(hipMemcpyAsync(d_tau_tab_, tau.data(), (size_t)tau_tab_cap_ * sizeof(float),
                                 hipMemcpyHostToDevice, stream_));
    }

    // 7. Quest block-sparse Global attention page metadata + shared selection scratch
    //    (allocated ONLY when --sparse-pages > 0: the dense path keeps 0 extra VRAM)
    if (cfg_.sparse_pages > 0) {
        const int32_t max_pages = std::min<int32_t>(
            (cfg_.max_ctx + SPARSE_PAGE_SIZE - 1) / SPARSE_PAGE_SIZE, SPARSE_MAX_PAGES);
        for (int s = 0; s < N_LAYER_SLOTS; ++s) {
            if (is_swa_slot(s)) {
                continue;
            }
            if (!sparse_global_page_meta_alloc(sparse_meta_[s], max_pages, cfg_.sparse_meta, stream_)) {
                std::fprintf(stderr,
                    "InklingEngine: sparse Global page metadata allocation failed (%d pages)\n",
                    max_pages);
                std::abort();
            }
            total_vram_bytes_ += sparse_global_page_meta_bytes(max_pages, cfg_.sparse_meta);
        }
        const int sp_max_qb = sparse_scratch_max_qb(cfg_.prefill_ubatch);
        if (!sparse_global_scratch_alloc(sparse_scratch_, stream_, sp_max_qb)) {
            std::fprintf(stderr, "InklingEngine: sparse Global selection scratch allocation failed\n");
            std::abort();
        }
        total_vram_bytes_ += sparse_global_scratch_bytes(sp_max_qb);
    }

    // 8. Pinned host staging (never pageable on the decode hot path)
    HIP_CHECK(hipHostMalloc((void **)&h_meta_pinned_,     sizeof(StepMeta)));
    HIP_CHECK(hipHostMalloc((void **)&h_argmax_pinned_,   sizeof(int32_t)));
    HIP_CHECK(hipHostMalloc((void **)&h_tok_hist_pinned_, (size_t)tok_hist_cap_ * sizeof(int32_t)));
    std::memset(h_meta_pinned_, 0, sizeof(StepMeta));
    *h_argmax_pinned_ = 0;

    // 8b. Issue #4: exact full-vocab GPU sampler scratch (4.1 KiB + 160 B; used by
    //     both the MTP verify rows and the plain decode row).
    d_sample_scratch_ = alloc_gpu<float>(MTP_SAMPLE_SCRATCH_WORDS, state_allocs_, total_vram_bytes_, stream_);
    d_sample_tok_     = alloc_gpu<int32_t>(MAX_VERIFY_TOKENS,     state_allocs_, total_vram_bytes_, stream_);
    d_sample_stats_   = alloc_gpu<float>((size_t)MAX_VERIFY_TOKENS * 4, state_allocs_, total_vram_bytes_, stream_);
    HIP_CHECK(hipHostMalloc((void **)&h_sample_tok_,   MAX_VERIFY_TOKENS * sizeof(int32_t)));
    HIP_CHECK(hipHostMalloc((void **)&h_sample_stats_, (size_t)MAX_VERIFY_TOKENS * 4 * sizeof(float)));

    // 9. Batched m-row decode scratch (only when n_slots > 1; also shared with MTP verify)
    if (cfg_.n_slots > 1) {
        alloc_batch_scratch();
    }
    HIP_CHECK(hipStreamSynchronize(stream_));
}

void InklingEngine::alloc_batch_scratch() {
    if (batch_scratch_ready_) return;
    d_verify_meta_    = alloc_gpu<StepMeta>(MAX_VERIFY_TOKENS, state_allocs_, total_vram_bytes_, stream_);
    d_target_         = alloc_gpu<int32_t>(MAX_VERIFY_TOKENS, state_allocs_, total_vram_bytes_, stream_);
    d_verify_unique_  = alloc_gpu<int32_t>(64, state_allocs_, total_vram_bytes_, stream_);
    d_verify_mask_    = alloc_gpu<uint32_t>(64, state_allocs_, total_vram_bytes_, stream_);
    d_verify_slot_    = alloc_gpu<int32_t>(64 * TOP_K, state_allocs_, total_vram_bytes_, stream_);
    d_verify_w_       = alloc_gpu<float>(64 * TOP_K, state_allocs_, total_vram_bytes_, stream_);
    d_verify_cnt_     = alloc_gpu<int32_t>(64, state_allocs_, total_vram_bytes_, stream_);
    d_verify_list_    = alloc_gpu<int32_t>(64 * TOP_K, state_allocs_, total_vram_bytes_, stream_);
    d_num_unique_     = alloc_gpu<int32_t>(1, state_allocs_, total_vram_bytes_, stream_);
    d_vdedup_rows_    = alloc_gpu<int32_t>(1, state_allocs_, total_vram_bytes_, stream_);
    HIP_CHECK(hipMemsetAsync(d_vdedup_rows_, 0, sizeof(int32_t), stream_));
    buf_moe_slot_     = alloc_gpu<float>((size_t)MAX_VERIFY_TOKENS * TOP_K * N_EMBD,
                                         state_allocs_, total_vram_bytes_, stream_);
    buf_verify_act_   = alloc_gpu<float>((size_t)MAX_VERIFY_TOKENS * TOP_K * N_FF_EXP,
                                         state_allocs_, total_vram_bytes_, stream_);
    buf_verify_mixed_ = alloc_gpu<float>((size_t)MAX_VERIFY_TOKENS * 3 * N_EMBD,
                                         state_allocs_, total_vram_bytes_, stream_);
    buf_verify_msg_   = alloc_gpu<float>((size_t)MAX_VERIFY_TOKENS * 4 * N_EMBD,
                                         state_allocs_, total_vram_bytes_, stream_);
    buf_verify_gate_  = alloc_gpu<float>((size_t)MAX_VERIFY_TOKENS * 3 * LOOP_GATE_RANK,
                                         state_allocs_, total_vram_bytes_, stream_);
    HIP_CHECK(hipHostMalloc((void **)&h_target_pinned_, MAX_VERIFY_TOKENS * sizeof(int32_t)));
    HIP_CHECK(hipHostMalloc((void **)&h_verify_meta_,   MAX_VERIFY_TOKENS * sizeof(StepMeta)));
    std::memset(h_target_pinned_, 0, MAX_VERIFY_TOKENS * sizeof(int32_t));
    std::memset(h_verify_meta_,   0, MAX_VERIFY_TOKENS * sizeof(StepMeta));
    batch_scratch_ready_ = true;
}

KVCacheSlot InklingEngine::slot_kv_view(int slot_id, int layer_slot) const {
    if (slot_id <= 0 || slot_id >= cfg_.n_slots) {
        return kv_slots_[layer_slot];
    }
    if (is_swa_slot(layer_slot)) {
        return slot_swa_kv_[slot_id][layer_slot];
    }
    KVCacheSlot v = kv_slots_[layer_slot];
    const size_t base = (size_t)slot_id * (size_t)slot_ctx_;
    const size_t qs_bytes_per_head = (cfg_.kv_type == KV_Q8_0) ? (size_t)HEAD_DIM : (size_t)(HEAD_DIM / 2);
    const size_t d_halves_per_head = (cfg_.kv_type == KV_Q4_1) ? (size_t)(HEAD_DIM / 16) : (size_t)(HEAD_DIM / 32);
    v.k_qs  += base * qs_bytes_per_head;
    v.k_d   += base * d_halves_per_head;
    v.v_qs  += base * qs_bytes_per_head;
    v.v_d   += base * d_halves_per_head;
    v.k_pos += base;
    return v;
}

SparseGlobalPageMeta InklingEngine::slot_sparse_meta_view(int slot_id, int layer_slot) const {
    SparseGlobalPageMeta m = sparse_meta_[layer_slot];
    if (slot_id <= 0 || slot_id >= cfg_.n_slots || m.max_pages <= 0) {
        return m;
    }
    const size_t base_page = ((size_t)slot_id * (size_t)slot_ctx_) / SPARSE_PAGE_SIZE;
    if (m.k_min_q) m.k_min_q += base_page * HEAD_DIM;
    if (m.k_max_q) m.k_max_q += base_page * HEAD_DIM;
    if (m.k_qmm)   m.k_qmm   += base_page * HEAD_DIM;
    if (m.k_mm_d)  m.k_mm_d  += base_page;
    return m;
}

float * InklingEngine::slot_sconv_hist(int slot_id, int layer_slot) const {
    if (slot_id <= 0 || slot_id >= cfg_.n_slots) {
        return sconv_slots_[layer_slot].hist;
    }
    return slot_sconv_[slot_id][layer_slot].hist;
}

void InklingEngine::reset_state() {
    cur_pos_ = 0;
    for (int c = 0; c < MAX_CONCURRENT_SLOTS; ++c) {
        slot_pos_[c] = 0;
        slot_span_[c] = 1;
    }
    for (int s = 0; s < N_LAYER_SLOTS; ++s) {
        HIP_CHECK(hipMemsetAsync(kv_slots_[s].k_pos, 0xFF, (size_t)kv_slots_[s].cap * sizeof(int32_t), stream_));
        HIP_CHECK(hipMemsetAsync(sconv_slots_[s].hist, 0, (size_t)N_SCONV_CHANNELS * N_CONV_HIST * sizeof(float), stream_));
    }
    for (int c = 1; c < cfg_.n_slots; ++c) {
        for (int s = 0; s < N_LAYER_SLOTS; ++s) {
            if (is_swa_slot(s)) {
                HIP_CHECK(hipMemsetAsync(slot_swa_kv_[c][s].k_pos, 0xFF, (size_t)cfg_.swa_cap * sizeof(int32_t), stream_));
            }
            HIP_CHECK(hipMemsetAsync(slot_sconv_[c][s].hist, 0, (size_t)N_SCONV_CHANNELS * N_CONV_HIST * sizeof(float), stream_));
        }
    }
    // One self-resetting barrier sector per verify row (Step 8C runs A/B/C with grid.y = row).
    HIP_CHECK(hipMemsetAsync(buf_router_scratch_, 0,
                             (size_t)MAX_VERIFY_TOKENS * 512 * sizeof(float), stream_));
    HIP_CHECK(hipMemsetAsync(buf_mix_scratch_, 0, 16384 * sizeof(float), stream_));
    HIP_CHECK(hipMemsetAsync(buf_fa_done_, 0, 128 * sizeof(int32_t), stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));
}

int32_t InklingEngine::slot_ctx_limit(int slot, int span) const {
    if (slot < 0 || slot >= cfg_.n_slots || span < 1) return 0;
    if (cfg_.n_slots == 1) return cfg_.max_ctx;
    const int max_span = cfg_.n_slots - slot;
    if (span > max_span) span = max_span;
    if (slot == 0 && span == cfg_.n_slots) return cfg_.max_ctx;
    return span * slot_ctx_;
}

void InklingEngine::reset_slot(int slot, int span) {
    if (slot < 0 || slot >= cfg_.n_slots) return;
    if (cfg_.n_slots == 1 && slot == 0) {
        reset_state();
        return;
    }
    const int max_span = cfg_.n_slots - slot;
    if (span < 1) span = 1;
    if (span > max_span) span = max_span;
    slot_span_[slot] = span;
    slot_pos_[slot] = 0;
    if (slot == 0) cur_pos_ = 0;
    const size_t base = (size_t)slot * (size_t)slot_ctx_;
    const int32_t clear_global = slot_ctx_limit(slot, span);
    for (int s = 0; s < N_LAYER_SLOTS; ++s) {
        if (is_swa_slot(s)) {
            KVCacheSlot kv = slot_kv_view(slot, s);
            HIP_CHECK(hipMemsetAsync(kv.k_pos, 0xFF, (size_t)kv.cap * sizeof(int32_t), stream_));
        } else {
            HIP_CHECK(hipMemsetAsync(kv_slots_[s].k_pos + base, 0xFF,
                                     (size_t)clear_global * sizeof(int32_t), stream_));
        }
        HIP_CHECK(hipMemsetAsync(slot_sconv_hist(slot, s), 0,
                                 (size_t)N_SCONV_CHANNELS * N_CONV_HIST * sizeof(float), stream_));
    }
    HIP_CHECK(hipStreamSynchronize(stream_));
}

bool InklingEngine::expand_slot_span(int slot, int new_span) {
    if (slot < 0 || slot >= cfg_.n_slots) return false;
    if (cfg_.n_slots == 1) return (new_span == 1);
    const int max_span = cfg_.n_slots - slot;
    if (new_span <= slot_span_[slot] || new_span > max_span) return false;
    const int32_t old_limit = slot_ctx_limit(slot, slot_span_[slot]);
    const int32_t new_limit = slot_ctx_limit(slot, new_span);
    const size_t base = (size_t)slot * (size_t)slot_ctx_;
    const int32_t clear_n = new_limit - old_limit;
    if (clear_n > 0) {
        for (int s = 0; s < N_LAYER_SLOTS; ++s) {
            if (!is_swa_slot(s)) {
                HIP_CHECK(hipMemsetAsync(kv_slots_[s].k_pos + base + (size_t)old_limit, 0xFF,
                                         (size_t)clear_n * sizeof(int32_t), stream_));
            }
        }
        HIP_CHECK(hipStreamSynchronize(stream_));
    }
    slot_span_[slot] = new_span;
    return true;
}

bool InklingEngine::shrink_slot_span(int slot, int new_span) {
    if (slot < 0 || slot >= cfg_.n_slots) return false;
    if (cfg_.n_slots == 1) return (new_span == 1);
    if (new_span < 1 || new_span > cfg_.n_slots - slot) return false;
    if (slot_pos_[slot] > slot_ctx_limit(slot, new_span)) return false;
    slot_span_[slot] = new_span;
    return true;
}

void InklingEngine::rewind_pos_for_bench(int32_t target_pos) {
    if (target_pos <= 0) {
        reset_state();
        return;
    }
    if (target_pos >= cur_pos_) return;
    // Clear global k_pos entries [target_pos .. cur_pos_-1] back to -1 so FA ignores overwritten benchmark tokens
    const int32_t clear_n = cur_pos_ - target_pos;
    for (int s = 0; s < N_LAYER_SLOTS; ++s) {
        if (!kv_slots_[s].is_swa) {
            HIP_CHECK(hipMemsetAsync(
                kv_slots_[s].k_pos + target_pos, 0xFF,
                (size_t)clear_n * sizeof(int32_t), stream_));
        }
    }
    cur_pos_ = target_pos;
    slot_pos_[0] = target_pos;
    HIP_CHECK(hipStreamSynchronize(stream_));
}

// ---- slot-0 prompt-end checkpoint (host RAM) ----
// SWA K/V rows are head-major [N_HEAD_KV][swa_cap][row] with ring index = pos % swa_cap. Only the last
// SWA_WINDOW positions can still be attended to, so by default (NIB_CKPT_WINDOW=1) a checkpoint keeps just
// those rows (+64 margin) per head, plus the whole k_pos[] ring.
// OPT-IN ONLY (NIB_CKPT_WINDOW=1), NOT EXACT: measured 2026-11-30, greedy output after restoring a checkpoint
// whose live-window rows were overwritten (reply > ~1984 tokens) diverges ~1300 tokens later vs the whole-ring
// restore. Some kernel lets ring rows 2048..3024 positions back influence results despite k_pos masking
// (margin 1024 still differs, 2000 matches; not the SWA gap skip, not MTP; prefill FA masking looks clean).
// Gain is only ~6 ms per save + ~7 ms per restore. Default = whole ring (the original layout, byte for byte).
namespace {
struct SwaCkptLayout {
    size_t  qs_rb = 0, d_rb = 0;           // bytes per (head, row)
    int32_t cap = 0, rows = 0, r0 = 0, seg1 = 0, seg2 = 0;
    size_t  per_swa = 0;                   // blob bytes per SWA slot
};
bool ckpt_window_on() {
    static const bool v = [] { const char * e = std::getenv("NIB_CKPT_WINDOW"); return e && e[0] && e[0] != '0'; }();
    return v;
}
SwaCkptLayout swa_ckpt_layout(KVType kv_type, int32_t cap, int32_t pos, int32_t win_rows) {
    SwaCkptLayout L;
    L.qs_rb = (kv_type == KV_Q8_0) ? (size_t)HEAD_DIM : (size_t)(HEAD_DIM / 2);
    L.d_rb  = ((kv_type == KV_Q4_1) ? (size_t)(HEAD_DIM / 16) : (size_t)(HEAD_DIM / 32)) * sizeof(__half);
    L.cap = cap;
    if (win_rows >= cap || win_rows <= 0) {
        L.rows = cap; L.r0 = 0; L.seg1 = cap; L.seg2 = 0;
    } else {
        L.rows = win_rows;
        L.r0 = (pos - win_rows) % cap;
        L.seg1 = std::min(win_rows, cap - L.r0);
        L.seg2 = win_rows - L.seg1;
    }
    L.per_swa = (size_t)N_HEAD_KV * L.rows * (2 * L.qs_rb + 2 * L.d_rb) + (size_t)cap * sizeof(int32_t);
    return L;
}
// Copy the layout's rows of one head-major array between device (ring) and host (packed [head][rows][rb]).
void ckpt_copy_rows(const SwaCkptLayout & L, uint8_t * host, uint8_t * dev, size_t rb, bool to_host,
                    hipStream_t stream) {
    if (L.rows == L.cap) {   // whole ring: contiguous, same as the original layout
        const size_t n = (size_t)N_HEAD_KV * L.cap * rb;
        HIP_CHECK(to_host ? hipMemcpyAsync(host, dev, n, hipMemcpyDeviceToHost, stream)
                          : hipMemcpyAsync(dev, host, n, hipMemcpyHostToDevice, stream));
        return;
    }
    const size_t hpitch = (size_t)L.rows * rb, dpitch = (size_t)L.cap * rb;
    const int32_t starts[2] = {L.r0, 0};
    const int32_t lens[2]   = {L.seg1, L.seg2};
    size_t hoff = 0;
    for (int k = 0; k < 2; ++k) {
        if (lens[k] <= 0) continue;
        uint8_t * d = dev + (size_t)starts[k] * rb;
        uint8_t * h = host + hoff;
        const size_t w = (size_t)lens[k] * rb;
        HIP_CHECK(to_host ? hipMemcpy2DAsync(h, hpitch, d, dpitch, w, N_HEAD_KV, hipMemcpyDeviceToHost, stream)
                          : hipMemcpy2DAsync(d, dpitch, h, hpitch, w, N_HEAD_KV, hipMemcpyHostToDevice, stream));
        hoff += w;
    }
}
} // namespace

bool InklingEngine::save_slot0_checkpoint(Slot0Checkpoint & out) const {
    const int32_t pos = slot_pos_[0];
    if (pos <= 0 || cur_pos_ != pos) return false;

    const int32_t cap = cfg_.swa_cap;
    static const int32_t win_margin = [] { const char * e = std::getenv("NIB_CKPT_WIN_MARGIN"); return (e && e[0]) ? std::atoi(e) : 64; }();
    const int32_t win = ckpt_window_on() ? std::min<int32_t>(pos, SWA_WINDOW + win_margin) : cap;
    const SwaCkptLayout L = swa_ckpt_layout(cfg_.kv_type, cap, pos, win);
    const size_t sconv_elems = (size_t)N_SCONV_CHANNELS * N_CONV_HIST;

    size_t n_swa = 0;
    for (int s = 0; s < N_LAYER_SLOTS; ++s) {
        if (is_swa_slot(s)) ++n_swa;
    }
    out.swa_blob.resize(n_swa * L.per_swa);
    out.sconv_blob.resize((size_t)N_LAYER_SLOTS * sconv_elems);

    size_t swa_off = 0;
    for (int s = 0; s < N_LAYER_SLOTS; ++s) {
        if (is_swa_slot(s)) {
            const KVCacheSlot & kv = kv_slots_[s];
            uint8_t * dst = out.swa_blob.data() + swa_off;
            const size_t qs_n = (size_t)N_HEAD_KV * L.rows * L.qs_rb, d_n = (size_t)N_HEAD_KV * L.rows * L.d_rb;
            ckpt_copy_rows(L, dst, (uint8_t *)kv.k_qs, L.qs_rb, true, stream_); dst += qs_n;
            ckpt_copy_rows(L, dst, (uint8_t *)kv.k_d,  L.d_rb,  true, stream_); dst += d_n;
            ckpt_copy_rows(L, dst, (uint8_t *)kv.v_qs, L.qs_rb, true, stream_); dst += qs_n;
            ckpt_copy_rows(L, dst, (uint8_t *)kv.v_d,  L.d_rb,  true, stream_); dst += d_n;
            HIP_CHECK(hipMemcpyAsync(dst, kv.k_pos, (size_t)cap * sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
            swa_off += L.per_swa;
        }
        HIP_CHECK(hipMemcpyAsync(out.sconv_blob.data() + (size_t)s * sconv_elems,
                                 sconv_slots_[s].hist,
                                 sconv_elems * sizeof(float),
                                 hipMemcpyDeviceToHost, stream_));
    }
    HIP_CHECK(hipStreamSynchronize(stream_));
    out.pos      = pos;
    out.swa_cap  = cap;
    out.kv_type  = cfg_.kv_type;
    out.win_rows = L.rows;
    return true;
}

bool InklingEngine::restore_slot0_checkpoint(const Slot0Checkpoint & ckpt) {
    if (ckpt.pos <= 0 || ckpt.swa_cap != cfg_.swa_cap || ckpt.kv_type != cfg_.kv_type) {
        return false;
    }
    const int32_t old_pos = slot_pos_[0];
    if (old_pos < ckpt.pos || cur_pos_ != old_pos) {
        return false;
    }

    const int32_t cap = cfg_.swa_cap;
    const SwaCkptLayout L = swa_ckpt_layout(cfg_.kv_type, cap, ckpt.pos, ckpt.win_rows);
    const size_t sconv_elems = (size_t)N_SCONV_CHANNELS * N_CONV_HIST;

    size_t n_swa = 0;
    for (int s = 0; s < N_LAYER_SLOTS; ++s) {
        if (is_swa_slot(s)) ++n_swa;
    }
    if (ckpt.swa_blob.size() != n_swa * L.per_swa ||
        ckpt.sconv_blob.size() != (size_t)N_LAYER_SLOTS * sconv_elems) {
        return false;
    }

    const int32_t clear_n = old_pos - ckpt.pos;
    const bool fix_boundary_page = (cfg_.sparse_pages > 0 && clear_n > 0 && (ckpt.pos % SPARSE_PAGE_SIZE) != 0);
    const int boundary_page_start = (ckpt.pos / SPARSE_PAGE_SIZE) * SPARSE_PAGE_SIZE;
    const int boundary_page_len   = ckpt.pos - boundary_page_start;

    size_t swa_off = 0;
    for (int s = 0; s < N_LAYER_SLOTS; ++s) {
        if (is_swa_slot(s)) {
            const KVCacheSlot & kv = kv_slots_[s];
            uint8_t * src = const_cast<uint8_t *>(ckpt.swa_blob.data()) + swa_off;
            const size_t qs_n = (size_t)N_HEAD_KV * L.rows * L.qs_rb, d_n = (size_t)N_HEAD_KV * L.rows * L.d_rb;
            ckpt_copy_rows(L, src, (uint8_t *)kv.k_qs, L.qs_rb, false, stream_); src += qs_n;
            ckpt_copy_rows(L, src, (uint8_t *)kv.k_d,  L.d_rb,  false, stream_); src += d_n;
            ckpt_copy_rows(L, src, (uint8_t *)kv.v_qs, L.qs_rb, false, stream_); src += qs_n;
            ckpt_copy_rows(L, src, (uint8_t *)kv.v_d,  L.d_rb,  false, stream_); src += d_n;
            HIP_CHECK(hipMemcpyAsync(kv.k_pos, src, (size_t)cap * sizeof(int32_t), hipMemcpyHostToDevice, stream_));
            swa_off += L.per_swa;
        } else {
            if (clear_n > 0) {
                HIP_CHECK(hipMemsetAsync(kv_slots_[s].k_pos + ckpt.pos, 0xFF,
                                         (size_t)clear_n * sizeof(int32_t), stream_));
            }
            if (fix_boundary_page) {
                launch_kv_update_page_minmax_prefill(
                    kv_slots_[s], sparse_meta_[s],
                    boundary_page_start, boundary_page_len, stream_);
            }
        }
        HIP_CHECK(hipMemcpyAsync(sconv_slots_[s].hist,
                                 ckpt.sconv_blob.data() + (size_t)s * sconv_elems,
                                 sconv_elems * sizeof(float),
                                 hipMemcpyHostToDevice, stream_));
    }
    HIP_CHECK(hipStreamSynchronize(stream_));
    cur_pos_ = ckpt.pos;
    slot_pos_[0] = ckpt.pos;
    return true;
}

// ---- NIB_PHASE_PROF=1 phase timing ----
extern void (*g_moe_hash_hook)(const void * p, size_t n_words, int tag);
static InklingEngine * g_lh_engine = nullptr;
static void lh_moe_hook(const void * p, size_t n, int tag) { if (g_lh_engine) g_lh_engine->layer_hash_extra(p, n, 10 + tag); }
void InklingEngine::layer_hash_extra(const void * p, size_t n_words, int phase) {
    if (graph_capturing_ || lh_n_ <= 0 || verify_m_ > 0 || d_lh_ == nullptr || lh_k_ >= 4096) return;
    launch_hash_accum(p, n_words, d_lh_ + lh_k_, stream_);
    lh_.push_back({ (uint64_t)prof_cur_slot_, (uint64_t)phase, 0ull });
    ++lh_k_;
}
void InklingEngine::layer_hash_reset() {
    lh_.clear(); lh_n_ = 0; lh_k_ = 0;
    static const int mode = [] { const char * e = std::getenv("NIB_LAYER_HASH"); return (e && e[0]) ? std::atoi(e) : 0; }();
    if (mode == 2) {
        g_lh_engine = this; g_moe_hash_hook = lh_moe_hook;
        if (d_lh_ == nullptr) HIP_CHECK(hipMalloc(&d_lh_, 4096 * sizeof(unsigned long long)));
        HIP_CHECK(hipMemsetAsync(d_lh_, 0, 4096 * sizeof(unsigned long long), stream_));
    }
}
void InklingEngine::layer_hash_fetch() {
    if (d_lh_ == nullptr || lh_k_ == 0) return;
    std::vector<unsigned long long> v(lh_k_);
    HIP_CHECK(hipMemcpyAsync(v.data(), d_lh_, lh_k_ * sizeof(unsigned long long), hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));
    for (int i = 0; i < lh_k_ && i < (int)lh_.size(); ++i) lh_[i][2] = v[i];
}
void InklingEngine::layer_hash_mark(int phase) {
    static const int mode = [] { const char * e = std::getenv("NIB_LAYER_HASH"); return (e && e[0]) ? std::atoi(e) : 0; }();
    if (!mode || graph_capturing_ || lh_n_ <= 0 || verify_m_ > 0) return;
    if (mode == 2) {
        const float * src2 = nullptr; size_t n2 = 0;
        switch (phase) {
            case 0: src2 = lh_in_;       n2 = (size_t)lh_n_ * N_EMBD; break;
            case 1: src2 = buf_norm_[0]; n2 = (size_t)lh_n_ * N_EMBD; break;
            case 3: case 7: src2 = buf_q_prep_; n2 = (size_t)lh_n_ * N_Q; break;
            case 4: src2 = buf_fa_out_;  n2 = (size_t)lh_n_ * N_Q; break;
            case 5: src2 = buf_ffn_inp_; n2 = (size_t)lh_n_ * N_EMBD; break;
            case 6: src2 = lh_out_;      n2 = (size_t)lh_n_ * N_EMBD; break;
            default: return;
        }
        if (src2 == nullptr || d_lh_ == nullptr || lh_k_ >= 4096) return;
        launch_hash_accum(src2, n2, d_lh_ + lh_k_, stream_);
        lh_.push_back({ (uint64_t)prof_cur_slot_, (uint64_t)phase, 0ull });
        ++lh_k_;
        return;
    }
    const float * src = nullptr; size_t n = 0;
    switch (phase) {
        case 0: src = lh_in_;          n = (size_t)lh_n_ * N_EMBD; break;
        case 1: src = buf_norm_[0];    n = (size_t)lh_n_ * N_EMBD; break;
        case 3: case 7: src = buf_q_prep_; n = (size_t)lh_n_ * N_Q; break;
        case 4: src = buf_fa_out_;     n = (size_t)lh_n_ * N_Q; break;
        case 5: src = buf_ffn_inp_;    n = (size_t)lh_n_ * N_EMBD; break;
        case 6: src = lh_out_;         n = (size_t)lh_n_ * N_EMBD; break;
        default: return;
    }
    if (src == nullptr) return;
    std::vector<uint32_t> h(n);
    HIP_CHECK(hipMemcpyAsync(h.data(), src, n * 4, hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));
    uint64_t x = 1469598103934665603ull;
    for (uint32_t u : h) x = (x ^ u) * 1099511628211ull;
    lh_.push_back({ (uint64_t)prof_cur_slot_, (uint64_t)phase, x });
}

void InklingEngine::prof_mark(int phase) {
    layer_hash_mark(phase);
    {   // EXPERIMENT (B0): NIB_SYNC_PHASES=<mask> -> hipStreamSynchronize at these phase marks (eager prefill only)
        static const int smask = [] { const char * e = std::getenv("NIB_SYNC_PHASES"); return (e && e[0]) ? (int)std::strtol(e, nullptr, 0) : 0; }();
        if (smask && !graph_capturing_ && verify_m_ == 0 && ((smask >> phase) & 1)) HIP_CHECK(hipStreamSynchronize(stream_));
    }
    static const int skip_mask = [] { const char * e = std::getenv("NIB_EXP_SKIP"); return (e && e[0]) ? (int)std::strtol(e, nullptr, 0) : 0; }();
    if (skip_mask != 0 && graph_capturing_ && decode_capture_) {
        if (skip_active_) { stream_ = skip_saved_stream_; skip_active_ = false; }
        if ((skip_mask >> phase) & 1) {
            if (skip_side_stream_ == nullptr) HIP_CHECK(hipStreamCreateWithFlags(&skip_side_stream_, hipStreamNonBlocking));
            skip_saved_stream_ = stream_; stream_ = skip_side_stream_; skip_active_ = true;
        }
    }
    if (prof_on_ < 0) prof_on_ = (std::getenv("NIB_PHASE_PROF") != nullptr) ? 1 : 0;
    if (prof_on_ == 0) return;
    if (graph_capturing_) {
        if (!prof_capture_) return;
        const size_t k = prof_gphase_.size();
        if (k >= 1024 || d_prof_ts_ == nullptr) return;
        launch_prof_stamp(d_prof_ts_, (int)k, stream_);   // captured as a kernel node
        prof_gphase_.push_back(phase);
        prof_gslot_.push_back(prof_cur_slot_);
        return;
    }
    const size_t k = prof_phase_.size();
    if (k >= prof_pool_.size()) { hipEvent_t ev; HIP_CHECK(hipEventCreate(&ev)); prof_pool_.push_back(ev); }
    HIP_CHECK(hipEventRecord(prof_pool_[k], stream_));
    prof_phase_.push_back(phase);
}
void InklingEngine::prof_flush() {
    if (prof_on_ != 1 || graph_capturing_ || prof_phase_.empty()) { prof_phase_.clear(); return; }
    prof_mark(6);
    HIP_CHECK(hipEventSynchronize(prof_pool_[prof_phase_.size() - 1]));
    for (size_t k = 0; k + 1 < prof_phase_.size(); ++k) {
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, prof_pool_[k], prof_pool_[k + 1]));
        prof_ms_[prof_phase_[k]] += ms;
    }
    prof_phase_.clear();
}
void InklingEngine::prof_graph_accumulate() {
    if (prof_on_ != 1 || prof_gphase_.size() < 2 || d_prof_ts_ == nullptr) return;
    const size_t n = prof_gphase_.size();
    h_prof_ts_.resize(n);
    HIP_CHECK(hipMemcpyAsync(h_prof_ts_.data(), d_prof_ts_, n * sizeof(unsigned long long), hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));
    if (prof_seg_ms_.size() != n) prof_seg_ms_.assign(n, 0.0);
    for (size_t k = 0; k + 1 < n; ++k) {
        const double ms = (double)(h_prof_ts_[k + 1] - h_prof_ts_[k]) / prof_clk_khz_;
        prof_ms_[prof_gphase_[k]] += ms;
        prof_seg_ms_[k] += ms;
    }
}
void InklingEngine::vuniq_reset(int m) {
    if (!d_vuniq_) return;
    HIP_CHECK(hipStreamSynchronize(stream_));
    HIP_CHECK(hipMemsetAsync(d_vuniq_ + (size_t)(m - 1) * N_LAYER_SLOTS, 0, N_LAYER_SLOTS * sizeof(unsigned), stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));
}
void InklingEngine::vuniq_report(int m, int n_steps) {
    if (!d_vuniq_) return;
    std::vector<unsigned> v(N_LAYER_SLOTS);
    HIP_CHECK(hipStreamSynchronize(stream_));
    HIP_CHECK(hipMemcpyAsync(v.data(), d_vuniq_ + (size_t)(m - 1) * N_LAYER_SLOTS, v.size() * sizeof(unsigned), hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));
    double tot = 0.0; int n = 0;
    for (unsigned x : v) if (x) { tot += x; ++n; }
    std::printf("[vuniq] m=%d visits=%d mean unique experts/visit %.2f (new per extra row %.2f) |", m, n,
                n ? tot / n / n_steps : 0.0, (n && m > 1) ? (tot / n / n_steps - 8.0) / (m - 1) : 0.0);
    for (int i = 0; i < N_LAYER_SLOTS; i += 6) std::printf(" %.1f", v[i] / (double)n_steps);
    std::printf("\n");
}
void InklingEngine::vprof_reset(int m) { for (double & v : vprof_ms_[m - 1]) v = 0.0; }
void InklingEngine::vprof_accumulate(int m) {
    const int idx = m - 1;
    const std::vector<int> & ph = vprof_gphase_[idx];
    if (ph.size() < 2 || d_vprof_ts_[idx] == nullptr) return;
    std::vector<unsigned long long> ts(ph.size());
    HIP_CHECK(hipMemcpyAsync(ts.data(), d_vprof_ts_[idx], ts.size() * sizeof(unsigned long long), hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));
    for (size_t k = 0; k + 1 < ph.size(); ++k) vprof_ms_[idx][ph[k]] += (double)(ts[k + 1] - ts[k]) / prof_clk_khz_;
}
void InklingEngine::vprof_report(int m, int n_steps) const {
    static const char * names[PROF_PHASES] = {"mix+norm", "qkv_proj", "prep+kv", "attn_glob", "wo_proj", "moe", "other", "attn_swa", "sparse_sel", "x_router", "x_gu", "x_dn"};
    const int idx = m - 1;
    double tot = 0.0; for (double v : vprof_ms_[idx]) tot += v;
    std::printf("[vprof] m=%d stamps=%zu total %.3f ms/step |", m, vprof_gphase_[idx].size(), tot / n_steps);
    for (int p = 0; p < PROF_PHASES; ++p) std::printf(" %s %.3f", names[p], vprof_ms_[idx][p] / n_steps);
    std::printf("\n");
}
void InklingEngine::prof_reset() { for (double & v : prof_ms_) v = 0.0; prof_phase_.clear(); }
void InklingEngine::prof_report(const char * tag, int n_tokens) const {
    if (prof_on_ != 1) return;
    static const char * names[PROF_PHASES] = {"mix+norm", "qkv_proj", "prep+kv", "attn_glob", "wo_proj", "moe", "other", "attn_swa", "sparse_sel", "x_router", "x_gu", "x_dn"};
    double tot = 0.0; for (double v : prof_ms_) tot += v;
    std::printf("[prof] %s: %.1f ms GPU over %d tokens (%.4f ms/token)\n", tag, tot, n_tokens, n_tokens > 0 ? tot / n_tokens : 0.0);
    for (int p = 0; p < PROF_PHASES; ++p)
        std::printf("[prof]   %-10s %10.1f ms  %5.1f%%  %.4f ms/token\n", names[p], prof_ms_[p],
                    tot > 0 ? 100.0 * prof_ms_[p] / tot : 0.0, n_tokens > 0 ? prof_ms_[p] / n_tokens : 0.0);
    std::fflush(stdout);
}

void launch_moe_nvfp4_ship_fused192_ts(
    const SoaNVFP4Experts & gate_up, const SoaNVFP4Experts & down,
    const float * x_norm, const int32_t * topk_ids, const float * topk_w,
    float * tmp_act, float * out, hipStream_t stream,
    const float * post_conv_w, float * post_sconv_h, const float * post_res_add,
    float * scratch, unsigned long long * ts);
void dump_qkv_ts(int grid);   // kernels_decode_fused.hip (EXPERIMENT build -DNIB_QKV_TS=1 only)
static int exp_moe_mode() {   // EXPERIMENT: NIB_EXP_MOE (timing only)
    static const int v = [] { const char * e = std::getenv("NIB_EXP_MOE"); return (e && e[0]) ? std::atoi(e) : 0; }();
    return v;
}

void InklingEngine::record_layer(
        int slot, int ip,
        const float * cur_in, float * cur_out,
        std::vector<const float *> & blocks,
        const float * messages,
        const LoopLayerWeights * loop,
        int n_tokens, int pos_start, const StepMeta * d_meta,
        bool attn_already_mixed,
        const float * const * mix_states0, int n_mix_states0,
        const float * const * mix_states1, int n_mix_states1,
        int row_slot) {
    prof_cur_slot_ = slot;
    lh_n_ = n_tokens; lh_in_ = cur_in; lh_out_ = cur_out;   // EXPERIMENT NIB_LAYER_HASH
    const int phys = slot_to_phys(slot);
    const auto & L = weights_.layers[phys];
    const bool is_swa = L.is_swa;
    const size_t tok_embd_stride = (size_t)n_tokens * N_EMBD;

    // Step 8A: row offsets of the [MAX_UBATCH, ...] activation buffers for the
    // speculative verify path (row_slot == 0 gives 0 for every one of them).
    const size_t o_embd = (size_t)row_slot * N_EMBD;
    const size_t o_mix  = (size_t)row_slot * 4 * N_EMBD;
    const size_t o_gate = (size_t)row_slot * 3 * LOOP_GATE_RANK;
    const size_t o_qkv  = (size_t)row_slot * 8600;
    const size_t o_kv   = (size_t)row_slot * 1056;
    const size_t o_q    = (size_t)row_slot * N_Q;
    const size_t o_rel  = (size_t)row_slot * N_HEAD * N_REL_EXTENT;
    const size_t o_topk = (size_t)row_slot * TOP_K;

    float       * const norm_[3]     = { buf_norm_[0] + o_embd, buf_norm_[1] + o_embd, buf_norm_[2] + o_embd };
    float       * const mixed_       = buf_mixed_ + o_mix;
    float       * const ctrl_gate_   = buf_ctrl_gate_ + o_gate;
    float       * const proj_qkv_    = buf_proj_qkv_ + o_qkv;
    float       * const proj_k_      = buf_proj_k_ + o_kv;
    float       * const proj_v_      = buf_proj_v_ + o_kv;
    float       * const q_prep_      = buf_q_prep_ + o_q;
    float       * const rel_table_   = buf_rel_table_ + o_rel;
    float       * const fa_out_      = buf_fa_out_ + o_q;
    float       * const wo_out_      = buf_wo_out_ + o_embd;
    float       * const x_norm_      = buf_x_norm_ + o_embd;
    int32_t     * const topk_ids_    = buf_topk_ids_ + o_topk;
    float       * const topk_w_      = buf_topk_w_ + o_topk;

    // Step 8A: the DSpark taps are the hidden entering visits 5, 23, 41 (in this
    // engine: prelude layer 5, pass 1 ip 11 => slot 29, pass 2 ip 17 => slot 47);
    // the reference writes them as bf16(hid) inside the visit's mix launch.
    if (d_taps_ != nullptr && mtp_io_ && !batch_slots_active_ && active_slot_ == 0) {
        const int tap = (slot == 5) ? 0 : (slot == 29) ? 1 : (slot == 47) ? 2 : -1;
        if (tap >= 0) {
            launch_mtp_capture_tap(cur_in, d_taps_ + o_mix, n_tokens, tap, stream_);
        }
    }

    const float * inpSA = cur_in;

    prof_mark(0);
    // 1 + 2 + 3. Depth attention mix -> optional cross-pass loop controller -> Attention input RMSNorm
    const bool shared_swa_inp = (is_swa && messages == nullptr);
    const float * inputs[3] = { cur_in, cur_in, cur_in };

    // ---- Step 7I-1: capture the input-norm / A arguments for the fused
    //      launches (Pass-0 norm+QKV, Pass-1/2 A+QKV) and skip the split
    //      kernels when the winning fused launch takes over. --------------
    const bool s7i_decode   = (n_tokens == 1 && d_meta != nullptr);
    const bool s7i_mixqkv   = s7i_decode && messages == nullptr && !attn_already_mixed &&
                              cfg_.fuse_mix_qkv != 0 &&
                              (std::getenv("INKLING_MQKV_SWA_ONLY") == nullptr || is_swa) &&
                              (std::getenv("INKLING_MQKV_GLOBAL_ONLY") == nullptr || !is_swa);
    const bool s7i_aqkv2    = s7i_decode && messages != nullptr && FUSE_A &&
                              cfg_.fuse_a_qkv >= 2 && !attn_already_mixed &&
                              mix_states0 != nullptr && mix_states1 != nullptr;
    const bool s7i_a_v3     = s7i_decode && messages != nullptr && FUSE_A &&
                              cfg_.fuse_a_qkv == 1 && !attn_already_mixed &&
                              mix_states0 != nullptr && mix_states1 != nullptr;

    const float * s7i_query  = nullptr;
    int           s7i_nq     = 0;
    const float * s7i_states[MAX_RES_BLOCKS] = { nullptr };
    int           s7i_nstate = 0;
    const float * s7i_wn[3]  = { nullptr, nullptr, nullptr };
    float *       s7i_out    = nullptr;

    const size_t q_stride_rows = (size_t)N_EMBD;

    const float * a_q0 = nullptr, * a_q1 = nullptr;
    float * a_o0 = nullptr, * a_o1 = nullptr;
    int a_nq0 = 0, a_nq1 = 0, a_ns0 = 0, a_ns1 = 0;
    const float * a_s0[MAX_RES_BLOCKS] = { nullptr };
    const float * a_s1[MAX_RES_BLOCKS] = { nullptr };
    const __half * a_wd[3] = { nullptr, nullptr, nullptr };
    const __half * a_wg[3] = { nullptr, nullptr, nullptr };
    const __half * a_wf[3] = { nullptr, nullptr, nullptr };
    const float *  a_wn3[3] = { nullptr, nullptr, nullptr };
    float *        a_on[3]  = { nullptr, nullptr, nullptr };

    if (messages == nullptr) {
        if (L.attn_res_query != nullptr) {
            const int n_states = (int)blocks.size() + 1;
            const float * states[MAX_RES_BLOCKS];
            int idx = 0;
            for (int i = (int)blocks.size() - 1; i >= 0; --i) {
                states[idx++] = blocks[i];
            }
            states[idx++] = cur_in;
            if (s7i_mixqkv) {
                s7i_query = L.attn_res_query;
                s7i_nq    = is_swa ? 1 : 3;
                s7i_nstate = n_states;
                for (int i = 0; i < n_states; ++i) s7i_states[i] = states[i];
                if (is_swa) {
                    s7i_wn[0] = L.attn_norm;
                    s7i_out   = norm_[0];
                } else {
                    s7i_wn[0] = L.attn_q_inp_norm;
                    s7i_wn[1] = L.attn_k_inp_norm;
                    s7i_wn[2] = L.attn_v_inp_norm;
                    s7i_out   = mixed_;
                }
            }
            if (is_swa) {
                const float * w_norms[1] = { L.attn_norm };
                if (!s7i_mixqkv) {
                    if (cfg_.mix_fast > 0 && n_tokens == 1) {
                        launch_mix_rms_norm_2304_fast(L.attn_res_query, 1, states, n_states, w_norms,
                                                      norm_[0], RMS_EPS, stream_);
                    } else {
                        launch_inkling_mix_rms_norm(L.attn_res_query, 1, states, n_states, w_norms, norm_[0], n_tokens, RMS_EPS, stream_);
                    }
                }
                inputs[0] = inputs[1] = inputs[2] = norm_[0];
            } else {
                const float * w_norms[3] = { L.attn_q_inp_norm, L.attn_k_inp_norm, L.attn_v_inp_norm };
                if (!s7i_mixqkv) {
                    if (cfg_.mix_fast > 0 && n_tokens == 1) {
                        launch_mix_rms_norm_2304_fast(L.attn_res_query, 3, states, n_states, w_norms,
                                                      mixed_, RMS_EPS, stream_);
                    } else {
                        launch_inkling_mix_rms_norm(L.attn_res_query, 3, states, n_states, w_norms, mixed_, n_tokens, RMS_EPS, stream_);
                    }
                }
                inputs[0] = mixed_ + 0 * tok_embd_stride;
                inputs[1] = mixed_ + 1 * tok_embd_stride;
                inputs[2] = mixed_ + 2 * tok_embd_stride;
            }
        } else {
            // phys == 0 (always SWA, no attn_res_query)
            if (s7i_mixqkv) {
                s7i_query  = cur_in;
                s7i_nq     = 1;
                s7i_nstate = 0;
                s7i_wn[0]  = L.attn_norm;
                s7i_out    = norm_[0];
            } else {
                launch_rms_norm(cur_in, L.attn_norm, norm_[0], n_tokens, N_EMBD, RMS_EPS, stream_);
            }
            inputs[0] = inputs[1] = inputs[2] = norm_[0];
        }
    } else {
        // Looped Pass 1 & Pass 2 (layers 6..17): mix (possibly pre-fused with msg_mix!) -> fused 3-way (Q, K, V) ctrl + RMSNorm
        const __half * w_down[3]   = { loop->ctrl_down[LOOP_CTRL_Q],   loop->ctrl_down[LOOP_CTRL_K],   loop->ctrl_down[LOOP_CTRL_V] };
        const __half * w_gain[3]   = { loop->ctrl_gain[LOOP_CTRL_Q],   loop->ctrl_gain[LOOP_CTRL_K],   loop->ctrl_gain[LOOP_CTRL_V] };
        const __half * w_forget[3] = { loop->ctrl_forget[LOOP_CTRL_Q], loop->ctrl_forget[LOOP_CTRL_K], loop->ctrl_forget[LOOP_CTRL_V] };
        const float  * w_norm[3]   = {
            is_swa ? L.attn_norm : L.attn_q_inp_norm,
            is_swa ? L.attn_norm : L.attn_k_inp_norm,
            is_swa ? L.attn_norm : L.attn_v_inp_norm
        };
        float * out_norm[3] = { norm_[0], norm_[1], norm_[2] };

        bool fused_a = (verify_m_ > 0 && attn_already_mixed);
        if (L.attn_res_query != nullptr) {
            const int n_q = is_swa ? 1 : 3;
            if (!attn_already_mixed) {
                if (FUSE_A && n_tokens == 1 && d_meta != nullptr &&
                    mix_states0 != nullptr && mix_states1 != nullptr) {
                    if (s7i_aqkv2 || s7i_a_v3) {
                        a_q0 = loop->msg_query; a_nq0 = LOOP_CTRL_COUNT;
                        a_ns0 = n_mix_states0;
                        for (int i = 0; i < n_mix_states0; ++i) a_s0[i] = mix_states0[i];
                        a_o0 = const_cast<float *>(messages);
                        a_q1 = L.attn_res_query; a_nq1 = n_q;
                        a_ns1 = n_mix_states1;
                        for (int i = 0; i < n_mix_states1; ++i) a_s1[i] = mix_states1[i];
                        a_o1 = mixed_;
                        for (int i = 0; i < 3; ++i) {
                            a_wd[i] = w_down[i]; a_wg[i] = w_gain[i]; a_wf[i] = w_forget[i];
                            a_wn3[i] = w_norm[i]; a_on[i] = out_norm[i];
                        }
                    }
                    if (!s7i_aqkv2) {
                        if (s7i_a_v3) {
                            launch_a_v3_decode(
                                a_q0, a_nq0, a_s0, a_ns0, a_o0,
                                a_q1, a_nq1, a_s1, a_ns1, a_o1,
                                a_wd, a_wg, a_wf, a_wn3,
                                ctrl_gate_, a_on, RMS_EPS, stream_, buf_mix_scratch_,
                                buf_router_scratch_);
                        } else {
                            // A: dual depth mix + 3-way ctrl QKV + RMSNorm in ONE launch.
                            launch_mix_dual_ctrl_qkv3_norm_decode(
                                loop->msg_query, LOOP_CTRL_COUNT, mix_states0, n_mix_states0, const_cast<float *>(messages),
                                L.attn_res_query, n_q, mix_states1, n_mix_states1, mixed_,
                                w_down, w_gain, w_forget, w_norm,
                                ctrl_gate_, out_norm, 1, RMS_EPS, stream_, buf_router_scratch_);
                        }
                        fused_a = true;
                    } else {
                        fused_a = true;   // the fused A+QKV launch happens below
                    }
                } else {
                    const int n_states = (int)blocks.size() + 1;
                    const float * states[MAX_RES_BLOCKS];
                    int idx = 0;
                    for (int i = (int)blocks.size() - 1; i >= 0; --i) {
                        states[idx++] = blocks[i];
                    }
                    states[idx++] = cur_in;
                    launch_inkling_mix(L.attn_res_query, n_q, states, n_states, mixed_, n_tokens, stream_);
                }
            }
            if (!fused_a) {
                if (is_swa) {
                    inputs[0] = inputs[1] = inputs[2] = mixed_;
                } else {
                    inputs[0] = mixed_ + 0 * tok_embd_stride;
                    inputs[1] = mixed_ + 1 * tok_embd_stride;
                    inputs[2] = mixed_ + 2 * tok_embd_stride;
                }
            }
        }
        if (!fused_a) {
            launch_inkling_ctrl_qkv_norm(
                inputs, messages + (size_t)LOOP_CTRL_Q * tok_embd_stride,
                w_down, w_gain, w_forget, w_norm,
                ctrl_gate_, out_norm, n_tokens, RMS_EPS, stream_, buf_router_scratch_);
        }
        inputs[0] = norm_[0];
        inputs[1] = norm_[1];
        inputs[2] = norm_[2];
    }

    prof_mark(1);
    // 4. Fused SoA Q8_0 Attention Projections (GEMV on decode, FP16 WMMA on prefill)
    auto run_proj = [&](const SoaQ8Matrix & W, const float * X, float * Y) {
        if (n_tokens == 1) {
            launch_soa_q8_gemv(W, X, Y, stream_);
        } else {
            launch_soa_q8_gemm_wmma(W, X, Y, n_tokens, stream_);
        }
    };

    // Step 8B: batched verify streams every QKV weight once for all m rows.
    const bool vsync2 = std::getenv("INKLING_VERIFY_SYNC") != nullptr;
    const bool vrow_qkv = std::getenv("INKLING_VROW_QKV") != nullptr;
    const int vq_xstride = (int)q_stride_rows;
    if (verify_m_ > 0 && vrow_qkv) {
        for (int vr = 0; vr < n_tokens; ++vr) {
            if (shared_swa_inp) {
                launch_soa_q8_gemv(L.proj_qkv_all, inputs[0] + (size_t)vr * N_EMBD,
                                   proj_qkv_ + (size_t)vr * 8600, stream_);
            } else {
                launch_soa_q8_gemv_qkv3(
                    L.proj_q4, inputs[0] + (size_t)vr * N_EMBD, proj_qkv_ + (size_t)vr * 6552,
                    L.proj_k,  inputs[1] + (size_t)vr * N_EMBD, proj_k_ + (size_t)vr * L.proj_k.rows,
                    L.proj_v,  inputs[2] + (size_t)vr * N_EMBD, proj_v_ + (size_t)vr * L.proj_v.rows,
                    stream_);
            }
        }
    } else if (verify_m_ > 0) {
        if (shared_swa_inp) {
            const VerifyGemvSeg sg[1] = {{ L.proj_qkv_all, inputs[0], proj_qkv_, 0 }};
            launch_verify_gemv_mrows(sg, 1, verify_m_, vq_xstride, stream_);
        } else {
            const VerifyGemvSeg sg[3] = {
                { L.proj_q4, inputs[0], proj_qkv_, 0 },
                { L.proj_k,  inputs[1], proj_k_,  0 },
                { L.proj_v,  inputs[2], proj_v_,  0 },
            };
            launch_verify_gemv_mrows(sg, 3, verify_m_, vq_xstride, stream_);
        }
        if (std::getenv("INKLING_QKV_CHECK") != nullptr && slot == 0 && shared_swa_inp) {
            HIP_CHECK(hipStreamSynchronize(stream_));
            double md = 0.0; int wi = -1, wr = -1;
            for (int vr = 0; vr < n_tokens; ++vr) {
                launch_soa_q8_gemv(L.proj_qkv_all, inputs[0] + (size_t)vr * N_EMBD,
                                   buf_moe_out_, stream_);
                HIP_CHECK(hipStreamSynchronize(stream_));
                std::vector<float> a(8600), b(8600);
                HIP_CHECK(hipMemcpy(a.data(), proj_qkv_ + (size_t)vr * 8600, a.size() * 4, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(b.data(), buf_moe_out_, b.size() * 4, hipMemcpyDeviceToHost));
                for (int i = 0; i < 8600; ++i) {
                    const double d = std::fabs((double)a[(size_t)i] - (double)b[(size_t)i]);
                    if (d > md) { md = d; wi = i; wr = vr; }
                }
            }
            std::printf("[qkv-check] max |d| = %.6g (row %d col %d)\n", md, wr, wi);
            std::fflush(stdout);
        }
        if (vsync2) { HIP_CHECK(hipStreamSynchronize(stream_)); std::fprintf(stderr, "[v] slot=%d qkv ok\n", slot); }
    }

    int q_stride = 0, k_stride = 0, v_stride = 0;
    const float * q_raw = nullptr;
    const float * qgate = nullptr;
    const float * r_raw = nullptr;
    const float * sinks = nullptr;
    const float * k_raw = nullptr;
    const float * k_dyn = nullptr;
    const float * v_raw = nullptr;
    const float * v_dyn = nullptr;

    // E (Step 7D): QKV GEMV + qkvr_prep in ONE launch (decode only; needs d_meta).
    const bool fuse_e = FUSE_E && n_tokens == 1 && d_meta != nullptr;

    if (shared_swa_inp) {
        // ONE launch computes all 6 projections: [q(3072) | gate(3072) | rel(384) | sink(24) | k(1024) | v(1024)] = 8600
        if (!fuse_e && verify_m_ == 0) run_proj(L.proj_qkv_all, inputs[0], proj_qkv_);
        q_stride = k_stride = v_stride = 8600;
        q_raw = proj_qkv_ + 0;
        qgate = proj_qkv_ + 3072;
        r_raw = proj_qkv_ + 6144;
        sinks = proj_qkv_ + 6528;
        k_raw = proj_qkv_ + 6552;
        v_raw = proj_qkv_ + 7576;
    } else {
        // Q-side: [q(3072) | gate(3072) | rel(384) | sink(24)] = 6552, plus separate K and V
        if (verify_m_ > 0) {
            // already launched above (m-row exact GEMV)
        } else if (fuse_e) {
            // projections are launched by launch_qkv_qkvr_prep_fused_decode below
        } else if (n_tokens == 1) {
            launch_soa_q8_gemv_qkv3(
                L.proj_q4, inputs[0], proj_qkv_,
                L.proj_k,  inputs[1], proj_k_,
                L.proj_v,  inputs[2], proj_v_,
                stream_);
        } else {
            launch_soa_q8_gemm_wmma_qkv3(
                L.proj_q4, inputs[0], proj_qkv_,
                L.proj_k,  inputs[1], proj_k_,
                L.proj_v,  inputs[2], proj_v_,
                n_tokens, stream_);
        }
        q_stride = 6552;
        q_raw = proj_qkv_ + 0;
        qgate = proj_qkv_ + 3072;
        r_raw = proj_qkv_ + 6144;
        sinks = proj_qkv_ + 6528;

        k_stride = L.proj_k.rows; // 1024 (SWA) or 1056 (Global)
        v_stride = L.proj_v.rows;
        k_raw = proj_k_;
        v_raw = proj_v_;
        if (!is_swa) {
            k_dyn = proj_k_ + N_KV;
            v_dyn = proj_v_ + N_KV;
        }
    }

    prof_mark(2);
    rel_prep_ready_ = false;
    bool vprep_copied = false;   // verify fused prep also performed the MTP raw K/V copy
    // 5 + 6. K/V shortconv+KV store AND Q/R prep+rel_table
    float * hist_base = slot_sconv_hist(active_slot_, slot);
    const KVCacheSlot cur_kv = slot_kv_view(active_slot_, slot);
    const SparseGlobalPageMeta cur_sm = slot_sparse_meta_view(active_slot_, slot);
    bool minmax_folded = false;
    if (verify_m_ > 0 && batch_slots_active_) {
        BatchKVSlotArgs kv_args{};
        for (int r = 0; r < n_tokens; ++r) {
            const int c = batch_slot_ids_[r];
            kv_args.hist_base[r] = slot_sconv_hist(c, slot);
            kv_args.kv[r]        = slot_kv_view(c, slot);
        }
        launch_batch_sconv_kv_store_q8(
            k_raw, k_stride, L.attn_k_conv, k_dyn, k_stride,
            v_raw, v_stride, L.attn_v_conv, v_dyn, v_stride,
            kv_args, n_tokens, d_meta, stream_);
        launch_q_r_prep_and_reltable(
            q_raw, q_stride, L.attn_q_clip,
            r_raw, q_stride, L.attn_rel_clip, L.attn_rel_bias,
            q_prep_, rel_table_, /*apply_tau=*/!is_swa,
            n_tokens, pos_start, d_meta, stream_);
    } else if (verify_m_ > 0 && d_meta != nullptr && n_tokens > 1 && std::getenv("NIB_VPREP_SPLIT") == nullptr) {
        // Step 8B, one launch: K/V shortconv+store, q/r prep + rel table and the MTP raw K/V copy run as
        // independent block ranges of one kernel (the exact stand-alone bodies => bit-identical).
        launch_verify_qkvr_prep_fused(
            q_raw, q_stride, L.attn_q_clip,
            r_raw, q_stride, L.attn_rel_clip, L.attn_rel_bias,
            k_raw, k_stride, L.attn_k_conv, k_dyn, k_stride,
            v_raw, v_stride, L.attn_v_conv, v_dyn, v_stride,
            hist_base, cur_kv, q_prep_, rel_table_, /*apply_tau=*/!is_swa,
            n_tokens, pos_start, d_meta,
            d_verify_raw_ + (size_t)slot * MAX_VERIFY_TOKENS * N_SCONV_CHANNELS, N_SCONV_CHANNELS, stream_);
        vprep_copied = true;
        if (vsync2) { HIP_CHECK(hipStreamSynchronize(stream_)); std::fprintf(stderr, "[v] slot=%d prep ok\n", slot); }
    } else if (verify_m_ > 0) {
        // Step 8B: exact sequential 4-tap shortconv across the m rows (per-channel
        // in registers) + per-row RoPE/KV store + q/r prep; pos comes from
        // d_verify_meta_[t] so the whole pass is HIP-graph static.
        launch_sconv_kv_store_q8(
            k_raw, k_stride, L.attn_k_conv, k_dyn, k_stride,
            hist_base + 0 * N_CONV_HIST, cur_kv, /*is_v=*/false,
            n_tokens, pos_start, d_meta, stream_);
        launch_sconv_kv_store_q8(
            v_raw, v_stride, L.attn_v_conv, v_dyn, v_stride,
            hist_base + (size_t)N_KV * N_CONV_HIST, cur_kv, /*is_v=*/true,
            n_tokens, pos_start, d_meta, stream_);
        launch_q_r_prep_and_reltable(
            q_raw, q_stride, L.attn_q_clip,
            r_raw, q_stride, L.attn_rel_clip, L.attn_rel_bias,
            q_prep_, rel_table_, /*apply_tau=*/!is_swa,
            n_tokens, pos_start, d_meta, stream_);
        if (vsync2) { HIP_CHECK(hipStreamSynchronize(stream_)); std::fprintf(stderr, "[v] slot=%d prep ok\n", slot); }
    } else if (s7i_mixqkv) {
        const SoaQ8Matrix none{};
        launch_mix_rms_qkv_qkvr_prep_fused(
            s7i_query, s7i_nq, s7i_states, s7i_nstate, s7i_wn, s7i_out,
            shared_swa_inp ? L.proj_qkv_all : L.proj_q4,
            shared_swa_inp ? inputs[0] : inputs[0],
            proj_qkv_,
            shared_swa_inp ? none : L.proj_k,
            shared_swa_inp ? nullptr : inputs[1],
            shared_swa_inp ? nullptr : proj_k_,
            shared_swa_inp ? none : L.proj_v,
            shared_swa_inp ? nullptr : inputs[2],
            shared_swa_inp ? nullptr : proj_v_,
            q_raw, L.attn_q_clip,
            r_raw, L.attn_rel_clip, L.attn_rel_bias,
            k_raw, L.attn_k_conv, k_dyn,
            v_raw, L.attn_v_conv, v_dyn,
            hist_base, cur_kv,
            q_prep_, rel_table_, /*apply_tau=*/!is_swa,
            d_meta, cfg_.fuse_minmax != 0, cur_sm,
            buf_mix_scratch_, stream_, buf_router_scratch_);
        minmax_folded = cfg_.fuse_minmax != 0 && std::getenv("INKLING_NO_MINMAX_FOLD") == nullptr;
    } else if (s7i_aqkv2) {
        launch_a_qkv_qkvr_prep_fused(
            a_q0, a_nq0, a_s0, a_ns0, a_o0,
            a_q1, a_nq1, a_s1, a_ns1, a_o1,
            a_wd, a_wg, a_wf, a_wn3,
            ctrl_gate_, a_on, RMS_EPS,
            L.proj_q4, inputs[0], proj_qkv_,
            L.proj_k, inputs[1], proj_k_,
            L.proj_v, inputs[2], proj_v_,
            q_raw, L.attn_q_clip,
            r_raw, L.attn_rel_clip, L.attn_rel_bias,
            k_raw, L.attn_k_conv, k_dyn,
            v_raw, L.attn_v_conv, v_dyn,
            hist_base, cur_kv,
            q_prep_, rel_table_, /*apply_tau=*/!is_swa,
            d_meta, cfg_.fuse_minmax != 0, cur_sm,
            buf_mix_scratch_, stream_, buf_router_scratch_);
        minmax_folded = cfg_.fuse_minmax != 0;
    } else if (fuse_e) {
        const SoaQ8Matrix none{};
        // Step 7G A/B: 1 = the 6-wave/SIMD v3 super-fused prep, else the
        // shipped v2 fused prep (bit-identical math, different launch shape).
        const bool use_qkv_v3 = (cfg_.qkv_super_v3 >= 1);   // 1 = v3 (v2 parser maps "v3" -> 2)
        if (cfg_.fdot2_qkv > 0) {
            launch_qkv_qkvr_prep_fdot2(
                shared_swa_inp ? L.proj_qkv_all : L.proj_q4, inputs[0], proj_qkv_,
                shared_swa_inp ? none : L.proj_k,
                shared_swa_inp ? nullptr : inputs[1],
                shared_swa_inp ? nullptr : proj_k_,
                shared_swa_inp ? none : L.proj_v,
                shared_swa_inp ? nullptr : inputs[2],
                shared_swa_inp ? nullptr : proj_v_,
                q_raw, L.attn_q_clip,
                r_raw, L.attn_rel_clip, L.attn_rel_bias,
                k_raw, L.attn_k_conv, k_dyn,
                v_raw, L.attn_v_conv, v_dyn,
                hist_base, cur_kv,
                q_prep_, rel_table_, /*apply_tau=*/!is_swa,
                d_meta, buf_router_scratch_, stream_,
                cfg_.fdot2_qkv == 3 ? 0 : (cfg_.fdot2_qkv == 2 ? 2 : 1));
        } else if (shared_swa_inp) {
            if (use_qkv_v3) {
                launch_qkv_qkvr_prep_fused_v3(
                    L.proj_qkv_all, inputs[0], proj_qkv_,
                    none, nullptr, nullptr, none, nullptr, nullptr,
                    q_raw, L.attn_q_clip,
                    r_raw, L.attn_rel_clip, L.attn_rel_bias,
                    k_raw, L.attn_k_conv, k_dyn,
                    v_raw, L.attn_v_conv, v_dyn,
                    hist_base, cur_kv,
                    q_prep_, rel_table_, /*apply_tau=*/!is_swa,
                    d_meta, buf_router_scratch_, stream_);
            } else {
                launch_qkv_qkvr_prep_fused_decode_g(
                    L.proj_qkv_all, inputs[0], proj_qkv_,
                    none, nullptr, nullptr, none, nullptr, nullptr,
                    q_raw, L.attn_q_clip,
                    r_raw, L.attn_rel_clip, L.attn_rel_bias,
                    k_raw, L.attn_k_conv, k_dyn,
                    v_raw, L.attn_v_conv, v_dyn,
                    hist_base, cur_kv,
                    q_prep_, rel_table_, /*apply_tau=*/!is_swa,
                    d_meta, buf_router_scratch_, stream_, cfg_.qkv_grid);
            }
        } else {
            if (use_qkv_v3) {
                launch_qkv_qkvr_prep_fused_v3(
                    L.proj_q4, inputs[0], proj_qkv_,
                    L.proj_k, inputs[1], proj_k_,
                    L.proj_v, inputs[2], proj_v_,
                    q_raw, L.attn_q_clip,
                    r_raw, L.attn_rel_clip, L.attn_rel_bias,
                    k_raw, L.attn_k_conv, k_dyn,
                    v_raw, L.attn_v_conv, v_dyn,
                    hist_base, cur_kv,
                    q_prep_, rel_table_, /*apply_tau=*/!is_swa,
                    d_meta, buf_router_scratch_, stream_);
            } else {
                launch_qkv_qkvr_prep_fused_decode_g(
                    L.proj_q4, inputs[0], proj_qkv_,
                    L.proj_k, inputs[1], proj_k_,
                    L.proj_v, inputs[2], proj_v_,
                    q_raw, L.attn_q_clip,
                    r_raw, L.attn_rel_clip, L.attn_rel_bias,
                    k_raw, L.attn_k_conv, k_dyn,
                    v_raw, L.attn_v_conv, v_dyn,
                    hist_base, cur_kv,
                    q_prep_, rel_table_, /*apply_tau=*/!is_swa,
                    d_meta, buf_router_scratch_, stream_, cfg_.qkv_grid);
            }
        }
    } else if (n_tokens == 1 && d_meta != nullptr) {
        launch_qkvr_prep_fused_decode(
            q_raw, q_stride, L.attn_q_clip,
            r_raw, q_stride, L.attn_rel_clip, L.attn_rel_bias,
            k_raw, k_stride, L.attn_k_conv, k_dyn, k_stride,
            v_raw, v_stride, L.attn_v_conv, v_dyn, v_stride,
            hist_base, cur_kv,
            q_prep_, rel_table_, /*apply_tau=*/!is_swa,
            d_meta, stream_);
    } else if (n_tokens > 1 && d_meta == nullptr) {
        // Prefill: emit the 16 RelBias features per (token, head) and let attention evaluate the bias on
        // the fly (bit-identical) instead of materializing the [n_tokens, 24, 1024] rel_table.
        const bool fly = rel_fly_ && row_slot == 0;
        launch_qkvr_prep_prefill(
            q_raw, q_stride, L.attn_q_clip,
            r_raw, q_stride, L.attn_rel_clip, L.attn_rel_bias,
            k_raw, k_stride, L.attn_k_conv, k_dyn, k_stride,
            v_raw, v_stride, L.attn_v_conv, v_dyn, v_stride,
            hist_base, cur_kv,
            q_prep_, fly ? nullptr : rel_table_, /*apply_tau=*/!is_swa,
            n_tokens, pos_start, stream_, fly ? buf_rel_prep_ : nullptr);
        rel_prep_ready_ = fly;
    } else {
        launch_sconv_kv_store_q8(
            k_raw, k_stride, L.attn_k_conv, k_dyn, k_stride,
            hist_base + 0 * N_CONV_HIST, cur_kv, /*is_v=*/false,
            n_tokens, pos_start, d_meta, stream_);
        launch_sconv_kv_store_q8(
            v_raw, v_stride, L.attn_v_conv, v_dyn, v_stride,
            hist_base + (size_t)N_KV * N_CONV_HIST, cur_kv, /*is_v=*/true,
            n_tokens, pos_start, d_meta, stream_);
        launch_q_r_prep_and_reltable(
            q_raw, q_stride, L.attn_q_clip,
            r_raw, q_stride, L.attn_rel_clip, L.attn_rel_bias,
            q_prep_, rel_table_, /*apply_tau=*/!is_swa,
            n_tokens, pos_start, d_meta, stream_);
    }

    // Step 8A: speculative verify records the raw pre-conv K/V inputs of this row
    // (they are still in the projection buffer; the fused epilogue only read them).
    if (vprep_copied) {
        // already copied by launch_verify_qkvr_prep_fused
    } else if (verify_mode_) {
        float * raw = d_verify_raw_ + ((size_t)slot * MAX_VERIFY_TOKENS + verify_row_) * N_SCONV_CHANNELS;
        launch_mtp_copy_raw_pair(k_raw, k_stride, v_raw, v_stride, raw, stream_);
    } else if (verify_m_ > 0 && !batch_slots_active_) {
        // Step 8C: one launch for all m rows (was one per row per layer slot).
        launch_mtp_copy_raw_pair_mrows(
            k_raw, k_stride, v_raw, v_stride,
            d_verify_raw_ + (size_t)slot * MAX_VERIFY_TOKENS * N_SCONV_CHANNELS,
            N_SCONV_CHANNELS, n_tokens, stream_);
    }

    if (const char * dq = std::getenv("INKLING_DUMP_Q")) {
        HIP_CHECK(hipStreamSynchronize(stream_));
        std::vector<float> tmp(3 * N_EMBD + N_Q + N_EMBD);
        HIP_CHECK(hipMemcpy(tmp.data(), mixed_, (size_t)3 * N_EMBD * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(tmp.data() + 3 * N_EMBD, q_prep_, (size_t)N_Q * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(tmp.data() + 3 * N_EMBD + N_Q, norm_[0], (size_t)N_EMBD * sizeof(float), hipMemcpyDeviceToHost));
        if (FILE * fp = std::fopen(dq, "ab")) {
            std::fwrite(tmp.data(), 4, tmp.size(), fp);
            std::fclose(fp);
        }
    }

    const char * stage_dump = std::getenv("INKLING_DUMP_STAGE");
    const int stage_slot = std::getenv("INKLING_STAGE_SLOT") ? std::atoi(std::getenv("INKLING_STAGE_SLOT")) : 0;
    const int stage_rows = (verify_m_ > 0) ? verify_m_ : ((n_tokens == 1) ? 1 : 0);
    if (stage_dump != nullptr && slot == stage_slot && stage_rows > 0) {
        HIP_CHECK(hipStreamSynchronize(stream_));
        auto dump = [&](const char * tag, const float * p, size_t n) {
            if (FILE * fp = std::fopen(stage_dump, "ab")) {
                const int32_t hdr[2] = { stage_rows, cur_pos_ };
                std::fwrite(hdr, 4, 2, fp);
                std::fwrite(tag, 1, 8, fp);
                std::fwrite(p, 4, n, fp);
                std::fclose(fp);
            }
        };
        dump("norm0   ", norm_[0], (size_t)stage_rows * N_EMBD);
        dump("projqkv ", proj_qkv_, (size_t)stage_rows * q_stride);
        dump("qprep   ", q_prep_, (size_t)stage_rows * N_Q);
        dump("reltab  ", rel_table_, (size_t)stage_rows * N_HEAD * N_REL_EXTENT);
    }

    prof_mark(is_swa ? 7 : 3);
    static const int exp_pf = [] { const char * e = std::getenv("NIB_EXP_PF"); return (e && e[0]) ? std::atoi(e) : 0; }();
    if (exp_pf > 0 && decode_capture_ && graph_capturing_ && n_tokens == 1 && verify_m_ == 0 && d_pf_sink_ != nullptr) {
        // EXPERIMENT: fork a side branch that pulls this layer's wo weights into L2 / Infinity Cache.
        HIP_CHECK(hipEventRecord(pf_fork_, stream_));
        HIP_CHECK(hipStreamWaitEvent(pf_stream_, pf_fork_, 0));
        launch_l2_prefetch(L.wo.qs, (size_t)L.wo.rows * L.wo.K, d_pf_sink_, exp_pf, pf_stream_);
        launch_l2_prefetch(L.wo.d, (size_t)L.wo.rows * (L.wo.K / 32) * 2, d_pf_sink_, exp_pf, pf_stream_);
        HIP_CHECK(hipEventRecord(pf_join_, pf_stream_));
        pf_open_ = true;
    }
    // 7. Native RDNA3 On-The-Fly RelBias FlashAttention + fused output FWHT-128 + sigmoid(qgate)
    //    Global layers with --sparse-pages > 0 use Quest-style block-sparse attention
    //    over the query-selected 64-position KV pages; SWA layers stay dense (window <= 1536).
    if (verify_m_ > 0 && batch_slots_active_) {
        // Multi-stream independent-slot decode attention: each row vr attends over
        // its own slot's SWA ring or zero-copy shifted Global slice & Quest metadata.
        for (int vr = 0; vr < n_tokens; ++vr) {
            const int c = batch_slot_ids_[vr];
            const KVCacheSlot kv_r = slot_kv_view(c, slot);
            const SparseGlobalPageMeta sm_r = slot_sparse_meta_view(c, slot);
            const float * qv    = q_prep_ + (size_t)vr * N_Q;
            const float * sinkv = (sinks != nullptr) ? (sinks + (size_t)vr * q_stride) : nullptr;
            const float * relv  = rel_table_ + (size_t)vr * N_HEAD * N_REL_EXTENT;
            const float * gatev = (qgate != nullptr) ? (qgate + (size_t)vr * q_stride) : nullptr;
            float * outv        = fa_out_ + (size_t)vr * N_Q;
            const StepMeta * dm = d_meta + vr;
            if (!is_swa && cfg_.sparse_pages > 0) {
                launch_kv_update_page_minmax_decode(kv_r, sm_r, dm, stream_);
                SparseGlobalScratch & vs = sparse_scratch_;
                const int sel_ver  = (cfg_.fa_select_v3 < 0) ? 1 : cfg_.fa_select_v3;
                const int glob_ver = (cfg_.fa_global_v3 < 0) ? 3 : cfg_.fa_global_v3;
                if (sel_ver == 3) {
                    launch_sparse_global_select_v4(qv, sm_r, vs, dm,
                                                   cfg_.sparse_pages, buf_fa_done_ + 16, stream_,
                                                   cfg_.fa_q_lds, cfg_.fa_cached, cfg_.fa_sel_chunks);
                } else if (sel_ver == 2) {
                    launch_sparse_global_select_v3(qv, sm_r, vs, dm,
                                                   cfg_.sparse_pages, buf_fa_done_ + 16, stream_);
                } else if (sel_ver == 0) {
                    launch_sparse_global_select_pages_decode(qv, sm_r, vs, dm,
                                                             cfg_.sparse_pages, stream_);
                } else {
                    launch_sparse_global_select_v2(qv, sm_r, vs, dm,
                                                   cfg_.sparse_pages, buf_fa_done_ + 16, stream_);
                }
                if (glob_ver == 0) {
                    launch_fa_sparse_global_decode(
                        qv, kv_r, sinkv, q_stride, relv,
                        nullptr, nullptr, gatev, q_stride, outv,
                        vs.selected_pages, vs.n_selected,
                        buf_fa_tmp_o_, buf_fa_tmp_m_,
                        (cfg_.fa_glob_splits > 0) ? cfg_.fa_glob_splits : SPARSE_DECODE_SPLITS,
                        dm, stream_, buf_fa_done_);
                } else if (glob_ver == 2) {
                    launch_fa_sparse_global_decode_v3(
                        qv, kv_r, sinkv, q_stride, relv, gatev, q_stride, outv,
                        vs.selected_pages, vs.n_selected, buf_fa_tmp_o_, buf_fa_tmp_m_,
                        (cfg_.fa_glob_splits > 0) ? cfg_.fa_glob_splits : FA_V3_GLOBAL_SPLITS,
                        dm, stream_, buf_fa_done_);
                } else if (glob_ver == 3) {
                    launch_fa_sparse_global_decode_v4(
                        qv, kv_r, sinkv, q_stride, relv, gatev, q_stride, outv,
                        vs.selected_pages, vs.n_selected, buf_fa_tmp_o_, buf_fa_tmp_m_,
                        (cfg_.fa_glob_splits > 0) ? cfg_.fa_glob_splits : FA_V4_GLOBAL_SPLITS,
                        dm, stream_, buf_fa_done_, cfg_.fa_q_lds, cfg_.fa_cached);
                } else {
                    launch_fa_sparse_global_decode_v2(
                        qv, kv_r, sinkv, q_stride, relv, gatev, q_stride, outv,
                        vs.selected_pages, vs.n_selected, buf_fa_tmp_o_, buf_fa_tmp_m_,
                        (cfg_.fa_glob_splits > 0) ? cfg_.fa_glob_splits : FA_V2_GLOBAL_SPLITS,
                        dm, stream_, buf_fa_done_);
                }
            } else if (is_swa) {
                const int swa_ver = (cfg_.fa_swa_v3 < 0) ? 3 : cfg_.fa_swa_v3;
                if (swa_ver == 0) {
                    launch_fa_relbias(qv, kv_r, sinkv, q_stride, relv,
                                      gatev, q_stride, outv, buf_fa_tmp_o_, buf_fa_tmp_m_,
                                      1, 0, dm, stream_, buf_fa_done_);
                } else if (swa_ver == 2) {
                    launch_fa_swa_decode_v3(qv, kv_r, sinkv, q_stride, relv,
                                            gatev, q_stride, outv, buf_fa_tmp_o_, buf_fa_tmp_m_,
                                            (cfg_.fa_swa_splits > 0) ? cfg_.fa_swa_splits : FA_V3_SWA_SPLITS,
                                            dm, stream_, buf_fa_done_);
                } else if (swa_ver == 3) {
                    launch_fa_swa_decode_v4(qv, kv_r, sinkv, q_stride, relv,
                                            gatev, q_stride, outv, buf_fa_tmp_o_, buf_fa_tmp_m_,
                                            (cfg_.fa_swa_splits > 0) ? cfg_.fa_swa_splits : FA_V4_SWA_SPLITS,
                                            dm, stream_, buf_fa_done_, cfg_.fa_q_lds, cfg_.fa_cached);
                } else {
                    launch_fa_swa_decode_v2(qv, kv_r, sinkv, q_stride, relv,
                                            gatev, q_stride, outv, buf_fa_tmp_o_, buf_fa_tmp_m_,
                                            (cfg_.fa_swa_splits > 0) ? cfg_.fa_swa_splits : FA_V2_SWA_SPLITS,
                                            dm, stream_, buf_fa_done_);
                }
            } else {
                launch_fa_relbias(qv, kv_r, sinkv, q_stride, relv,
                                  gatev, q_stride, outv, buf_fa_tmp_o_, buf_fa_tmp_m_,
                                  1, 0, dm, stream_, buf_fa_done_);
            }
        }
    } else if (verify_m_ > 0) {
        // Step 8B: the exact per-row decode FA (identical kernels and arithmetic
        // as a plain decode step) for each verify row.  Global Quest selection is
        // per row too (each row keeps its own top-K page list).
        for (int vr = 0; vr < n_tokens; ++vr) {
            const float * qv = q_prep_ + (size_t)vr * N_Q;
            const float * sinkv = (sinks != nullptr) ? (sinks + (size_t)vr * q_stride) : nullptr;
            const float * relv = rel_table_ + (size_t)vr * N_HEAD * N_REL_EXTENT;
            const float * gatev = (qgate != nullptr) ? (qgate + (size_t)vr * q_stride) : nullptr;
            float * outv = fa_out_ + (size_t)vr * N_Q;
            const StepMeta * dm = d_meta + vr;
            if (!is_swa && cfg_.sparse_pages > 0) {
                SparseGlobalScratch & vs = sparse_scratch_;
                const int sel_ver = (cfg_.fa_select_v3 < 0) ? 1 : cfg_.fa_select_v3;
                const int glob_ver = (cfg_.fa_global_v3 < 0) ? 3 : cfg_.fa_global_v3;
                if (vr == 0 && n_tokens > 1 && sel_ver == 1 && glob_ver == 3 &&
                    sparse_meta_[slot].fmt == SPARSE_META_Q8 &&
                    n_tokens <= SPARSE_MAX_QB) {
                    // Step 8D: 1x HBM metadata scan + parallel Top-K + 1-launch
                    // L2/L3-cached m-row Global sparse FA (bit-identical to per-row).
                    // EXPERIMENT (NIB_VPROF + NIB_VPROF_SEL): verify Quest selection gets its own phase ("sparse_sel");
                    // do not combine with NIB_VPROF_TAIL, which re-uses that phase for the LM head.
                    static const bool vsel = std::getenv("NIB_VPROF_SEL") != nullptr;
                    if (vsel) prof_mark(8);
                    launch_sparse_global_select_v2_mrows(
                        q_prep_, sparse_meta_[slot], vs, d_meta,
                        cfg_.sparse_pages, stream_, n_tokens);
                    if (vsel) prof_mark(3);
                    launch_fa_sparse_global_decode_v4_mrows(
                        q_prep_, kv_slots_[slot], sinks, q_stride, rel_table_,
                        qgate, q_stride, fa_out_,
                        vs.selected_pages, vs.n_selected,
                        buf_fa_tmp_o_, buf_fa_tmp_m_,
                        (cfg_.fa_glob_splits > 0) ? cfg_.fa_glob_splits : FA_V4_GLOBAL_SPLITS,
                        d_meta, stream_, buf_fa_done_ + 32, cfg_.fa_q_lds,
                        vfa_cached(cfg_.fa_cached, 0), n_tokens);
                    break;
                }
                if (sel_ver == 3) {
                    launch_sparse_global_select_v4(qv, sparse_meta_[slot], vs, dm,
                                                   cfg_.sparse_pages, buf_fa_done_ + 16, stream_,
                                                   cfg_.fa_q_lds, cfg_.fa_cached, cfg_.fa_sel_chunks);
                } else if (sel_ver == 2) {
                    launch_sparse_global_select_v3(qv, sparse_meta_[slot], vs, dm,
                                                   cfg_.sparse_pages, buf_fa_done_ + 16, stream_);
                } else if (sel_ver == 0) {
                    launch_sparse_global_select_pages_decode(qv, sparse_meta_[slot], vs, dm,
                                                             cfg_.sparse_pages, stream_);
                } else {
                    launch_sparse_global_select_v2(qv, sparse_meta_[slot], vs, dm,
                                                   cfg_.sparse_pages, buf_fa_done_ + 16, stream_);
                }
                if (glob_ver == 0) {
                    launch_fa_sparse_global_decode(
                        qv, kv_slots_[slot], sinkv, q_stride, relv,
                        nullptr, nullptr, gatev, q_stride, outv,
                        vs.selected_pages, vs.n_selected,
                        buf_fa_tmp_o_, buf_fa_tmp_m_,
                        (cfg_.fa_glob_splits > 0) ? cfg_.fa_glob_splits : SPARSE_DECODE_SPLITS,
                        dm, stream_, buf_fa_done_);
                } else if (glob_ver == 2) {
                    launch_fa_sparse_global_decode_v3(
                        qv, kv_slots_[slot], sinkv, q_stride, relv, gatev, q_stride, outv,
                        vs.selected_pages, vs.n_selected, buf_fa_tmp_o_, buf_fa_tmp_m_,
                        (cfg_.fa_glob_splits > 0) ? cfg_.fa_glob_splits : FA_V3_GLOBAL_SPLITS,
                        dm, stream_, buf_fa_done_);
                } else if (glob_ver == 3) {
                    launch_fa_sparse_global_decode_v4(
                        qv, kv_slots_[slot], sinkv, q_stride, relv, gatev, q_stride, outv,
                        vs.selected_pages, vs.n_selected, buf_fa_tmp_o_, buf_fa_tmp_m_,
                        (cfg_.fa_glob_splits > 0) ? cfg_.fa_glob_splits : FA_V4_GLOBAL_SPLITS,
                        dm, stream_, buf_fa_done_, cfg_.fa_q_lds, cfg_.fa_cached);
                } else {
                    launch_fa_sparse_global_decode_v2(
                        qv, kv_slots_[slot], sinkv, q_stride, relv, gatev, q_stride, outv,
                        vs.selected_pages, vs.n_selected, buf_fa_tmp_o_, buf_fa_tmp_m_,
                        (cfg_.fa_glob_splits > 0) ? cfg_.fa_glob_splits : FA_V2_GLOBAL_SPLITS,
                        dm, stream_, buf_fa_done_);
                }
            } else if (is_swa) {
                const int swa_ver = (cfg_.fa_swa_v3 < 0) ? 3 : cfg_.fa_swa_v3;
                if (swa_ver == 3 && vr == 0) {
                    // Step 8C/8D: all m rows in ONE launch (per-row scratch slices).
                    launch_fa_swa_decode_v4_mrows(
                        q_prep_, kv_slots_[slot], sinks, q_stride, rel_table_,
                        qgate, q_stride, fa_out_, buf_fa_tmp_o_, buf_fa_tmp_m_,
                        (cfg_.fa_swa_splits > 0) ? cfg_.fa_swa_splits : FA_V4_SWA_SPLITS,
                        d_meta, stream_, buf_fa_done_ + 32, cfg_.fa_q_lds,
                        vfa_cached(cfg_.fa_cached, 1), n_tokens);
                    break;
                }
                if (swa_ver == 0) {
                    launch_fa_relbias(qv, kv_slots_[slot], sinkv, q_stride, relv,
                                      gatev, q_stride, outv, buf_fa_tmp_o_, buf_fa_tmp_m_,
                                      1, 0, dm, stream_, buf_fa_done_);
                } else if (swa_ver == 2) {
                    launch_fa_swa_decode_v3(qv, kv_slots_[slot], sinkv, q_stride, relv,
                                            gatev, q_stride, outv, buf_fa_tmp_o_, buf_fa_tmp_m_,
                                            (cfg_.fa_swa_splits > 0) ? cfg_.fa_swa_splits : FA_V3_SWA_SPLITS,
                                            dm, stream_, buf_fa_done_);
                } else if (swa_ver == 3) {
                    launch_fa_swa_decode_v4(qv, kv_slots_[slot], sinkv, q_stride, relv,
                                            gatev, q_stride, outv, buf_fa_tmp_o_, buf_fa_tmp_m_,
                                            (cfg_.fa_swa_splits > 0) ? cfg_.fa_swa_splits : FA_V4_SWA_SPLITS,
                                            dm, stream_, buf_fa_done_, cfg_.fa_q_lds, cfg_.fa_cached);
                } else {
                    launch_fa_swa_decode_v2(qv, kv_slots_[slot], sinkv, q_stride, relv,
                                            gatev, q_stride, outv, buf_fa_tmp_o_, buf_fa_tmp_m_,
                                            (cfg_.fa_swa_splits > 0) ? cfg_.fa_swa_splits : FA_V2_SWA_SPLITS,
                                            dm, stream_, buf_fa_done_);
                }
            } else {
                launch_fa_relbias(qv, kv_slots_[slot], sinkv, q_stride, relv,
                                  gatev, q_stride, outv, buf_fa_tmp_o_, buf_fa_tmp_m_,
                                  1, 0, dm, stream_, buf_fa_done_);
            }
        }
        if (vsync2) { HIP_CHECK(hipStreamSynchronize(stream_)); std::fprintf(stderr, "[v] slot=%d fa ok\n", slot); }
    } else if (!is_swa && cfg_.sparse_pages > 0) {
        if (n_tokens == 1 && d_meta != nullptr) {
            // Decode: 100% static-HIP-graph safe (every decision comes from d_meta).
            // Step 7I-1: skipped when the fused norm+prep already refreshed it.
            if (!minmax_folded) {
                launch_kv_update_page_minmax_decode(
                    cur_kv, cur_sm, d_meta, stream_);
            }
            const int sel_ver = (cfg_.fa_select_v3 < 0) ? 1 : cfg_.fa_select_v3;
            (void)cfg_.fa_sel_chunks;   // chunk-count override handled in the v3 header
            if (sel_ver == 0) {
                launch_sparse_global_select_pages_decode(
                    q_prep_, cur_sm, sparse_scratch_, d_meta,
                    cfg_.sparse_pages, stream_);
            } else if (sel_ver == 2) {
                launch_sparse_global_select_v3(
                    q_prep_, cur_sm, sparse_scratch_, d_meta,
                    cfg_.sparse_pages, buf_fa_done_ + 16, stream_);
            } else if (sel_ver == 3) {
                launch_sparse_global_select_v4(
                    q_prep_, cur_sm, sparse_scratch_, d_meta,
                    cfg_.sparse_pages, buf_fa_done_ + 16, stream_,
                    cfg_.fa_q_lds, cfg_.fa_cached, cfg_.fa_sel_chunks);
            } else {
                launch_sparse_global_select_v2(
                    q_prep_, cur_sm, sparse_scratch_, d_meta,
                    cfg_.sparse_pages, buf_fa_done_ + 16, stream_);
            }
            const int glob_ver = (cfg_.fa_global_v3 < 0) ? 3 : cfg_.fa_global_v3;
            if (glob_ver == 0) {
                launch_fa_sparse_global_decode(
                    q_prep_, cur_kv,
                    sinks, q_stride, rel_table_,
                    /*r_prep=*/nullptr, /*attn_rel_bias=*/nullptr,
                    qgate, q_stride, fa_out_,
                    sparse_scratch_.selected_pages, sparse_scratch_.n_selected,
                    buf_fa_tmp_o_, buf_fa_tmp_m_,
                    (cfg_.fa_glob_splits > 0) ? cfg_.fa_glob_splits : SPARSE_DECODE_SPLITS,
                    d_meta, stream_, buf_fa_done_);
            } else if (glob_ver == 2) {
                launch_fa_sparse_global_decode_v3(
                    q_prep_, cur_kv,
                    sinks, q_stride, rel_table_,
                    qgate, q_stride, fa_out_,
                    sparse_scratch_.selected_pages, sparse_scratch_.n_selected,
                    buf_fa_tmp_o_, buf_fa_tmp_m_,
                    (cfg_.fa_glob_splits > 0) ? cfg_.fa_glob_splits : FA_V3_GLOBAL_SPLITS,
                    d_meta, stream_, buf_fa_done_);
            } else if (glob_ver == 3) {
                launch_fa_sparse_global_decode_v4(
                    q_prep_, cur_kv,
                    sinks, q_stride, rel_table_,
                    qgate, q_stride, fa_out_,
                    sparse_scratch_.selected_pages, sparse_scratch_.n_selected,
                    buf_fa_tmp_o_, buf_fa_tmp_m_,
                    (cfg_.fa_glob_splits > 0) ? cfg_.fa_glob_splits : FA_V4_GLOBAL_SPLITS,
                    d_meta, stream_, buf_fa_done_,
                    cfg_.fa_q_lds, cfg_.fa_cached);
            } else {
                launch_fa_sparse_global_decode_v2(
                    q_prep_, cur_kv,
                    sinks, q_stride, rel_table_,
                    qgate, q_stride, fa_out_,
                    sparse_scratch_.selected_pages, sparse_scratch_.n_selected,
                    buf_fa_tmp_o_, buf_fa_tmp_m_,
                    (cfg_.fa_glob_splits > 0) ? cfg_.fa_glob_splits : FA_V2_GLOBAL_SPLITS,
                    d_meta, stream_, buf_fa_done_);
            }
        } else {
            launch_kv_update_page_minmax_prefill(
                cur_kv, cur_sm, pos_start, n_tokens, stream_);
            const int kv_end = pos_start + n_tokens;
            if (kv_end <= SPARSE_DENSE_PREFILL_LIMIT) {
                launch_fa_relbias(
                    q_prep_, cur_kv,
                    sinks, q_stride, rel_table_, qgate, q_stride,
                    fa_out_, buf_fa_tmp_o_, buf_fa_tmp_m_,
                    n_tokens, pos_start, d_meta, stream_,
                    (n_tokens == 1) ? buf_fa_done_ : nullptr,
                    rel_prep_ready_ ? buf_rel_prep_ : nullptr, rel_prep_ready_ ? L.attn_rel_bias : nullptr);
            } else {
                const int prefill_pages = std::max(cfg_.sparse_pages, SPARSE_PREFILL_MIN_PAGES);
                const float * rbw = rel_prep_ready_ ? L.attn_rel_bias : nullptr;
                // Sparse selection + sparse FA for tokens [off, off + sn) of this chunk. kv_sub > 0 makes each
                // 64-token query block see exactly the key bound of a launch per kv_sub-token sub-chunk.
                auto sparse_range = [&](int off, int sn, int kv_sub) {
                    const int sub_pos = pos_start + off;
                    const float * qv = q_prep_ + (size_t)off * N_Q;
                    const float * sinkv = (sinks != nullptr) ? (sinks + (size_t)off * q_stride) : nullptr;
                    const float * relv = rel_table_ + (size_t)off * N_HEAD * N_REL_EXTENT;
                    const float * rpv  = rel_prep_ready_ ? (buf_rel_prep_ + (size_t)off * N_HEAD * N_REL) : nullptr;
                    const float * gatev = (qgate != nullptr) ? (qgate + (size_t)off * q_stride) : nullptr;
                    float * outv = fa_out_ + (size_t)off * N_Q;
                    prof_mark(8);
                    launch_sparse_global_select_pages_prefill(
                        qv, cur_sm, sparse_scratch_,
                        sn, sub_pos, prefill_pages, stream_);
                    prof_mark(3);
                    launch_fa_sparse_global_prefill(
                        qv, cur_kv,
                        sinkv, q_stride, rpv ? nullptr : relv,  // rel_table == nullptr -> on-the-fly r_prep path
                        rpv, rbw,
                        gatev, q_stride, outv,
                        sparse_scratch_.selected_pages, sparse_scratch_.n_selected,
                        sn, sub_pos, sub_pos + sn, stream_, kv_sub);
                };
                // Sub-chunks of a chunk that crosses the 64K dense/sparse switch: the leading ones whose end is
                // <= SPARSE_DENSE_PREFILL_LIMIT stay exact-dense, exactly as before.
                int off = 0;
                for (; off < n_tokens; off += MAX_UBATCH) {
                    const int sn = std::min(MAX_UBATCH, n_tokens - off);
                    const int sub_pos = pos_start + off;
                    if (sub_pos + sn > SPARSE_DENSE_PREFILL_LIMIT) break;
                    const float * rpv = rel_prep_ready_ ? (buf_rel_prep_ + (size_t)off * N_HEAD * N_REL) : nullptr;
                    launch_fa_relbias(
                        q_prep_ + (size_t)off * N_Q, cur_kv,
                        (sinks != nullptr) ? (sinks + (size_t)off * q_stride) : nullptr, q_stride,
                        rel_table_ + (size_t)off * N_HEAD * N_REL_EXTENT,
                        (qgate != nullptr) ? (qgate + (size_t)off * q_stride) : nullptr, q_stride,
                        fa_out_ + (size_t)off * N_Q, buf_fa_tmp_o_, buf_fa_tmp_m_,
                        sn, sub_pos, d_meta, stream_, nullptr, rpv, rbw);
                }
                if (off < n_tokens) {
                    // One selection + one sparse FA launch for the whole sparse range (4x the CTAs of a 512-token
                    // sub-chunk at --ubatch 2048). NIB_SPARSE_SUBCHUNK=1: the original launch per 512 tokens.
                    static const bool subchunk = [] { const char * e = std::getenv("NIB_SPARSE_SUBCHUNK"); return e && e[0] == '1'; }();
                    static const bool fa_verify = std::getenv("NIB_SPARSE_FA_VERIFY") != nullptr;
                    const int n_sp = n_tokens - off;
                    const bool one = !subchunk && (n_sp + SPARSE_PAGE_SIZE - 1) / SPARSE_PAGE_SIZE <= sparse_scratch_.max_qb;
                    if (one && fa_verify && !graph_capturing_) {
                        sparse_fa_verify(fa_out_, off, n_sp, [&](int o, int n, int ks) { sparse_range(o, n, ks); });
                    } else if (one) {
                        sparse_range(off, n_sp, MAX_UBATCH);
                    } else {
                        for (int o = off; o < n_tokens; o += MAX_UBATCH) {
                            sparse_range(o, std::min(MAX_UBATCH, n_tokens - o), 0);
                        }
                    }
                }
            }
        }
    } else {
        if (is_swa && n_tokens == 1 && d_meta != nullptr) {
            const int swa_ver = (cfg_.fa_swa_v3 < 0) ? 3 : cfg_.fa_swa_v3;
            if (swa_ver == 0) {
                launch_fa_relbias(
                    q_prep_, cur_kv,
                    sinks, q_stride, rel_table_, qgate, q_stride,
                    fa_out_, buf_fa_tmp_o_, buf_fa_tmp_m_,
                    n_tokens, pos_start, d_meta, stream_, buf_fa_done_);
            } else if (swa_ver == 2) {
                launch_fa_swa_decode_v3(
                    q_prep_, cur_kv,
                    sinks, q_stride, rel_table_,
                    qgate, q_stride, fa_out_,
                    buf_fa_tmp_o_, buf_fa_tmp_m_,
                    (cfg_.fa_swa_splits > 0) ? cfg_.fa_swa_splits : FA_V3_SWA_SPLITS,
                    d_meta, stream_, buf_fa_done_);
            } else if (swa_ver == 3) {
                launch_fa_swa_decode_v4(
                    q_prep_, cur_kv,
                    sinks, q_stride, rel_table_,
                    qgate, q_stride, fa_out_,
                    buf_fa_tmp_o_, buf_fa_tmp_m_,
                    (cfg_.fa_swa_splits > 0) ? cfg_.fa_swa_splits : FA_V4_SWA_SPLITS,
                    d_meta, stream_, buf_fa_done_,
                    cfg_.fa_q_lds, cfg_.fa_cached);
            } else {
                launch_fa_swa_decode_v2(
                    q_prep_, cur_kv,
                    sinks, q_stride, rel_table_,
                    qgate, q_stride, fa_out_,
                    buf_fa_tmp_o_, buf_fa_tmp_m_,
                    (cfg_.fa_swa_splits > 0) ? cfg_.fa_swa_splits : FA_V2_SWA_SPLITS,
                    d_meta, stream_, buf_fa_done_);
            }
        } else {
            launch_fa_relbias(
                q_prep_, cur_kv,
                sinks, q_stride, rel_table_, qgate, q_stride,
                fa_out_, buf_fa_tmp_o_, buf_fa_tmp_m_,
                n_tokens, pos_start, d_meta, stream_,
                (n_tokens == 1) ? buf_fa_done_ : nullptr,
                rel_prep_ready_ ? buf_rel_prep_ : nullptr, rel_prep_ready_ ? L.attn_rel_bias : nullptr);
        }
    }

    if (stage_dump != nullptr && slot == stage_slot && stage_rows > 0) {
        HIP_CHECK(hipStreamSynchronize(stream_));
        if (FILE * fp = std::fopen(stage_dump, "ab")) {
            const int32_t hdr[2] = { stage_rows, cur_pos_ };
            std::fwrite(hdr, 4, 2, fp);
            std::fwrite("faout   ", 1, 8, fp);
            std::fwrite(fa_out_, 4, (size_t)stage_rows * N_Q, fp);
            std::fclose(fp);
        }
    }

    // Step 7G debug: dump this slot's raw FA output (host sync; use --no-graph).
    if (const char * dslot = std::getenv("INKLING_DUMP_FA_SLOT")) {
        const int want = std::atoi(dslot);
        const char * dpath = std::getenv("INKLING_DUMP_FA_PATH");
        if ((want < 0 || slot == want) && dpath != nullptr && n_tokens == 1) {
            std::vector<float> tmp((size_t)N_HEAD * HEAD_DIM);
            HIP_CHECK(hipMemcpyAsync(tmp.data(), fa_out_, tmp.size() * 4,
                                     hipMemcpyDeviceToHost, stream_));
            HIP_CHECK(hipStreamSynchronize(stream_));
            if (FILE * fp = std::fopen(dpath, "ab")) {
                std::fwrite(tmp.data(), 4, tmp.size(), fp);
                std::fclose(fp);
            }
        }
    }

    prof_mark(4);
    if (pf_open_) {
        HIP_CHECK(hipStreamWaitEvent(stream_, pf_join_, 0));
        pf_open_ = false;
    }
    // 8. Attention output projection wo + fused attn_post_conv + residual handling
    const float * attn_res_add = nullptr;
    if (ip % ATTN_RES_BLOCK_SIZE == 0) {
        blocks.push_back(inpSA);
    } else {
        attn_res_add = inpSA;
    }
    // Step 7I-1: B/C depth states, built here so the fused wo launch sees them.
    const int b_n_states = (int)blocks.size() + 1;
    const float * b_states[MAX_RES_BLOCKS];
    {
        int idx = 0;
        for (int i = (int)blocks.size() - 1; i >= 0; --i) {
            b_states[idx++] = blocks[i];
        }
        b_states[idx++] = buf_ffn_inp_;
    }
    const bool s7i_wob = (n_tokens == 1 && messages == nullptr && cfg_.fuse_wob != 0 &&
                          cfg_.b_v3 == 0 && cfg_.mix_fast == 0 && cfg_.wo_v3 < 0);
    const bool s7i_woc = (n_tokens == 1 && messages != nullptr && loop != nullptr &&
                          cfg_.fuse_woc != 0 && cfg_.c_v3 == 0 && cfg_.wo_v3 < 0 &&
                          cfg_.fdot2_wo != 2);
    bool norm_router_done = false;
    // Step 8A: the verify path asks the fused epilogue to dump its raw pre-conv input.
    float * const wo_raw = ((verify_mode_ || verify_m_ > 0) && !batch_slots_active_)
        ? (d_verify_raw_ + ((size_t)slot * MAX_VERIFY_TOKENS + (verify_mode_ ? verify_row_ : 0)) * N_SCONV_CHANNELS + 2 * N_KV)
        : nullptr;

    if (verify_m_ > 0 && batch_slots_active_) {
        BatchHistPtrs wo_hists{};
        for (int r = 0; r < n_tokens; ++r) {
            wo_hists.p[r] = slot_sconv_hist(batch_slot_ids_[r], slot) + (size_t)(2 * N_KV) * N_CONV_HIST;
        }
        launch_batch_wo_mrows(
            L.wo, fa_out_, N_Q, L.attn_post_conv,
            wo_hists, attn_res_add, buf_ffn_inp_, n_tokens, stream_);
    } else if (verify_m_ > 0) {
        // Step 8C: ONE weight stream for all m rows + the exact causal
        // multi-token sconv_post_res epilogue (identical per-row math to the
        // fused decode epilogue); the raw pre-conv rows feed the rollback.
        // The wo GEMV is K = N_Q, whose decode kernel uses a 32-lane-per-row
        // reduction; the m-row kernel keeps that exact lane/block order, so the
        // verify logits stay bit-identical to a plain decode step while wo is
        // read once (7.1 MB) instead of once per row.
        launch_verify_wo_mrows(
            L.wo, fa_out_, N_Q, L.attn_post_conv,
            hist_base + (size_t)(2 * N_KV) * N_CONV_HIST,
            attn_res_add, buf_ffn_inp_, n_tokens, wo_raw, N_SCONV_CHANNELS, stream_);
        if (vsync2) { HIP_CHECK(hipStreamSynchronize(stream_)); std::fprintf(stderr, "[v] slot=%d wo ok\n", slot); }
    } else if (n_tokens == 1) {
        if (s7i_wob) {
            launch_wo_b_fused(
                L.wo, fa_out_, L.attn_post_conv,
                hist_base + (size_t)(2 * N_KV) * N_CONV_HIST,
                attn_res_add, buf_ffn_inp_,
                L.ffn_res_query, b_states, b_n_states, L.ffn_norm,
                L.ffn_gate_inp, L.ffn_exp_probs_b,
                x_norm_, topk_ids_, topk_w_, buf_mix_scratch_, stream_,
                buf_router_scratch_);
            if (const char * dp = std::getenv("INKLING_DUMP_XNORM")) {
                HIP_CHECK(hipStreamSynchronize(stream_));
                std::vector<float> tmp(N_EMBD);
                HIP_CHECK(hipMemcpy(tmp.data(), x_norm_, N_EMBD * sizeof(float), hipMemcpyDeviceToHost));
                int32_t tk[TOP_K];
                HIP_CHECK(hipMemcpy(tk, topk_ids_, sizeof(tk), hipMemcpyDeviceToHost));
                if (FILE * fp = std::fopen(dp, "ab")) {
                    std::fwrite(tmp.data(), 4, tmp.size(), fp);
                    std::fwrite(tk, 4, TOP_K, fp);
                    std::fclose(fp);
                }
            }
            norm_router_done = true;
        } else if (s7i_woc && cfg_.fdot2_wo == 1) {
            const float * msg_ffn = messages + (size_t)LOOP_CTRL_FFN * tok_embd_stride;
            launch_wo_c_fused_fdot2(
                L.wo, fa_out_, L.attn_post_conv,
                hist_base + (size_t)(2 * N_KV) * N_CONV_HIST,
                attn_res_add, buf_ffn_inp_,
                L.ffn_res_query, b_states, b_n_states, msg_ffn,
                loop->ctrl_down[LOOP_CTRL_FFN], loop->ctrl_gain[LOOP_CTRL_FFN],
                loop->ctrl_forget[LOOP_CTRL_FFN], L.ffn_norm,
                L.ffn_gate_inp, L.ffn_exp_probs_b,
                mixed_, ctrl_gate_, x_norm_,
                topk_ids_, topk_w_, buf_mix_scratch_, stream_,
                buf_router_scratch_);
            norm_router_done = true;
        } else if (s7i_woc) {
            const float * msg_ffn = messages + (size_t)LOOP_CTRL_FFN * tok_embd_stride;
            launch_wo_c_fused(
                L.wo, fa_out_, L.attn_post_conv,
                hist_base + (size_t)(2 * N_KV) * N_CONV_HIST,
                attn_res_add, buf_ffn_inp_,
                L.ffn_res_query, b_states, b_n_states, msg_ffn,
                loop->ctrl_down[LOOP_CTRL_FFN], loop->ctrl_gain[LOOP_CTRL_FFN],
                loop->ctrl_forget[LOOP_CTRL_FFN], L.ffn_norm,
                L.ffn_gate_inp, L.ffn_exp_probs_b,
                mixed_, ctrl_gate_, x_norm_,
                topk_ids_, topk_w_, buf_mix_scratch_, stream_, wo_raw,
                buf_router_scratch_);
            norm_router_done = true;
        } else if (cfg_.fdot2_wo >= 1) {
            launch_soa_q8_gemv_wo_fdot2(
                L.wo, fa_out_, L.attn_post_conv,
                hist_base + (size_t)(2 * N_KV) * N_CONV_HIST,
                attn_res_add, buf_ffn_inp_, stream_, cfg_.fdot2_wo_shape);
        } else if (cfg_.wo_v3 >= 0) {
            launch_soa_q8_gemv_wo_v3(
                L.wo, fa_out_, L.attn_post_conv,
                hist_base + (size_t)(2 * N_KV) * N_CONV_HIST,
                attn_res_add, buf_ffn_inp_, stream_, cfg_.wo_v3);
        } else if (FUSE_WO) {
            launch_soa_q8_gemv_wo_v2(
                L.wo, fa_out_, L.attn_post_conv,
                hist_base + (size_t)(2 * N_KV) * N_CONV_HIST,
                attn_res_add, buf_ffn_inp_, stream_, wo_raw);
        } else {
            launch_soa_q8_gemv_sconv_post_res(
                L.wo, fa_out_, L.attn_post_conv,
                hist_base + (size_t)(2 * N_KV) * N_CONV_HIST,
                attn_res_add, buf_ffn_inp_, stream_);
        }
    } else {
        run_proj(L.wo, fa_out_, wo_out_);
        launch_sconv_post_res(
            wo_out_, L.attn_post_conv,
            hist_base + (size_t)(2 * N_KV) * N_CONV_HIST,
            attn_res_add, buf_ffn_inp_, n_tokens, stream_);
    }

    if (stage_dump != nullptr && slot == stage_slot && stage_rows > 0) {
        HIP_CHECK(hipStreamSynchronize(stream_));
        if (FILE * fp = std::fopen(stage_dump, "ab")) {
            const int32_t hdr[2] = { stage_rows, cur_pos_ };
            std::fwrite(hdr, 4, 2, fp);
            std::fwrite("ffnin   ", 1, 8, fp);
            std::fwrite(buf_ffn_inp_, 4, (size_t)stage_rows * N_EMBD, fp);
            std::fclose(fp);
        }
    }

    // Verify: let the m-row router build the unique-expert table (NIB_VDEDUP_SEP=1 -> separate dedup launch).
    static const bool vdedup_sep = std::getenv("NIB_VDEDUP_SEP") != nullptr;
    bool vdedup_done = false;
    VDedupOut vdedup{d_verify_unique_, d_verify_mask_, d_verify_slot_, d_verify_w_,
                     d_verify_cnt_, d_verify_list_, d_num_unique_, d_vdedup_rows_};
    const VDedupOut * vdedup_ptr = (verify_m_ > 0 && !vdedup_sep && d_vdedup_rows_ != nullptr) ? &vdedup : nullptr;
    prof_mark((verify_m_ > 0 && std::getenv("NIB_VPROF_MOESPLIT")) ? 9 : 5);
    // 9. MoE block: depth mix -> optional loop ctrl -> fused ffn_norm+router+topk -> experts -> ffn_post_conv+residual
    if (!norm_router_done) {
        const int n_states = (int)blocks.size() + 1;
        const float * states[MAX_RES_BLOCKS];
        int idx = 0;
        for (int i = (int)blocks.size() - 1; i >= 0; --i) {
            states[idx++] = blocks[i];
        }
        states[idx++] = buf_ffn_inp_;

        if (n_tokens == 1 && messages == nullptr) {
            if (cfg_.b_v3 > 0) {
                launch_mix_ffn_norm_router_topk_decode_v3(
                    L.ffn_res_query, states, n_states,
                    L.ffn_norm, L.ffn_gate_inp, L.ffn_exp_probs_b,
                    x_norm_, topk_ids_, topk_w_,
                    buf_router_scratch_, stream_);
            } else if (FUSE_B) {
                launch_mix_ffn_norm_router_topk_decode_v2(
                    L.ffn_res_query, states, n_states,
                    L.ffn_norm, L.ffn_gate_inp, L.ffn_exp_probs_b,
                    x_norm_, topk_ids_, topk_w_,
                    buf_router_scratch_, stream_);
                if (const char * dp = std::getenv("INKLING_DUMP_XNORM")) {
                    HIP_CHECK(hipStreamSynchronize(stream_));
                    std::vector<float> tmp(N_EMBD);
                    HIP_CHECK(hipMemcpy(tmp.data(), x_norm_, N_EMBD * sizeof(float), hipMemcpyDeviceToHost));
                    int32_t tk[TOP_K];
                    HIP_CHECK(hipMemcpy(tk, topk_ids_, sizeof(tk), hipMemcpyDeviceToHost));
                    if (FILE * fp = std::fopen(dp, "ab")) {
                        std::fwrite(tmp.data(), 4, tmp.size(), fp);
                        std::fwrite(tk, 4, TOP_K, fp);
                        std::fclose(fp);
                    }
                }
            } else {
                launch_mix_ffn_norm_router_topk_decode(
                    L.ffn_res_query, states, n_states,
                    L.ffn_norm, L.ffn_gate_inp, L.ffn_exp_probs_b,
                    x_norm_, topk_ids_, topk_w_,
                    buf_router_scratch_, stream_);
            }
        } else if (verify_m_ > 0 && messages != nullptr) {
            // Step 8C: exact fused C for all verify rows in ONE launch (grid.y = row).
            const float * msg_ffn = messages + (size_t)LOOP_CTRL_FFN * N_EMBD;
            vdedup_done = launch_mix_ctrl_ffn_norm_router_topk_decode_v2_mrows(
                L.ffn_res_query, states, n_states,
                msg_ffn,
                loop->ctrl_down[LOOP_CTRL_FFN], loop->ctrl_gain[LOOP_CTRL_FFN],
                loop->ctrl_forget[LOOP_CTRL_FFN],
                L.ffn_norm, L.ffn_gate_inp, L.ffn_exp_probs_b,
                mixed_, ctrl_gate_,
                x_norm_, topk_ids_, topk_w_,
                buf_router_scratch_, n_tokens, stream_, vdedup_ptr);
            norm_router_done = true;
        } else if (n_tokens == 1 && messages != nullptr) {
            const float * msg_ffn = messages + (size_t)LOOP_CTRL_FFN * tok_embd_stride;
            if (cfg_.c_v3 > 0) {
                launch_mix_ctrl_ffn_norm_router_topk_decode_v3(
                    L.ffn_res_query, states, n_states, msg_ffn,
                    loop->ctrl_down[LOOP_CTRL_FFN],
                    loop->ctrl_gain[LOOP_CTRL_FFN],
                    loop->ctrl_forget[LOOP_CTRL_FFN],
                    L.ffn_norm, L.ffn_gate_inp, L.ffn_exp_probs_b,
                    mixed_, ctrl_gate_,
                    x_norm_, topk_ids_, topk_w_,
                    buf_router_scratch_, stream_);
            } else if (FUSE_C) {
                launch_mix_ctrl_ffn_norm_router_topk_decode_v2(
                    L.ffn_res_query, states, n_states,
                    msg_ffn,
                    loop->ctrl_down[LOOP_CTRL_FFN],
                    loop->ctrl_gain[LOOP_CTRL_FFN],
                    loop->ctrl_forget[LOOP_CTRL_FFN],
                    L.ffn_norm, L.ffn_gate_inp, L.ffn_exp_probs_b,
                    mixed_, ctrl_gate_,
                    x_norm_, topk_ids_, topk_w_,
                    buf_router_scratch_, stream_);
            } else {
                launch_mix_ctrl_down_decode(
                    L.ffn_res_query, states, n_states,
                    msg_ffn, loop->ctrl_down[LOOP_CTRL_FFN],
                    mixed_, ctrl_gate_, stream_);
                launch_ctrl_apply_ffn_norm_router_topk_decode(
                    mixed_, msg_ffn, ctrl_gate_,
                    loop->ctrl_gain[LOOP_CTRL_FFN], loop->ctrl_forget[LOOP_CTRL_FFN],
                    L.ffn_norm, L.ffn_gate_inp, L.ffn_exp_probs_b,
                    x_norm_, topk_ids_, topk_w_,
                    buf_router_scratch_, stream_);
            }
        } else if (verify_m_ > 0) {
            // Step 8C: exact fused B for all verify rows in ONE launch (grid.y =
            // row); the m-row kernel is the single-token decode kernel verbatim.
            vdedup_done = launch_mix_ffn_norm_router_topk_decode_v2_mrows(
                L.ffn_res_query, states, n_states,
                L.ffn_norm, L.ffn_gate_inp, L.ffn_exp_probs_b,
                x_norm_, topk_ids_, topk_w_,
                buf_router_scratch_, n_tokens, stream_, vdedup_ptr);
            norm_router_done = true;
        } else {
            launch_inkling_mix(L.ffn_res_query, 1, states, n_states, mixed_, n_tokens, stream_);
            layer_hash_extra(mixed_, (size_t)n_tokens * N_EMBD, 16);   // EXPERIMENT B0 (NIB_LAYER_HASH=2)
            const float * ffn_x = mixed_;
            if (messages != nullptr) {
                const float * msg_ffn = messages + (size_t)LOOP_CTRL_FFN * tok_embd_stride;
                layer_hash_extra(msg_ffn, (size_t)n_tokens * N_EMBD, 18);
                launch_inkling_ctrl(
                    ffn_x, msg_ffn,
                    loop->ctrl_down[LOOP_CTRL_FFN],
                    loop->ctrl_gain[LOOP_CTRL_FFN],
                    loop->ctrl_forget[LOOP_CTRL_FFN],
                    ctrl_gate_, buf_ctrl_[0], n_tokens, stream_);
                layer_hash_extra(ctrl_gate_, (size_t)n_tokens * LOOP_GATE_RANK, 19);
                if (std::getenv("NIB_CTRL_DUP")) {   // EXPERIMENT B0: recompute ctrl on identical inputs, fingerprint again
                    launch_inkling_ctrl(ffn_x, msg_ffn, loop->ctrl_down[LOOP_CTRL_FFN], loop->ctrl_gain[LOOP_CTRL_FFN],
                                        loop->ctrl_forget[LOOP_CTRL_FFN], ctrl_gate_, buf_ctrl_[0], n_tokens, stream_);
                    layer_hash_extra(ctrl_gate_, (size_t)n_tokens * LOOP_GATE_RANK, 20);
                }
                layer_hash_extra(buf_ctrl_[0], (size_t)n_tokens * N_EMBD, 17);
                ffn_x = buf_ctrl_[0];
            }
            launch_ffn_norm_router_topk(
                ffn_x, L.ffn_norm, L.ffn_gate_inp, L.ffn_exp_probs_b,
                x_norm_, topk_ids_, topk_w_, n_tokens, stream_, buf_router_scratch_);
        }
    }

    if (const char * dp = std::getenv("INKLING_DUMP_ROUTER")) {
        const int rows = (verify_m_ > 0) ? verify_m_ : 1;
        HIP_CHECK(hipStreamSynchronize(stream_));
        std::vector<float> xn((size_t)rows * N_EMBD);
        std::vector<int32_t> ti((size_t)rows * TOP_K);
        std::vector<float> tw((size_t)rows * TOP_K);
        HIP_CHECK(hipMemcpy(xn.data(), x_norm_, xn.size() * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(ti.data(), topk_ids_, ti.size() * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(tw.data(), topk_w_, tw.size() * 4, hipMemcpyDeviceToHost));
        if (FILE * fp = std::fopen(dp, "ab")) {
            const int hdr[3] = { slot, rows, cur_pos_ };
            std::fwrite(hdr, 4, 3, fp);
            std::fwrite(xn.data(), 4, xn.size(), fp);
            std::fwrite(ti.data(), 4, ti.size(), fp);
            std::fwrite(tw.data(), 4, tw.size(), fp);
            std::fclose(fp);
        }
    }
    float * ffn_hist = hist_base + (size_t)(2 * N_KV + N_EMBD) * N_CONV_HIST;
    // Step 8A: raw pre-conv FFN input for the verify rollback (see wo_raw).
    float * const ffn_raw = ((verify_mode_ || verify_m_ > 0) && !batch_slots_active_)
        ? (d_verify_raw_ + ((size_t)slot * MAX_VERIFY_TOKENS + (verify_mode_ ? verify_row_ : 0)) * N_SCONV_CHANNELS + 2 * N_KV + N_EMBD)
        : nullptr;
    if (verify_m_ > 0 && !batch_slots_active_ && std::getenv("INKLING_VROW_MOE") != nullptr) {
        // A/B fallback: the exact shipped per-row fused decode MoE + post-conv.
        for (int vr = 0; vr < n_tokens; ++vr) {
            if (L.is_nvfp4) {
                launch_moe_nvfp4_ship_fused192(L.gate_up_nvfp4, L.down_nvfp4,
                                               x_norm_ + (size_t)vr * N_EMBD,
                                               topk_ids_ + (size_t)vr * TOP_K,
                                               topk_w_ + (size_t)vr * TOP_K,
                                               buf_verify_act_, cur_out + (size_t)vr * N_EMBD, stream_,
                                               L.ffn_post_conv, ffn_hist, buf_ffn_inp_ + (size_t)vr * N_EMBD,
                                               buf_router_scratch_,
                                               (ffn_raw != nullptr) ? (ffn_raw + (size_t)vr * N_SCONV_CHANNELS) : nullptr);
            } else if (L.is_iq_moe) {
                launch_moe_iq_decode(L.gate_up_iq, L.down_iq,
                                     x_norm_ + (size_t)vr * N_EMBD,
                                     topk_ids_ + (size_t)vr * TOP_K,
                                     topk_w_ + (size_t)vr * TOP_K,
                                     buf_verify_act_, cur_out + (size_t)vr * N_EMBD, stream_,
                                     L.ffn_post_conv, ffn_hist, buf_ffn_inp_ + (size_t)vr * N_EMBD,
                                     (ffn_raw != nullptr) ? (ffn_raw + (size_t)vr * N_SCONV_CHANNELS) : nullptr);
            } else {
                launch_moe_q8_decode(L.gate_up_q8, L.down_q8,
                                     x_norm_ + (size_t)vr * N_EMBD,
                                     topk_ids_ + (size_t)vr * TOP_K,
                                     topk_w_ + (size_t)vr * TOP_K,
                                     buf_verify_act_, cur_out + (size_t)vr * N_EMBD, stream_,
                                     L.ffn_post_conv, ffn_hist, buf_ffn_inp_ + (size_t)vr * N_EMBD,
                                     (ffn_raw != nullptr) ? (ffn_raw + (size_t)vr * N_SCONV_CHANNELS) : nullptr);
            }
        }
    } else if (verify_m_ > 0) {
        // Step 8B: unique-expert batched MoE.  The dedup table is shared by every
        // layer (recomputed per layer from that layer's own topk_ids/topk_w).
        if (std::getenv("NIB_VPROF_MOESPLIT")) prof_mark(10);  // EXPERIMENT: (dedup) + gate_up
        if (!vdedup_done) launch_verify_moe_dedup(topk_ids_, topk_w_, n_tokens,
                                d_verify_unique_, d_verify_mask_, d_verify_slot_,
                                d_verify_w_, d_verify_cnt_, d_verify_list_,
                                d_num_unique_, stream_);
        if (L.is_nvfp4) {
            launch_verify_moe_gu_nvfp4(L.gate_up_nvfp4, x_norm_, N_EMBD,
                                       d_verify_unique_, d_verify_mask_, d_verify_slot_,
                                       d_verify_w_, d_verify_cnt_, d_verify_list_,
                                       d_num_unique_, n_tokens,
                                       buf_verify_act_, stream_);
            if (std::getenv("INKLING_MOE_CHECK") != nullptr && slot == 0) {
                HIP_CHECK(hipStreamSynchronize(stream_));
                launch_moe_nvfp4_gate_up_ship(L.gate_up_nvfp4, x_norm_, topk_ids_,
                                              buf_verify_act_ + 8 * N_FF_EXP, stream_);
                HIP_CHECK(hipStreamSynchronize(stream_));
                std::vector<float> a((size_t)TOP_K * N_FF_EXP), b((size_t)TOP_K * N_FF_EXP);
                HIP_CHECK(hipMemcpy(a.data(), buf_verify_act_, a.size() * 4, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(b.data(), buf_verify_act_ + 8 * N_FF_EXP, b.size() * 4, hipMemcpyDeviceToHost));
                double md = 0.0; int wi = -1;
                for (size_t i = 0; i < a.size(); ++i) {
                    const double d = std::fabs((double)a[i] - (double)b[i]);
                    if (d > md) { md = d; wi = (int)i; }
                }
                std::printf("[moe-check] act max |d| = %.6g at %d (slot %d row %d) mine=%.6f ref=%.6f\n",
                            md, wi, wi / N_FF_EXP, wi % N_FF_EXP, a[(size_t)wi], b[(size_t)wi]);
                std::fflush(stdout);
            }
            if (std::getenv("NIB_VPROF_MOESPLIT")) prof_mark(11);  // EXPERIMENT: dn + ffn_post
            launch_verify_moe_dn_nvfp4(L.down_nvfp4, buf_verify_act_,
                                       d_verify_unique_, d_verify_mask_, d_verify_slot_,
                                       d_verify_w_, d_verify_cnt_, d_verify_list_,
                                       d_num_unique_, n_tokens,
                                       buf_moe_slot_, stream_);
            if (std::getenv("INKLING_MOE_CHECK") != nullptr && slot == 0) {
                HIP_CHECK(hipStreamSynchronize(stream_));
                launch_moe_nvfp4_down_ship(L.down_nvfp4, buf_verify_act_, topk_ids_, topk_w_,
                                           buf_moe_out_, stream_, nullptr, nullptr, nullptr);
                HIP_CHECK(hipStreamSynchronize(stream_));
                std::vector<float> sl((size_t)TOP_K * N_EMBD), ref((size_t)N_EMBD);
                HIP_CHECK(hipMemcpy(sl.data(), buf_moe_slot_, sl.size() * 4, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(ref.data(), buf_moe_out_, ref.size() * 4, hipMemcpyDeviceToHost));
                double md = 0.0; int wi = -1;
                for (int i = 0; i < N_EMBD; ++i) {
                    const float s0 = sl[(size_t)0 * N_EMBD + i], s1 = sl[(size_t)1 * N_EMBD + i];
                    const float s2 = sl[(size_t)2 * N_EMBD + i], s3 = sl[(size_t)3 * N_EMBD + i];
                    const float s4 = sl[(size_t)4 * N_EMBD + i], s5 = sl[(size_t)5 * N_EMBD + i];
                    const float s6 = sl[(size_t)6 * N_EMBD + i], s7 = sl[(size_t)7 * N_EMBD + i];
                    const double d = std::fabs((double)(((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))) - (double)ref[(size_t)i]);
                    if (d > md) { md = d; wi = i; }
                }
                std::printf("[moe-check] down sum max |d| = %.6g at %d (ref=%.6f)\n", md, wi,
                            wi >= 0 ? ref[(size_t)wi] : 0.0f);
                for (int k = 0; k < TOP_K; ++k) {
                    std::printf("  slot %d: mine=%.6f\n", k,
                                sl[(size_t)k * N_EMBD + (wi < 0 ? 0 : wi)]);
                }
                std::fflush(stdout);
            }
        } else if (L.is_iq_moe) {
            launch_verify_moe_gu_iq(L.gate_up_iq, x_norm_, N_EMBD,
                                    d_verify_unique_, d_verify_mask_, d_verify_slot_,
                                    d_verify_w_, d_verify_cnt_, d_verify_list_,
                                    d_num_unique_, n_tokens,
                                    buf_verify_act_, stream_);
            launch_verify_moe_dn_iq(L.down_iq, buf_verify_act_,
                                    d_verify_unique_, d_verify_mask_, d_verify_slot_,
                                    d_verify_w_, d_verify_cnt_, d_verify_list_,
                                    d_num_unique_, n_tokens,
                                    buf_moe_slot_, stream_);
        } else {
            launch_verify_moe_gu_q8(L.gate_up_q8, x_norm_, N_EMBD,
                                    d_verify_unique_, d_verify_mask_, d_verify_slot_,
                                    d_verify_w_, d_verify_cnt_, d_verify_list_,
                                    d_num_unique_, n_tokens,
                                    buf_verify_act_, stream_);
            if (std::getenv("NIB_VPROF_MOESPLIT")) prof_mark(11);
            launch_verify_moe_dn_q8(L.down_q8, buf_verify_act_,
                                    d_verify_unique_, d_verify_mask_, d_verify_slot_,
                                    d_verify_w_, d_verify_cnt_, d_verify_list_,
                                    d_num_unique_, n_tokens,
                                    buf_moe_slot_, stream_);
        }
        if (d_vuniq_ != nullptr && graph_capturing_ && !batch_slots_active_)   // EXPERIMENT NIB_VUNIQ
            launch_verify_count_unique(d_num_unique_, d_vuniq_ + (size_t)(verify_m_ - 1) * N_LAYER_SLOTS + slot, stream_);
        if (batch_slots_active_) {
            BatchHistPtrs ffn_hists{};
            for (int r = 0; r < n_tokens; ++r) {
                ffn_hists.p[r] = slot_sconv_hist(batch_slot_ids_[r], slot) + (size_t)(2 * N_KV + N_EMBD) * N_CONV_HIST;
            }
            launch_batch_ffn_post(buf_moe_slot_, n_tokens, L.ffn_post_conv, ffn_hists,
                                  buf_ffn_inp_, cur_out, stream_);
        } else {
            launch_verify_ffn_post(buf_moe_slot_, n_tokens, L.ffn_post_conv, ffn_hist,
                                   buf_ffn_inp_, cur_out, ffn_raw, N_SCONV_CHANNELS, stream_);
        }
        if (vsync2) { HIP_CHECK(hipStreamSynchronize(stream_)); std::fprintf(stderr, "[v] slot=%d moe ok\n", slot); }
    } else if (n_tokens == 1 && L.is_nvfp4 && exp_moe_mode() == 9 && d_moe_ts_ != nullptr) {
        // EXPERIMENT (exact output): fused192 with in-kernel per-block stamps, bracketed by stamp kernels.
        unsigned long long * pp = d_moe_ts_ + (size_t)48 * 192 * 8;
        launch_prof_stamp(pp, slot, stream_);
        launch_moe_nvfp4_ship_fused192_ts(
            L.gate_up_nvfp4, L.down_nvfp4, x_norm_,
            topk_ids_, topk_w_, buf_moe_act_dec_, cur_out, stream_,
            L.ffn_post_conv, ffn_hist, buf_ffn_inp_, buf_router_scratch_, d_moe_ts_ + (size_t)slot * 192 * 8);
        launch_prof_stamp(pp, 48 + slot, stream_);
    } else if (n_tokens == 1 && L.is_nvfp4 && exp_moe_mode() >= 5 && exp_moe_mode() <= 7) {
        // EXPERIMENT (timing only): 5 = fused192 twice (2nd call sees warm I-cache/TLB/args),
        // 6 = probe over the same experts first (warm TLB + page walks, cold MoE code), then fused192,
        // 7 = probe only (same as mode 2 but keeps every other mode-0 kernel).
        if (exp_moe_mode() >= 6) {
            launch_moe_bw_probe(L.gate_up_nvfp4, L.down_nvfp4, topk_ids_,
                                reinterpret_cast<unsigned *>(buf_fa_tmp_o_), 192, stream_);
        }
        if (exp_moe_mode() <= 6) {
            const int ncall = (exp_moe_mode() == 5) ? 2 : 1;
            for (int c = 0; c < ncall; ++c) {
                launch_moe_nvfp4_ship_fused192(
                    L.gate_up_nvfp4, L.down_nvfp4, x_norm_,
                    topk_ids_, topk_w_, buf_moe_act_dec_, cur_out, stream_,
                    L.ffn_post_conv, ffn_hist, buf_ffn_inp_, buf_router_scratch_, ffn_raw);
            }
        }
    } else if (n_tokens == 1 && (exp_moe_mode() == 1 || exp_moe_mode() == 2 ||
                                 (exp_moe_mode() == 3 && !L.is_nvfp4) || (exp_moe_mode() == 4 && L.is_nvfp4))) {
        // EXPERIMENT modes 3 / 4: drop only the Q8 / only the NVFP4 MoE layers (timing only).
        // EXPERIMENT (timing only, wrong output): NIB_EXP_MOE=1 drops the decode MoE kernels from the
        // graph; =2 replaces the NVFP4 MoE with a pure streaming read of the same 35.8 MB.
        if (exp_moe_mode() == 2 && L.is_nvfp4) {
            launch_moe_bw_probe(L.gate_up_nvfp4, L.down_nvfp4, topk_ids_,
                                reinterpret_cast<unsigned *>(buf_fa_tmp_o_), 192, stream_);
        }
    } else if (n_tokens == 1) {
        // Step 7F: per-stage v3 A/B switches.  Each of gate_up / down is
        // independently selectable (so a single stage can be measured against
        // the shipped kernel with everything else fixed); the fused path
        // replaces both stages plus one graph node per MoE layer.
        if (L.is_nvfp4) {
            if (cfg_.fdot2_moe == 4) {
                launch_moe_nvfp4_fdot2_split(
                    L.gate_up_nvfp4, L.down_nvfp4, x_norm_,
                    topk_ids_, topk_w_, buf_moe_act_dec_, cur_out, stream_,
                    L.ffn_post_conv, ffn_hist, buf_ffn_inp_);
            } else if (cfg_.fdot2_moe == 2) {
                launch_moe_nvfp4_fdot2_fused288(
                    L.gate_up_nvfp4, L.down_nvfp4, x_norm_,
                    topk_ids_, topk_w_, buf_moe_act_dec_, cur_out, stream_,
                    L.ffn_post_conv, ffn_hist, buf_ffn_inp_, buf_router_scratch_);
            } else if (cfg_.fdot2_moe == 1) {
                launch_moe_nvfp4_fdot2_fused(
                    L.gate_up_nvfp4, L.down_nvfp4, x_norm_,
                    topk_ids_, topk_w_, buf_moe_act_dec_, cur_out, stream_,
                    L.ffn_post_conv, ffn_hist, buf_ffn_inp_, buf_router_scratch_);
            } else if (cfg_.moe_ship_fused == 1) {
                launch_moe_nvfp4_ship_fused(
                    L.gate_up_nvfp4, L.down_nvfp4, x_norm_,
                    topk_ids_, topk_w_, buf_moe_act_dec_, cur_out, stream_,
                    L.ffn_post_conv, ffn_hist, buf_ffn_inp_, buf_router_scratch_, ffn_raw);
            } else if (cfg_.moe_ship_fused == 5) {
                launch_moe_nvfp4_ship_fused192_rpf(
                    L.gate_up_nvfp4, L.down_nvfp4, x_norm_,
                    topk_ids_, topk_w_, buf_moe_act_dec_, cur_out, stream_,
                    L.ffn_post_conv, ffn_hist, buf_ffn_inp_, buf_router_scratch_, ffn_raw);
            } else if (cfg_.moe_ship_fused == 4) {
                launch_moe_nvfp4_ship_fused192_epl(
                    L.gate_up_nvfp4, L.down_nvfp4, x_norm_,
                    topk_ids_, topk_w_, buf_moe_act_dec_, cur_out, stream_,
                    L.ffn_post_conv, ffn_hist, buf_ffn_inp_, buf_router_scratch_, ffn_raw);
            } else if (cfg_.moe_ship_fused == 3) {
                launch_moe_nvfp4_ship_fused192_dp(
                    L.gate_up_nvfp4, L.down_nvfp4, x_norm_,
                    topk_ids_, topk_w_, buf_moe_act_dec_, cur_out, stream_,
                    L.ffn_post_conv, ffn_hist, buf_ffn_inp_, buf_router_scratch_, ffn_raw);
            } else if (cfg_.moe_ship_fused == 2) {
                launch_moe_nvfp4_ship_fused192(
                    L.gate_up_nvfp4, L.down_nvfp4, x_norm_,
                    topk_ids_, topk_w_, buf_moe_act_dec_, cur_out, stream_,
                    L.ffn_post_conv, ffn_hist, buf_ffn_inp_, buf_router_scratch_, ffn_raw);
            } else if (cfg_.moe_fused_v3 >= 0) {
                launch_moe_nvfp4_fused_v3(
                    L.gate_up_nvfp4, L.down_nvfp4, x_norm_,
                    topk_ids_, topk_w_, buf_moe_act_dec_, cur_out, stream_,
                    L.ffn_post_conv, ffn_hist, buf_ffn_inp_,
                    buf_router_scratch_, cfg_.moe_fused_v3);
            } else if (cfg_.moe_gu_v3 >= 0 || cfg_.moe_dn_v3 >= 0) {
                if (cfg_.moe_gu_v3 >= 0) {
                    launch_moe_nvfp4_gate_up_v3(
                        L.gate_up_nvfp4, x_norm_, topk_ids_,
                        buf_moe_act_dec_, stream_, cfg_.moe_gu_v3);
                } else {
                    launch_moe_nvfp4_gate_up_ship(
                        L.gate_up_nvfp4, x_norm_, topk_ids_,
                        buf_moe_act_dec_, stream_);
                }
                if (cfg_.moe_dn_v3 >= 0) {
                    launch_moe_nvfp4_down_v3(
                        L.down_nvfp4, buf_moe_act_dec_, topk_ids_, topk_w_,
                        cur_out, stream_, L.ffn_post_conv, ffn_hist, buf_ffn_inp_,
                        cfg_.moe_dn_v3);
                } else {
                    launch_moe_nvfp4_down_ship(
                        L.down_nvfp4, buf_moe_act_dec_, topk_ids_, topk_w_,
                        cur_out, stream_, L.ffn_post_conv, ffn_hist, buf_ffn_inp_);
                }
            } else if (FUSE_MOE) {
                launch_moe_nvfp4_decode_v2(
                    L.gate_up_nvfp4, L.down_nvfp4, x_norm_,
                    topk_ids_, topk_w_, buf_moe_act_dec_, cur_out, stream_,
                    L.ffn_post_conv, ffn_hist, buf_ffn_inp_);
            } else {
                launch_moe_nvfp4_decode(
                    L.gate_up_nvfp4, L.down_nvfp4, x_norm_,
                    topk_ids_, topk_w_, buf_moe_act_dec_, cur_out, stream_,
                    L.ffn_post_conv, ffn_hist, buf_ffn_inp_);
            }
        } else if (L.is_iq_moe) {
            launch_moe_iq_decode(
                L.gate_up_iq, L.down_iq, x_norm_,
                topk_ids_, topk_w_, buf_moe_act_dec_, cur_out, stream_,
                L.ffn_post_conv, ffn_hist, buf_ffn_inp_, ffn_raw);
        } else {
            if (cfg_.fdot2_q8moe == 1) {
                launch_moe_q8_fdot2_fused(
                    L.gate_up_q8, L.down_q8, x_norm_,
                    topk_ids_, topk_w_, buf_moe_act_dec_, cur_out, stream_,
                    L.ffn_post_conv, ffn_hist, buf_ffn_inp_, buf_router_scratch_);
            } else if (cfg_.moe_q8_fused == 1) {
                launch_moe_q8_ship_fused(
                    L.gate_up_q8, L.down_q8, x_norm_,
                    topk_ids_, topk_w_, buf_moe_act_dec_, cur_out, stream_,
                    L.ffn_post_conv, ffn_hist, buf_ffn_inp_, buf_router_scratch_);
            } else if (cfg_.moe_fused_v3 >= 0) {
                launch_moe_q8_fused_v3(
                    L.gate_up_q8, L.down_q8, x_norm_,
                    topk_ids_, topk_w_, buf_moe_act_dec_, cur_out, stream_,
                    L.ffn_post_conv, ffn_hist, buf_ffn_inp_,
                    buf_router_scratch_, cfg_.moe_fused_v3);
            } else if (cfg_.moe_gu_v3 >= 0 || cfg_.moe_dn_v3 >= 0) {
                // SHIP/SHIP3 are NVFP4-only gate_up variants; the Q8 stage keeps
                // the shipped kernel so a NVFP4 gate_up A/B leaves Q8 untouched.
                if (cfg_.moe_gu_v3 >= 0 && cfg_.moe_gu_v3 <= MOE_V3_CACHE) {
                    launch_moe_q8_gate_up_v3(
                        L.gate_up_q8, x_norm_, topk_ids_,
                        buf_moe_act_dec_, stream_, cfg_.moe_gu_v3);
                } else {
                    launch_moe_q8_gate_up_ship(
                        L.gate_up_q8, x_norm_, topk_ids_,
                        buf_moe_act_dec_, stream_);
                }
                if (cfg_.moe_dn_v3 >= 0) {
                    launch_moe_q8_down_v3(
                        L.down_q8, buf_moe_act_dec_, topk_ids_, topk_w_,
                        cur_out, stream_, L.ffn_post_conv, ffn_hist, buf_ffn_inp_,
                        cfg_.moe_dn_v3);
                } else {
                    launch_moe_q8_down_ship(
                        L.down_q8, buf_moe_act_dec_, topk_ids_, topk_w_,
                        cur_out, stream_, L.ffn_post_conv, ffn_hist, buf_ffn_inp_);
                }
            } else {
                launch_moe_q8_decode(
                    L.gate_up_q8, L.down_q8, x_norm_,
                    topk_ids_, topk_w_, buf_moe_act_dec_, cur_out, stream_,
                    L.ffn_post_conv, ffn_hist, buf_ffn_inp_, ffn_raw);
            }
        }
    } else {
        if (L.is_nvfp4 && fp8_moe_prefill_ && n_tokens > cfg_.fp8_min_m) {
            launch_moe_nvfp4_prefill_fp8_wmma(
                L.gate_up_nvfp4, L.down_nvfp4, x_norm_,
                topk_ids_, topk_w_, moe_scratch_, cur_out, n_tokens, stream_,
                L.ffn_post_conv, ffn_hist, buf_ffn_inp_, cfg_.prefill_ubatch);
        } else if (L.is_nvfp4) {
            launch_moe_nvfp4_prefill_wmma(
                L.gate_up_nvfp4, L.down_nvfp4, x_norm_,
                topk_ids_, topk_w_, moe_scratch_, cur_out, n_tokens, stream_,
                L.ffn_post_conv, ffn_hist, buf_ffn_inp_);
        } else if (L.is_iq_moe && fp8_moe_prefill_ && n_tokens > cfg_.fp8_min_m) {
            launch_moe_iq_prefill_fp8_wmma(
                L.gate_up_iq, L.down_iq, x_norm_,
                topk_ids_, topk_w_, moe_scratch_, cur_out, n_tokens, stream_,
                L.ffn_post_conv, ffn_hist, buf_ffn_inp_, cfg_.prefill_ubatch);
        } else if (L.is_iq_moe) {
            launch_moe_iq_prefill_wmma(
                L.gate_up_iq, L.down_iq, x_norm_,
                topk_ids_, topk_w_, moe_scratch_, cur_out, n_tokens, stream_,
                L.ffn_post_conv, ffn_hist, buf_ffn_inp_, cfg_.prefill_ubatch);
        } else {
            launch_moe_q8_prefill_wmma(
                L.gate_up_q8, L.down_q8, x_norm_,
                topk_ids_, topk_w_, moe_scratch_, cur_out, n_tokens, stream_,
                L.ffn_post_conv, ffn_hist, buf_ffn_inp_);
        }
    }
    prof_mark(6);
}

bool InklingEngine::set_fp8_prefill(int32_t mode) {
    fp8_moe_prefill_ = false;
    cfg_.fp8_prefill = FP8_PREFILL_OFF;
    if (mode == FP8_PREFILL_OFF) {
        return true;
    }
    if (mode != FP8_PREFILL_MOE) {
        std::fprintf(stderr, "[nib] WARNING: unknown FP8 prefill mode %d; FP8 prefill disabled\n", (int)mode);
        return false;
    }
    if (cfg_.prefill_ubatch > FP8_MAX_UBATCH) {
        std::fprintf(stderr, "[nib] WARNING: FP8 prefill supports --ubatch <= %d (got %d); FP8 prefill disabled\n",
                     FP8_MAX_UBATCH, cfg_.prefill_ubatch);
        return false;
    }
    if (!rdna4_fp8_prefill_supported()) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            if (rdna4_fp8_prefill_built()) {
                std::fprintf(stderr, "[nib] WARNING: FP8 prefill needs an RDNA4 (gfx1200/gfx1201) GPU, this one is %s; "
                                     "FP8 prefill disabled\n", nib_device_info().gcn_arch);
            } else {
                std::fprintf(stderr, "[nib] WARNING: this binary was built without a gfx1200/gfx1201 target; "
                                     "FP8 prefill disabled\n");
            }
        }
        return false;
    }
    cfg_.fp8_prefill = mode;
    fp8_moe_prefill_ = true;
    return true;
}

void InklingEngine::record_forward_pass(
        int n_tokens, int pos_start, const StepMeta * d_meta, bool compute_all_logits,
        const float * d_raw_embeds, int row_slot, bool skip_head) {
    prof_mark(6);
    struct ProfFlush { InklingEngine * e; ~ProfFlush() { e->prof_flush(); } } prof_flush_guard{this};
    // Step 8A: `row_slot` shifts every per-token activation buffer by that row of
    // [MAX_UBATCH, ...] so `m` speculative verify rows can keep their own state
    // while every launch is the exact single-token decode kernel (row_slot == 0
    // in the non-MTP path: every offset below is a no-op).
    const size_t o_embd = (size_t)row_slot * N_EMBD;
    const size_t o_mix  = (size_t)row_slot * 4 * N_EMBD;
    // 1. Input embedding -> buf_blk0_ (preserved because il=0 pushes it to blocks!)
    // IMPORTANT: raw image embeddings MUST bypass tok_norm (per llama.cpp/src/models/inkling2.cpp).
    if (d_raw_embeds != nullptr) {
        HIP_CHECK(hipMemcpyAsync(
            buf_blk0_ + o_embd, d_raw_embeds,
            (size_t)n_tokens * N_EMBD * sizeof(float),
            hipMemcpyDeviceToDevice, stream_));
    } else {
        // Step 8B: the batched verify gathers every row's token id into
        // d_token_ids_ (d_meta->token_id is only for the single-token path).
        launch_embed_norm(weights_.tok_embd, weights_.tok_norm, d_token_ids_,
                          (verify_m_ > 0) ? nullptr : d_meta, buf_blk0_ + o_embd, n_tokens, stream_);
    }

    const bool dbg_sync = std::getenv("INKLING_DEBUG_SYNC") != nullptr && !graph_capturing_;

    std::vector<const float *> blocks;
    blocks.reserve(8);

    // Prelude layers 0..5:
    //   il=0 reads buf_blk0_ (pushed to blocks), writes buf_a_
    //   il=1..4 ping-pong buf_a_ <-> buf_b_
    //   il=5 writes buf_prelude_ (preserved across all 3 loop passes!)
    const float * cur = buf_blk0_ + o_embd;
    for (int il = 0; il < LOOP_START; ++il) {
        float * dst = (il == LOOP_START - 1) ? (buf_prelude_ + o_embd)
                    : ((cur == buf_a_ + o_embd) ? (buf_b_ + o_embd) : (buf_a_ + o_embd));
        record_layer(il, il, cur, dst, blocks, nullptr, nullptr, n_tokens, pos_start, d_meta,
                     /*attn_already_mixed=*/false, nullptr, 0, nullptr, 0, row_slot);
        cur = dst;
        if (dbg_sync) { HIP_CHECK(hipStreamSynchronize(stream_)); std::fprintf(stderr, "[dbg] prelude il=%d ok\n", il); }
    }

    const float * prelude = cur; // == buf_prelude_
    const auto prelude_blocks = blocks; // [buf_blk0_]

    // 3 Looped Passes over physical layers 6..17
    for (int pass = 0; pass < LOOP_COUNT; ++pass) {
        std::vector<const float *> bank;
        const float * bank_out = nullptr;
        if (pass > 0) {
            bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
            bank_out = cur;
            cur = prelude;
            blocks = prelude_blocks;
        }

        for (int ip = LOOP_START; ip < LOOP_END; ++ip) {
            const int slot = (pass == 0) ? ip : (N_LAYER_PHYS + (pass - 1) * LOOP_CORE_LEN + (ip - LOOP_START));

            // Select non-aliasing destination buffer:
            //   - When ip == 6:  cur_in will be pushed to blocks! For pass 0..2, cur_in is buf_prelude_ (safe!),
            //     wait: at ip==6, inpSA == buf_prelude_, which is never overwritten!
            //   - When ip == 11: write into buf_pass_b12_[pass] so at ip==12 inpSA is preserved in buf_pass_b12_[pass]!
            //   - When ip == 17: for pass 0,1 write into buf_pass_out_[pass] (preserved as bank_out for next pass!);
            //     for pass 2 write into buf_b18_ (so at il==18 inpSA is preserved in buf_b18_!).
            float * dst = nullptr;
            if (ip == 11) {
                dst = buf_pass_b12_[pass] + o_embd;
            } else if (ip == LOOP_END - 1) {
                dst = (pass < LOOP_COUNT - 1) ? (buf_pass_out_[pass] + o_embd) : (buf_b18_ + o_embd);
            } else {
                dst = (cur == buf_a_ + o_embd) ? (buf_b_ + o_embd) : (buf_a_ + o_embd);
            }

            if (pass == 0) {
                record_layer(slot, ip, cur, dst, blocks, nullptr, nullptr, n_tokens, pos_start, d_meta,
                             /*attn_already_mixed=*/false, nullptr, 0, nullptr, 0, row_slot);
            } else {
                const auto & loop = weights_.loop[ip - LOOP_START];
                const auto & L    = weights_.layers[ip];
                // Compute cross-pass messages AND attn_mix in ONE parallel launch!
                const int n_msg_states = (int)bank.size() + 1;
                const float * msg_states[MAX_RES_BLOCKS];
                int idx = 0;
                for (int i = (int)bank.size() - 1; i >= 0; --i) {
                    msg_states[idx++] = bank[i];
                }
                msg_states[idx++] = bank_out;

                if (L.attn_res_query != nullptr) {
                    const int n_attn_q = L.is_swa ? 1 : 3;
                    const float * w_norm3[3] = {
                        L.is_swa ? L.attn_norm : L.attn_q_inp_norm,
                        L.is_swa ? L.attn_norm : L.attn_k_inp_norm,
                        L.is_swa ? L.attn_norm : L.attn_v_inp_norm
                    };

                    const int n_cur_states = (int)blocks.size() + 1;
                    const float * cur_states[MAX_RES_BLOCKS];
                    int cidx = 0;
                    for (int i = (int)blocks.size() - 1; i >= 0; --i) {
                        cur_states[cidx++] = blocks[i];
                    }
                    cur_states[cidx++] = cur;
                    if (FUSE_A && n_tokens == 1 && d_meta != nullptr) {
                        // A launches the dual mix itself; the split mix_dual is skipped.
                        record_layer(slot, ip, cur, dst, blocks, buf_messages_ + o_mix, &loop,
                                     n_tokens, pos_start, d_meta, /*attn_already_mixed=*/false,
                                     msg_states, n_msg_states, cur_states, n_cur_states, row_slot);
                    } else if (verify_m_ > 0) {
                        // Step 8C: ONE m-row launch of the exact fused A (grid.y =
                        // row); the ctrl step inside record_layer is then skipped
                        // (attn_already_mixed = true).
                        float * on3[3] = { buf_norm_[0], buf_norm_[1], buf_norm_[2] };
                        launch_mix_dual_ctrl_qkv3_norm_decode_mrows(
                            loop.msg_query, LOOP_CTRL_COUNT, msg_states, n_msg_states,
                            buf_verify_msg_,
                            L.attn_res_query, n_attn_q, cur_states, n_cur_states,
                            buf_verify_mixed_,
                            loop.ctrl_down, loop.ctrl_gain, loop.ctrl_forget, w_norm3,
                            buf_verify_gate_, on3,
                            RMS_EPS, stream_, buf_router_scratch_, n_tokens);
                        record_layer(slot, ip, cur, dst, blocks, buf_verify_msg_, &loop, n_tokens, pos_start, d_meta,
                                     /*attn_already_mixed=*/true, nullptr, 0, nullptr, 0, row_slot);
                    } else {
                        launch_inkling_mix_dual(
                            loop.msg_query, LOOP_CTRL_COUNT, msg_states, n_msg_states, buf_messages_ + o_mix,
                            L.attn_res_query, n_attn_q, cur_states, n_cur_states, buf_mixed_ + o_mix,
                            n_tokens, stream_);
                        record_layer(slot, ip, cur, dst, blocks, buf_messages_ + o_mix, &loop, n_tokens, pos_start, d_meta, /*attn_already_mixed=*/true,
                                     nullptr, 0, nullptr, 0, row_slot);
                    }
                } else {
                    launch_inkling_mix(loop.msg_query, LOOP_CTRL_COUNT, msg_states, n_msg_states, buf_messages_ + o_mix, n_tokens, stream_);
                    record_layer(slot, ip, cur, dst, blocks, buf_messages_ + o_mix, &loop, n_tokens, pos_start, d_meta, /*attn_already_mixed=*/false,
                                 nullptr, 0, nullptr, 0, row_slot);
                }
            }
            cur = dst;
            if (dbg_sync) { HIP_CHECK(hipStreamSynchronize(stream_)); std::fprintf(stderr, "[dbg] pass=%d ip=%d slot=%d ok\n", pass, ip, slot); }
        }
    }

    // Post-loop layers 18..23 (at il=18, cur == buf_b18_ which is pushed to blocks and never overwritten!)
    for (int il = LOOP_END; il < N_LAYER_PHYS; ++il) {
        float * dst = (cur == buf_a_ + o_embd) ? (buf_b_ + o_embd) : (buf_a_ + o_embd);
        record_layer(il, il, cur, dst, blocks, nullptr, nullptr, n_tokens, pos_start, d_meta,
                     /*attn_already_mixed=*/false, nullptr, 0, nullptr, 0, row_slot);
        cur = dst;
        if (dbg_sync) { HIP_CHECK(hipStreamSynchronize(stream_)); std::fprintf(stderr, "[dbg] post il=%d ok\n", il); }
    }

    // Final output mix + RMSNorm + lm_head + softcap
    {
        const int n_states = (int)blocks.size() + 1;
        const float * states[MAX_RES_BLOCKS];
        int idx = 0;
        for (int i = (int)blocks.size() - 1; i >= 0; --i) {
            states[idx++] = blocks[i];
        }
        states[idx++] = cur;
        const float * out_norms[1] = { weights_.output_norm };
        if (cfg_.mix_fast > 0 && n_tokens == 1) {
            launch_mix_rms_norm_2304_fast(weights_.output_res_q, 1, states, n_states, out_norms,
                                          buf_x_norm_ + o_embd, RMS_EPS, stream_);
        } else {
            launch_inkling_mix_rms_norm(weights_.output_res_q, 1, states, n_states, out_norms, buf_x_norm_ + o_embd, n_tokens, RMS_EPS, stream_);
        }
    }

    // Step 8A: tap 3 = the final normed hidden (right before lm_head).
    if (d_taps_ != nullptr && mtp_io_ && !batch_slots_active_ && active_slot_ == 0) {
        launch_mtp_capture_tap(buf_x_norm_ + o_embd, d_taps_ + (size_t)row_slot * 4 * N_EMBD, n_tokens, /*tap=*/3, stream_);
    }

    if (skip_head) {
        return; // speculative verify finishes all rows with one batched lm_head
    }

    if (n_tokens == 1) {
        if (cfg_.fdot2_lm > 0 && d_meta != nullptr) {
            launch_soa_q8_gemv_fdot2(weights_.lm_head, buf_x_norm_ + o_embd, buf_logits_, stream_, 0);
        } else {
            launch_soa_q8_gemv(weights_.lm_head, buf_x_norm_ + o_embd, buf_logits_, stream_);
        }
        if (d_meta != nullptr) {
            // In-graph deterministic meta advance: lets N captured-graph executions chain
            // back-to-back with zero host round-trips (single sync for the whole batch).
            launch_logit_softcap_argmax_advance(
                buf_logits_, VOCAB_UNPADDED, LOGIT_SOFTCAP, d_argmax_id_, buf_router_scratch_,
                const_cast<StepMeta *>(d_meta), d_tau_tab_, cfg_.swa_cap,
                d_tok_hist_, tok_hist_cap_, stream_);
        } else {
            launch_logit_softcap_argmax(buf_logits_, VOCAB_UNPADDED, LOGIT_SOFTCAP, d_argmax_id_, buf_router_scratch_, stream_);
        }
    } else if (compute_all_logits) {
        launch_soa_q8_gemm_wmma(weights_.lm_head, buf_x_norm_ + o_embd, buf_logits_, n_tokens, stream_);
        launch_logit_softcap(buf_logits_, n_tokens, VOCAB_UNPADDED, LOGIT_SOFTCAP, stream_);
    } else {
        // Only compute logits for the last token in the prefill chunk!
        const float * last_x = buf_x_norm_ + o_embd + (size_t)(n_tokens - 1) * N_EMBD;
        launch_soa_q8_gemv(weights_.lm_head, last_x, buf_logits_, stream_);
        launch_logit_softcap_argmax(buf_logits_, VOCAB_UNPADDED, LOGIT_SOFTCAP, d_argmax_id_, buf_router_scratch_, stream_);
    }
}


static inline StepMeta make_step_meta(int32_t token_id, int32_t pos, int32_t swa_cap);

// ============================================================================
// Step 8A: DSpark MTP support — tap capture, speculative verify, exact rollback
// ============================================================================
bool InklingEngine::enable_mtp_io() {
    if (mtp_io_) return true;
    d_taps_        = alloc_gpu<uint16_t>((size_t)cfg_.prefill_ubatch * 4 * N_EMBD,  state_allocs_, total_vram_bytes_, stream_);
    d_verify_raw_  = alloc_gpu<float>((size_t)N_LAYER_SLOTS * MAX_VERIFY_TOKENS * N_SCONV_CHANNELS,
                                      state_allocs_, total_vram_bytes_, stream_);
    d_hist_bak_    = alloc_gpu<float>((size_t)N_LAYER_SLOTS * N_SCONV_CHANNELS * N_CONV_HIST,
                                      state_allocs_, total_vram_bytes_, stream_);
    float ** d_hist_ptrs = alloc_gpu<float *>(N_LAYER_SLOTS, state_allocs_, total_vram_bytes_, stream_);
    d_hist_ptrs_ = d_hist_ptrs;
    {
        std::vector<float *> hp((size_t)N_LAYER_SLOTS);
        for (int s = 0; s < N_LAYER_SLOTS; ++s) hp[(size_t)s] = sconv_slots_[s].hist;
        HIP_CHECK(hipMemcpy(d_hist_ptrs, hp.data(), hp.size() * sizeof(float *), hipMemcpyHostToDevice));
    }
    d_verify_topk_vals_ = alloc_gpu<float>((size_t)MAX_VERIFY_TOKENS * MTP_VERIFY_TOPK, state_allocs_, total_vram_bytes_, stream_);
    d_verify_topk_ids_  = alloc_gpu<int32_t>((size_t)MAX_VERIFY_TOKENS * MTP_VERIFY_TOPK, state_allocs_, total_vram_bytes_, stream_);
    d_verify_stats_     = alloc_gpu<float>((size_t)MAX_VERIFY_TOKENS * 2, state_allocs_, total_vram_bytes_, stream_);
    HIP_CHECK(hipHostMalloc(&h_verify_topk_vals_, (size_t)MAX_VERIFY_TOKENS * MTP_VERIFY_TOPK * sizeof(float)));
    HIP_CHECK(hipHostMalloc(&h_verify_topk_ids_,  (size_t)MAX_VERIFY_TOKENS * MTP_VERIFY_TOPK * sizeof(int32_t)));
    HIP_CHECK(hipHostMalloc(&h_verify_stats_,     (size_t)MAX_VERIFY_TOKENS * 2 * sizeof(float)));
    // Shared batched-verify / multi-slot decode scratch (idempotent if n_slots > 1 already allocated it)
    alloc_batch_scratch();
    HIP_CHECK(hipStreamSynchronize(stream_));
    mtp_io_ = true;
    std::printf("[InklingEngine] MTP I/O enabled: taps=%.1f MiB verify_raw=%.1f MiB hist_bak=%.1f MiB\n",
                (double)((size_t)cfg_.prefill_ubatch * 4 * N_EMBD * 2) / 1048576.0,
                (double)((size_t)N_LAYER_SLOTS * MAX_VERIFY_TOKENS * N_SCONV_CHANNELS * 4) / 1048576.0,
                (double)((size_t)N_LAYER_SLOTS * N_SCONV_CHANNELS * N_CONV_HIST * 4) / 1048576.0);
    std::fflush(stdout);
    return true;
}

void InklingEngine::set_tap_hook(std::function<void(const uint16_t *, const int32_t *, int, int)> hook) {
    tap_hook_ = std::move(hook);
}

void InklingEngine::clear_tap_hook() { tap_hook_ = nullptr; }

// ============================================================================
// Step 8B: m-token batched verify.  ONE weight stream per matrix / expert for
// all m rows, exact per-row arithmetic (same kernels or bit-identical copies of
// the decode ones), all state (positions, KV writes, shortconv) driven by
// d_verify_meta_[0..m-1] so the whole pass is a static HIP graph.
// ============================================================================
void InklingEngine::record_verify_pass(int m) {
    const bool vsync = std::getenv("INKLING_VERIFY_SYNC") != nullptr;
    verify_m_ = m;
    // 1. embed the m verify rows from d_verify_meta_[r].token_id
    launch_verify_gather_tokens(d_verify_meta_, d_token_ids_, m, stream_);
    // 2. the exact decode layer stack with n_tokens = m (per-row meta drives
    //    positions, RoPE, KV writes, tau and the attention windows)
    if (vsync) { HIP_CHECK(hipStreamSynchronize(stream_)); std::fprintf(stderr, "[verify] gather+embed ok\n"); }
    record_forward_pass(m, /*pos_start=*/0, d_verify_meta_, /*compute_all_logits=*/false,
                        /*d_raw_embeds=*/nullptr, /*row_slot=*/0, /*skip_head=*/true);
    verify_m_ = 0;
    if (vsync) { HIP_CHECK(hipStreamSynchronize(stream_)); std::fprintf(stderr, "[verify] layers ok\n"); }
    if (const char * dp = std::getenv("INKLING_DUMP_HID")) {
        HIP_CHECK(hipStreamSynchronize(stream_));
        std::vector<float> h((size_t)m * N_EMBD);
        HIP_CHECK(hipMemcpy(h.data(), buf_x_norm_, h.size() * 4, hipMemcpyDeviceToHost));
        if (FILE * fp = std::fopen(dp, "ab")) {
            std::fwrite(h.data(), 4, h.size(), fp);
            std::fclose(fp);
        }
    }
    // 3. one m-row lm_head weight stream + per-row softcapped argmax
    // EXPERIMENT (NIB_VPROF + NIB_VPROF_TAIL): re-use phases unused in verify -> "sparse_sel" = lm_head, "moe" = argmax
    static const bool vtail = std::getenv("NIB_VPROF_TAIL") != nullptr;
    if (vtail) prof_mark(8);
    launch_soa_q8_gemv_fdot2_mrows(weights_.lm_head, buf_x_norm_, buf_logits_, m, stream_, 0);
    if (vtail) prof_mark(5);
    for (int r = 0; r < m; ++r) {
        launch_logit_softcap_argmax(buf_logits_ + (size_t)r * VOCAB_UNPADDED, VOCAB_UNPADDED,
                                    LOGIT_SOFTCAP, d_target_ + r, buf_router_scratch_, stream_);
    }
}

void InklingEngine::capture_verify_graph(int idx, int m) {
    if (idx < 0 || idx >= MAX_VERIFY_TOKENS || verify_graph_ready_[idx]) return;
    HIP_CHECK(hipStreamSynchronize(stream_));
    hipGraph_t g = nullptr;
    static const bool vprof = std::getenv("NIB_VPROF") != nullptr;   // EXPERIMENT: stamp this verify graph
    if (std::getenv("NIB_VUNIQ") != nullptr && d_vuniq_ == nullptr) {
        HIP_CHECK(hipMalloc(&d_vuniq_, (size_t)MAX_VERIFY_TOKENS * N_LAYER_SLOTS * sizeof(unsigned)));
        HIP_CHECK(hipMemset(d_vuniq_, 0, (size_t)MAX_VERIFY_TOKENS * N_LAYER_SLOTS * sizeof(unsigned)));
    }
    unsigned long long * saved_ts = d_prof_ts_;
    const int saved_on = prof_on_;
    if (vprof) {
        if (d_vprof_ts_[idx] == nullptr) HIP_CHECK(hipMalloc(&d_vprof_ts_[idx], 1024 * sizeof(unsigned long long)));
        if (prof_clk_khz_ <= 0.0) {
            int khz = 0;
            HIP_CHECK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0));
            prof_clk_khz_ = (khz > 0) ? (double)khz : 100000.0;
        }
        d_prof_ts_ = d_vprof_ts_[idx]; prof_on_ = 1; prof_capture_ = true;
        prof_gphase_.clear(); prof_gslot_.clear();
    }
    HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal));
    graph_capturing_ = true;
    if (vprof) prof_mark(6);    // graph head (gather + embed counted as "other")
    record_verify_pass(m);
    if (vprof) prof_mark(6);    // graph tail
    graph_capturing_ = false;
    HIP_CHECK(hipStreamEndCapture(stream_, &g));
    if (vprof) {
        vprof_gphase_[idx] = prof_gphase_;
        prof_gphase_.clear(); prof_gslot_.clear();
        d_prof_ts_ = saved_ts; prof_on_ = saved_on; prof_capture_ = false;
    }
    exp_graph_surgery(g, stream_, m);
    HIP_CHECK(hipGraphInstantiate(&verify_graph_exec_[idx], g, nullptr, nullptr, 0));
    size_t nodes = 0;
    (void)hipGraphGetNodes(g, nullptr, &nodes);
    bool keep_g = false;   // EXPERIMENT (nib_direct.h): the direct replay keeps pointers into g's kernel params
    if (const char * de = std::getenv("NIB_DIRECT")) {
        const int dm = std::atoi(de);
        char tag[16];
        std::snprintf(tag, sizeof tag, "verify%d", m);
        if (dm > 0 && idx < 8) keep_g = g_direct_verify[idx].build(g, dm, tag);
        if (keep_g) {
            const std::string mp = nib_direct_mpol(m);
            if (!mp.empty()) {
                g_direct_verify[idx].apply(mp.c_str());
                std::fprintf(stderr, "[direct] %s: per-m policy '%s'\n", tag, mp.c_str());
            }
        }
    }
    if (!keep_g) (void)hipGraphDestroy(g);
    verify_graph_ready_[idx] = true;
    std::fprintf(stderr, "[InklingEngine] Captured static verify(m=%d) HIP Graph: %zu kernel nodes\n",
                 m, nodes);
    std::fflush(stderr);
}

bool InklingEngine::verify_step(const int32_t * tokens, int m, int pos_start, bool sync) {
    if (!mtp_io_ || tokens == nullptr || m < 1 || m > MAX_VERIFY_TOKENS) {
        std::fprintf(stderr, "[InklingEngine] verify_step: bad arguments (mtp_io=%d m=%d)\n", (int)mtp_io_, m);
        return false;
    }
    if (pos_start != cur_pos_ || pos_start + m > cfg_.max_ctx) {
        std::fprintf(stderr, "[InklingEngine] verify_step: pos mismatch (%d vs cur %d) or past max_ctx\n",
                     pos_start, cur_pos_);
        return false;
    }
    // The short-conv state must be recoverable when the round does not accept all rows.
    if (m > 1) {
        launch_mtp_save_hist(d_hist_ptrs_, d_hist_bak_, stream_);
    }
    // Per-row decode metadata (exactly what make_step_meta produces for each token).
    for (int r = 0; r < m; ++r) {
        h_verify_meta_[r] = make_step_meta(tokens[r], pos_start + r, cfg_.swa_cap);
    }
    HIP_CHECK(hipMemcpyAsync(d_verify_meta_, h_verify_meta_, (size_t)m * sizeof(StepMeta),
                             hipMemcpyHostToDevice, stream_));
    // Step 8B: batched m-token verify (one weight/expert stream per matrix for
    // all m rows) inside a static HIP graph.
    if (cfg_.verify_batch > 0) {
        const int gidx = (m >= 1 && m <= MAX_VERIFY_TOKENS) ? (m - 1) : -1;
        if (gidx >= 0 && cfg_.use_hip_graph) {
            if (!verify_graph_ready_[gidx]) capture_verify_graph(gidx, m);
            if (verify_graph_ready_[gidx]) {
                if (gidx < 8 && g_direct_verify[gidx].mode > 0) {
                    g_direct_verify[gidx].launch(stream_);   // EXPERIMENT (NIB_DIRECT)
                } else {
                    HIP_CHECK(hipGraphLaunch(verify_graph_exec_[gidx], stream_));
                }
                HIP_CHECK(hipMemcpyAsync(h_target_pinned_, d_target_, (size_t)m * sizeof(int32_t),
                                         hipMemcpyDeviceToHost, stream_));
                if (sync) HIP_CHECK(hipStreamSynchronize(stream_));
                cur_pos_ = pos_start + m;
                slot_pos_[0] = cur_pos_;
                return true;
            }
        }
        record_verify_pass(m);
        HIP_CHECK(hipMemcpyAsync(h_target_pinned_, d_target_, (size_t)m * sizeof(int32_t),
                                 hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));
        cur_pos_ = pos_start + m;
        slot_pos_[0] = cur_pos_;
        return true;
    }
    // Default: m exact single-token decode rows (the same launches as the non-MTP
    // path) -- bit-identical greedy verification.
    verify_mode_ = true;
    for (int r = 0; r < m; ++r) {
        verify_row_ = r;
        record_forward_pass(1, pos_start + r, d_verify_meta_ + r, /*compute_all_logits=*/false,
                            /*d_raw_embeds=*/nullptr, /*row_slot=*/r, /*skip_head=*/true);
    }
    verify_mode_ = false;
    verify_row_  = 0;
    if (mtp_batched_head_) {
        launch_soa_q8_gemv_fdot2_mrows(weights_.lm_head, buf_x_norm_, buf_logits_, m, stream_, 0);
    } else {
        for (int r = 0; r < m; ++r) {
            launch_soa_q8_gemv_fdot2(weights_.lm_head, buf_x_norm_ + (size_t)r * N_EMBD,
                                     buf_logits_ + (size_t)r * VOCAB_UNPADDED, stream_, 0);
        }
    }
    for (int r = 0; r < m; ++r) {
        launch_logit_softcap_argmax(buf_logits_ + (size_t)r * VOCAB_UNPADDED, VOCAB_UNPADDED,
                                    LOGIT_SOFTCAP, d_target_ + r, buf_router_scratch_, stream_);
    }
    HIP_CHECK(hipMemcpyAsync(h_target_pinned_, d_target_, (size_t)m * sizeof(int32_t),
                             hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));
    cur_pos_ = pos_start + m;
    slot_pos_[0] = cur_pos_;
    return true;
}

void InklingEngine::debug_dump_hist(int slot, std::vector<float> & out) {
    out.resize((size_t)N_SCONV_CHANNELS * N_CONV_HIST);
    HIP_CHECK(hipMemcpy(out.data(), sconv_slots_[slot].hist, out.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
}

void InklingEngine::verify_logits_to_host(int m, std::vector<float> & out) const {
    if (m < 1) m = 1;
    out.resize((size_t)m * VOCAB_UNPADDED);
    HIP_CHECK(hipMemcpyAsync(out.data(), buf_logits_, (size_t)m * VOCAB_UNPADDED * sizeof(float),
                             hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));
}

void InklingEngine::verify_row_logits_to_host(int row, std::vector<float> & out) const {
    if (row < 0) row = 0;
    if (row >= MAX_VERIFY_TOKENS) row = MAX_VERIFY_TOKENS - 1;
    out.resize(VOCAB_UNPADDED);
    HIP_CHECK(hipMemcpyAsync(out.data(), buf_logits_ + (size_t)row * VOCAB_UNPADDED,
                             (size_t)VOCAB_UNPADDED * sizeof(float),
                             hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));
}

bool InklingEngine::verify_topk_to_host(int m, float inv_t,
                                        float * out_vals, int32_t * out_ids,
                                        float * out_max_l, float * out_sum_exp) const {
    if (!mtp_io_ || m < 1 || m > MAX_VERIFY_TOKENS ||
        out_vals == nullptr || out_ids == nullptr ||
        out_max_l == nullptr || out_sum_exp == nullptr ||
        d_verify_topk_vals_ == nullptr) {
        return false;
    }
    launch_mtp_verify_topk(buf_logits_, m, VOCAB_UNPADDED, inv_t,
                           d_verify_topk_vals_, d_verify_topk_ids_,
                           d_verify_stats_, d_verify_stats_ + MAX_VERIFY_TOKENS, stream_);
    const size_t n_k = (size_t)m * MTP_VERIFY_TOPK;
    HIP_CHECK(hipMemcpyAsync(h_verify_topk_vals_, d_verify_topk_vals_, n_k * sizeof(float),
                             hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipMemcpyAsync(h_verify_topk_ids_, d_verify_topk_ids_, n_k * sizeof(int32_t),
                             hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipMemcpyAsync(h_verify_stats_, d_verify_stats_,
                             (size_t)MAX_VERIFY_TOKENS * 2 * sizeof(float),
                             hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));
    std::memcpy(out_vals, h_verify_topk_vals_, n_k * sizeof(float));
    std::memcpy(out_ids,  h_verify_topk_ids_,  n_k * sizeof(int32_t));
    std::memcpy(out_max_l,   h_verify_stats_,                     (size_t)m * sizeof(float));
    std::memcpy(out_sum_exp, h_verify_stats_ + MAX_VERIFY_TOKENS, (size_t)m * sizeof(float));
    return true;
}

bool InklingEngine::sample_rows_full_to_host(int m, float inv_t, float min_p,
                                             const int32_t * excl, uint64_t seed,
                                             int32_t * out_tok, float * out_stats) const {
    static_assert(MAX_VERIFY_TOKENS <= MTP_SAMPLE_MAX_ROWS, "sampler row capacity");
    if (m < 1 || m > MAX_VERIFY_TOKENS || !(inv_t > 0.0f) || !std::isfinite(inv_t) ||
        out_tok == nullptr || out_stats == nullptr || d_sample_scratch_ == nullptr) {
        return false;
    }
    MtpSampleExcl ex{};
    for (int r = 0; r < MTP_SAMPLE_MAX_ROWS; ++r) {
        const int32_t t = (excl != nullptr && r < m) ? excl[r] : -1;
        ex.tok[r] = (t >= 0 && t < VOCAB_UNPADDED) ? t : -1;
    }
    launch_mtp_sample_full(buf_logits_, m, VOCAB_UNPADDED, VOCAB_UNPADDED, inv_t, min_p, ex, seed,
                           d_sample_scratch_, d_sample_tok_, d_sample_stats_, stream_);
    HIP_CHECK(hipMemcpyAsync(h_sample_tok_, d_sample_tok_, (size_t)m * sizeof(int32_t),
                             hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipMemcpyAsync(h_sample_stats_, d_sample_stats_, (size_t)m * 4 * sizeof(float),
                             hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));
    std::memcpy(out_tok, h_sample_tok_, (size_t)m * sizeof(int32_t));
    std::memcpy(out_stats, h_sample_stats_, (size_t)m * 4 * sizeof(float));
    return true;
}

bool InklingEngine::sample_batch_rows_full_to_host(int n, const int32_t * row_idx,
                                                   const float * inv_t, const float * min_p,
                                                   const uint64_t * seeds,
                                                   int32_t * out_tok, float * out_stats) const {
    static_assert(MAX_CONCURRENT_SLOTS <= MAX_VERIFY_TOKENS, "batch sampler row capacity");
    static_assert(MAX_VERIFY_TOKENS <= MTP_SAMPLE_MAX_ROWS, "sampler row capacity");
    if (n < 1 || n > MAX_VERIFY_TOKENS ||
        row_idx == nullptr || inv_t == nullptr || min_p == nullptr || seeds == nullptr ||
        out_tok == nullptr || out_stats == nullptr || d_sample_scratch_ == nullptr) {
        return false;
    }
    MtpSampleBatchParams params{};
    for (int i = 0; i < n; ++i) {
        if (row_idx[i] < 0 || row_idx[i] >= MAX_VERIFY_TOKENS ||
            !(inv_t[i] > 0.0f) || !std::isfinite(inv_t[i])) {
            return false;
        }
        params.row_idx[i] = row_idx[i];
        params.excl[i]    = -1;
        params.inv_t[i]   = inv_t[i];
        params.min_p[i]   = (min_p[i] > 0.0f) ? min_p[i] : 0.0f;
        params.k0[i]      = (uint32_t)seeds[i];
        params.k1[i]      = (uint32_t)(seeds[i] >> 32);
        params.salt[i]    = 0u;
    }
    launch_mtp_sample_full_batch(buf_logits_, n, VOCAB_UNPADDED, VOCAB_UNPADDED, params,
                                 d_sample_scratch_, d_sample_tok_, d_sample_stats_, stream_);
    HIP_CHECK(hipMemcpyAsync(h_sample_tok_, d_sample_tok_, (size_t)n * sizeof(int32_t),
                             hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipMemcpyAsync(h_sample_stats_, d_sample_stats_, (size_t)n * 4 * sizeof(float),
                             hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));
    std::memcpy(out_tok, h_sample_tok_, (size_t)n * sizeof(int32_t));
    std::memcpy(out_stats, h_sample_stats_, (size_t)n * 4 * sizeof(float));
    return true;
}

void InklingEngine::verify_rollback(int pos_start, int commit, int m) {
    if (!mtp_io_) return;
    if (commit < 1) commit = 1;
    if (commit > m) commit = m;
    if (commit < m) {
        // Hist after `commit` rows = the raw pre-conv inputs of the last 3 committed
        // positions (from the verify dump) or, before the block, the saved state.
        launch_mtp_rebuild_hist(d_hist_ptrs_, d_hist_bak_, d_verify_raw_, commit, stream_);
        // Rejected Global KV rows: mark them empty (never read again, overwritten
        // by the next verify row; the SWA ring cap 1536 > window 1024 makes the
        // stale SWA slots unreachable, so no SWA restore is needed).
        static const bool vrb = [] { const char * e = std::getenv("NIB_VRB"); return e && e[0] == '1'; }();
        int32_t * kp[8]; int nkp = 0, ng = 0;
        for (int s = 0; s < N_LAYER_SLOTS && vrb; ++s) if (!kv_slots_[s].is_swa) { if (ng < 8) kp[nkp++] = kv_slots_[s].k_pos; ++ng; }
        if (vrb && ng <= 8) {   // EXPERIMENT (NIB_VRB): one launch instead of one memset per Global slot (same bytes)
            launch_kpos_mark_empty_batch(kp, nkp, pos_start + commit, m - commit, stream_);
        } else
        for (int s = 0; s < N_LAYER_SLOTS; ++s) {
            if (kv_slots_[s].is_swa) continue;
            HIP_CHECK(hipMemsetAsync(kv_slots_[s].k_pos + pos_start + commit, 0xFF,
                                     (size_t)(m - commit) * sizeof(int32_t), stream_));
        }
    }
    cur_pos_ = pos_start + commit;
    slot_pos_[0] = cur_pos_;
    // Quest page metadata was deliberately NOT touched during verify (candidate
    // pages are >= SPARSE_RECENT_PAGES = 24 pages behind the query, so the block's
    // own page is never scored).  Recompute it now for exactly the committed
    // tokens, once per touched page, with the same kernel a decode step uses.
    if (cfg_.sparse_pages > 0) {
        for (int r = 0; r < commit; ++r) {
            const bool page_end = (r + 1 == commit) ||
                                  (((pos_start + r) / SPARSE_PAGE_SIZE) != ((pos_start + r + 1) / SPARSE_PAGE_SIZE));
            if (!page_end) continue;
            static const bool vrb = [] { const char * e = std::getenv("NIB_VRB"); return e && e[0] == '1'; }();
            if (vrb) {   // EXPERIMENT (NIB_VRB): all Global slots in one launch (falls through if not batchable)
                KVCacheSlot kvb[8]; SparseGlobalPageMeta mb[8]; int nb = 0; bool fit = true;
                for (int s = 0; s < N_LAYER_SLOTS; ++s) {
                    if (kv_slots_[s].is_swa) continue;
                    if (nb == 8) { fit = false; break; }
                    kvb[nb] = kv_slots_[s]; mb[nb] = sparse_meta_[s]; ++nb;
                }
                if (fit && launch_kv_update_page_minmax_decode_batch(kvb, mb, nb, d_verify_meta_ + r, stream_)) continue;
            }
            for (int s = 0; s < N_LAYER_SLOTS; ++s) {
                if (kv_slots_[s].is_swa) continue;
                launch_kv_update_page_minmax_decode(kv_slots_[s], sparse_meta_[s], d_verify_meta_ + r, stream_);
            }
        }
    }
}


// NIB_SPARSE_FA_VERIFY=1 (debug): for one sparse attention call, run the original launch-per-512-token schedule,
// keep its output, NaN-fill, run the single-launch schedule and compare the sparse rows of fa_out_ bitwise.
void InklingEngine::sparse_fa_verify(float * fa_out, int off, int n_sp, const std::function<void(int, int, int)> & run) {
    static long long calls = 0, cmp = 0, bad = 0;
    const size_t n = (size_t)n_sp * N_Q;
    float * rows = fa_out + (size_t)off * N_Q;
    std::vector<uint32_t> a(n), b(n);
    for (int o = off; o < off + n_sp; o += MAX_UBATCH) {
        run(o, std::min(MAX_UBATCH, off + n_sp - o), 0);
    }
    HIP_CHECK(hipMemcpyAsync(a.data(), rows, n * sizeof(float), hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipMemsetAsync(rows, 0xFF, n * sizeof(float), stream_));
    run(off, n_sp, MAX_UBATCH);
    HIP_CHECK(hipMemcpyAsync(b.data(), rows, n * sizeof(float), hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));
    long long nb = 0;
    for (size_t i = 0; i < n; ++i) nb += (a[i] != b[i]) ? 1 : 0;
    cmp += (long long)n;
    bad += nb;
    ++calls;
    static const bool every = [] { const char * e = std::getenv("NIB_SPARSE_FA_VERIFY"); return e && e[0] == '2'; }();
    if (nb != 0 || every || calls % 32 == 0) {
        std::fprintf(stderr, "[sparse-fa-verify] %lld calls (last: chunk off %d, %d rows): %lld values compared, "
                     "%lld mismatches (this call %lld)\n", calls, off, n_sp, cmp, bad, nb);
    }
}

void InklingEngine::moe_prefill_bench(int phys, int M, int reps) {
    const PhysLayerWeights & L = weights_.layers[phys];
    M = std::min(M, moe_scratch_.fp16_rows);
    std::mt19937 rng(77);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> hx((size_t)M * N_EMBD);
    for (auto & v : hx) v = nd(rng);
    std::vector<int32_t> hid((size_t)M * TOP_K);
    std::vector<float> hw((size_t)M * TOP_K, 1.0f / TOP_K);
    std::vector<int> perm(N_EXPERT);
    for (int t = 0; t < M; ++t) {
        for (int e = 0; e < N_EXPERT; ++e) perm[e] = e;
        for (int k = 0; k < TOP_K; ++k) {
            std::uniform_int_distribution<int> ud(k, N_EXPERT - 1);
            std::swap(perm[k], perm[ud(rng)]);
            hid[(size_t)t * TOP_K + k] = perm[k];
        }
    }
    float * dx = nullptr, * dw = nullptr, * dy = nullptr; int32_t * did = nullptr;
    HIP_CHECK(hipMalloc(&dx, hx.size() * 4)); HIP_CHECK(hipMalloc(&dy, hx.size() * 4));
    HIP_CHECK(hipMalloc(&did, hid.size() * 4)); HIP_CHECK(hipMalloc(&dw, hw.size() * 4));
    HIP_CHECK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(did, hid.data(), hid.size() * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dw, hw.data(), hw.size() * 4, hipMemcpyHostToDevice));
    auto one = [&]() {
        if (L.is_nvfp4) {
            launch_moe_nvfp4_prefill_wmma(L.gate_up_nvfp4, L.down_nvfp4, dx, did, dw, moe_scratch_, dy, M, stream_);
        } else {
            launch_moe_q8_prefill_wmma(L.gate_up_q8, L.down_q8, dx, did, dw, moe_scratch_, dy, M, stream_);
        }
    };
    for (int i = 0; i < 3; ++i) one();
    HIP_CHECK(hipStreamSynchronize(stream_));
    hipEvent_t e0, e1; HIP_CHECK(hipEventCreate(&e0)); HIP_CHECK(hipEventCreate(&e1));
    HIP_CHECK(hipEventRecord(e0, stream_));
    for (int i = 0; i < reps; ++i) one();
    HIP_CHECK(hipEventRecord(e1, stream_)); HIP_CHECK(hipEventSynchronize(e1));
    float ms = 0.0f; HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
    const double per = ms / reps;
    const double flop = (double)M * TOP_K * ((double)N_GATE_UP_EXP * N_EMBD + (double)N_EMBD * N_FF_EXP) * 2.0;
    std::printf("[moe-prefill-bench] phys %d (%s) M=%d: %.3f ms/call  %.1f TFLOP/s\n", phys,
                L.is_nvfp4 ? "NVFP4" : "Q8", M, per, flop / (per * 1e9));
    std::fflush(stdout);
    (void)hipEventDestroy(e0); (void)hipEventDestroy(e1);
    (void)hipFree(dx); (void)hipFree(dy); (void)hipFree(did); (void)hipFree(dw);
}

void InklingEngine::capture_decode_graph() {
    if (graph_captured_) return;
    active_slot_ = 0;
    batch_slots_active_ = false;
    verify_m_ = 0;
    HIP_CHECK(hipStreamSynchronize(stream_));
    if (prof_on_ < 0) prof_on_ = (std::getenv("NIB_PHASE_PROF") != nullptr) ? 1 : 0;
    if (prof_on_ == 1 && d_prof_ts_ == nullptr) {   // allocate before capture (no hipMalloc while capturing)
        HIP_CHECK(hipMalloc(&d_prof_ts_, 1024 * sizeof(unsigned long long)));
        int khz = 0;
        HIP_CHECK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0));
        prof_clk_khz_ = (khz > 0) ? (double)khz : 100000.0;
    }
    if (std::getenv("NIB_EXP_PF") != nullptr && d_pf_sink_ == nullptr) {
        HIP_CHECK(hipStreamCreateWithFlags(&pf_stream_, hipStreamNonBlocking));
        HIP_CHECK(hipEventCreateWithFlags(&pf_fork_, hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&pf_join_, hipEventDisableTiming));
        HIP_CHECK(hipMalloc(&d_pf_sink_, (size_t)1024 * 256 * sizeof(unsigned)));
    }
    if (exp_moe_mode() == 9 && d_moe_ts_ == nullptr) {
        HIP_CHECK(hipMalloc(&d_moe_ts_, ((size_t)48 * 192 * 8 + 96) * sizeof(unsigned long long)));
        HIP_CHECK(hipMemset(d_moe_ts_, 0, ((size_t)48 * 192 * 8 + 96) * sizeof(unsigned long long)));
    }
    HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal));
    graph_capturing_ = true;
    prof_capture_ = (prof_on_ == 1);
    decode_capture_ = true;
    prof_gphase_.clear();
    prof_gslot_.clear();
    record_forward_pass(/*n_tokens=*/1, /*pos_start=*/0, d_meta_, /*compute_all_logits=*/false);
    prof_mark(6);   // graph tail (lm_head / argmax epilogue end)
    if (skip_active_) { stream_ = skip_saved_stream_; skip_active_ = false; }
    decode_capture_ = false;
    prof_capture_ = false;
    graph_capturing_ = false;
    HIP_CHECK(hipStreamEndCapture(stream_, &decode_graph_));
    exp_graph_surgery(decode_graph_, stream_, 0);
    HIP_CHECK(hipGraphInstantiate(&decode_graph_exec_, decode_graph_, nullptr, nullptr, 0));
    graph_captured_ = true;
    if (const char * de = std::getenv("NIB_DIRECT")) {   // EXPERIMENT (nib_direct.h)
        const int dm = std::atoi(de);
        if (dm > 0 && !g_direct_decode.build(decode_graph_, dm)) std::fprintf(stderr, "[direct] disabled\n");
        else if (dm > 0) {   // NIB_DIRECT_MPOL entry "1=..." = the decode graph's policy
            const std::string mp = nib_direct_mpol(1);
            if (!mp.empty()) { g_direct_decode.apply(mp.c_str()); std::fprintf(stderr, "[direct] decode: policy '%s'\n", mp.c_str()); }
        }
    }

    size_t num_nodes = 0;
    (void)hipGraphGetNodes(decode_graph_, nullptr, &num_nodes);
    std::fprintf(stderr, "[InklingEngine] Captured 1-shot static decode HIP Graph: %zu kernel nodes!\n", num_nodes);
    if (prof_on_ == 1) std::fprintf(stderr, "[prof] decode graph: %zu phase events captured\n", prof_gphase_.size());
    std::fflush(stderr);
}

static inline StepMeta make_step_meta(int32_t token_id, int32_t pos, int32_t swa_cap) {
    StepMeta m{};
    m.token_id        = token_id;
    m.pos             = pos;
    m.kv_len_global   = pos + 1;
    m.kv_len_swa      = std::min(pos + 1, swa_cap);
    m.kv_write_global = pos;
    m.kv_write_swa    = pos % swa_cap;
    float ratio       = (float)(pos + 1) / LOG_SCALE_FLOOR;
    m.tau             = 1.0f + LOG_SCALE_ALPHA * std::log(ratio > 1.0f ? ratio : 1.0f);
    m._pad            = 0;
    return m;
}

bool InklingEngine::prefill(
        const std::vector<int32_t> & tokens,
        bool compute_all_logits,
        std::vector<float> * out_logits) {
    const int total = (int)tokens.size();
    if (total <= 0) return true;
    if (cur_pos_ + total > cfg_.max_ctx) {
        std::fprintf(stderr, "InklingEngine::prefill: exceeds max_ctx (%d + %d > %d)\n",
                     cur_pos_, total, cfg_.max_ctx);
        return false;
    }
    // The whole prompt is known here: chunks that end before the drafter's last window are skipped.
    struct TapFloor {
        InklingEngine * e; int32_t saved;
        ~TapFloor() { e->set_tap_skip_below(saved); }
    } tap_floor_guard{this, tap_skip_below_};
    if (tap_window_ > 0) set_tap_skip_below(cur_pos_ + total - tap_window_);

    if (out_logits) {
        if (compute_all_logits) {
            out_logits->resize((size_t)total * VOCAB_UNPADDED);
        } else {
            out_logits->resize(VOCAB_UNPADDED);
        }
    }

    active_slot_ = 0;
    int offset = 0;
    while (offset < total) {
        const int chunk = std::min(cfg_.prefill_ubatch, total - offset);
        const bool is_last_chunk = (offset + chunk == total);
        if (chunk == 1) {
            // Single-token chunk: use fast decode path (eager while MTP taps are on,
            // because the captured graph does not write them).
            StepMeta meta = make_step_meta(tokens[offset], cur_pos_, cfg_.swa_cap);
            HIP_CHECK(hipMemcpyAsync(d_meta_, &meta, sizeof(StepMeta), hipMemcpyHostToDevice, stream_));
            if (cfg_.use_hip_graph && !mtp_io_) {
                if (!graph_captured_) capture_decode_graph();
                nib_launch_decode_exec(decode_graph_exec_, stream_);
            } else {
                record_forward_pass(1, cur_pos_, d_meta_, false);
            }
            if (out_logits && (compute_all_logits || is_last_chunk)) {
                float * dst = compute_all_logits ? (out_logits->data() + (size_t)offset * VOCAB_UNPADDED)
                                                 : out_logits->data();
                HIP_CHECK(hipMemcpyAsync(dst, buf_logits_, (size_t)VOCAB_UNPADDED * sizeof(float), hipMemcpyDeviceToHost, stream_));
            }
        } else {
            HIP_CHECK(hipMemcpyAsync(d_token_ids_, tokens.data() + offset, (size_t)chunk * sizeof(int32_t), hipMemcpyHostToDevice, stream_));
            const bool need_all = compute_all_logits;
            record_forward_pass(chunk, cur_pos_, /*d_meta=*/nullptr, need_all);
            if (out_logits && need_all) {
                HIP_CHECK(hipMemcpyAsync(
                    out_logits->data() + (size_t)offset * VOCAB_UNPADDED,
                    buf_logits_, (size_t)chunk * VOCAB_UNPADDED * sizeof(float),
                    hipMemcpyDeviceToHost, stream_));
            } else if (out_logits && is_last_chunk) {
                HIP_CHECK(hipMemcpyAsync(
                    out_logits->data(), buf_logits_,
                    (size_t)VOCAB_UNPADDED * sizeof(float),
                    hipMemcpyDeviceToHost, stream_));
            }
        }
        if (tap_hook_ && mtp_io_) {
            tap_hook_(d_taps_, tokens.data() + offset, chunk, cur_pos_);
        }
        cur_pos_ += chunk;
        slot_pos_[0] = cur_pos_;
        offset   += chunk;
    }

    HIP_CHECK(hipStreamSynchronize(stream_));
    return true;
}

bool InklingEngine::prefill_embeds(
        const float * d_embeds,
        int n_tokens,
        bool compute_all_logits,
        std::vector<float> * out_logits) {
    if (n_tokens <= 0) return true;
    if (cur_pos_ + n_tokens > cfg_.max_ctx) {
        std::fprintf(stderr, "InklingEngine::prefill_embeds: exceeds max_ctx (%d + %d > %d)\n",
                     cur_pos_, n_tokens, cfg_.max_ctx);
        return false;
    }

    if (out_logits) {
        if (compute_all_logits) {
            out_logits->resize((size_t)n_tokens * VOCAB_UNPADDED);
        } else {
            out_logits->resize(VOCAB_UNPADDED);
        }
    }

    active_slot_ = 0;
    int offset = 0;
    while (offset < n_tokens) {
        const int chunk = std::min(cfg_.prefill_ubatch, n_tokens - offset);
        const bool is_last_chunk = (offset + chunk == n_tokens);
        const float * chunk_ptr = d_embeds + (size_t)offset * N_EMBD;
        if (chunk == 1) {
            StepMeta meta = make_step_meta(0, cur_pos_, cfg_.swa_cap);
            HIP_CHECK(hipMemcpyAsync(d_meta_, &meta, sizeof(StepMeta), hipMemcpyHostToDevice, stream_));
            record_forward_pass(1, cur_pos_, d_meta_, false, chunk_ptr);
            if (out_logits && (compute_all_logits || is_last_chunk)) {
                float * dst = compute_all_logits ? (out_logits->data() + (size_t)offset * VOCAB_UNPADDED)
                                                 : out_logits->data();
                HIP_CHECK(hipMemcpyAsync(dst, buf_logits_, (size_t)VOCAB_UNPADDED * sizeof(float), hipMemcpyDeviceToHost, stream_));
            }
        } else {
            record_forward_pass(chunk, cur_pos_, /*d_meta=*/nullptr, compute_all_logits, chunk_ptr);
            if (out_logits && compute_all_logits) {
                HIP_CHECK(hipMemcpyAsync(
                    out_logits->data() + (size_t)offset * VOCAB_UNPADDED,
                    buf_logits_, (size_t)chunk * VOCAB_UNPADDED * sizeof(float),
                    hipMemcpyDeviceToHost, stream_));
            } else if (out_logits && is_last_chunk) {
                HIP_CHECK(hipMemcpyAsync(
                    out_logits->data(), buf_logits_,
                    (size_t)VOCAB_UNPADDED * sizeof(float),
                    hipMemcpyDeviceToHost, stream_));
            }
        }
        if (tap_hook_ && mtp_io_) {
            tap_hook_(d_taps_, nullptr, chunk, cur_pos_);
        }
        cur_pos_ += chunk;
        slot_pos_[0] = cur_pos_;
        offset   += chunk;
    }

    HIP_CHECK(hipStreamSynchronize(stream_));
    return true;
}

double InklingEngine::benchmark_prefill_chunk(const std::vector<int32_t> & tokens) {
    active_slot_ = 0;
    const int total = (int)tokens.size();
    if (total <= 0) return 0.0;
    if (total <= cfg_.prefill_ubatch) {
        HIP_CHECK(hipMemcpyAsync(d_token_ids_, tokens.data(), (size_t)total * sizeof(int32_t), hipMemcpyHostToDevice, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));

        auto t0 = std::chrono::steady_clock::now();
        record_forward_pass(total, cur_pos_, nullptr, /*compute_all_logits=*/false);
        HIP_CHECK(hipStreamSynchronize(stream_));
        auto t1 = std::chrono::steady_clock::now();

        cur_pos_ += total;
        slot_pos_[0] = cur_pos_;
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    // Multi-ubatch prefill benchmark (e.g. -p 1024/2048/4096): drain prior work,
    // then run all chunks back-to-back on stream_ up to the final sync.
    HIP_CHECK(hipStreamSynchronize(stream_));
    auto t0 = std::chrono::steady_clock::now();
    int offset = 0;
    while (offset < total) {
        const int chunk = std::min(cfg_.prefill_ubatch, total - offset);
        const bool is_last = (offset + chunk == total);
        if (chunk == 1) {
            StepMeta meta = make_step_meta(tokens[offset], cur_pos_, cfg_.swa_cap);
            HIP_CHECK(hipMemcpyAsync(d_meta_, &meta, sizeof(StepMeta), hipMemcpyHostToDevice, stream_));
            record_forward_pass(1, cur_pos_, d_meta_, /*compute_all_logits=*/false,
                                /*d_raw_embeds=*/nullptr, /*row_slot=*/0, /*skip_head=*/!is_last);
        } else {
            HIP_CHECK(hipMemcpyAsync(d_token_ids_, tokens.data() + offset, (size_t)chunk * sizeof(int32_t), hipMemcpyHostToDevice, stream_));
            record_forward_pass(chunk, cur_pos_, nullptr, /*compute_all_logits=*/false,
                                /*d_raw_embeds=*/nullptr, /*row_slot=*/0, /*skip_head=*/!is_last);
        }
        cur_pos_ += chunk;
        slot_pos_[0] = cur_pos_;
        offset   += chunk;
    }
    HIP_CHECK(hipStreamSynchronize(stream_));
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

int32_t InklingEngine::decode_step(int32_t token_id, std::vector<float> * out_logits) {
    if (cur_pos_ >= cfg_.max_ctx) {
        std::fprintf(stderr, "InklingEngine::decode_step: max_ctx reached (%d)\n", cfg_.max_ctx);
        return -1;
    }
    active_slot_ = 0;
    if (cfg_.use_hip_graph && !graph_captured_) {
        capture_decode_graph();
    }

    // Pinned staging: zero pageable-staging stalls before/after the graph.
    StepMeta * meta = h_meta_pinned_;
    *meta = make_step_meta(token_id, cur_pos_, cfg_.swa_cap);
    HIP_CHECK(hipMemcpyAsync(d_meta_, meta, sizeof(StepMeta), hipMemcpyHostToDevice, stream_));

    if (cfg_.use_hip_graph) {
        nib_launch_decode_exec(decode_graph_exec_, stream_);
    } else {
        record_forward_pass(1, cur_pos_, d_meta_, false);
    }

    HIP_CHECK(hipMemcpyAsync(h_argmax_pinned_, d_argmax_id_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
    if (out_logits) {
        out_logits->resize(VOCAB_UNPADDED);
        HIP_CHECK(hipMemcpyAsync(out_logits->data(), buf_logits_, (size_t)VOCAB_UNPADDED * sizeof(float), hipMemcpyDeviceToHost, stream_));
    }
    HIP_CHECK(hipStreamSynchronize(stream_));
    if (const char * dp = std::getenv("INKLING_DUMP_HID")) {
        std::vector<float> h((size_t)N_EMBD);
        HIP_CHECK(hipMemcpy(h.data(), buf_x_norm_, h.size() * 4, hipMemcpyDeviceToHost));
        if (FILE * fp = std::fopen(dp, "ab")) {
            std::fwrite(h.data(), 4, h.size(), fp);
            std::fclose(fp);
        }
    }
    const int32_t next_id = *h_argmax_pinned_;
    cur_pos_ += 1;
    slot_pos_[0] = cur_pos_;
    return next_id;
}

double InklingEngine::benchmark_decode_steps(int32_t start_token, int n_steps, std::vector<int32_t> * out_tokens) {
    active_slot_ = 0;
    if (cfg_.use_hip_graph && !graph_captured_) {
        capture_decode_graph();
    }
    if (out_tokens) out_tokens->clear();
    if (n_steps <= 0) return 0.0;

    // The in-graph softcap/argmax epilogue advances d_meta_ (token_id, pos, kv len/write,
    // tau) and writes the produced token to d_tok_hist_[pos] on the device, so the whole
    // step loop needs exactly ONE host<->device round-trip (initial meta) + ONE final sync.
    const int32_t pos0 = cur_pos_;
    if (pos0 + n_steps + 2 > tok_hist_cap_) {
        std::fprintf(stderr, "InklingEngine::benchmark_decode_steps: exceeds token history capacity\n");
        return 0.0;
    }
    StepMeta * meta = h_meta_pinned_;
    *meta = make_step_meta(start_token, pos0, cfg_.swa_cap);
    HIP_CHECK(hipMemcpyAsync(d_meta_, meta, sizeof(StepMeta), hipMemcpyHostToDevice, stream_));

    // Warmup sync (before the timer, so all prior work has drained)
    HIP_CHECK(hipStreamSynchronize(stream_));
    auto t0 = std::chrono::steady_clock::now();

    const bool gprof = (prof_on_ == 1 && cfg_.use_hip_graph && !prof_gphase_.empty());
    if (gprof) prof_reset();
    for (int i = 0; i < n_steps; ++i) {
        if (cfg_.use_hip_graph) {
            nib_launch_decode_exec(decode_graph_exec_, stream_);
            if (gprof) prof_graph_accumulate();
        } else {
            record_forward_pass(1, pos0 + i, d_meta_, false);
        }
    }
    if (g_direct_decode.mode >= 2) {
        HIP_CHECK(hipStreamSynchronize(stream_));
        const int ne = g_direct_decode.errors();
        if (ne) std::fprintf(stderr, "[direct] WARNING: %d chain-wait timeouts (output invalid)\n", ne);
    }
    if (std::getenv("NIB_EXP_QKVTS") && cfg_.use_hip_graph) {
        dump_qkv_ts(cfg_.qkv_grid);
    }
    if (exp_moe_mode() == 9 && d_moe_ts_ != nullptr && cfg_.use_hip_graph) {
        HIP_CHECK(hipStreamSynchronize(stream_));
        std::vector<unsigned long long> h((size_t)48 * 192 * 8 + 96);
        HIP_CHECK(hipMemcpy(h.data(), d_moe_ts_, h.size() * 8, hipMemcpyDeviceToHost));
        const unsigned long long * pp = h.data() + (size_t)48 * 192 * 8;
        std::printf("[moe-ts] last token, per NVFP4 visit (us): pre-stamp->first entry | span first entry->last end | last end->post-stamp |"
                    " med: xLDS gu_done bar end | max gu_done, max end\n");
        double sg = 0, ss = 0, st = 0; int nv = 0;
        for (int sl = 0; sl < 48; ++sl) {
            const unsigned long long * c = h.data() + (size_t)sl * 192 * 8;
            if (c[0] == 0ull) continue;
            unsigned long long t0 = ~0ull, tend = 0ull;
            for (int b = 0; b < 192; ++b) { t0 = std::min(t0, c[b * 8]); tend = std::max(tend, c[b * 8 + 5]); }
            auto med = [&](int i) { std::vector<double> v(192); for (int b = 0; b < 192; ++b) v[b] = ((double)c[b * 8 + i] - (double)t0) * 0.01; std::sort(v.begin(), v.end()); return std::make_pair(v[96], v[191]); };
            const double gap = ((double)t0 - (double)pp[sl]) * 0.01, span = ((double)tend - (double)t0) * 0.01, tail = ((double)pp[48 + sl] - (double)tend) * 0.01;
            std::printf("[moe-ts] s%-2d %6.2f | %6.2f | %6.2f | %6.2f %6.2f %6.2f %6.2f | %6.2f %6.2f\n", sl, gap, span, tail,
                        med(1).first, med(2).first, med(3).first, med(5).first, med(2).second, med(5).second);
            sg += gap; ss += span; st += tail; ++nv;
        }
        if (nv) std::printf("[moe-ts] mean over %d visits: gap %.2f  span %.2f  tail %.2f us\n", nv, sg / nv, ss / nv, st / nv);
        std::fflush(stdout);
    }
    if (gprof) {
        prof_report("decode (HIP graph, per token)", n_steps);
        static const bool per_visit = [] { const char * e = std::getenv("NIB_PHASE_PROF"); return e && std::atoi(e) >= 2; }();
        if (per_visit && !prof_seg_ms_.empty()) {
            // per visit-type averages of every phase (us/visit/token)
            static const char * pn[PROF_PHASES] = {"mix+norm", "qkv_proj", "prep+kv", "attn_glob", "wo_proj", "moe", "other", "attn_swa", "sparse_sel"};
            auto grp = [](int sl) { const int ph = slot_to_phys(sl); return (sl >= N_LAYER_PHYS) ? 2 : ((ph >= LOOP_START && ph < LOOP_END) ? 1 : 0); };
            double acc[3][PROF_PHASES] = {}; int cnt[3][PROF_PHASES] = {};
            for (size_t k = 0; k + 1 < prof_gphase_.size(); ++k) {
                if (prof_gslot_[k] < 0) continue;
                const int g = grp(prof_gslot_[k]);
                acc[g][prof_gphase_[k]] += 1000.0 * prof_seg_ms_[k] / n_steps; cnt[g][prof_gphase_[k]]++;
            }
            static const char * gn[3] = {"plain (prelude/post, 12)", "loop pass 1 (12)", "loop passes 2-3 (24)"};
            for (int g = 0; g < 3; ++g) {
                std::printf("[prof] %-26s", gn[g]);
                for (int ph = 0; ph < PROF_PHASES; ++ph) if (cnt[g][ph]) std::printf(" %s %.1f", pn[ph] ? pn[ph] : "?", acc[g][ph] / cnt[g][ph]);
                std::printf("  (us/visit)\n");
            }
            std::printf("[prof] per-visit MoE segment (us/token, incl ~2.2 us stamp):\n[prof]  ");
            int col = 0;
            for (size_t k = 0; k + 1 < prof_gphase_.size(); ++k) {
                if (prof_gphase_[k] != 5) continue;
                std::printf(" s%d:%.1f", prof_gslot_[k], 1000.0 * prof_seg_ms_[k] / n_steps);
                if (++col % 12 == 0) std::printf("\n[prof]  ");
            }
            std::printf("\n");
            std::fflush(stdout);
        }
        prof_seg_ms_.clear();
    }
    HIP_CHECK(hipMemcpyAsync(h_tok_hist_pinned_, d_tok_hist_ + pos0, (size_t)(n_steps + 1) * sizeof(int32_t),
                             hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));

    auto t1 = std::chrono::steady_clock::now();
    cur_pos_ += n_steps;
    slot_pos_[0] = cur_pos_;

    // Produced tokens are hist[pos] for pos = pos0+1 .. pos0+n_steps
    for (int i = 0; i < n_steps; ++i) {
        const int32_t tok = h_tok_hist_pinned_[i + 1];
        if (tok < 0 || tok >= VOCAB_UNPADDED) {
            std::fprintf(stderr, "[InklingEngine] ERROR: invalid token %d at step=%d pos=%d\n", tok, i, pos0 + i + 1);
            std::abort();
        }
        if (out_tokens) out_tokens->push_back(tok);
    }
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// ============================================================================
// Multi-slot continuous batching (zero-regression on single-stream slot 0)
// ============================================================================
bool InklingEngine::prefill_slot_chunk(
        int slot, const int32_t * tokens, int n_tokens,
        bool want_logits, std::vector<float> * out_logits) {
    if (slot < 0 || slot >= cfg_.n_slots || tokens == nullptr || n_tokens <= 0 || n_tokens > cfg_.prefill_ubatch) {
        return false;
    }
    const int32_t limit = slot_ctx_limit(slot);
    const int32_t pos = slot_pos_[slot];
    if (pos + n_tokens > limit) {
        std::fprintf(stderr, "InklingEngine::prefill_slot_chunk(slot=%d, span=%d): exceeds limit (%d + %d > %d)\n",
                     slot, slot_span_[slot], pos, n_tokens, limit);
        return false;
    }

    active_slot_ = slot;
    if (n_tokens == 1) {
        StepMeta meta = make_step_meta(tokens[0], pos, cfg_.swa_cap);
        HIP_CHECK(hipMemcpyAsync(d_meta_, &meta, sizeof(StepMeta), hipMemcpyHostToDevice, stream_));
        if (slot == 0 && cfg_.use_hip_graph && !mtp_io_) {
            if (!graph_captured_) capture_decode_graph();
            nib_launch_decode_exec(decode_graph_exec_, stream_);
        } else {
            record_forward_pass(1, pos, d_meta_, /*compute_all_logits=*/false,
                                /*d_raw_embeds=*/nullptr, /*row_slot=*/0, /*skip_head=*/!want_logits);
        }
    } else {
        HIP_CHECK(hipMemcpyAsync(d_token_ids_, tokens, (size_t)n_tokens * sizeof(int32_t),
                                 hipMemcpyHostToDevice, stream_));
        record_forward_pass(n_tokens, pos, /*d_meta=*/nullptr, /*compute_all_logits=*/false,
                            /*d_raw_embeds=*/nullptr, /*row_slot=*/0, /*skip_head=*/!want_logits);
    }

    if (want_logits && out_logits != nullptr) {
        out_logits->resize(VOCAB_UNPADDED);
        HIP_CHECK(hipMemcpyAsync(out_logits->data(), buf_logits_,
                                 (size_t)VOCAB_UNPADDED * sizeof(float),
                                 hipMemcpyDeviceToHost, stream_));
    }
    if (slot == 0 && tap_hook_ && mtp_io_) {
        tap_hook_(d_taps_, tokens, n_tokens, pos);
    }
    HIP_CHECK(hipStreamSynchronize(stream_));
    active_slot_ = 0;

    slot_pos_[slot] = pos + n_tokens;
    if (slot == 0) cur_pos_ = slot_pos_[0];
    return true;
}

bool InklingEngine::prefill_embeds_slot_chunk(
        int slot, const float * d_embeds, int n_tokens,
        bool want_logits, std::vector<float> * out_logits) {
    if (slot < 0 || slot >= cfg_.n_slots || d_embeds == nullptr || n_tokens <= 0 || n_tokens > cfg_.prefill_ubatch) {
        return false;
    }
    const int32_t limit = slot_ctx_limit(slot);
    const int32_t pos = slot_pos_[slot];
    if (pos + n_tokens > limit) {
        std::fprintf(stderr, "InklingEngine::prefill_embeds_slot_chunk(slot=%d, span=%d): exceeds limit (%d + %d > %d)\n",
                     slot, slot_span_[slot], pos, n_tokens, limit);
        return false;
    }

    active_slot_ = slot;
    if (n_tokens == 1) {
        StepMeta meta = make_step_meta(0, pos, cfg_.swa_cap);
        HIP_CHECK(hipMemcpyAsync(d_meta_, &meta, sizeof(StepMeta), hipMemcpyHostToDevice, stream_));
        record_forward_pass(1, pos, d_meta_, /*compute_all_logits=*/false,
                            d_embeds, /*row_slot=*/0, /*skip_head=*/!want_logits);
    } else {
        record_forward_pass(n_tokens, pos, /*d_meta=*/nullptr, /*compute_all_logits=*/false,
                            d_embeds, /*row_slot=*/0, /*skip_head=*/!want_logits);
    }

    if (want_logits && out_logits != nullptr) {
        out_logits->resize(VOCAB_UNPADDED);
        HIP_CHECK(hipMemcpyAsync(out_logits->data(), buf_logits_,
                                 (size_t)VOCAB_UNPADDED * sizeof(float),
                                 hipMemcpyDeviceToHost, stream_));
    }
    if (slot == 0 && tap_hook_ && mtp_io_) {
        tap_hook_(d_taps_, nullptr, n_tokens, pos);
    }
    HIP_CHECK(hipStreamSynchronize(stream_));
    active_slot_ = 0;

    slot_pos_[slot] = pos + n_tokens;
    if (slot == 0) cur_pos_ = slot_pos_[0];
    return true;
}

int32_t InklingEngine::decode_slot_single(int slot, int32_t token_id, std::vector<float> * out_logits) {
    if (slot < 0 || slot >= cfg_.n_slots) return -1;
    if (slot == 0) {
        const int32_t limit0 = slot_ctx_limit(0);
        if (slot_pos_[0] >= limit0) {
            std::fprintf(stderr, "InklingEngine::decode_slot_single(slot=0, span=%d): limit reached (%d)\n",
                         slot_span_[0], limit0);
            return -1;
        }
        return decode_step(token_id, out_logits);
    }
    const int32_t pos = slot_pos_[slot];
    const int32_t limit = slot_ctx_limit(slot);
    if (pos >= limit) {
        std::fprintf(stderr, "InklingEngine::decode_slot_single(slot=%d, span=%d): limit reached (%d)\n",
                     slot, slot_span_[slot], limit);
        return -1;
    }

    active_slot_ = slot;
    StepMeta * meta = h_meta_pinned_;
    *meta = make_step_meta(token_id, pos, cfg_.swa_cap);
    HIP_CHECK(hipMemcpyAsync(d_meta_, meta, sizeof(StepMeta), hipMemcpyHostToDevice, stream_));
    record_forward_pass(1, pos, d_meta_, /*compute_all_logits=*/false);

    HIP_CHECK(hipMemcpyAsync(h_argmax_pinned_, d_argmax_id_, sizeof(int32_t),
                             hipMemcpyDeviceToHost, stream_));
    if (out_logits) {
        out_logits->resize(VOCAB_UNPADDED);
        HIP_CHECK(hipMemcpyAsync(out_logits->data(), buf_logits_,
                                 (size_t)VOCAB_UNPADDED * sizeof(float),
                                 hipMemcpyDeviceToHost, stream_));
    }
    HIP_CHECK(hipStreamSynchronize(stream_));
    active_slot_ = 0;

    const int32_t next_id = *h_argmax_pinned_;
    slot_pos_[slot] = pos + 1;
    return next_id;
}

bool InklingEngine::decode_batch(
        const int32_t * slots, const int32_t * token_ids, int batch_size,
        int32_t * out_argmax, float * out_logits_buf) {
    if (slots == nullptr || token_ids == nullptr || batch_size < 1 ||
        batch_size > cfg_.n_slots || batch_size > MAX_CONCURRENT_SLOTS) {
        return false;
    }
    if (batch_size == 1) {
        std::vector<float> tmp_logits;
        const int32_t id = decode_slot_single(slots[0], token_ids[0],
                                              out_logits_buf ? &tmp_logits : nullptr);
        if (id < 0) return false;
        if (out_argmax) out_argmax[0] = id;
        if (out_logits_buf) {
            std::memcpy(out_logits_buf, tmp_logits.data(), (size_t)VOCAB_UNPADDED * sizeof(float));
        }
        return true;
    }
    if (!batch_scratch_ready_) {
        alloc_batch_scratch();
    }

    uint32_t seen_mask = 0;
    uint32_t graph_key = 0;
    for (int r = 0; r < batch_size; ++r) {
        const int c = slots[r];
        if (c < 0 || c >= cfg_.n_slots) return false;
        if (seen_mask & (1u << c)) return false; // duplicate slot in same batch
        seen_mask |= (1u << c);
        graph_key = (graph_key << 4) | (uint32_t)(c + 1);
        const int32_t limit = slot_ctx_limit(c);
        if (slot_pos_[c] >= limit) return false;
        batch_slot_ids_[r] = c;
        h_verify_meta_[r]  = make_step_meta(token_ids[r], slot_pos_[c], cfg_.swa_cap);
    }

    HIP_CHECK(hipMemcpyAsync(d_verify_meta_, h_verify_meta_, (size_t)batch_size * sizeof(StepMeta),
                             hipMemcpyHostToDevice, stream_));

    auto record_batch_body = [&]() {
        batch_slots_active_ = true;
        verify_m_ = batch_size;
        launch_verify_gather_tokens(d_verify_meta_, d_token_ids_, batch_size, stream_);
        record_forward_pass(batch_size, /*pos_start=*/0, d_verify_meta_, /*compute_all_logits=*/false,
                            /*d_raw_embeds=*/nullptr, /*row_slot=*/0, /*skip_head=*/true);
        verify_m_ = 0;
        batch_slots_active_ = false;

        // 1x weight-streamed lm_head across all batch_size rows + per-row softcap/argmax
        launch_soa_q8_gemv_fdot2_mrows(weights_.lm_head, buf_x_norm_, buf_logits_, batch_size, stream_, 0);
        for (int r = 0; r < batch_size; ++r) {
            launch_logit_softcap_argmax(buf_logits_ + (size_t)r * VOCAB_UNPADDED, VOCAB_UNPADDED,
                                        LOGIT_SOFTCAP, d_target_ + r, buf_router_scratch_, stream_);
        }
    };

    if (cfg_.use_hip_graph) {
        auto it = batch_graphs_.find(graph_key);
        if (it == batch_graphs_.end()) {
            HIP_CHECK(hipStreamSynchronize(stream_));
            if (batch_graphs_.size() >= MAX_BATCH_GRAPHS) {
                auto victim = batch_graphs_.begin();
                for (auto cand = batch_graphs_.begin(); cand != batch_graphs_.end(); ++cand) {
                    if (cand->second.last_used < victim->second.last_used) {
                        victim = cand;
                    }
                }
                if (victim->second.exec) {
                    (void)hipGraphExecDestroy(victim->second.exec);
                }
                batch_graphs_.erase(victim);
            }
            hipGraph_t g = nullptr;
            HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal));
            graph_capturing_ = true;
            record_batch_body();
            graph_capturing_ = false;
            HIP_CHECK(hipStreamEndCapture(stream_, &g));
            hipGraphExec_t exec = nullptr;
            HIP_CHECK(hipGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            size_t nodes = 0;
            (void)hipGraphGetNodes(g, nullptr, &nodes);
            (void)hipGraphDestroy(g);
            it = batch_graphs_.emplace(graph_key, BatchGraphEntry{exec, ++batch_graph_lru_seq_}).first;
            std::fprintf(stderr,
                         "[InklingEngine] Captured static batch(B=%d, key=0x%x) HIP Graph: %zu kernel nodes (cached %zu/%zu)\n",
                         batch_size, graph_key, nodes, batch_graphs_.size(), MAX_BATCH_GRAPHS);
            std::fflush(stderr);
        } else {
            it->second.last_used = ++batch_graph_lru_seq_;
        }
        HIP_CHECK(hipGraphLaunch(it->second.exec, stream_));
    } else {
        record_batch_body();
    }

    HIP_CHECK(hipMemcpyAsync(h_target_pinned_, d_target_, (size_t)batch_size * sizeof(int32_t),
                             hipMemcpyDeviceToHost, stream_));
    if (out_logits_buf != nullptr) {
        HIP_CHECK(hipMemcpyAsync(out_logits_buf, buf_logits_,
                                 (size_t)batch_size * VOCAB_UNPADDED * sizeof(float),
                                 hipMemcpyDeviceToHost, stream_));
    }
    HIP_CHECK(hipStreamSynchronize(stream_));

    for (int r = 0; r < batch_size; ++r) {
        const int c = slots[r];
        slot_pos_[c] += 1;
        if (c == 0) cur_pos_ = slot_pos_[0];
        if (out_argmax) out_argmax[r] = h_target_pinned_[r];
    }
    return true;
}

} // namespace inkling
