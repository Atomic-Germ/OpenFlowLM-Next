/// \file cli.cpp
/// \brief Drive the open Qwen3.6 engine without the OFLM app: token ids in,
///        greedy token ids and logits out. The test surface for core.cpp and
///        the way to run the engine on a box where the app itself does not
///        build (this one: no Boost / vcpkg / tokenizers-cpp).
///
///   open_qwen36_cli --model <dir> --kernels <dir (manifest.json + xclbins)> --ids 1,2,3 [--max-tokens N]
///       [--layers N] [--max-ctx N] [--dump-logits <prefix>] [--twice]
///       [--at-position P] [--ids-file <path>] [--gemm-block] [--prefill-logits]
///       [--dump-act <layer>:<off>:<bytes>:<path>]   bring-up: a slice of a layer's act scratch
///
/// The prompt ids are prefilled by sequential decode (logits skipped), then
/// greedy decode runs for --max-tokens. Each produced id is printed on its
/// own line as `token <id>` so a wrapper can detokenize (tools/chat.py).
/// --dump-logits writes `<prefix>_t<i>.bin` (f32[vocab]) for every position
/// with logits, which compare_decode.py can score. --twice runs the whole
/// request a second time on the same resident engine (state reset check).
/// --at-position P first seeks to position P with no cache rows in between
/// (a capacity check: the attention window then spans P rows).
/// --det-step N [--det-full] steps the --ids (forced, from --at-position) N times on one
/// resident engine and compares every step's logits (--det-full: every buffer) bit for
/// bit against a reference pass (OPEN-REQUEST-ISOLATION); exit 1 if any rep moved.
/// OFLM_ROUTE_CHECK=1 re-reads each router record and counts reads that changed.
///
/// 0167/#32: --gemm-block prefills via Core::step_gemm_block() (T tokens per
/// layer as 5 whole-array GEMM dispatches plus T attention dispatches, the
/// whole prompt padded up to a multiple of the kernel set's block size)
/// instead of one step() per token. --prefill-logits forces logits at every
/// PREFILL position reached (not just the true last one), written to
/// `<prefix>_p<position>.bin` (position-indexed, independent of
/// --dump-logits' own `_t<i>` decode-loop numbering) so a --gemm-block run
/// and a plain run over the SAME --ids can be compared position for position:
/// run once without --gemm-block, once with, then diff `_p<position>.bin`
/// pairs (correlation / argmax / top-5).
#include <algorithm>
#include <numeric>
#include <cctype>
#include <stdexcept>
#include <chrono>
#include <cmath>
#include <limits>
#include <random>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <immintrin.h>

#include "open_qwen36/core.hpp"
#include "open_qwen36/dflash2.hpp"
#include "open_qwen36/omp_policy.hpp"
#include "open_qwen36/spec_lookup.hpp"
#include "open_qwen36/vision/prompt.hpp"

using open_qwen36::Core;
using open_qwen36::CoreConfig;

namespace {

std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> ids;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        if (j > i) ids.push_back(std::atoi(s.substr(i, j - i).c_str()));
        i = j + 1;
    }
    return ids;
}

// The scalar `v[i] > v[best]` loop's exact answer; its dependent v[best] reload cost 0.7 ms a token over 100k logits.
int argmax(const std::vector<float>& v, size_t n) {
    if (n == 0) return 0;
    const float* p = v.data();
    if (std::isnan(p[0])) return 0;
    __m256 lv = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    __m256i li = _mm256_set1_epi32(-1), idx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i eight = _mm256_set1_epi32(8);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 x = _mm256_loadu_ps(p + i);
        const __m256 gt = _mm256_cmp_ps(x, lv, _CMP_GT_OQ);
        lv = _mm256_blendv_ps(lv, x, gt);
        li = _mm256_blendv_epi8(li, idx, _mm256_castps_si256(gt));
        idx = _mm256_add_epi32(idx, eight);
    }
    alignas(32) float fv[8];
    alignas(32) int fi[8];
    _mm256_store_ps(fv, lv);
    _mm256_store_si256(reinterpret_cast<__m256i*>(fi), li);
    int best = -1;
    float bv = 0.0f;
    for (int j = 0; j < 8; ++j)
        if (fi[j] >= 0 && (best < 0 || fv[j] > bv || (fv[j] == bv && fi[j] < best))) { bv = fv[j]; best = fi[j]; }
    // nothing above -inf in the vector part (or none): p[0] stands, as in the scalar loop
    if (best < 0) { best = 0; bv = p[0]; }
    for (; i < n; ++i)
        if (p[i] > bv) { bv = p[i]; best = static_cast<int>(i); }
    return best;
}

// The app's greedy (Engine::logits_view, Sampler::sample_greedy): bf16-rounded logits, subnormals to zero, lowest id on a tie.
int argmax_bf16(const std::vector<float>& v, size_t n) {
    int best = 0;
    float bv = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n; ++i) {
        const float x = std::fpclassify(v[i]) == FP_SUBNORMAL ? 0.0f : open_qwen36::bf16_to_f32(open_qwen36::f32_to_bf16(v[i]));
        if (x > bv) { bv = x; best = static_cast<int>(i); }
    }
    return best;
}

void dump(const std::string& prefix, int t, const std::vector<float>& v) {
    std::string p = prefix + "_t" + std::to_string(t) + ".bin";
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * 4));
    if (!f) throw std::runtime_error("cannot write " + p);
    std::fprintf(stderr, "wrote %s\n", p.c_str());
}

/// 0167/#32: position-indexed (not sequence-indexed) so a --gemm-block run
/// and a plain run dump the SAME filename for the SAME absolute prompt
/// position, however many dispatches produced it.
void dump_pos(const std::string& prefix, int pos, const std::vector<float>& v) {
    std::string p = prefix + "_p" + std::to_string(pos) + ".bin";
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * 4));
    if (!f) throw std::runtime_error("cannot write " + p);
    std::fprintf(stderr, "wrote %s\n", p.c_str());
}

struct Args {
    CoreConfig cfg;
    std::vector<int> ids;
    std::vector<std::string> images;  // --image <file.ppm>: binary PPM, both sides multiples of patch * merge (OPEN-VISION-BLOCK)
    bool image_seq = false;           // --image-seq: the image prompt one step a row, not on the block route
    std::string ids_list, list_out;  // --ids-list: one prompt a line; its logits at every position and greedy ids go to --list-out
    std::vector<int> ids2;          // a second prompt prefilled after ids at the position they ended (a chat turn)
    int max_tokens = 16;
    std::string dump_prefix;
    bool twice = false;
    int repeat = 1;
    int gap_ms = 0;
    int at_position = 0;
    bool gemm_block = false;        // 0167/#32: prefill via step_gemm_block()
    bool block_major = false;       // --block-major: force the old block-at-a-time schedule
    bool prefill_logits = false;    // 0167/#32: logits (dump_pos) at every prefill position reached
    std::string logit_stats;        // per-position next-token log-prob, argmax and top 8 from logit_stats_from on
    size_t logit_stats_from = 0;
    std::string dump_act;           // bring-up: "<layer>:<off>:<bytes>:<path>"
    std::string dump_kv;            // bring-up: every attention layer's KV rows [0, pos) -> <prefix>_L<j>.bin
    int bench = 0;                  // --bench N[:LAYER]: time the route's dispatches instead of running a prompt
    int bench_layer = 0;            // which layer's route -- the 35B's two types run different GEMM shapes
    int bench_decode = 0;           // --bench-decode N: the same for the per-token program
    int det_step = 0;               // --det-step N: the --ids steps from --at-position, N times, compared
    bool det_full = false;          // --det-full: compare every buffer a step writes, not only the logits
    int bench_step = 0;             // --bench-step N: the REAL step, min of N, at --at-position
    std::string bench_kernel;       // --bench-kernel NAME:REPS[:LAYER]: one kernel, over and over
    int verify_check = 0;           // --verify-check N: N verify passes against plain steps (OPEN-VERIFY-ROWS-QWEN36MOE)
    int mtp_accept = 0;             // --mtp-accept N: N greedy plain steps, each scored against the MTP layer's draft
    int spec_dflash2 = 0;           // --spec-dflash2 N: N greedy tokens plain, then by DFlash 2 drafts + verify passes
    bool spec_lookup_verify = false; // --spec-lookup-verify N: the same loop with prompt-lookup drafts
    int draft_bench = 0;            // --draft-bench N: time N DFlash 2 block passes on synthetic taps
    std::string draft, draft_kernels, target_gguf;   // --draft <gguf>, --draft-kernels <dir>, --target-gguf <gguf>
    int spec_mtp = 0;               // --spec-mtp N: N greedy tokens plain, then by MTP draft + verify pass; compared and timed
    std::string pmode = "performance";   // --pmode: the NPU power mode to set first ("none" leaves it)
    std::string decode_route;        // Stage 2.7: --decode-route {npu,host,auto} (default: the env's initial route)
    std::string decode_schedule;    // Stage 2.7: --decode-schedule "6n,6h,6n" -- per-step routes in the decode loop
    int rows_check = 0;             // OPEN-DECODE-ROWS: N decode steps, then the same positions as L-row passes
    int uno = 0;                    // OPEN-UNO-DECODE: N tokens by Uno's two-pass cycle, then by decode
    int spec = 0;                   // OPEN-SPEC-LOOKUP: N tokens by the per-cycle policy, then by decode
    int spec_probe = 0;             // N greedy tokens by draft passes, each position's drafts to --spec-dump
    bool spec_probe_seed = false;   // --spec-probe-seed: the draft rows' inputs are lookup drafts where it has any
    std::string spec_mode = "adaptive";
    int spec_nmax = 4, spec_nmin = 1;
    bool spec_extend = true;
    std::string spec_dump;
};

/// Set the NPU power mode, exactly as the app does for `run` / `serve` / `bench`
/// (src/src/main.cpp). The app has always done this and this CLI never did, so a
/// standalone measurement silently inherited whatever mode the last app run left
/// behind -- and the mode is worth about 2x on this hardware, which made open and
/// closed numbers taken minutes apart incomparable for reasons neither engine
/// controlled. Anything measured here now starts from a stated mode.
void set_power_mode(const std::string& mode) {
    if (mode == "none") return;
    if (mode != "default" && mode != "powersaver" && mode != "balanced" && mode != "performance" && mode != "turbo") {
        std::fprintf(stderr, "invalid --pmode %s (default, powersaver, balanced, performance, turbo, none)\n", mode.c_str());
        std::exit(2);
    }
#ifdef _WIN32
    const std::string cmd = "cd \"C:\\Windows\\System32\\AMD\" && .\\xrt-smi.exe configure --pmode " + mode + " > NUL 2>&1";
#else
    const std::string cmd = "xrt-smi configure --pmode " + mode + " > /dev/null 2>&1";
#endif
    const int rc = std::system(cmd.c_str());
    std::fprintf(stderr, "NPU power mode: %s%s\n", mode.c_str(), rc == 0 ? "" : " (xrt-smi failed; mode is whatever it was)");
}

/// Write a slice of a layer's act scratch to a file, so a bring-up run can compare one
/// stage's output against the reference instead of inferring it from the logits.
void dump_act_slice(Core& core, const std::string& spec) {
    if (spec.rfind("all:", 0) == 0) {                     // "all:<prefix>": every layer's whole act -> <prefix>_L<j>.bin
        const std::string pre = spec.substr(4);
        for (int l = 0; l < core.num_layers(); ++l) {
            std::vector<uint8_t> buf(core.act_bytes(l));
            core.read_act(l, 0, buf.size(), buf.data());
            const std::string path = pre + "_L" + std::to_string(l) + ".bin";
            std::FILE* f = std::fopen(path.c_str(), "wb");
            if (!f) { std::fprintf(stderr, "cannot write %s\n", path.c_str()); return; }
            std::fwrite(buf.data(), 1, buf.size(), f);
            std::fclose(f);
        }
        std::fprintf(stderr, "wrote every layer's act -> %s_L*.bin\n", pre.c_str());
        return;
    }
    int layer = 0; long long off = 0, n = 0;
    char path[512] = {0};
    if (std::sscanf(spec.c_str(), "%d:%lld:%lld:%511s", &layer, &off, &n, path) != 4 || n <= 0) {
        std::fprintf(stderr, "--dump-act wants <layer>:<off>:<bytes>:<path>, got %s\n", spec.c_str());
        return;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(n));
    core.read_act(layer, static_cast<size_t>(off), buf.size(), buf.data());
    std::FILE* f = std::fopen(path, "wb");
    if (!f) { std::fprintf(stderr, "cannot write %s\n", path); return; }
    std::fwrite(buf.data(), 1, buf.size(), f);
    std::fclose(f);
    std::fprintf(stderr, "wrote %lld B of layer %d act at %lld -> %s\n", n, layer, off, path);
}

Args parse(int argc, char** argv) {
    Args a;
    a.cfg.model_dir = std::getenv("OFLM_MODEL_DIR") ? std::getenv("OFLM_MODEL_DIR") : "";
    a.cfg.kernel_dir = std::getenv("OFLM_OPEN_KERNELS_DIR") ? std::getenv("OFLM_OPEN_KERNELS_DIR") : "";
    if (const char* pm = std::getenv("OFLM_OPEN_PREFILL_MODE")) a.cfg.prefill_mode = pm;
    if (const char* pp = std::getenv("OFLM_OPEN_PREFILL_PRECISION"))
        a.cfg.prefill_precision = open_qwen36::prefill_precision_switch::parse(pp);
    // PHASE 23 attribution: name the roles that run the experimental arithmetic.
    if (const char* rp = std::getenv("OFLM_OPEN_PREFILL_ROLES"))
        a.cfg.prefill_role_precision = open_qwen36::prefill_precision_switch::parse_roles(rp);
    if (const char* rm = std::getenv("OFLM_OPEN_PREFILL_ROLE_MODE"))
        a.cfg.prefill_role_mode = open_qwen36::prefill_precision_switch::parse(rm);
    bool no_draft = false;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", k.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (k == "--model") a.cfg.model_dir = val();
        else if (k == "--kernels") a.cfg.kernel_dir = val();
        else if (k == "--prefill-mode") a.cfg.prefill_mode = val();
        else if (k == "--prefill-precision") a.cfg.prefill_precision = open_qwen36::prefill_precision_switch::parse(val());
        else if (k == "--prefill-roles") a.cfg.prefill_role_precision = open_qwen36::prefill_precision_switch::parse_roles(val());
        else if (k == "--prefill-role-mode") a.cfg.prefill_role_mode = open_qwen36::prefill_precision_switch::parse(val());
        else if (k == "--ids") a.ids = parse_ids(val());
        else if (k == "--ids-list") a.ids_list = val();
        else if (k == "--list-out") a.list_out = val();
        else if (k == "--ids2") a.ids2 = parse_ids(val());
        else if (k == "--ids2-file") {
            std::ifstream f(val());
            std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            a.ids2 = parse_ids(s);
        }
        else if (k == "--ids-file") {
            std::ifstream f(val());
            std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            a.ids = parse_ids(s);
        } else if (k == "--max-tokens") a.max_tokens = std::atoi(val().c_str());
        else if (k == "--layers") a.cfg.num_layers = std::atoi(val().c_str());
        else if (k == "--max-ctx") a.cfg.max_ctx = static_cast<size_t>(std::atoll(val().c_str()));
        else if (k == "--dump-logits") a.dump_prefix = val();
        else if (k == "--twice") a.twice = true;
        else if (k == "--repeat") a.repeat = std::atoi(val().c_str());
        else if (k == "--at-position") a.at_position = std::atoi(val().c_str());
        else if (k == "--dump-act") a.dump_act = val();            // "<layer>:<off>:<n>:<path>"
        else if (k == "--dump-kv") a.dump_kv = val();
        else if (k == "--quiet") a.cfg.verbose = false;
        else if (k == "--gemm-block") a.gemm_block = true;
        else if (k == "--image") a.images.push_back(val());
        else if (k == "--image-seq") a.image_seq = true;
        else if (k == "--block-major") a.block_major = true;
        else if (k == "--prefill-logits") a.prefill_logits = true;
        else if (k == "--logit-stats") a.logit_stats = val();
        else if (k == "--logit-stats-from") a.logit_stats_from = static_cast<size_t>(std::atoll(val().c_str()));
        else if (k == "--bench") {
            const std::string v = val();
            const size_t c = v.find(':');
            a.bench = std::atoi(v.substr(0, c).c_str());
            if (c != std::string::npos) a.bench_layer = std::atoi(v.substr(c + 1).c_str());
        }
        else if (k == "--bench-decode") a.bench_decode = std::atoi(val().c_str());
        else if (k == "--det-step") a.det_step = std::atoi(val().c_str());
        else if (k == "--det-full") a.det_full = true;
        else if (k == "--bench-step") a.bench_step = std::atoi(val().c_str());
        else if (k == "--bench-kernel") a.bench_kernel = val();
        else if (k == "--verify-check") a.verify_check = std::atoi(val().c_str());
        else if (k == "--mtp-accept") a.mtp_accept = std::atoi(val().c_str());
        else if (k == "--spec-mtp") a.spec_mtp = std::atoi(val().c_str());
        else if (k == "--spec-dflash2") a.spec_dflash2 = std::atoi(val().c_str());
        else if (k == "--spec-lookup-verify") { a.spec_dflash2 = std::atoi(val().c_str()); a.spec_lookup_verify = true; }
        else if (k == "--draft-bench") a.draft_bench = std::atoi(val().c_str());
        else if (k == "--draft") a.draft = val();
        else if (k == "--draft-kernels") a.draft_kernels = val();
        else if (k == "--target-gguf") a.target_gguf = val();
        else if (k == "--pmode") a.pmode = val();
        // The server has a host gap right here that the CLI does not: between the last
        // prefill dispatch and the first decode one it samples, detokenises and writes
        // the first SSE chunk to a socket. Every dx timeout so far has landed on that
        // dispatch, so this makes the gap reproducible without the server.
        else if (k == "--gap-ms") a.gap_ms = std::atoi(val().c_str());
        else if (k == "--timeout-ms") a.cfg.timeout_ms = static_cast<unsigned>(std::strtoul(val().c_str(), nullptr, 10));
        else if (k == "--decode-route") a.decode_route = val();          // Stage 2.7
        else if (k == "--decode-schedule") a.decode_schedule = val();     // Stage 2.7
        else if (k == "--rows-check") a.rows_check = std::atoi(val().c_str());
        else if (k == "--uno") { a.uno = std::atoi(val().c_str()); a.cfg.draft = true; }
        // the drafter is prompt lookup; the Uno adapter stays off unless --uno asks for it
        else if (k == "--spec") a.spec = std::atoi(val().c_str());
        else if (k == "--spec-probe") a.spec_probe = std::atoi(val().c_str());
        else if (k == "--spec-mode") a.spec_mode = val();
        else if (k == "--spec-ngram") {
            const std::string v = val();
            const size_t c = v.find(':');
            a.spec_nmax = std::atoi(v.substr(0, c).c_str());
            if (c != std::string::npos) a.spec_nmin = std::atoi(v.substr(c + 1).c_str());
        }
        else if (k == "--spec-no-extend") a.spec_extend = false;
        else if (k == "--spec-probe-seed") a.spec_probe_seed = true;
        else if (k == "--spec-dump") a.spec_dump = val();
        else if (k == "--no-draft") no_draft = true;
        else { std::fprintf(stderr, "unknown option %s\n", k.c_str()); std::exit(2); }
    }
    if (no_draft) a.cfg.draft = false;
    if (a.cfg.model_dir.empty() || a.cfg.kernel_dir.empty() || (a.ids.empty() && a.ids_list.empty())) {
        std::fprintf(stderr, "usage: open_qwen36_cli --model <dir> --kernels <dir> --ids 1,2,3 [--max-tokens N] "
                             "[--layers N] [--max-ctx N] [--dump-logits <prefix>] [--twice] [--at-position P] "
                             "[--gemm-block] [--block-major] [--prefill-logits] [--bench N[:LAYER]] [--bench-decode N] "
                             "[--bench-step N] [--bench-kernel NAME:REPS[:LAYER]] [--pmode MODE] "
                             "[--prefill-mode fast|lean|accurate|bfp16] [--ids2 1,2 | --ids2-file <path>] "
                             "[--ids-list <file> --list-out <dir>] [--rows-check N] [--uno N] "
                             "[--spec N [--spec-mode adaptive|lookup|lookup-uno|uno|plain] [--spec-ngram NMAX[:NMIN]] "
                             "[--spec-no-extend] [--no-draft]] [--spec-probe N --spec-dump <json> [--spec-probe-seed]]\n");
        std::exit(2);
    }
    return a;
}

// OPEN-DECODE-ROWS
int rows_check(Core& core, const Args& a, int n) {
    const size_t L = core.rows_l(), V = core.vocab();
    if (!L) { std::fprintf(stderr, "rows-check: this kernel set has no L-row pass\n"); return 1; }
    const size_t P = a.ids.size();
    std::vector<int> seq(a.ids);
    std::vector<std::vector<float>> lg;
    if (a.gemm_block && core.layer_major_ok() && P > 1) {
        core.step_gemm_prompt(std::vector<int>(a.ids.begin(), a.ids.end() - 1), false);
        core.step(a.ids[P - 1], true);
    } else {
        for (size_t i = 0; i < P; ++i) core.step(a.ids[i], i + 1 == P);
    }
    double step_ms = 0;
    for (int t = 0; t < n; ++t) {
        lg.emplace_back(core.logits().begin(), core.logits().end());
        seq.push_back(argmax_bf16(core.logits(), core.real_vocab()));
        if (t + 1 == n) break;
        core.step(seq.back(), true);
        step_ms += core.last_timing().total_ms;
    }
    int bad = 0, flips = 0, close = 0;
    double rows_ms = 0, min_corr = 1;
    size_t passes = 0;
    for (size_t p0 = P - 1; p0 + L <= P - 1 + lg.size(); p0 += L) {
        core.seek(static_cast<int>(p0));
        std::vector<int> am(L);
        core.step_rows(&seq[p0], am.data(), true);
        rows_ms += core.rows_ms();
        ++passes;
        for (size_t j = 0; j < L; ++j) {
            const std::vector<float>& ref = lg[p0 + j - (P - 1)];
            const float* got = core.rows_logits(j);
            size_t diff = 0;
            double sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
            for (size_t v = 0; v < V; ++v) {
                diff += std::memcmp(&ref[v], &got[v], 4) != 0;
                sx += ref[v]; sy += got[v]; sxx += double(ref[v]) * ref[v]; syy += double(got[v]) * got[v]; sxy += double(ref[v]) * got[v];
            }
            const double nv = static_cast<double>(V);
            const double corr = (sxy - sx * sy / nv) / std::sqrt(std::max(1e-30, (sxx - sx * sx / nv) * (syy - sy * sy / nv)));
            min_corr = std::min(min_corr, corr);
            const bool same = am[j] == seq[p0 + j + 1];
            const bool ok = diff == 0 && same;
            flips += !same;
            close += !ok && same && corr >= 0.9998;
            bad += !ok;
            std::printf("rows @%zu row %zu: %s argmax %d step %d, %zu of %zu logits differ, corr %.6f\n", p0, j,
                        ok ? "PASS" : "FAIL", am[j], seq[p0 + j + 1], diff, V, corr);
        }
    }
    const double per_step = step_ms / std::max(1, n - 1);
    if (passes)
        std::fprintf(stderr, "rows-check: %zu passes of %zu rows, %.1f ms a pass; decode %.1f ms a step (%.2fx)\n",
                     passes, L, rows_ms / passes, per_step, (rows_ms / passes) / per_step);
    if (!passes) {
        std::fprintf(stderr, "rows-check: no complete L-row pass was checked; request at least %zu tokens\n", L);
        return 1;
    }
    if (bad && !flips && close == bad) {
        std::printf("ROWS CLOSE (%d rows not bit-identical, min corr %.6f, argmax all equal)\n", bad, min_corr);
        return 0;
    }
    std::printf(bad ? "ROWS FAIL (%d rows, %d argmax flips, min corr %.6f)\n" : "ROWS PASS\n", bad, flips, min_corr);
    return bad;
}

// OPEN-UNO-DECODE: IFM's two-pass cycle (nano_vllm_uno two_pass_decoding.py), then plain decode it must reproduce.
int uno(Core& core, const Args& a, int n) {
    using clock = std::chrono::steady_clock;
    const size_t L = core.rows_l();
    if (!L || !core.has_draft()) { std::fprintf(stderr, "uno: this kernel set or model has no draft pass\n"); return 1; }
    const size_t P = a.ids.size();
    std::mt19937 rng(0);
    std::uniform_int_distribution<int> noise(1, static_cast<int>(core.uno_noise_bound()) - 1);   // the adapter's [1, N)
    for (size_t i = 0; i + 1 < P; ++i) core.step(a.ids[i], false);
    std::vector<int> out, hist(L, 0), dr(L), vr(L), am(L), av(L);
    int seed = a.ids[P - 1];
    size_t cycles = 0;
    const auto t0 = clock::now();
    while (out.size() < static_cast<size_t>(n)) {
        const int p = core.position();                  // the seed's own position
        dr[0] = seed;
        for (size_t j = 1; j < L; ++j) dr[j] = noise(rng);
        core.step_rows(dr.data(), am.data(), false, true);
        vr[0] = am[0];
        for (size_t j = 1; j < L; ++j) vr[j] = am[j];
        core.seek(p + 1);
        core.step_rows(vr.data(), av.data(), false, false);
        size_t k = 0;
        while (k + 1 < L && vr[k + 1] == av[k]) ++k;    // draft k+1 checked by verify row k
        ++hist[k];
        ++cycles;
        for (size_t j = 0; j <= k; ++j) out.push_back(vr[j]);
        out.push_back(av[k]);
        seed = av[k];
        core.seek(p + 2 + static_cast<int>(k));
    }
    const double uno_ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    out.resize(n);
    std::string h;
    for (size_t j = 0; j < L; ++j) h += (j ? " " : "") + std::to_string(hist[j]);
    std::fprintf(stderr, "uno: %d tokens in %zu cycles (%.2f a cycle, accepted-draft histogram %s): %.1f ms/token "
                         "(%.2f tok/s)\n", n, cycles, static_cast<double>(n) / cycles, h.c_str(), uno_ms / n,
                 1000.0 * n / uno_ms);
    for (int t : out) std::printf("token %d\n", t);
    // plain decode from the same prompt
    core.seek(0);
    for (size_t i = 0; i < P; ++i) core.step(a.ids[i], i + 1 == P);
    std::vector<int> ar;
    const auto t1 = clock::now();
    for (int t = 0; t < n; ++t) {
        ar.push_back(argmax_bf16(core.logits(), core.real_vocab()));
        if (t + 1 < n) core.step(ar.back(), true);
    }
    const double ar_ms = std::chrono::duration<double, std::milli>(clock::now() - t1).count();
    size_t first = 0;
    while (first < ar.size() && ar[first] == out[first]) ++first;
    std::fprintf(stderr, "decode: %d tokens, %.1f ms/token (%.2f tok/s); uno is %.2fx\n", n, ar_ms / std::max(1, n - 1),
                 1000.0 * (n - 1) / ar_ms, (ar_ms / std::max(1, n - 1)) / (uno_ms / n));
    if (first == ar.size()) std::printf("UNO IDENTICAL to decode over %d tokens\n", n);
    else std::printf("UNO DIFFERS from decode at token %zu (%d vs %d)\n", first, out[first], ar[first]);
    return first == ar.size() ? 0 : 1;
}

// The prompt but its last token, whose row the first cycle steps: every side of a comparison starts from one cache.
void prefill_but_last(Core& core, const Args& a) {
    const size_t P = a.ids.size();
    if (a.gemm_block && core.layer_major_ok() && P > 1)
        core.step_gemm_prompt(std::vector<int>(a.ids.begin(), a.ids.end() - 1), false);
    else
        for (size_t i = 0; i + 1 < P; ++i) core.step(a.ids[i], false);
}

std::vector<int> plain_reference(Core& core, const Args& a, int n, double& ms) {
    core.seek(0);
    prefill_but_last(core, a);
    core.step(a.ids.back(), true);
    std::vector<int> ar;
    const auto t1 = std::chrono::steady_clock::now();
    for (int t = 0; t < n; ++t) {
        ar.push_back(argmax_bf16(core.logits(), core.real_vocab()));
        if (t + 1 < n) core.step(ar.back(), true);
    }
    ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    return ar;
}

bool spec_policy_mode(const std::string& s, open_qwen36::SpecPolicy::Mode& m) {
    using M = open_qwen36::SpecPolicy::Mode;
    if (s == "adaptive") m = M::adaptive;
    else if (s == "lookup") m = M::lookup;
    else if (s == "lookup-uno") m = M::lookup_uno;
    else if (s == "uno") m = M::uno;
    else if (s == "plain") m = M::plain;
    else return false;
    return true;
}

// OPEN-SPEC-LOOKUP: each cycle a lookup verify pass, Uno's two passes or a plain step, then the plain decode it must equal.
int spec(Core& core, const Args& a, int n) {
    using clock = std::chrono::steady_clock;
    using open_qwen36::SpecMethod;
    const size_t L = core.rows_l();
    if (!L) { std::fprintf(stderr, "spec: this kernel set has no L-row pass\n"); return 1; }
    open_qwen36::SpecPolicy pol;
    if (!spec_policy_mode(a.spec_mode, pol.mode)) {
        std::fprintf(stderr, "--spec-mode wants adaptive, lookup, lookup-uno, uno or plain, got %s\n", a.spec_mode.c_str());
        return 2;
    }
    const bool uno_ok = core.has_draft();
    const size_t P = a.ids.size(), cap = core.max_ctx();
    std::mt19937 rng(0);
    std::uniform_int_distribution<int> noise(1, std::max(1, static_cast<int>(core.uno_noise_bound()) - 1));
    prefill_but_last(core, a);
    std::vector<int> hist(a.ids), out, drafts, vr(L), av(L), dr(L), am(L);
    int pending = a.ids[P - 1];
    struct Tally { size_t cycles = 0, tokens = 0; double ms = 0; };
    Tally tl[3];
    size_t by_n[5] = {}, acc_n[5] = {}, passes[3] = {};
    double lookup_ms = 0, pass_ms[3] = {};
    std::string trace;
    const auto t0 = clock::now();
    while (out.size() < static_cast<size_t>(n)) {
        const int p = core.position();
        const auto tq = clock::now();
        const int matched = open_qwen36::lookup_drafts(hist.data(), hist.size(), L - 1, a.spec_nmax, a.spec_nmin, drafts,
                                                       a.spec_extend);
        lookup_ms += std::chrono::duration<double, std::milli>(clock::now() - tq).count();
        // strict: the cycle's last seek lands on its next position, which must itself be inside the capacity
        const SpecMethod m = pol.choose(matched, static_cast<size_t>(p) + L < cap,
                                        uno_ok && static_cast<size_t>(p) + 1 + L < cap);
        const auto tc = clock::now();
        std::vector<int> got;
        size_t k = 0;
        double ms3[3] = {};
        if (m == SpecMethod::plain) {
            core.step(pending, true);
            ms3[0] = core.last_timing().total_ms;
            got.push_back(argmax_bf16(core.logits(), core.real_vocab()));
        } else if (m == SpecMethod::lookup) {
            vr[0] = pending;
            for (size_t j = 1; j < L; ++j) vr[j] = j - 1 < drafts.size() ? drafts[j - 1] : vr[j - 1];
            core.step_rows(vr.data(), av.data(), false, false);
            ms3[1] = core.rows_ms();
            while (k + 1 < L && vr[k + 1] == av[k]) ++k;    // draft k+1 checked by verify row k
            for (size_t j = 0; j <= k; ++j) got.push_back(av[j]);
            core.seek(p + 1 + static_cast<int>(k));
            ++by_n[std::min(matched, 4)];
            acc_n[std::min(matched, 4)] += k;
        } else {
            dr[0] = pending;
            for (size_t j = 1; j < L; ++j) dr[j] = noise(rng);
            core.step_rows(dr.data(), am.data(), false, true);
            ms3[2] = core.rows_ms();
            core.seek(p + 1);
            core.step_rows(am.data(), av.data(), false, false);
            ms3[1] = core.rows_ms();
            while (k + 1 < L && am[k + 1] == av[k]) ++k;
            for (size_t j = 0; j <= k; ++j) got.push_back(am[j]);
            got.push_back(av[k]);
            core.seek(p + 2 + static_cast<int>(k));
        }
        const double cyc = std::chrono::duration<double, std::milli>(clock::now() - tc).count();
        Tally& t = tl[static_cast<int>(m)];
        ++t.cycles;
        t.tokens += got.size();
        t.ms += cyc;
        for (int i = 0; i < 3; ++i)
            if (ms3[i] > 0) { pass_ms[i] += ms3[i]; ++passes[i]; }
        pol.record(m, matched, static_cast<int>(k), ms3[0], ms3[1], ms3[2]);
        if (!a.spec_dump.empty())
            trace += std::string(trace.empty() ? "" : ",\n") + "[" + std::to_string(p) + ",\"" + open_qwen36::spec_method_name(m) + "\"," +
                     std::to_string(matched) + "," + std::to_string(k) + "," + std::to_string(got.size()) + "," +
                     std::to_string(cyc) + "]";
        for (int tok : got) { out.push_back(tok); hist.push_back(tok); }
        pending = got.back();
    }
    const double spec_ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    out.resize(n);
    size_t cycles = 0;
    for (const Tally& t : tl) cycles += t.cycles;
    std::fprintf(stderr, "spec: %d tokens in %zu cycles (%.2f a cycle), mode %s: %.1f ms/token (%.2f tok/s); lookup %.3f ms a cycle\n",
                 n, cycles, static_cast<double>(n) / cycles, a.spec_mode.c_str(), spec_ms / n, 1000.0 * n / spec_ms,
                 lookup_ms / cycles);
    for (int i = 0; i < 3; ++i)
        if (tl[i].cycles)
            std::fprintf(stderr, "spec %-6s: %zu cycles, %zu tokens (%.2f a cycle), %.2f ms a cycle\n",
                         open_qwen36::spec_method_name(static_cast<SpecMethod>(i)), tl[i].cycles, tl[i].tokens,
                         static_cast<double>(tl[i].tokens) / tl[i].cycles, tl[i].ms / tl[i].cycles);
    std::string bn;
    for (int g = 1; g <= 4; ++g)
        if (by_n[g]) bn += " n" + std::to_string(g) + " " + std::to_string(by_n[g]) + "/" + std::to_string(acc_n[g]);
    if (!bn.empty()) std::fprintf(stderr, "spec lookup passes / drafts accepted by matched n:%s\n", bn.c_str());
    std::fprintf(stderr, "spec pass ms: step %.2f (%zu), verify %.2f (%zu), draft %.2f (%zu)\n",
                 passes[0] ? pass_ms[0] / passes[0] : 0.0, passes[0], passes[1] ? pass_ms[1] / passes[1] : 0.0, passes[1],
                 passes[2] ? pass_ms[2] / passes[2] : 0.0, passes[2]);
    for (int t : out) std::printf("token %d\n", t);
    if (!a.spec_dump.empty()) {
        std::ofstream f(a.spec_dump);
        f << "{\"prompt_len\": " << P << ", \"mode\": \"" << a.spec_mode << "\", \"cycles\": [\n" << trace << "\n]}\n";
    }
    double ar_ms = 0;
    const std::vector<int> ar = plain_reference(core, a, n, ar_ms);
    size_t first = 0;
    while (first < ar.size() && ar[first] == out[first]) ++first;
    std::fprintf(stderr, "decode: %d tokens, %.1f ms/token (%.2f tok/s); spec is %.2fx\n", n, ar_ms / std::max(1, n - 1),
                 1000.0 * (n - 1) / ar_ms, (ar_ms / std::max(1, n - 1)) / (spec_ms / n));
    if (first == ar.size()) std::printf("SPEC IDENTICAL to decode over %d tokens\n", n);
    else std::printf("SPEC DIFFERS from decode at token %zu (%d vs %d)\n", first, out[first], ar[first]);
    return first == ar.size() ? 0 : 1;
}

// Greedy decode by draft passes: row 0 is the decode step, rows 1.. are the drafts a Uno cycle seeded there would verify.
int spec_probe(Core& core, const Args& a, int n) {
    const size_t L = core.rows_l();
    if (!L) { std::fprintf(stderr, "spec-probe: this kernel set has no L-row pass\n"); return 1; }
    if (a.spec_dump.empty()) { std::fprintf(stderr, "spec-probe needs --spec-dump <json>\n"); return 2; }
    const bool draft = core.has_draft();
    const size_t P = a.ids.size();
    std::mt19937 rng(0);
    std::uniform_int_distribution<int> noise(1, std::max(1, static_cast<int>(core.uno_noise_bound()) - 1));
    prefill_but_last(core, a);
    std::vector<int> seq(a.ids), dr(L), am(L), look;
    std::string uno;
    double ms = 0;
    int done = 0;
    for (; done < n; ++done) {
        const int p = core.position();
        if (static_cast<size_t>(p) + L > core.max_ctx()) break;
        dr[0] = seq.back();
        for (size_t j = 1; j < L; ++j) dr[j] = draft ? noise(rng) : dr[0];
        // a what-if: the draft rows start from the lookup's guess of their own positions instead of noise
        if (draft && a.spec_probe_seed && open_qwen36::lookup_drafts(seq.data(), seq.size(), L - 1, a.spec_nmax, a.spec_nmin, look))
            for (size_t j = 1; j < L; ++j) dr[j] = j - 1 < look.size() ? look[j - 1] : dr[j - 1];
        core.step_rows(dr.data(), am.data(), false, draft);
        ms += core.rows_ms();
        uno += std::string(uno.empty() ? "" : ",") + "[";
        for (size_t j = 1; j < L; ++j) uno += std::to_string(am[j]) + (j + 1 < L ? "," : "");
        uno += "]";
        seq.push_back(am[0]);
        core.seek(p + 1);
    }
    std::ofstream f(a.spec_dump);
    const double per = done ? ms / done : 0.0;
    f << "{\"prompt_len\": " << P << ", \"draft\": " << (draft ? "true" : "false") << ", \"pass_ms\": " << per
      << ", \"ids\": [";
    for (size_t i = 0; i < seq.size(); ++i) f << (i ? "," : "") << seq[i];
    f << "], \"uno\": [" << uno << "]}\n";
    std::fprintf(stderr, "spec-probe: %zu tokens after %zu, %.2f ms a pass -> %s\n", seq.size() - P, P, per, a.spec_dump.c_str());
    return 0;
}


/// Prefill + greedy decode; returns the produced ids.
std::vector<int> request(Core& core, const Args& a) {
    using clock = std::chrono::steady_clock;
    core.reset();
    if (a.at_position > 0) {
        // Capacity check: jump the position so the next token's attention
        // window spans P rows (the rows in between are the zeroed buffer).
        std::fprintf(stderr, "seeking to position %d\n", a.at_position);
        core.seek(a.at_position);
    }
    auto t0 = clock::now();
    int dumped = 0;
    // 0167/#32: --gemm-block prefills the WHOLE prompt in GT-wide blocks via
    // step_gemm_block() (never falling back to step() for a short tail -- the
    // last block is padded with a repeated in-range id, hardware-proven exact
    // for the real columns). --prefill-logits forces logits (want_logits) at
    // every position reached, dumped by ABSOLUTE position (dump_pos), so a
    // --gemm-block run and a plain run can be diffed position for position
    // over the SAME --ids.
    // Stage lines shared by both schedules: which stage to work on, when the line above
    // says the route is too slow.
    auto stages = [&](const char* what, size_t n0, size_t n1, size_t t_real) {
        const auto& tm = core.last_timing();
        std::fprintf(stderr, "  %s [%zu,%zu) t_real=%zu: %.1f ms (GEMM %.1f, host %.1f, per-token %.1f, lm_head %.1f)\n",
                     what, n0, n1, t_real, tm.total_ms, tm.part0_ms, tm.part1_ms, tm.route_ms, tm.lmhead_ms);
        std::fprintf(stderr,
                     "      mid %.1f (dn conv %.1f, dn rule %.1f, attn %.1f), prenorm %.1f, gemm tile %.1f,"
                     " gemm tr %.1f, tail %.1f, shared %.1f, state %.1f, sync %.1f, setup %.1f"
                     " | moe prep %.1f, patch %.1f, run %.1f, read %.1f | qkv scatter %.1f | npu prep %.1f | rope+kv %.1f, qpack %.1f, qsync %.1f | residue %.1f\n",
                     tm.mid_ms, tm.dn_conv_ms, tm.dn_rule_ms, tm.attn_ms, tm.prenorm_ms, tm.gemm_tile_ms,
                     tm.gemm_tr_ms, tm.tail_ms, tm.shared_ms, tm.state_ms, tm.sync_ms, tm.setup_ms,
                     tm.moe_prep_ms, tm.moe_patch_ms, tm.moe_run_ms, tm.moe_read_ms,
                     tm.qkv_scatter_ms, tm.prep_ms, tm.rope_ms, tm.qpack_ms, tm.qsync_ms,
                     tm.total_ms - tm.part0_ms - tm.part1_ms - tm.route_ms - tm.lmhead_ms);
        for (int s = 0; s < 6; ++s) {
            const auto& g = tm.gemm_stage[s];
            if (g.prep + g.pack + g.sync + g.wait + g.untile + g.post > 0)
                std::fprintf(stderr, "      step %d: prep %.1f, pack %.1f, sync %.1f, wait %.1f, untile %.1f, post %.1f ms\n", s,
                             g.prep, g.pack, g.sync, g.wait, g.untile, g.post);
        }
        for (const auto& [kn, d] : core.take_dispatch_stats())
            std::fprintf(stderr, "      %-22s %4d calls %8.1f ms total %7.3f mean %7.3f min\n", kn.c_str(),
                         d.calls, d.ms, d.ms / d.calls, d.min_ms);
    };
    size_t i = 0;
    // B(2): the whole prompt through each layer before the next, so a layer's MoE streams
    // each expert once for every token of the prompt that wants it instead of once per
    // block. Bit-exact against the block-at-a-time loop below, which --block-major forces.
    if (a.gemm_block && core.layer_major_ok() && !a.block_major) {
        core.set_block_logits_all(a.prefill_logits && !a.dump_prefix.empty() && a.ids2.empty());   // with a turn 2, its positions are the dump
        core.step_gemm_prompt(a.ids, true);
        stages("gemm-prompt", 0, a.ids.size(), a.ids.size());
        for (size_t t = 0; t < core.block_logits().size(); ++t)
            dump_pos(a.dump_prefix, static_cast<int>(t), core.block_logits()[t]);
        if (!a.dump_prefix.empty() && core.block_logits().empty())
            dump_pos(a.dump_prefix, static_cast<int>(a.ids.size() - 1), core.logits());
        if (!a.dump_prefix.empty()) dump(a.dump_prefix, dumped++, core.logits());
        i = a.ids.size();
        if (!a.ids2.empty()) {
            const size_t base = a.ids.size();
            core.set_block_logits_all(a.prefill_logits && !a.dump_prefix.empty());
            core.step_gemm_prompt(a.ids2, true);
            stages("gemm-prompt turn 2", base, base + a.ids2.size(), a.ids2.size());
            for (size_t t = 0; t < core.block_logits().size(); ++t)
                dump_pos(a.dump_prefix, static_cast<int>(base + t), core.block_logits()[t]);
            if (!a.dump_prefix.empty() && core.block_logits().empty())
                dump_pos(a.dump_prefix, static_cast<int>(base + a.ids2.size() - 1), core.logits());
            if (!a.dump_prefix.empty()) dump(a.dump_prefix, dumped++, core.logits());
        }
    } else if (a.gemm_block) {
        size_t GT = core.gemm_block_t();
        if (GT == 0) { std::fprintf(stderr, "ERROR: --gemm-block given but this kernel set has no gemm_block program\n"); std::exit(2); }
        core.set_block_logits_all(a.prefill_logits && !a.dump_prefix.empty());
        std::FILE* ls = a.logit_stats.empty() ? nullptr : std::fopen(a.logit_stats.c_str(), "w");
        while (i < a.ids.size()) {
            size_t t_real = std::min(GT, a.ids.size() - i);
            std::vector<int> blk(a.ids.begin() + static_cast<long>(i), a.ids.begin() + static_cast<long>(i + t_real));
            blk.resize(GT, blk.empty() ? 0 : blk.back());
            const bool stats = ls && i + t_real > a.logit_stats_from;
            if (ls) core.set_block_logits_all(stats);
            bool want = a.prefill_logits || stats || (i + t_real == a.ids.size());
            core.step_gemm_block(blk, t_real, want);
            for (size_t t = 0; stats && t < core.block_logits().size(); ++t) {
                const size_t p = i + t;
                if (p < a.logit_stats_from || p + 1 >= a.ids.size()) continue;
                const std::vector<float>& v = core.block_logits()[t];
                double mx = -1e300, se = 0;
                for (float x : v) mx = std::max(mx, static_cast<double>(x));
                for (float x : v) se += std::exp(static_cast<double>(x) - mx);
                const double lz = mx + std::log(se);
                std::vector<int> top(v.size());
                std::iota(top.begin(), top.end(), 0);
                std::partial_sort(top.begin(), top.begin() + 8, top.end(), [&](int x, int y) { return v[x] > v[y]; });
                std::fprintf(ls, "%zu %d %.6f", p, a.ids[p + 1], v[a.ids[p + 1]] - lz);
                for (int j = 0; j < 8; ++j) std::fprintf(ls, " %d:%.5f", top[j], v[top[j]] - lz);
                std::fprintf(ls, "\n");
            }
            stages("gemm-block", i, i + GT, t_real);
            // every real position of the block, like the sequential path's --prefill-logits
            for (size_t t = 0; t < core.block_logits().size(); ++t)
                dump_pos(a.dump_prefix, static_cast<int>(i + t), core.block_logits()[t]);
            if (!a.dump_prefix.empty() && want && core.block_logits().empty())
                dump_pos(a.dump_prefix, static_cast<int>(i + t_real - 1), core.logits());
            if (!a.dump_prefix.empty() && i + t_real == a.ids.size()) dump(a.dump_prefix, dumped++, core.logits());
            i += t_real;
        }
        if (ls) std::fclose(ls);
    }
    if (!a.ids2.empty() && i < a.ids.size()) {
        std::fprintf(stderr, "ERROR: --ids2 needs --gemm-block on a layer-major kernel set\n");
        std::exit(2);
    }
    for (; i < a.ids.size(); ++i) {
        bool last = i + 1 == a.ids.size();
        bool want = a.prefill_logits || last;
        core.step(a.ids[i], want);
        if (!a.dump_prefix.empty() && want) dump_pos(a.dump_prefix, static_cast<int>(i), core.logits());
        if (!a.dump_prefix.empty() && last) dump(a.dump_prefix, dumped++, core.logits());  // preserve the original _t<i> convention
    }
    if (a.gap_ms > 0) {
        std::fprintf(stderr, "idling %d ms before the first decode dispatch\n", a.gap_ms);
        std::this_thread::sleep_for(std::chrono::milliseconds(a.gap_ms));
    }
    double prefill_ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    std::fprintf(stderr, "prefill %zu tokens: %.0f ms (%.0f ms/token)\n", a.ids.size() + a.ids2.size(), prefill_ms,
                 prefill_ms / (a.ids.size() + a.ids2.size()));

    core.dump_step_trace("prefill");  // finish/reset the trace before timing generation
    // OFLM_OPEN_PROFILE_STEPS=decode:N: the prompt above must not consume the budget.
    core.arm_profile_decode();
    std::vector<int> out;
    auto t1 = clock::now();
    core.take_dispatch_stats();   // prefill's dispatches are not this loop's
    int tok = argmax(core.logits(), core.real_vocab());
    // Stage 2.7 Gate B: the per-step decode schedule ("6n,6h,6n"), the tool for
    // the one-process mid-stream switch test. Entries are (count, route) pairs
    // applied to the decode loop's steps in order; beyond the schedule the last
    // entry's route stays. Letters: n=npu, h=host, a=auto.
    std::vector<std::pair<int, std::string>> sched;
    if (!a.decode_schedule.empty()) {
        size_t at = 0;
        while (at <= a.decode_schedule.size()) {
            const size_t comma = a.decode_schedule.find(',', at);
            const std::string seg = a.decode_schedule.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
            const size_t x = seg.find_first_of("nha");
            if (x == std::string::npos || x == 0 || seg.find_first_of("nha", x + 1) != std::string::npos)
                { std::fprintf(stderr, "--decode-schedule wants <N><n|h|a> segments, got '%s'\n", seg.c_str()); std::exit(2); }
            sched.push_back({std::atoi(seg.substr(0, x).c_str()), seg.substr(x)});
            if (comma == std::string::npos) break;
            at = comma + 1;
        }
    }
    auto sched_route = [&sched](int n) -> const char* {
        auto full = [](const std::string& s) -> const char* {
            if (s == "n") return "npu";
            if (s == "h") return "host";
            if (s == "a") return "auto";
            return s.c_str();
        };
        int acc = 0;
        for (const auto& [cnt, r] : sched)
            if (n < (acc += cnt)) return full(r);
        return sched.empty() ? nullptr : full(sched.back().second);
    };
    for (int n = 0; n < a.max_tokens; ++n) {
        out.push_back(tok);
        std::printf("token %d\n", tok);
        std::fflush(stdout);
        if (n + 1 == a.max_tokens) break;
        if (const char* r = sched_route(n)) core.set_decode_route(r);
        const std::string rt = core.decode_route_at(core.position());
        core.step(tok, true);
        if (!a.dump_prefix.empty()) dump(a.dump_prefix, dumped++, core.logits());
        const auto& tm = core.last_timing();
        std::fprintf(stderr,
                     "  step @%d [%s]: %.1f ms (part0 %.1f, route %.2f, part1 %.1f, lm_head %.1f; embed %.2f, patch %.2f,"
                     " dispatches %.1f)\n",
                     core.position() - 1, rt.c_str(), tm.total_ms, tm.part0_ms, tm.route_ms, tm.part1_ms, tm.lmhead_ms,
                     tm.embed_ms, tm.patch_ms, tm.dispatch_ms);
        for (const auto& [kn, d] : core.take_dispatch_stats())
            std::fprintf(stderr, "      %-22s %4d calls %8.1f ms total %7.3f mean %7.3f min\n", kn.c_str(),
                         d.calls, d.ms, d.ms / d.calls, d.min_ms);
        tok = argmax(core.logits(), core.real_vocab());
    }
    double dec_ms = std::chrono::duration<double, std::milli>(clock::now() - t1).count();
    if (core.late_route_reads())
        std::fprintf(stderr, "late router reads caught so far: %llu\n",
                     static_cast<unsigned long long>(core.late_route_reads()));
    core.dump_step_trace("the decode loop");        // OFLM_OPEN_STEP_TRACE=1; silent otherwise
    if (out.size() > 1)
        std::fprintf(stderr, "decode %zu tokens: %.0f ms/token (%.2f tok/s)\n", out.size() - 1, dec_ms / (out.size() - 1),
                     1000.0 * (out.size() - 1) / dec_ms);
    return out;
}

}  // namespace

// A binary PPM (P6, maxval 255) as the vision prompt's RGB image.
open_qwen36::vision::RgbImage read_ppm(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    auto word = [&]() {
        std::string w;
        char c;
        while (f.get(c)) {
            if (c == '#') { std::string skip; std::getline(f, skip); continue; }
            if (std::isspace(static_cast<unsigned char>(c))) { if (!w.empty()) break; continue; }
            w += c;
        }
        return w;
    };
    if (word() != "P6") throw std::runtime_error(path + " is not a binary PPM (P6)");
    open_qwen36::vision::RgbImage im;
    im.width = std::stoi(word());
    im.height = std::stoi(word());
    if (std::stoi(word()) != 255) throw std::runtime_error(path + ": maxval must be 255");
    im.rgb.resize(static_cast<size_t>(im.width) * im.height * 3);
    f.read(reinterpret_cast<char*>(im.rgb.data()), static_cast<std::streamsize>(im.rgb.size()));
    if (!f) throw std::runtime_error(path + " is short");
    return im;
}

// --draft-bench / --spec-dflash2: the DFlash 2 drafter (OPEN-DRAFT-DFLASH2) on the target's device.
int run_dflash2(Core& core, const Args& a) {
    using Ms = std::chrono::duration<double, std::milli>;
    const bool lookup = a.spec_lookup_verify;
    if (!lookup && (a.draft.empty() || a.draft_kernels.empty() || a.target_gguf.empty())) {
        std::fprintf(stderr, "dflash2: needs --draft <gguf> --draft-kernels <dir> --target-gguf <gguf>\n");
        return 2;
    }
    std::unique_ptr<open_qwen36::dflash2::Proposer> pp;
    if (!lookup) pp = std::make_unique<open_qwen36::dflash2::Proposer>(core, a.draft, a.draft_kernels, a.target_gguf, a.cfg.verbose);
    if (a.draft_bench) {
        auto& d = pp->drafter();
        std::vector<float> taps(64 * d.config().tap_width());
        std::mt19937 rng(1);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : taps) v = nd(rng);
        d.restart(0);
        auto ti = std::chrono::steady_clock::now();
        d.inject(taps.data(), 64);
        const double inject_ms = Ms(std::chrono::steady_clock::now() - ti).count() / 64;
        double best = 1e30, sum = 0;
        for (int i = 0; i < a.draft_bench; ++i) {
            d.truncate(64);
            d.draft(1000 + i, 7);
            best = std::min(best, d.last_pass().total_ms);
            sum += d.last_pass().total_ms;
        }
        const auto& t = d.last_pass();
        std::printf("dflash2 pass: mean %.1f ms, min %.1f ms (gemv %.1f, head %.1f, attn %.1f, select %.1f, host %.1f), "
                    "inject %.2f ms a row\n", sum / a.draft_bench, best, t.gemv_ms, t.head_ms, t.attn_ms, t.select_ms,
                    t.host_ms, inject_ms);
        return 0;
    }
    // without a verify pass the drafts are checked one decode step at a time: acceptance, not speed
    const bool serial = core.verify_rows() < 2;
    const size_t V = serial ? 8 : core.verify_rows();
    const size_t P = a.ids.size(), nv = core.real_vocab(), N = static_cast<size_t>(a.spec_dflash2);
    for (size_t i = 0; i < P; ++i) core.step(a.ids[i], i + 1 == P);
    const int seed0 = argmax_bf16(core.logits(), nv);
    const auto snap = core.checkpoint();
    std::vector<int> plain{seed0};
    auto tp = std::chrono::steady_clock::now();
    while (plain.size() < N) {
        core.step(plain.back(), true);
        plain.push_back(argmax_bf16(core.logits(), nv));
    }
    const double plain_ms = Ms(std::chrono::steady_clock::now() - tp).count() / (N - 1);
    core.restore(snap);
    std::vector<int> hist(a.ids.begin(), a.ids.end()), spec{seed0};
    size_t cycles = 0, accepted = 0;
    double draft_ms = 0, verify_ms = 0;
    auto ts = std::chrono::steady_clock::now();
    while (spec.size() < N) {
        const int s = spec.back();
        auto t1 = std::chrono::steady_clock::now();
        std::vector<int> dr;
        if (!lookup) {
            dr = pp->propose(hist, s, V - 1);
        } else {
            hist.push_back(s);
            open_qwen36::lookup_drafts(hist.data(), hist.size(), V - 1, a.spec_nmax, a.spec_nmin, dr, a.spec_extend);
            hist.pop_back();
        }
        auto t2 = std::chrono::steady_clock::now();
        std::vector<int> rows{s};
        rows.insert(rows.end(), dr.begin(), dr.end());
        rows.resize(V, rows.back());
        std::vector<int> am(V);
        size_t n = 1;
        if (serial || dr.empty()) {     // nothing drafted: a plain step is cheaper than a pass
            for (;;) {
                core.step(rows[n - 1], true);
                am[n - 1] = argmax_bf16(core.logits(), nv);
                if (n < 1 + dr.size() && am[n - 1] == rows[n] && spec.size() + n < N) ++n;
                else break;
            }
        } else {
            core.step_verify(rows.data(), am.data(), false);
            while (n < 1 + dr.size() && am[n - 1] == rows[n]) ++n;
            core.verify_commit(n);
        }
        auto t3 = std::chrono::steady_clock::now();
        hist.push_back(s);
        for (size_t i = 1; i < n; ++i) { spec.push_back(rows[i]); hist.push_back(rows[i]); }
        spec.push_back(am[n - 1]);
        accepted += n;
        ++cycles;
        draft_ms += Ms(t2 - t1).count();
        verify_ms += Ms(t3 - t2).count();
    }
    const double spec_ms = Ms(std::chrono::steady_clock::now() - ts).count() / (spec.size() - 1);
    spec.resize(N);
    if (serial) std::printf("(no verify pass: drafts checked by serial decode steps)\n");
    std::printf("plain %.1f ms/token; %s + verify %.1f ms/token (%.2fx), %zu cycles, %.2f tokens a cycle\n",
                plain_ms, lookup ? "lookup" : "DFlash 2", spec_ms, plain_ms / spec_ms, cycles, static_cast<double>(accepted) / cycles);
    std::printf("  per cycle: draft %.1f, verify %.1f ms\n", draft_ms / cycles, verify_ms / cycles);
    std::printf("%s\n", spec == plain ? "SPEC IDENTICAL" : "SPEC DIFFERS");
    return spec == plain ? 0 : 1;
}

// --image: the prompt's image placeholders (one image_token_id each, as the tokenizer gives them) become each
// image's tokens; the vision tower runs on the host, the prompt on the block route (or one step a row with
// --image-seq), then greedy decode. --dump-logits writes the prompt's last-position logits.
int run_images(Core& core, const Args& a) {
    namespace vis = open_qwen36::vision;
    using Ms = std::chrono::duration<double, std::milli>;
    auto t0 = std::chrono::steady_clock::now();
    const vis::VitConfig vcfg = vis::VitConfig::for_model_dir(a.cfg.model_dir);
    const vis::VitWeights vw = vis::load_vit(a.cfg.model_dir + "/" + vis::vision_weights_path(a.cfg.model_dir), vcfg);
    std::fprintf(stderr, "vision tower: %d blocks, resident in %.1f s\n", vcfg.depth,
                 Ms(std::chrono::steady_clock::now() - t0).count() / 1000);
    const float mean[3] = {0.5f, 0.5f, 0.5f}, stdv[3] = {0.5f, 0.5f, 0.5f};
    std::vector<vis::PromptImage> imgs;
    for (const auto& p : a.images) imgs.push_back(vis::patchify(vcfg, read_ppm(p), mean, stdv));
    std::vector<int> ids;
    size_t k = 0;
    for (int t : a.ids) {
        if (t != core.image_token_id()) { ids.push_back(t); continue; }
        if (k >= imgs.size()) throw std::runtime_error("more image placeholders in the prompt than --image files");
        ids.insert(ids.end(), imgs[k++].tokens(vcfg.merge), t);
    }
    if (k != imgs.size()) throw std::runtime_error("fewer image placeholders in the prompt than --image files");
    const bool block = !a.image_seq && core.layer_major_ok();
    const auto st = vis::prefill_images(core, vcfg, vw, ids, imgs, block, true);
    std::fprintf(stderr, "image prompt %zu tokens (%zu image tokens, %zu images): vision tower %.0f ms, prefill %.0f ms (%s)\n",
                 ids.size(), st.image_tokens, imgs.size(), st.vit_ms, st.prefill_ms, block ? "block" : "sequential");
    if (!a.dump_prefix.empty()) dump_pos(a.dump_prefix, static_cast<int>(ids.size() - 1), core.logits());
    const size_t V = core.real_vocab();
    int tok = argmax(core.logits(), V);
    auto td = std::chrono::steady_clock::now();
    for (int n = 0; n < a.max_tokens; ++n) {
        std::printf("token %d\n", tok);
        std::fflush(stdout);
        if (n + 1 == a.max_tokens) break;
        core.step(tok, true);
        tok = argmax(core.logits(), V);
    }
    if (a.max_tokens > 1)
        std::fprintf(stderr, "decode %d tokens: %.0f ms/token\n", a.max_tokens - 1,
                     Ms(std::chrono::steady_clock::now() - td).count() / (a.max_tokens - 1));
    return 0;
}

int run_list(Core& core, const Args& a) {
    std::ifstream f(a.ids_list);
    std::string line;
    int k = -1;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        ++k;
        const std::vector<int> ids = parse_ids(line);
        core.reset();
        core.set_block_logits_all(true);
        core.step_gemm_prompt(ids, true);
        std::ofstream lf(a.list_out + "/p" + std::to_string(k) + "_logits.f32", std::ios::binary);
        const size_t V = core.real_vocab();
        for (const auto& row : core.block_logits()) lf.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(V * 4));
        core.set_block_logits_all(false);
        std::vector<int> gen;
        int tok = argmax(core.logits(), V);
        for (int n = 0; n < a.max_tokens; ++n) {
            gen.push_back(tok);
            if (n + 1 == a.max_tokens) break;
            core.step(tok, true);
            tok = argmax(core.logits(), V);
        }
        std::ofstream gf(a.list_out + "/p" + std::to_string(k) + "_gen.txt");
        for (size_t i = 0; i < gen.size(); ++i) gf << (i ? "," : "") << gen[i];
        gf << "\n";
        std::fprintf(stderr, "prompt %d: %zu tokens\n", k, ids.size());
    }
    return 0;
}


int main(int argc, char** argv) {
    // libgomp fixes its wait policy when it loads, so a process that did not start with
    // OMP_WAIT_POLICY cannot apply it. Re-exec once with it set. Never returns when it fires.
    if (open_qwen36::reexec_with_passive(argv)) return 0;
    Args a = parse(argc, argv);
    // The server reads this (engine.cpp); the CLI is the tool you reach for when a
    // dispatch times out, so it should honour the same knob - and a small value is how
    // the timeout path itself gets exercised without waiting for a real one.
    if (const char* tm = std::getenv("OFLM_OPEN_TIMEOUT_MS"))
        a.cfg.timeout_ms = static_cast<unsigned>(std::strtoul(tm, nullptr, 10));
    set_power_mode(a.pmode);
    try {
        auto t0 = std::chrono::steady_clock::now();
        Core core(a.cfg);
        core.load_weights();
        // Stage 2.7: the runtime decode route (env only set the initial one).
        // Stage 2.10 P6: auto is the default when nothing named a route --
        // NPU-first since the fast attention promotion -- but the 2.6 env's
        // initial host route still wins for the compat/debug path, so nothing
        // switches silently under an env user.
        if (!a.decode_route.empty()) core.set_decode_route(a.decode_route);
        else if (!std::getenv("OFLM_OPEN_HOST_ATTN_DECODE")) core.set_decode_route("auto");
        std::fprintf(stderr, "resident after %.1f s\n",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        if (a.bench) {
            core.bench_dispatch(a.bench_layer, a.bench);
            std::printf("DONE\n");
            return 0;
        }
        if (!a.images.empty()) return run_images(core, a);
        if (a.draft_bench || a.spec_dflash2) return run_dflash2(core, a);
        if (a.spec_mtp) {
            if (!core.mtp_ready() || core.verify_rows() != 2) {
                std::fprintf(stderr, "--spec-mtp: needs OFLM_OPEN_MTP=1, OFLM_OPEN_VERIFY=1 and a 2-row verify pass\n");
                return 2;
            }
            using Ms = std::chrono::duration<double, std::milli>;
            const size_t P = a.ids.size(), nv = core.logits().size(), N = static_cast<size_t>(a.spec_mtp);
            // the prompt by plain steps, the MTP cache row i written from (token i + 1, h_i) as it goes
            std::vector<float> h;
            for (size_t i = 0; i < P; ++i) {
                core.step(a.ids[i], i + 1 == P);
                h = core.hidden_row(false, 0);
                if (i + 1 < P && !std::getenv("OFLM_MTP_NOWARM")) core.mtp_step(a.ids[i + 1], h.data(), static_cast<int>(i), false);
            }
            const int seed0 = argmax_bf16(core.logits(), nv);
            const auto h0 = h;
            const auto snap = core.checkpoint();
            std::vector<int> plain{seed0};
            auto tp = std::chrono::steady_clock::now();
            while (plain.size() < N) {
                core.step(plain.back(), true);
                plain.push_back(argmax_bf16(core.logits(), nv));
            }
            const double plain_ms = Ms(std::chrono::steady_clock::now() - tp).count() / (N - 1);
            core.restore(snap);
            std::vector<int> spec{seed0};
            int p = static_cast<int>(P), s = seed0, cycles = 0, two = 0;
            std::vector<float> hp = h0;
            double draft_ms = 0, verify_ms = 0, commit_ms = 0;
            auto ts = std::chrono::steady_clock::now();
            while (spec.size() < N) {
                auto t1 = std::chrono::steady_clock::now();
                const int d = core.mtp_step(s, hp.data(), p - 1, true);
                auto t2 = std::chrono::steady_clock::now();
                const int rows[2] = {s, d};
                int am[2];
                core.step_verify(rows, am, false);
                auto t3 = std::chrono::steady_clock::now();
                const auto h_p = core.hidden_row(true, 0), h_p1 = core.hidden_row(true, 1);
                ++cycles;
                if (am[0] == d) {
                    ++two;
                    core.verify_commit(2);
                    spec.push_back(d);
                    spec.push_back(am[1]);
                    core.mtp_step(d, h_p.data(), p, false);
                    s = am[1];
                    hp = h_p1;
                    p += 2;
                } else {
                    core.verify_commit(1);
                    spec.push_back(am[0]);
                    s = am[0];
                    hp = h_p;
                    p += 1;
                }
                auto t4 = std::chrono::steady_clock::now();
                draft_ms += Ms(t2 - t1).count();
                verify_ms += Ms(t3 - t2).count();
                commit_ms += Ms(t4 - t3).count();
            }
            const double spec_ms = Ms(std::chrono::steady_clock::now() - ts).count() / (spec.size() - 1);
            spec.resize(N);
            std::printf("plain %.1f ms/token; MTP+verify %.1f ms/token (%.2fx), %d cycles, %d took both rows (%.1f %%)\n",
                        plain_ms, spec_ms, plain_ms / spec_ms, cycles, two, 100.0 * two / cycles);
            std::printf("  per cycle: draft %.1f, verify %.1f, commit + catch-up %.1f ms\n", draft_ms / cycles,
                        verify_ms / cycles, commit_ms / cycles);
            std::printf("%s\n", spec == plain ? "SPEC IDENTICAL" : "SPEC DIFFERS");
            return spec == plain ? 0 : 1;
        }
        if (a.mtp_accept) {
            // Every position, prompt included, runs the MTP layer once (its cache stays current); a draft made at
            // position i guesses the token at i + 2 and is scored when that token is a generated one.
            if (!core.mtp_ready()) { std::fprintf(stderr, "--mtp-accept: needs OFLM_OPEN_MTP=1 and a GGUF with an MTP layer\n"); return 2; }
            const size_t P = a.ids.size(), nv = core.logits().size(), N = static_cast<size_t>(a.mtp_accept);
            std::vector<int> seq(a.ids.begin(), a.ids.end()), draft(P + N + 2, -1);
            size_t drafted = 0, hit = 0;
            double draft_ms = 0, warm_ms = 0, target_ms = 0;
            size_t drafts = 0, warmed = 0;
            for (size_t i = 0; i < P + N; ++i) {
                if (i >= P && draft[i] >= 0) { ++drafted; hit += draft[i] == seq[i]; }
                core.step(seq[i], true);
                if (i >= P) target_ms += core.last_timing().total_ms;
                const auto h = core.hidden_row(false, 0);
                if (i + 1 >= seq.size()) seq.push_back(argmax_bf16(core.logits(), nv));
                const auto tm = std::chrono::steady_clock::now();
                const bool wants_draft = i + 1 >= P;
                draft[i + 2] = core.mtp_step(seq[i + 1], h.data(), static_cast<int>(i), wants_draft);
                const double elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm).count();
                if (wants_draft) { draft_ms += elapsed; ++drafts; }
                else { warm_ms += elapsed; ++warmed; }
            }
            const double acceptance = drafted ? static_cast<double>(hit) / drafted : 0.0;
            std::printf("MTP acceptance %zu of %zu (%.1f %%), MTP step %.1f ms mean\n", hit, drafted,
                        100.0 * acceptance, (draft_ms + warm_ms) / (P + N));
            std::printf("MTP timing: target %.2f ms (%zu), draft with logits %.2f ms (%zu), prompt warm %.2f ms (%zu)\n",
                        target_ms / N, N, draft_ms / drafts, drafts, warmed ? warm_ms / warmed : 0.0, warmed);
            std::string out;
            for (size_t i = P; i < seq.size(); ++i) out += std::to_string(seq[i]) + " ";
            std::printf("tokens: %s\n", out.c_str());
            return 0;
        }
        if (a.verify_check) {
            // Each cycle: plain steps from a checkpoint, then the verify pass from the same checkpoint over the same
            // tokens; every row's logits must be bit-identical, and the step after the commit too.
            const auto widths = core.verify_widths();
            if (core.verify_rows() < 2) { std::fprintf(stderr, "--verify-check: needs OFLM_OPEN_VERIFY=1 and a verify pass\n"); return 2; }
            const size_t P = a.ids.size(), nv = core.logits().size();
            if (a.at_position > 0) core.seek(a.at_position);   // window size at depth; the rows in between are zeros
            for (size_t i = 0; i < P; ++i) core.step(a.ids[i], i + 1 == P);
            int t0 = argmax_bf16(core.logits(), nv);
            int fails = 0;
            auto cmp = [&](const char* what, const std::vector<float>& ref, const float* got) {
                size_t nd = 0;
                double mx = 0;
                for (size_t i = 0; i < nv; ++i)
                    if (std::memcmp(&ref[i], &got[i], 4)) { ++nd; mx = std::max(mx, std::fabs(double(ref[i]) - got[i])); }
                std::printf("  %-22s %s (%zu of %zu differ, max |d| %.3g)\n", what, nd ? "DIFFER" : "identical", nd, nv, mx);
                fails += nd != 0;
            };
            for (int c = 0; c < a.verify_check; ++c) {
                const int p = core.position();
                // each loaded width in turn; per width, commit every row, then one fewer each time
                const size_t V = widths[c % widths.size()];
                const size_t keep = V - (c / widths.size()) % V;
                const auto snap = core.checkpoint();
                std::vector<std::vector<float>> ref(V + 1);
                std::vector<int> am(V), tok(V + 1, 0), rows(V);
                tok[0] = t0;
                for (size_t j = 0; j <= V; ++j) {
                    core.step(tok[j], true);
                    ref[j] = core.logits();
                    if (j < V) tok[j + 1] = argmax_bf16(ref[j], nv);
                }
                core.restore(snap);
                core.step(tok[0], true);                        // control: a plain step again from the checkpoint
                cmp("step again vs step", ref[0], core.logits().data());
                core.restore(snap);
                for (size_t j = 0; j < V; ++j) rows[j] = j < keep ? tok[j] : (tok[j] + 1) % static_cast<int>(nv);
                std::vector<std::vector<float>> dd, dv;
                // OFLM_VERIFY_BISECT=1: the serial decode path adds the shared expert inside the block, so set
                // OFLM_OPEN_SHARED_OVERLAP=0 too for a like-for-like layer table
                const bool bisect = c == 0 && V == 2 && std::getenv("OFLM_VERIFY_BISECT");
                if (bisect) {
                    // bisect: each layer's rows, two serial plain steps and then the verify pass
                    core.layer_dump_ = &dd;
                    core.step(rows[0], false);
                    core.step(rows[1], false);
                    core.restore(snap);
                    core.layer_dump_ = &dv;
                }
                core.step_verify(rows.data(), am.data(), true, V);
                core.layer_dump_ = nullptr;
                if (bisect) {
                    const size_t H = dd.size() / 2, hid = dd[0].size();
                    for (size_t l = 0; l < H && l < dv.size(); ++l) {
                        size_t n0 = 0, n1 = 0;
                        double m0 = 0, m1 = 0;
                        for (size_t i = 0; i < hid; ++i) {
                            const float a0 = dd[l][i], b0 = dv[l][i], a1 = dd[H + l][i], b1 = dv[l][hid + i];
                            if (std::memcmp(&a0, &b0, 4)) { ++n0; m0 = std::max(m0, std::fabs(double(a0) - b0)); }
                            if (std::memcmp(&a1, &b1, 4)) { ++n1; m1 = std::max(m1, std::fabs(double(a1) - b1)); }
                        }
                        std::printf("  layer %2zu: row 0 %5zu differ (max %.3g), row 1 %5zu differ (max %.3g)\n", l, n0, m0, n1, m1);
                    }
                }
                std::printf("cycle %d at %d: %zu rows, verify %.1f ms, keep %zu\n", c, p, V, core.verify_ms(), keep);
                const auto& vt = core.last_timing();
                std::printf("  verify: part0 %.1f, part1 %.1f, route %.1f, shared %.1f, heads %.1f ms\n", vt.part0_ms,
                            vt.part1_ms, vt.route_ms, vt.shared_ms, vt.lmhead_ms);
                for (size_t j = 0; j < keep; ++j)
                    cmp(("row " + std::to_string(j) + " vs step").c_str(), ref[j], core.verify_logits(j));
                const auto tc = std::chrono::steady_clock::now();
                core.verify_commit(keep);
                std::printf("  commit %.2f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc).count());
                core.step(tok[keep], true);
                cmp("step after commit", ref[keep], core.logits().data());
                if (core.position() != p + static_cast<int>(keep) + 1) { std::printf("  position %d\n", core.position()); ++fails; }
                t0 = argmax_bf16(core.logits(), nv);
            }
            std::printf("%s\n", fails ? "VERIFY CHECK FAIL" : "VERIFY CHECK PASS");
            return fails ? 1 : 0;
        }
        if (!a.bench_kernel.empty()) {
            const size_t c1 = a.bench_kernel.find(':');
            if (c1 == std::string::npos) { std::fprintf(stderr, "--bench-kernel wants NAME:REPS[:LAYER]\n"); std::exit(2); }
            const size_t c2 = a.bench_kernel.find(':', c1 + 1);
            const std::string name = a.bench_kernel.substr(0, c1);
            const int reps = std::atoi(a.bench_kernel.substr(c1 + 1, c2 - c1 - 1).c_str());
            const int layer = c2 == std::string::npos ? 0 : std::atoi(a.bench_kernel.substr(c2 + 1).c_str());
            core.bench_kernel(name, reps, layer, a.ids[0]);
            std::printf("DONE\n");
            return 0;
        }
        if (a.bench_decode) {
            // --at-position applies here too, and it is the whole point of the probe: ax0 is the
            // only decode dispatch whose transfers grow with the window, so a bench taken at
            // position 1 (which is all this path could measure before) says nothing about what a
            // step costs at a real context length. seek() moves the position; the rows in between
            // are the zeroed buffer, which is the right window SIZE and meaningless values -- the
            // bench times dispatches and never reads a logit.
            if (a.at_position > 0) {
                std::fprintf(stderr, "seeking to position %d\n", a.at_position);
                core.seek(a.at_position);
            }
            core.step(a.ids[0], true);       // one real step first: the attnpos and route patches
            core.bench_decode(a.bench_decode);
            core.dump_step_trace("bench_decode's serial replays");   // and clears, so the next table is clean
            // and the number bench_decode's serial sum is the floor for: what a real step of
            // those same dispatches costs when the route issues them (OPEN-DECODE-PIPELINE).
            core.bench_step(a.bench_step ? a.bench_step : 10, a.ids[0]);
            core.dump_step_trace("--bench-step");
            std::printf("DONE\n");
            return 0;
        }
        if (a.bench_step) {
            if (a.at_position > 0) {
                std::fprintf(stderr, "seeking to position %d\n", a.at_position);
                core.seek(a.at_position);
            }
            core.step(a.ids[0], true);       // one real step first: the attnpos and route patches
            core.dump_step_trace("the warm-up step");
            core.bench_step(a.bench_step, a.ids[0]);
            core.dump_step_trace("--bench-step");
            std::printf("DONE\n");
            return 0;
        }
        if (a.det_step) {
            if (a.at_position > 0) core.seek(a.at_position);
            const int bad = core.det_step(a.det_step, a.ids, a.det_full);
            std::printf(bad ? "NONDETERMINISTIC\n" : "DONE\n");
            return bad ? 1 : 0;
        }
        if (a.rows_check) return rows_check(core, a, a.rows_check) ? 1 : 0;
        if (a.uno) return uno(core, a, a.uno);
        if (a.spec) return spec(core, a, a.spec);
        if (a.spec_probe) return spec_probe(core, a, a.spec_probe);
        if (!a.ids_list.empty()) return run_list(core, a);
        std::vector<int> first = request(core, a);
        if (!a.dump_act.empty()) dump_act_slice(core, a.dump_act);
        if (!a.dump_kv.empty()) {
            const auto snap = core.checkpoint();
            for (size_t i = 0, l = 0; l < static_cast<size_t>(core.num_layers()); ++l) {
                if (!core.is_attention_layer(static_cast<int>(l))) continue;
                const std::string path = a.dump_kv + "_L" + std::to_string(l) + ".bin";
                if (std::FILE* f = std::fopen(path.c_str(), "wb")) {
                    std::fwrite(snap.kv[i].data(), 1, snap.kv[i].size(), f);
                    std::fclose(f);
                }
                ++i;
            }
            std::fprintf(stderr, "wrote KV rows [0, %d) -> %s_L*.bin\n", snap.pos, a.dump_kv.c_str());
        }
        int reps = a.twice ? 2 : a.repeat;
        for (int r = 1; r < reps; ++r) {
            // The app checkpoints after the prompt and restores before the next
            // request; do the same so the snapshot path is exercised too.
            auto snap = core.checkpoint();
            core.restore(snap);
            std::vector<int> again = request(core, a);
            bool same = first == again;
            std::fprintf(stderr, "request %d %s the first\n", r + 1, same ? "REPRODUCED" : "DIFFERS FROM");
            if (!same) return 1;
        }
        std::printf("DONE\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
