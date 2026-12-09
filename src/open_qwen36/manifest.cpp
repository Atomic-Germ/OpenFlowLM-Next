/// \file manifest.cpp
/// \brief manifest.json parsing and the model check (see manifest.hpp).
#include "open_qwen36/manifest.hpp"
#include "open_qwen36/prefill_precision_policy.hpp"

#include <cmath>
#include <fstream>
#include <initializer_list>
#include <set>
#include <unordered_set>
#include <stdexcept>
#include <utility>

namespace open_qwen36 {

using nlohmann::json;

namespace {

[[noreturn]] void fail(const std::string& where, const std::string& what) {
    throw std::runtime_error("open_qwen36: " + where + ": " + what);
}

const json& need(const json& j, const char* key, const std::string& where) {
    if (!j.is_object() || !j.contains(key)) fail(where, std::string("lacks '") + key + "'");
    return j[key];
}

template <class T>
T get(const json& j, const char* key, const std::string& where) {
    try {
        return need(j, key, where).get<T>();
    } catch (const json::exception& e) {
        fail(where, std::string("'") + key + "': " + e.what());
    }
}

PackOp parse_op(const json& j, const std::string& where) {
    PackOp p;
    p.op = get<std::string>(j, "op", where);
    p.tensor = j.value("tensor", "");
    p.up = j.value("up", "");
    p.gate = j.value("gate", "");
    p.bias = j.value("bias", "");
    p.up_bias = j.value("up_bias", "");
    p.gate_bias = j.value("gate_bias", "");
    p.dst = j.value("dst", 0ull);
    p.cap = j.value("cap", 0ull);
    p.nch = j.value("nch", 0ull);
    p.in_dim = j.value("in_dim", 0ull);
    p.chunk0 = j.value("chunk0", 0ull);
    p.qgate_rows = j.value("qgate_rows", 0ull);
    p.qgate_gate = j.value("qgate_gate", false);
    p.src_dim = j.value("src_dim", 0ull);
    p.rg = j.value("rg", 0ull);
    p.experts = j.value("experts", 0ull);
    p.stripes = j.value("stripes", 0ull);
    p.stripe_bytes = j.value("stripe_bytes", 0ull);
    p.expert_bytes = j.value("expert_bytes", 0ull);
    p.taps = j.value("taps", 0ull);
    p.groups = j.value("groups", 0ull);
    p.width = j.value("width", 0ull);
    p.chunk_bytes = j.value("chunk_bytes", 0ull);
    p.rows = j.value("rows", 0ull);
    p.cols = j.value("cols", 0ull);
    p.elem = j.value("elem", 0ull);
    p.dst_rows = j.value("dst_rows", 0ull);
    p.planes = j.value("planes", 0ull);
    p.split = j.value("split", "");
    p.via = j.value("via", "");
    p.fold = j.value("fold", 1.0);
    if (p.fold != 1.0 && p.op != "std_perm_gguf")
        fail(where, p.op + " " + p.tensor + ": fold is a std_perm_gguf field (the GGUF packer applies it)");
    if (!(p.fold > 0.0) || !std::isfinite(p.fold))
        fail(where, p.op + " " + p.tensor + ": fold must be a positive, finite scale");
    p.row0 = j.value("row0", 0ull);
    p.n_total = j.value("n_total", 0ull);
    p.glu = j.value("glu", "");
    if (!p.glu.empty() && (p.op != "bfp16_gemm" || (p.glu != "gate" && p.glu != "up")))
        fail(where, p.op + " " + p.tensor + ": glu must be gate or up, on a bfp16_gemm");
    p.ksplit = j.value("ksplit", 1ull);
    if (p.ksplit != 1 && (p.op != "bfp16_gemm" || p.ksplit != 3 || !p.glu.empty()))
        fail(where, p.op + " " + p.tensor + ": ksplit must be 3, on a bfp16_gemm that is not a glu half");
    p.period = j.value("period", 0ull);
    p.take = j.value("take", 0ull);
    p.offset = j.value("offset", 0ull);
    p.kheads = j.value("kheads", 0ull);
    p.vperk = j.value("vperk", 0ull);
    p.vdim = j.value("vdim", 0ull);
    p.v0 = j.value("v0", 0ull);
    p.vaxis = j.value("vaxis", 0ull);

    if (p.take && (p.period < p.take || p.offset + p.take > p.period))
        fail(where, p.op + " " + p.tensor + ": take / offset do not fit the period");
    if (p.kheads && (!p.vperk || !p.vdim || p.vaxis > 1))
        fail(where, p.op + " " + p.tensor + ": a value-head untile needs vperk, vdim and vaxis 0 / 1");
    p.div_running = j.value("div_running", "");
    // Gemma 4's layer_output_scale fold: the engine carries the residual divided by the
    // running product of this scalar (see recipes/gemma4.py's comment on the fold). It is
    // only legal on a put of a post-norm: the fold divides the weights so later readers
    // see the unscaled numbers; any other op would get a silently different arithmetic.
    // The {j} placeholder makes the per-layer semantics explicit: layer j of this model
    // divides by the product of s_0..s_{layer-1}, computed at pack time.
    if (!p.div_running.empty() && (p.op != "put" || p.div_running.find("{j}") == std::string::npos))
        fail(where, p.op + " " + p.tensor + ": div_running names a per-layer {j} tensor, on a put");
    if (!p.via.empty() && ((p.op != "bf16_gemm" && p.op != "q35_bf16") || p.via != "q4_1"))
        fail(where, p.op + " " + p.tensor + ": via must be q4_1, on a bf16_gemm or q35_bf16");
    if (!p.split.empty() && ((p.op != "std_perm" && p.op != "gp_bfp16" && p.op != "q35_mat") ||
                             (p.split != "hi" && p.split != "lo")))
        fail(where, p.op + " " + p.tensor + ": split must be hi or lo, on a std_perm, q35_mat or gp_bfp16");
    // The same fields pools::apply needs, checked here so a bad manifest is named
    // at load rather than surfacing as a "pools:" error part-way through packing.
    auto need_all = [&](std::initializer_list<std::pair<const char*, uint64_t>> fs) {
        for (const auto& [name, v] : fs)
            if (v == 0) fail(where, p.op + " " + (p.tensor.empty() ? p.up : p.tensor) + " without " + name);
    };
    if (p.op == "std_perm" || p.op == "std_perm_gguf" || p.op == "q8_perm" || p.op == "bf16_gemm" || p.op == "bfp16_gemm" ||
        p.op == "bfp16_dit" || p.op == "put" || p.op == "put_f32" || p.op == "expert_down" || p.op == "expert_down_gguf" || p.op == "q35_down" || p.op == "conv_transpose" || p.op == "lmhead_q8" ||
        p.op == "transpose" || p.op == "transpose_banked" || p.op == "gx_q8" || p.op == "gx_down" ||
        p.op == "gx_down_mx4" || p.op == "gx_lmhead" || p.op == "gp_bfp16" ||
        p.op == "q35_mat" || p.op == "q35_q8" || p.op == "q35_bf16" || p.op == "q35_lmhead" || p.op == "q35_lmhead6" || p.op == "q35_t" ||
        p.op == "q35_vec" || p.op == "q35_conv" || p.op == "q35_t2" || p.op == "t2_perm") {
        if (p.tensor.empty()) fail(where, p.op + " without a tensor");
    } else if (p.op == "q35_t2ab") {
        if (p.tensor.empty() || p.up.empty()) fail(where, "q35_t2ab without its alpha tensor and its beta (up)");
    } else if (p.op == "expert_stripes" || p.op == "expert_stripes_gguf" || p.op == "q35_stripes" || p.op == "gx_ug" || p.op == "gx_ug_mx4") {
        if (p.up.empty() || p.gate.empty()) fail(where, p.op + " without up / gate");
    } else if (p.op == "gp_mx4") {
        // the experts' down (one tensor) or their gate | up (both, the gate rows first)
        if (p.tensor.empty() == (p.up.empty() || p.gate.empty()))
            fail(where, "gp_mx4 takes a tensor (down) or up and gate (gate | up), not both or neither");
    } else {
        fail(where, "unknown pack op '" + p.op + "'");
    }
    if (p.op == "std_perm" || p.op == "std_perm_gguf" || p.op == "q8_perm" || p.op == "bf16_gemm" || p.op == "bfp16_dit")
        need_all({{"nch", p.nch}, {"in_dim", p.in_dim}});
    else if (p.op == "bfp16_gemm") need_all({{"nch", p.nch}, {"in_dim", p.in_dim}, {"n_total", p.n_total}});
    else if (p.op == "std_fuse") need_all({{"nch", p.nch}, {"in_dim", p.in_dim}, {"src_dim", p.src_dim}, {"rg", p.rg}});
    else if (p.op == "transpose" || p.op == "transpose_banked")
        need_all({{"rows", p.rows}, {"cols", p.cols}, {"elem", p.elem}});
    else if (p.op == "expert_stripes" || p.op == "expert_stripes_gguf")
        need_all({{"stripe_bytes", p.stripe_bytes}, {"stripes", p.stripes}, {"experts", p.experts}, {"in_dim", p.in_dim}});
    else if (p.op == "expert_down" || p.op == "expert_down_gguf")
        need_all({{"expert_bytes", p.expert_bytes}, {"experts", p.experts}});
    else if (p.op == "put" || p.op == "put_f32") need_all({{"cap", p.cap}});
    else if (p.op == "lmhead_q8") need_all({{"chunk_bytes", p.chunk_bytes}, {"in_dim", p.in_dim}});
    else if (p.op == "conv_transpose") need_all({{"taps", p.taps}, {"groups", p.groups}, {"width", p.width}});
    else if (p.op == "q35_mat" || p.op == "q35_q8" || p.op == "q35_bf16") need_all({{"nch", p.nch}, {"in_dim", p.in_dim}});
    else if (p.op == "q35_t2" || p.op == "t2_perm") need_all({{"nch", p.nch}, {"in_dim", p.in_dim}, {"chunk_bytes", p.chunk_bytes}});
    else if (p.op == "q35_t2ab")
        need_all({{"nch", p.nch}, {"in_dim", p.in_dim}, {"chunk_bytes", p.chunk_bytes}, {"rows", p.rows}, {"planes", p.planes}});
    else if (p.op == "q35_stripes") need_all({{"stripe_bytes", p.stripe_bytes}, {"stripes", p.stripes}, {"experts", p.experts}});
    else if (p.op == "q35_down") need_all({{"expert_bytes", p.expert_bytes}, {"experts", p.experts}});
    else if (p.op == "q35_lmhead") need_all({{"in_dim", p.in_dim}});
    else if (p.op == "q35_lmhead6") need_all({{"in_dim", p.in_dim}, {"groups", p.groups}, {"width", p.width}});
    else if (p.op == "q35_t") need_all({{"rows", p.rows}, {"cols", p.cols}});
    else if (p.op == "q35_vec") need_all({{"cap", p.cap}, {"elem", p.elem}});
    else if (p.op == "q35_conv") need_all({{"taps", p.taps}, {"groups", p.groups}, {"width", p.width}});
    else if (p.op == "gx_q8" || p.op == "gx_lmhead") need_all({{"rows", p.rows}, {"in_dim", p.in_dim}});
    else if (p.op == "gp_bfp16") need_all({{"n_total", p.n_total}, {"in_dim", p.in_dim}});
    else if (p.op == "gp_mx4")
        need_all({{"experts", p.experts}, {"n_total", p.n_total}, {"in_dim", p.in_dim}, {"expert_bytes", p.expert_bytes}});
    else if (p.op == "gx_ug" || p.op == "gx_down" || p.op == "gx_ug_mx4" || p.op == "gx_down_mx4")
        need_all({{"experts", p.experts}, {"rows", p.rows}, {"in_dim", p.in_dim}, {"expert_bytes", p.expert_bytes}});
    return p;
}

std::vector<Step> parse_program(const json& j, const std::string& where) {
    std::vector<Step> out;
    if (!j.is_array()) fail(where, "program is not a list");
    for (const auto& s : j) {
        Step st;
        st.op = get<std::string>(s, "op", where);
        st.kernel = get<std::string>(s, "kernel", where);
        if (st.op == "run") {
            st.args = get<std::vector<std::string>>(s, "args", where);
            if (st.args.empty() || st.args.size() > 8) fail(where, "run " + st.kernel + ": " + std::to_string(st.args.size()) + " buffer args (1..8)");
            st.split = s.value("split", false);
            st.fmt = s.value("fmt", "");
            st.n_pad = s.value("n_pad", 0ull);
            st.epi = s.value("epi", "");
            st.a_from = s.value("a", "");
            if (!st.fmt.empty() && st.fmt != "bfp16") fail(where, "run " + st.kernel + ": fmt '" + st.fmt + "' (bfp16 or nothing)");
            if (st.fmt == "bfp16" && (st.n_pad == 0 || st.split))
                fail(where, "run " + st.kernel + ": a bfp16 step needs n_pad and cannot be split");
            if ((!st.epi.empty() && st.epi != "glu") || (!st.a_from.empty() && st.a_from != "h" && st.a_from != "split3") ||
                ((!st.epi.empty() || !st.a_from.empty()) && st.fmt != "bfp16"))
                fail(where, "run " + st.kernel + ": epi glu / a h / a split3 are bfp16 step options");
        } else if (st.op == "moeroute2") {
            if (s.contains("act_offs")) {
                st.act_offs = s.at("act_offs").get<std::vector<uint64_t>>();
                if (st.act_offs.empty()) fail(where, "moeroute2: empty act_offs");
                st.act_off = st.act_offs[0];
            } else {
                st.act_off = get<uint64_t>(s, "act_off", where);
            }
        } else if (st.op == "gptoss_route") {
            st.a_xm = get<uint64_t>(s, "a_xm", where);
            st.a_w = get<uint64_t>(s, "a_w", where);
            st.a_bsum = get<uint64_t>(s, "a_bsum", where);
            st.hidden_real = get<uint64_t>(s, "hidden_real", where);
            st.router = get<std::string>(s, "router", where);
            st.router_bias = get<std::string>(s, "router_bias", where);
            st.down_bias = get<std::string>(s, "down_bias", where);
            if (!st.hidden_real) fail(where, "gptoss_route without hidden_real");
        } else if (st.op == "shared_q8") {
            st.a_xm = get<uint64_t>(s, "a_xm", where);
            st.a_res = get<uint64_t>(s, "a_res", where);
            st.up = get<std::string>(s, "up", where);
            st.gate = get<std::string>(s, "gate", where);
            st.down = get<std::string>(s, "down", where);
            st.gate_inp = get<std::string>(s, "gate_inp", where);
        } else {
            fail(where, "unknown program op '" + st.op + "'");
        }
        out.push_back(std::move(st));
    }
    return out;
}

/// A program step names a kernel this manifest declares, and a moeroute2 step names
/// one built with the routed-expert patch table (Core::route needs it).
void check_step(const Manifest& m, const Step& s, const std::string& where, const char* what) {
    auto it = m.kernels.find(s.kernel);
    if (it == m.kernels.end()) fail(where, std::string(what) + " names unknown kernel " + s.kernel);
    if (!it->second.weight_component.empty())
        fail(where, std::string(what) + ": low-weight kernel cannot be a standalone program step");
    if ((s.op == "moeroute2" || s.op == "gptoss_route") && it->second.patch != "moeroute2")
        fail(where, std::string(what) + ": " + s.op + " on kernel " + s.kernel + ", whose patch is '" +
                        (it->second.patch.empty() ? std::string("none") : it->second.patch) + "'");
}

std::vector<const GemmBlockProgram*> routes(const LayerType& t) {
    std::vector<const GemmBlockProgram*> r{&t.gemm_block};
    for (const auto& [n, g] : t.gemm_block_variants) r.push_back(&g);
    return r;
}

}  // namespace

Manifest Manifest::load(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("open_qwen36: no manifest at " + path);
    json j = json::parse(f, nullptr, false);
    if (j.is_discarded()) throw std::runtime_error("open_qwen36: " + path + " is not JSON");
    return parse(j, path);
}

Manifest Manifest::parse(const json& j, const std::string& where) {
    Manifest m;
    m.version = get<int>(j, "manifest_version", where);
    // 2 is 1 plus `split` route steps (OPEN-PREFILL-BATCH): an engine that reads only 1 would
    // ignore `split` and use the hi half of each such weight, so the recipe writes 2 exactly when
    // a step is split, and an older engine refuses the set by name instead of misreading it.
    // 3 adds the bf16_gemm pack op, which an engine that reads 2 cannot pack.
    // 4 adds the bfp16_gemm pack op and the `bfp16` step format (OPEN-PREFILL-BFP16).
    // 5 adds the glu epilogue, steps reading its H operand and the glu pack halves (OPEN-PREFILL-BFP16-FFN).
    // 6 adds attn_fa's prep stream and the fourth buffer of every attn_fa stream (OPEN-PREFILL-GLUE-PREP).
    // 7 adds bfp16_dit and the paired prefill products.
    if (m.version < 1 || m.version > 7)
        fail(where, "manifest_version " + std::to_string(m.version) + " (this engine reads 1 to 7)");
    m.family = get<std::string>(j, "family", where);
    m.block_loop_preferred = j.value("block_loop_preferred", false);
    m.spec_hash = j.value("spec_hash", "");
    m.build_key = j.value("build_key", "");
    m.max_ctx_default = j.value("max_ctx_default", 4096ull);

    const json& lay = need(j, "layout", where);
    const std::string lw = where + " layout";
    m.hidden = get<size_t>(lay, "hidden", lw);
    m.vocab = get<size_t>(lay, "vocab", lw);
    m.real_vocab = lay.value("real_vocab", m.vocab);
    m.chunk_bytes = get<size_t>(lay, "chunk_bytes", lw);
    m.pool_bytes = get<size_t>(lay, "pool_bytes", lw);
    m.lmhead_pool_bytes = get<size_t>(lay, "lmhead_pool_bytes", lw);
    m.lmhead_chunk_bytes = lay.value("lmhead_chunk_bytes", 0ull);
    m.lmhead_pack_chunk_bytes = lay.value("lmhead_pack_chunk_bytes", 0ull);
    m.kv_row = get<size_t>(lay, "kv_row", lw);
    m.ptab_row = get<size_t>(lay, "ptab_row", lw);
    m.rotary_dim = get<size_t>(lay, "rotary_dim", lw);
    m.rope_theta = get<double>(lay, "rope_theta", lw);
    m.rope_inv_freq = get<std::vector<double>>(lay, "rope_inv_freq", lw);
    if (m.rope_inv_freq.size() != m.rotary_dim / 2) fail(lw, "rope_inv_freq has " + std::to_string(m.rope_inv_freq.size()) + " values, the rotary dim wants " + std::to_string(m.rotary_dim / 2));
    // The pairing law the cos / sin table does not carry (it is pair-ordered either way).
    // Absent on manifests written before llama-family GGUF-direct: half-split (Qwen / neox).
    const std::string pairing = lay.value("rope_pairing", std::string("half-split"));
    if (pairing != "half-split" && pairing != "interleaved")
        fail(lw, "rope_pairing " + pairing + " is neither half-split nor interleaved");
    m.rope_interleaved = pairing == "interleaved";
    m.rout_idx_off = lay.value("rout_idx_off", 1024ull);
    m.final_logit_softcapping = lay.value("final_logit_softcapping", 0.0);
    if (m.final_logit_softcapping < 0.0 || !std::isfinite(m.final_logit_softcapping))
        fail(lw, "final_logit_softcapping must be finite and non-negative");
    m.has_moe = lay.contains("moe");
    if (m.has_moe) {
    const json& moe = lay["moe"];
    const std::string mw = lw + ".moe";
    m.moe.experts = get<unsigned>(moe, "experts", mw);
    m.moe.topk = get<unsigned>(moe, "topk", mw);
    m.moe.stripe = get<uint64_t>(moe, "stripe", mw);
    m.moe.up_bytes = get<uint64_t>(moe, "up_bytes", mw);
    m.moe.down_core = get<uint64_t>(moe, "down_core", mw);
    m.moe.pool_down = get<uint64_t>(moe, "pool_down", mw);
    m.moe.share_up = get<uint64_t>(moe, "share_up", mw);
    m.moe.share_gate = get<uint64_t>(moe, "share_gate", mw);
    m.moe.share_down = get<uint64_t>(moe, "share_down", mw);
    if (m.moe.topk > 8 || m.moe.topk == 0) fail(mw, "topk " + std::to_string(m.moe.topk) + " (the router record holds 8)");
    }
    const std::string kv_dtype = lay.value("attn_kv_dtype", "bfloat16");
    const std::string og_dtype = lay.value("attn_output_dtype", "bfloat16");
    const std::string entry_dtype = lay.value("attn_entry_dtype", "bfloat16");
    if (entry_dtype != "bfloat16" && entry_dtype != "float32")
        fail(lw, "unsupported attention entry dtype");
    m.attn_kv_pair = kv_dtype == "bfloat16_pair";
    if ((kv_dtype != "bfloat16" && !m.attn_kv_pair) ||
        og_dtype != (m.attn_kv_pair ? "float32" : "bfloat16"))
        fail(lw, "unsupported attention cache/output dtype combination");
    const std::string linear_entry = lay.value("linear_entry_dtype", "bfloat16");
    const std::string linear_conv = lay.value("linear_conv_dtype", "bfloat16");
    if ((linear_entry != "bfloat16" && linear_entry != "float32") ||
        (linear_conv != "bfloat16" && linear_conv != "float32"))
        fail(lw, "unsupported linear entry/history dtype");
    m.linear_conv_f32 = linear_conv == "float32";
    m.attn.kv_row = m.kv_row;
    m.attn.ptab_row = m.ptab_row;

    m.layers = get<std::vector<std::string>>(j, "layers", where);
    if (m.layers.empty()) fail(where, "no layers");
    for (const auto& [k, v] : need(j, "contexts", where).items()) m.contexts[k] = v.get<std::string>();
    for (const auto& [k, v] : need(j, "kernels", where).items()) {
        KernelDesc d;
        d.context = get<std::string>(v, "context", where + " kernel " + k);
        d.insts = get<std::string>(v, "insts", where + " kernel " + k);
        d.patch = v.value("patch", "");
        d.window = v.value("window", 0ull);
        d.rb = v.value("rb", 1ull);
        d.rb_win = v.value("rb_win", 1ull);
        if (d.rb_win != 1 && d.rb_win != 2 && d.rb_win != 4)
            fail(where, "kernel " + k + ": rb_win " + std::to_string(d.rb_win) + " is not 1, 2 or 4");
        if (d.rb_win > 1 && d.patch != "attnpos" && d.patch != "attnposv")
            fail(where, "kernel " + k + ": rb_win " + std::to_string(d.rb_win) + " needs the attnpos patch table");
        d.nq = v.value("nq", 0ull);
        d.kv_row = v.value("kv_row", static_cast<uint64_t>(m.kv_row));
        d.ptab_row = v.value("ptab_row", static_cast<uint64_t>(m.ptab_row));
        if (!d.kv_row || !d.ptab_row) fail(where, "kernel " + k + ": a zero kv_row / ptab_row");
        // attn_stepb*.cc build RB 2 and 4 only; any other count would pad the stream for
        // rows the kernel never takes, and the core waits on its fifo forever
        if (d.rb != 1 && d.rb != 2 && d.rb != 4)
            fail(where, "kernel " + k + ": rb " + std::to_string(d.rb) + " is not 1, 2 or 4");
        if (d.rb > 1 && d.patch != "attnpos")
            fail(where, "kernel " + k + ": rb " + std::to_string(d.rb) + " needs the attnpos patch table");
        d.kvslice = v.value("kvslice", 0ull);
        const std::string kvf = v.value("kv_format", "bfloat16");
        if (kvf != "bfloat16" && kvf != "bfp8") fail(where, "kernel " + k + ": kv_format " + kvf);
        d.kvbfp = kvf == "bfp8";
        if (d.kvbfp && (d.kvslice != 8 || d.patch != "attnpos"))
            fail(where, "kernel " + k + ": kv_format bfp8 walks 8-row window elements (kvslice 8) on the attnpos table");
        d.rows = v.value("rows", 1ull);
        if (d.rows < 1 || (d.rows > 1 && d.patch != "moeroute2"))
            fail(where, "kernel " + k + ": rows " + std::to_string(d.rows) + " needs the moeroute2 patch table");
        // attn_stepw.cc takes blocks of 2, 4 or 8 rows (8: attn.h's block kernel at ATTN_RB 8), and the
        // padding is its own (attn_kvslice_rows), not rb's
        if (d.kvslice && ((d.kvslice != 2 && d.kvslice != 4 && d.kvslice != 8) ||
                          (d.patch != "attnpos" && d.patch != "attnrows") || d.rb != 1))
            fail(where, "kernel " + k + ": kvslice " + std::to_string(d.kvslice) +
                            " needs 2, 4 or 8 rows, the attnpos or attnrows patch table and rb 1");
        if (!m.contexts.count(d.context)) fail(where, "kernel " + k + " names unknown context " + d.context);
        if (!d.patch.empty() && d.patch != "moeroute2" && d.patch != "attnpos" && d.patch != "moebatch" &&
            d.patch != "attnrows" && d.patch != "gxexpert" && d.patch != "stateslot" && d.patch != "attnposv" && d.patch != "fawpos")
            fail(where, "kernel " + k + ": unknown patch " + d.patch);
        if (d.patch == "fawpos") {
            d.fw_hd = get<uint64_t>(v, "hd", where + " kernel " + k);
            d.fw_kv_ld = get<uint64_t>(v, "kv_ld", where + " kernel " + k);
            d.fw_passes = get<uint64_t>(v, "passes", where + " kernel " + k);
            if ((d.fw_hd != 256 && d.fw_hd != 512) || d.fw_kv_ld == 0 || d.fw_kv_ld % d.fw_hd || d.fw_passes == 0 ||
                d.fw_passes > 8)
                fail(where, "kernel " + k + ": fawpos wants hd 256 or 512, kv_ld whole heads and 1 to 8 passes");
        }
        if ((d.patch == "moeroute2" || d.patch == "moebatch") && !m.has_moe)
            fail(where, "kernel " + k + " wants " + d.patch + " but layout.moe is absent");
        d.weight_component = v.value("weight_component", "");
        if (!d.weight_component.empty() &&
            (d.weight_component != "bf16_residual" || m.version < 4 || !d.patch.empty()))
            fail(where, "unsupported kernel weight_component or manifest version: " + k);
        m.kernels[k] = d;
    }
    if (j.contains("gptoss_prefill")) {
        const json& g = j["gptoss_prefill"];
        const std::string gw = where + " gptoss_prefill";
        GptossPrefill& p = m.gptoss;
        p.t = get<uint64_t>(g, "t", gw);
        if (p.t == 0 || p.t % 256) fail(gw, "t " + std::to_string(p.t) + " is not a positive multiple of 256");
        p.x = get<std::string>(g, "x", gw);
        p.y = get<std::string>(g, "y", gw);
        p.min_prompt = g.value("min_prompt", 0ull);
        for (const auto& [name, ops] : need(g, "weights", gw).items()) {
            if (!ops.is_array() || ops.empty()) fail(gw, "weights." + name + " is not a list of pack ops");
            for (const auto& o : ops) {
                PackOp op = parse_op(o, gw + ".weights." + name);
                if (op.op != "gp_bfp16" && op.op != "gp_mx4") fail(gw, "weights." + name + ": " + op.op + " is not a gp_ op");
                p.weights[name].push_back(std::move(op));
            }
        }
        auto gemm = [&](const char* key, bool expert) {
            const json& s = need(g, key, gw);
            const std::string sw = gw + "." + key;
            GptossGemm o;
            o.kernel = get<std::string>(s, "kernel", sw);
            o.w = get<std::string>(s, "w", sw);
            o.n = get<uint64_t>(s, "n", sw);
            o.k = get<uint64_t>(s, "k", sw);
            o.split = s.value("split", false);
            if (o.split && (expert || o.n % 2048)) fail(sw, "split is for q|k|v / o with whole tiles in each half");
            auto kd = m.kernels.find(o.kernel);
            if (kd == m.kernels.end()) fail(sw, "kernel " + o.kernel + " is not declared");
            if ((kd->second.patch == "gxexpert") != expert)
                fail(sw, "kernel " + o.kernel + (expert ? " lacks" : " carries") + " the gxexpert patch");
            if (!p.weights.count(o.w)) fail(sw, "weight " + o.w + " is not among gptoss_prefill.weights");
            if (expert) {
                o.expert_bytes = get<uint64_t>(s, "expert_bytes", sw);
                for (const PackOp& op : p.weights[o.w])
                    if (op.op != "gp_mx4" || op.expert_bytes != o.expert_bytes)
                        fail(sw, "weight " + o.w + " is not gp_mx4 experts of " + std::to_string(o.expert_bytes) + " B");
            }
            return o;
        };
        p.qkv = gemm("qkv", false);
        p.o = gemm("o", false);
        p.glu = gemm("glu", true);
        p.down = gemm("down", true);
        if (g.contains("t_small")) {
            p.t_small = get<uint64_t>(g, "t_small", gw);
            if (p.t_small == 0 || p.t_small % 128 || p.t_small >= p.t) fail(gw, "t_small is not a multiple of 128 below t");
            p.glu_small = gemm("glu_small", true);
            p.down_small = gemm("down_small", true);
        }
        if (g.contains("attn_fa")) {
            const json& f = g["attn_fa"];
            const std::string fw = gw + ".attn_fa";
            p.fa.hd = get<uint64_t>(f, "hd", fw);
            p.fa.l_max = get<uint64_t>(f, "l_max", fw);
            p.fa.q_head = get<uint64_t>(f, "q_head", fw);
            if (p.fa.hd != 64) fail(fw, "head dim " + std::to_string(p.fa.hd) + " is not the design's 64");
            if (p.fa.q_head != 4096 * 9) fail(fw, "q_head " + std::to_string(p.fa.q_head) + " is not the design's record + Q hi / lo");
            for (const auto& [len, name] : need(f, "kernels", fw).items()) {
                const uint64_t rows = std::stoull(len);
                if (rows == 0 || rows % 256 || rows > p.fa.l_max) fail(fw, "window " + len + " is not a multiple of 256 up to l_max");
                const std::string kn = name.get<std::string>();
                if (!m.kernels.count(kn)) fail(fw, "kernel " + kn + " is not declared");
                p.fa.kernels[rows] = kn;
            }
            if (p.fa.kernels.empty()) fail(fw, "no kernels");
        }
        for (const auto& [role, name] : need(g, "tensors", gw).items()) p.tensors[role] = name.get<std::string>();
        for (const char* role : {"attn_norm", "post_norm", "q_bias", "k_bias", "v_bias", "o_bias", "sinks", "router",
                                 "router_bias", "gate_bias", "up_bias", "down_bias"})
            if (!p.tensors.count(role)) fail(gw, std::string("tensors lacks ") + role);
        for (const auto& [lt, w] : need(g, "window", gw).items()) p.window[lt] = w.get<uint64_t>();
        p.hidden_real = get<uint64_t>(g, "hidden_real", gw);
        p.ff_real = get<uint64_t>(g, "ff_real", gw);
        p.nh = get<uint64_t>(g, "heads", gw);
        p.kvh = get<uint64_t>(g, "kv_heads", gw);
        p.hd = get<uint64_t>(g, "head_dim", gw);
        p.experts = get<uint64_t>(g, "experts", gw);
        p.topk = get<uint64_t>(g, "topk", gw);
        p.eps = get<double>(g, "eps", gw);
        p.rope_scale = g.value("rope_scale", 1.0);
        p.alpha = g.value("alpha", 1.702);
        p.limit = g.value("limit", 7.0);
        p.inv_freq = need(g, "inv_freq", gw).get<std::vector<double>>();
        if (p.inv_freq.size() * 2 != p.hd || p.nh % p.kvh || p.topk == 0 || p.topk > p.experts)
            fail(gw, "the attention / routing geometry does not hang together");
    }
    if (j.contains("rows")) {
        const json& r = j["rows"];
        const std::string rw = where + " rows";
        m.rows.l = get<uint64_t>(r, "l", rw);
        m.rows.kernel = get<std::string>(r, "kernel", rw);
        m.rows.head = get<std::string>(r, "head", rw);
        m.rows.act_bytes = get<uint64_t>(r, "act_bytes", rw);
        m.rows.head_act_bytes = get<uint64_t>(r, "head_act_bytes", rw);
        m.rows.head_cores = get<uint64_t>(r, "head_cores", rw);
        m.rows.head_out_floats = get<uint64_t>(r, "head_out_floats", rw);
        m.rows.head_fold = r.value("head_fold", false);
        m.rows.mode_off = r.value("mode_off", 0ull);
        m.rows.mode_elem = r.value("mode_elem", 0ull);
        if (m.rows.mode_elem && (m.rows.mode_elem < 4 || m.rows.mode_off + 3 * m.rows.mode_elem > m.rows.act_bytes))
            fail(rw, "the three mode elements at " + std::to_string(m.rows.mode_off) + " are not inside act_bytes");
        if (m.rows.l == 0 || m.rows.l % 4) fail(rw, "l " + std::to_string(m.rows.l) + " is not a multiple of 4");
        auto rk = m.kernels.find(m.rows.kernel);
        if (rk == m.kernels.end() || rk->second.patch != "attnrows")
            fail(rw, "kernel " + m.rows.kernel + " is not a kernel built with the attnrows patch table");
        if (!m.kernels.count(m.rows.head)) fail(rw, "head " + m.rows.head + " is not a kernel");
        m.rows.lora_kernel = r.value("lora_kernel", "");
        if (!m.rows.lora_kernel.empty()) {
            auto lk = m.kernels.find(m.rows.lora_kernel);
            if (lk == m.kernels.end() || lk->second.patch != "attnrows")
                fail(rw, "lora_kernel " + m.rows.lora_kernel + " is not a kernel built with the attnrows patch table");
            m.rows.lora_file = get<std::string>(r, "lora_file", rw);
            m.rows.lora_pool_bytes = get<uint64_t>(r, "lora_pool_bytes", rw);
            for (const auto& o : need(r, "lora_pack", rw)) m.rows.lora_pack.push_back(parse_op(o, rw + ".lora_pack"));
        }
    }
    for (const auto& [name, v] : need(j, "layer_types", where).items()) {
        const std::string tw = where + " layer type " + name;
        LayerType t;
        t.name = name;
        const json& b = need(v, "buffers", tw);
        t.consts_bytes = get<uint64_t>(b, "consts", tw);
        t.act_bytes = get<uint64_t>(b, "act", tw);
        const json& st = need(b, "state", tw);
        t.state_kind = get<std::string>(st, "kind", tw);
        if (t.state_kind == "linear") t.state_bytes = get<uint64_t>(st, "bytes", tw);
        else if (t.state_kind == "kv" || t.state_kind == "kv_shared") {
            t.state_row = get<uint64_t>(st, "row", tw);
            const std::string f = st.value("format", "bfloat16");
            if (f != "bfloat16" && f != "bfp8") fail(tw, "unknown state format " + f);
            t.state_bfp = f == "bfp8";
        }
        else fail(tw, "unknown state kind " + t.state_kind);
        if (v.contains("post_output")) {
            const auto& post = v["post_output"];
            const auto offset = get<uint64_t>(post, "offset", tw + " post_output");
            const auto bytes = get<uint64_t>(post, "bytes", tw + " post_output");
            if (t.state_kind != "linear" || get<std::string>(post, "dtype", tw + " post_output") != "float32" ||
                offset % 4096 || bytes == 0 || bytes % 4096 ||
                offset > t.act_bytes || bytes > t.act_bytes - offset)
                fail(tw, "invalid FP32 post_output region or scratch size");
        }
        t.ple_in = v.value("ple_in", static_cast<int64_t>(-1));
        t.scalar_in_program = v.value("scalar_in_program", false);
        t.program = parse_program(need(v, "program", tw), tw);
        for (const auto& s : t.program) check_step(m, s, tw, "program");
        auto parse_verify = [&](const json& vj, const std::string& vw, LayerType::Verify& out) {
            out.rows = get<uint64_t>(vj, "rows", vw);
            out.act_bytes = get<uint64_t>(vj, "act", vw);
            out.state_slots = vj.value("state_slots", 0ull);
            if (out.rows < 2) fail(vw, "rows must be 2 or more");
            if (t.state_kind == "linear" && out.state_slots != out.rows + 1)
                fail(vw, "a linear layer's verify pass needs rows + 1 state slots");
            out.program = parse_program(need(vj, "program", vw), vw);
            for (const auto& s : out.program) {
                check_step(m, s, vw, "program");
                if (s.op == "moeroute2" && s.act_offs.size() != out.rows)
                    fail(vw, "moeroute2 needs one act offset a row");
            }
        };
        if (v.contains("verify")) parse_verify(v.at("verify"), tw + ".verify", t.verify);
        if (v.contains("verify_narrow")) {
            if (!t.verify.rows) fail(tw, "verify_narrow without a verify pass");
            uint64_t prev = 1;
            for (const auto& nj : v.at("verify_narrow")) {
                LayerType::Verify nv;
                parse_verify(nj, tw + ".verify_narrow", nv);
                if (nv.rows <= prev || nv.rows >= t.verify.rows)
                    fail(tw + ".verify_narrow", "rows must ascend and stay below the verify pass's");
                if (nv.act_bytes > t.verify.act_bytes) fail(tw + ".verify_narrow", "act past the verify pass's");
                prev = nv.rows;
                t.verify_narrow.push_back(std::move(nv));
            }
        }
        // the block prefill route, independent of the sequential `program`
        // above (manifest.hpp's GemmBlockProgram): a per-kind fixed step list
        auto parse_gemm_block = [&](const json& gj, const std::string& gw, GemmBlockProgram& g) {
            g.t = get<uint64_t>(gj, "t", gw);
            if (g.t == 0) fail(gw, "t must be > 0 when gemm_block is present");
            g.kind = gj.value("kind", "dense");
            g.eps = get<double>(gj, "eps", gw);
            g.y_tn = gj.value("y_tn", false);
            g.x_tile_k = gj.value("x_tile_k", uint64_t{64});
            g.x_bfp = gj.value("x_bfp", false);
            g.ab_planes = gj.value("ab_planes", uint64_t{0});
            g.ab_lanes = gj.value("ab_lanes", uint64_t{0});
            if (g.ab_planes && (g.kind != "linear" || !g.ab_lanes || !g.y_tn))
                fail(gw, "ab_planes is the token-major linear route's (OPEN-GEMM-T2-AB), with ab_lanes");
            if (g.x_tile_k != 64 && g.x_tile_k != 128) fail(gw, "x_tile_k must be 64 or 128");
            if (g.y_tn && g.kind == "dense") fail(gw, "y_tn is the linear / full route's");
            if (g.x_bfp && (!g.y_tn || g.x_tile_k != 128)) fail(gw, "x_bfp is the token-major, 128-k tiled GEMM's (OPEN-GEMM-T2)");
            g.program = parse_program(need(gj, "program", gw), gw + ".program");
            for (const auto& s : g.program) {
                check_step(m, s, gw, "gemm_block.program");
                if (s.op != "run" || s.args.size() != 3)
                    fail(gw, "gemm_block.program step " + s.kernel + " must be a run with exactly 3 args (weight, x, y), has " +
                                 std::to_string(s.args.size()));
            }
            auto parse_weights = [&](const char* key, std::map<std::string, GemmWeight>& into) {
                if (!gj.contains(key)) return;
                for (const auto& [name, wj] : gj[key].items()) {
                    GemmWeight w;
                    w.from = get<std::string>(wj, "from", gw + "." + key + "." + name);
                    if (w.from == "pack") {
                        for (const auto& oj : need(wj, "pack", gw + "." + key + "." + name))
                            w.pack.push_back(parse_op(oj, gw + "." + key + "." + name));
                        if (w.pack.empty()) fail(gw, "weight " + name + " packs nothing");
                        // one format per weight: the q4_1 band law, or one GEMM pool the kernel was built for
                        const std::string& kind = w.pack.front().op;
                        for (const auto& o : w.pack)
                            if (o.op != "std_perm" && o.op != "bf16_gemm" && o.op != "bfp16_dit" && o.op != "bfp16_gemm" &&
                                o.op != "q35_mat" && o.op != "q35_bf16" && o.op != "t2_perm" && o.op != "q35_t2" && o.op != "q35_t2ab")
                                fail(gw, "weight " + name + ": a packed weight is std_perm, bf16_gemm, bfp16_dit, bfp16_gemm, "
                                         "q35_mat, q35_bf16, t2_perm or q35_t2 ops, not " + o.op);
                        for (const auto& o : w.pack)
                            if (o.op != kind && !(o.op == "q35_t2ab" && (kind == "q35_t2" || kind == "t2_perm")))
                                fail(gw, "weight " + name + " mixes " + kind + " and " + o.op + " ops; the GEMM reads one format");
                        into[name] = w;
                        continue;
                    }
                    if (w.from != "pool" && w.from != "consts") fail(gw, "weight " + name + ": from must be pool, consts or pack");
                    w.ops = get<std::vector<size_t>>(wj, "ops", gw + "." + key + "." + name);
                    if (w.ops.empty()) fail(gw, "weight " + name + " names no pack ops");
                    into[name] = w;
                }
            };
            parse_weights("weights", g.weights);
            // the attention products on the NPU: optional. A full-attention layer's host half
            // is fixed (q/k norm, rotation, output gate); a dense layer's is whatever its
            // family's attention is, so the manifest has to say (`prep`), and a dense
            // attn_block that does not is left to the dxB route.
            const bool dense_ab = g.kind == "dense" && gj.contains("attn_block") && gj["attn_block"].contains("prep");
            if ((g.kind == "full" && gj.contains("attn_block")) || dense_ab) {
                const json& aj = gj["attn_block"];
                const std::string aw = gw + ".attn_block";
                AttnBlock& a = g.attn_block;
                a.m = get<uint64_t>(aj, "m", aw);
                a.hd = get<uint64_t>(aj, "hd", aw);
                a.l_max = get<uint64_t>(aj, "l_max", aw);
                a.args = get<std::vector<std::string>>(aj, "args", aw);
                if (dense_ab) {
                    a.prep = get<std::string>(aj, "prep", aw);
                    if (a.prep != "qknorm_rope" && a.prep != "rope" && a.prep != "qkvnorm_rope")
                        fail(aw, "prep " + a.prep + " is not one this engine computes (qknorm_rope, rope, qkvnorm_rope)");
                    // rope always splits Q into hi / lo halves (core.cpp: split = rope || qsplit), so it may stack them
                    if (a.prep == "rope") a.qsplit = true;
                    if (a.prep == "qkvnorm_rope") {
                        a.scale = aj.value("scale", 0.0);
                        a.window = aj.value("window", uint64_t{0});
                        a.rot = get<uint64_t>(aj, "rot", aw);
                        a.rope_pair = aj.value("rope_pair", uint64_t{0});
                        a.inv_freq = get<std::vector<double>>(aj, "inv_freq", aw);
                        a.qsplit = aj.value("qsplit", false);
                        a.cd_qnorm = get<int64_t>(aj, "cd_qnorm", aw);
                        a.cd_knorm = get<int64_t>(aj, "cd_knorm", aw);
                        const size_t half = a.rot / 2, dist = a.rope_pair ? a.rope_pair : half;
                        if (a.rot == 0 || a.rot % 2 || a.inv_freq.size() != half || dist < half || dist + half > a.hd ||
                            a.cd_qnorm < 0 || a.cd_knorm < 0 || a.scale < 0)
                            fail(aw, "qkvnorm_rope wants rot / 2 inv_freq values, a pair distance inside the head, "
                                     "the consts offsets of both norms and a non-negative scale");
                    }
                }
                // the products tile K^T by (64, 32) and V by (64, 32): a dense head dim of 64 or
                // 128 is a narrower product, the full layers' 256 the widest
                if (a.m == 0 || a.m % 256 || a.l_max == 0 || a.l_max % 256 || a.hd == 0 || a.hd % (dense_ab ? 64 : 256))
                    fail(aw, dense_ab ? "wants m and l_max as positive multiples of 256 and hd of 64"
                                      : "wants m, hd and l_max as positive multiples of 256");
                if (a.args.size() != 3) fail(aw, "wants three args (a, b, c)");
                auto streams = [&](const char* key, std::map<size_t, std::string>& into) {
                    for (const auto& [rows_s, kname] : need(aj, key, aw).items()) {
                        const size_t rows = static_cast<size_t>(std::stoull(rows_s));
                        if (rows == 0 || rows % 256 || rows > a.l_max)
                            fail(aw, std::string(key) + ": window " + rows_s + " is not a positive multiple of 256 within l_max");
                        auto it = m.kernels.find(kname.get<std::string>());
                        if (it == m.kernels.end()) fail(aw, std::string(key) + " names unknown kernel " + kname.get<std::string>());
                        into[rows] = it->first;
                    }
                };
                streams("kernels_s", a.kernels_s);
                streams("kernels_pv", a.kernels_pv);
                if (a.kernels_s.empty() || !a.kernels_s.count(a.l_max)) fail(aw, "kernels_s must reach l_max");
                std::vector<size_t> ks, kpv;
                for (const auto& kv : a.kernels_s) ks.push_back(kv.first);
                for (const auto& kv : a.kernels_pv) kpv.push_back(kv.first);
                if (ks != kpv) fail(aw, "kernels_s and kernels_pv cover different windows");
                if (aj.contains("kernels_shl")) {
                    streams("kernels_shl", a.kernels_shl);
                    std::vector<size_t> kshl;
                    for (const auto& kv : a.kernels_shl) kshl.push_back(kv.first);
                    if (!a.qsplit || kshl != ks) fail(aw, "kernels_shl stacks qsplit's two scores products: it wants qsplit "
                                                          "and the windows of kernels_s");
                }
            }
            if ((g.kind == "dense" || g.kind == "full") && gj.contains("attn_fa")) {
                const json& fj = gj["attn_fa"];
                const std::string fw = gw + ".attn_fa";
                AttnFa& f = g.attn_fa;
                f.hd = get<uint64_t>(fj, "hd", fw);
                f.l_max = get<uint64_t>(fj, "l_max", fw);
                f.q_head = get<uint64_t>(fj, "q_head", fw);
                f.qsplit = fj.value("qsplit", true);
                // a full layer's is attn_fa256: head dim 256, per head 64 record rows then the block's Q rows, no lo
                const bool wide = g.kind == "full";
                if ((wide ? f.hd != 256 || f.qsplit : f.hd != 64) || g.t != 256 || f.l_max == 0 || f.l_max % 256)
                    fail(fw, wide ? "wants hd 256 without qsplit, t 256 and l_max a positive multiple of 256"
                                  : "wants hd 64, t 256 and l_max a positive multiple of 256");
                if (wide && f.q_head != (64 + 256) * 256)
                    fail(fw, "q_head " + std::to_string(f.q_head) + " is not 64 record rows plus 256 token rows of head dim 256");
                if (!wide && f.q_head != 4096 * (f.qsplit ? 9u : 5u))
                    fail(fw, "q_head " + std::to_string(f.q_head) + " is not the record plus Q hi" +
                                 (f.qsplit ? " and lo" : "") + " for 256 tokens of head dim 64");
                if (wide && fj.contains("prep")) fail(fw, "prep is the dense design's stream");
                // tiers may be sparse: a block takes the narrowest one that covers its window, the rest masked
                for (const auto& [rows_s, kname] : need(fj, "kernels", fw).items()) {
                    const size_t rows = static_cast<size_t>(std::stoull(rows_s));
                    if (rows == 0 || rows % 256 || rows > f.l_max)
                        fail(fw, "kernels: window " + rows_s + " is not a positive multiple of 256 within l_max");
                    auto it = m.kernels.find(kname.get<std::string>());
                    if (it == m.kernels.end()) fail(fw, "kernels names unknown kernel " + kname.get<std::string>());
                    f.kernels[rows] = it->first;
                }
                if (!f.kernels.count(f.l_max)) fail(fw, "kernels has no stream for l_max " + std::to_string(f.l_max));
                if (fj.contains("prep")) {
                    const json& pj = fj["prep"];
                    f.prep_kernel = get<std::string>(pj, "kernel", fw + ".prep");
                    f.prep_npad = get<uint64_t>(pj, "n_pad", fw + ".prep");
                    if (m.version < 6) fail(fw, "prep needs manifest_version 6; an engine that reads 5 would pass the streams three buffers");
                    if (!f.qsplit || f.prep_npad == 0 || f.prep_npad % 1024)
                        fail(fw, "prep needs Q hi / lo and an n_pad that is a whole number of 1024 columns");
                    if (!m.kernels.count(f.prep_kernel)) fail(fw, "prep names unknown kernel " + f.prep_kernel);
                }
            }
            if (g.kind == "dense") {
                // 4 steps: gate|up through the glu epilogue, down reading its H operand (OPEN-PREFILL-BFP16-FFN)
                const bool glu = g.program.size() == 4 && g.program[2].epi == "glu" && g.program[3].a_from == "h" &&
                                 g.program[3].args[1] == g.program[2].args[2];
                if (g.program.size() != 5 && !glu)
                    fail(gw, "a dense route has 5 steps (qkv3, o, gate, up, down), or 4 with gate|up's glu H as down's x; has " +
                                 std::to_string(g.program.size()));
                for (size_t i = 0; i < g.program.size(); ++i) {
                    const bool split3 = g.program[i].a_from == "split3";
                    if ((!g.program[i].epi.empty() && !(glu && i == 2)) ||
                        (!g.program[i].a_from.empty() && !(glu && i == 3) && !(split3 && i == 0)))
                        fail(gw, "step " + g.program[i].kernel + ": epi / a h only on a 4-step route's gate|up and down, "
                                 "a split3 only on qkv");
                }
                if (g.program.size() == 4 && m.version < 5)
                    fail(gw, "a glu route needs manifest_version 5; an engine that reads 4 would run it as five steps");
                g.qw = get<uint64_t>(gj, "qw", gw);
                g.kvw = get<uint64_t>(gj, "kvw", gw);
                g.ff = get<uint64_t>(gj, "ff", gw);
                g.ad_q = get<uint64_t>(gj, "ad_q", gw);
                g.ad_kvn = get<uint64_t>(gj, "ad_kvn", gw);
                g.ad_og = get<uint64_t>(gj, "ad_og", gw);
                // A layer type with its own sliding window (Gemma 3's dense_local) names its
                // own attention kernel and table; everyone else defaults to today's dxB / ptab.
                g.attn_kernel = gj.value("attn_kernel", std::string("dxB"));
                g.attn_args = gj.value("attn_args", std::vector<std::string>{"pool", "xres", "consts", "state", "act", "ptab"});
                g.sandwich = gj.value("sandwich", false);
                g.cd_preffn = gj.value("cd_preffn", int64_t{-1});
                g.cd_postffn = gj.value("cd_postffn", int64_t{-1});
                if ((g.cd_preffn >= 0 || g.cd_postffn >= 0) && !g.sandwich)
                    fail(gw, "cd_preffn / cd_postffn name sandwich norms, but sandwich is false");
                g.act = gj.value("act", std::string("silu"));
                g.gemm = gj.value("gemm", std::string("q4"));
                if (g.gemm != "q4" && g.gemm != "dit") fail(gw, "gemm must be q4 or dit, is " + g.gemm);
                if (gj.contains("qwen_prompt_fa")) {
                    const std::string fw = gw + ".qwen_prompt_fa";
                    if (m.family != "qwen3" || g.t != 256 || g.program.size() != 5 || g.gemm != "q4" ||
                        g.attn_block.prep != "qknorm_rope" || g.attn_block.hd != 128 || g.attn_block.window ||
                        !g.qw || g.qw % 256 || !g.kvw || g.kvw % 128 || g.qw % g.kvw ||
                        t.state_kind != "kv" || t.state_row < 4 * g.kvw)
                        fail(fw, "needs the five-step Qwen3 dense route with 128-wide heads and a full KV cache");
                    const json& tiers = gj["qwen_prompt_fa"];
                    if (!tiers.is_object() || tiers.empty()) fail(fw, "needs at least one stream tier");
                    for (const auto& [rows_s, kname] : tiers.items()) {
                        const size_t rows = static_cast<size_t>(std::stoull(rows_s));
                        if (rows == 0 || rows % 512 || rows > 32768 || std::to_string(rows) != rows_s)
                            fail(fw, "tier " + rows_s + " must be a multiple of 512 up to 32768");
                        auto it = m.kernels.find(kname.get<std::string>());
                        if (it == m.kernels.end() || !it->second.patch.empty())
                            fail(fw, "tier " + rows_s + " requires a declared unpatched stream");
                        g.qwen_prompt_fa.emplace(rows, it->first);
                    }
                }
                if (g.attn_args.size() != 6) fail(gw, "attn_args wants exactly 6 buffer names, has " + std::to_string(g.attn_args.size()));
                auto ak = m.kernels.find(g.attn_kernel);
                if (ak == m.kernels.end()) fail(gw, "gemm_block present but this manifest declares no " + g.attn_kernel + " kernel");
                if (ak->second.patch != "attnpos") fail(gw, "attn_kernel " + g.attn_kernel + " is not built with the attnpos patch table");
                if (g.act != "silu" && g.act != "gelu_tanh") fail(gw, "act must be silu or gelu_tanh, is " + g.act);
                // #39's hand-built sets carry no weights map: the dense recipe's pack order is q k v o up gate down
                if (g.weights.empty())
                    g.weights = {{"gqkv3_w", {"pool", {0, 1, 2}}}, {"go_w", {"pool", {3}}}, {"gup_w", {"pool", {4}}},
                                 {"ggate_w", {"pool", {5}}}, {"gdown_w", {"pool", {6}}}};
                if (g.gemm == "dit") {
                    // the products are built for 256-row blocks; the engine runs t / 256 of them a block
                    if (!g.attn_block.present() || g.attn_block.prep.empty() || g.t % 256)
                        fail(gw, "a dit route needs the attention products (attn_block with prep) and t a multiple of 256");
                    for (const auto& s : g.program) {
                        auto w = g.weights.find(s.args[0]);
                        if (w == g.weights.end() || w->second.from != "pack" || w->second.pack.front().op != "bfp16_dit")
                            fail(gw, "dit step " + s.kernel + ": its weight " + s.args[0] + " is not packed by bfp16_dit");
                    }
                }
            } else if (g.kind == "gemma4") {
                g.ple_dim = get<uint64_t>(gj, "ple_dim", gw);
                if (g.program.size() != (g.ple_dim ? 7u : 5u))
                    fail(gw, "a gemma4 route has exactly 7 steps (qkv or q, o, gate, up, down, per-layer gate, per-layer projection), "
                             "or 5 without per-layer inputs; has " + std::to_string(g.program.size()));
                g.qw = get<uint64_t>(gj, "qw", gw);
                g.kvw = get<uint64_t>(gj, "kvw", gw);
                g.ff = get<uint64_t>(gj, "ff", gw);
                g.hd = get<uint64_t>(gj, "hd", gw);
                g.kvh = get<uint64_t>(gj, "kvh", gw);
                g.rot = get<uint64_t>(gj, "rot", gw);
                g.window = get<uint64_t>(gj, "window", gw);
                g.ptab = get<std::string>(gj, "ptab", gw);
                g.sandwich = gj.value("sandwich", true);
                g.act = gj.value("act", std::string("gelu_tanh"));
                if (g.hd == 0 || g.hd % 8 || g.qw % g.hd || g.kvh == 0 || (g.qw / g.hd) % g.kvh || g.rot > g.hd || g.rot % 2)
                    fail(gw, "hd / qw / kvh / rot disagree");
                if (g.kvw != 0 && g.kvw != g.kvh * g.hd) fail(gw, "kvw is neither 0 (a shared layer) nor kvh * hd");
                if ((g.kvw == 0) != (t.state_kind == "kv_shared"))
                    fail(gw, "a gemma4 route reads an earlier layer's cache (kvw 0) exactly when its state is kv_shared");
                if (!g.sandwich || g.act != "gelu_tanh") fail(gw, "a gemma4 route is sandwich norms with gelu_tanh");
                if (gj.contains("attn_wide")) {
                    const json& wj = gj["attn_wide"];
                    const std::string ww = gw + ".attn_wide";
                    AttnWide& a = g.attn_wide;
                    a.kernel = get<std::string>(wj, "kernel", ww);
                    a.q = get<std::string>(wj, "q", ww);
                    a.o = get<std::string>(wj, "o", ww);
                    a.hd = get<uint64_t>(wj, "hd", ww);
                    a.window = wj.value("window", 0ull);
                    const auto it = m.kernels.find(a.kernel);
                    if (a.hd != g.hd || it == m.kernels.end() || it->second.patch != "fawpos" || it->second.fw_hd != a.hd ||
                        it->second.fw_passes * (a.hd == 256 ? 256 : 128) != g.t || a.window != g.window)
                        fail(ww, "kernel " + a.kernel + " is not an fa_wide stream (fawpos) of this route's head dim, block and window");
                }
                if (g.weights.empty()) fail(gw, "a gemma4 route names its weights");
            } else if (g.kind == "linear" || g.kind == "full") {
                if (g.program.size() != 2)
                    fail(gw, "a " + g.kind + " route has exactly 2 steps (the fused input projection, the output projection), has " +
                                 std::to_string(g.program.size()));
                // What follows the post-attention norm: the MoE block (the 35B -- per-token routed
                // experts, the shared expert as two GEMMs) or a dense FFN (Qwen3.5 -- the same two
                // GEMMs, ungated). A layer has one FFN, so exactly one of the two is present.
                if (gj.contains("ffn_program")) {
                    if (gj.contains("moe_kernel") || gj.contains("shared_program"))
                        fail(gw, "carries both a dense ffn_program and the MoE tail (moe_kernel / shared_program)");
                    g.ff = get<uint64_t>(gj, "ff", gw);
                    g.ffn_program = parse_program(gj["ffn_program"], gw + ".ffn_program");
                    if (g.ffn_program.size() != 2)
                        fail(gw, "ffn_program has exactly 2 steps (up|gate, down), has " + std::to_string(g.ffn_program.size()));
                    for (const auto& s : g.ffn_program) {
                        check_step(m, s, gw, "gemm_block.ffn_program");
                        if (s.op != "run" || s.args.size() != 3)
                            fail(gw, "gemm_block.ffn_program step " + s.kernel + " must be a run with exactly 3 args, has " +
                                         std::to_string(s.args.size()));
                    }
                    parse_weights("ffn_weights", g.ffn_weights);
                } else {
                    if (!m.has_moe)
                        fail(gw, "a " + g.kind + " route needs an ffn_program or layout.moe (the per-token MoE tail)");
                    g.a_xm = get<uint64_t>(gj, "a_xm", gw);
                    g.a_rout = get<uint64_t>(gj, "a_rout", gw);
                    g.a_res = get<uint64_t>(gj, "a_res", gw);
                    g.moe_kernel = get<std::string>(gj, "moe_kernel", gw);
                    g.moe_args = get<std::vector<std::string>>(gj, "moe_args", gw);
                    auto mk = m.kernels.find(g.moe_kernel);
                    if (mk == m.kernels.end()) fail(gw, "moe_kernel names unknown kernel " + g.moe_kernel);
                    if (mk->second.patch != "moeroute2") fail(gw, "moe_kernel " + g.moe_kernel + " is not built with the moeroute2 patch table");
                    if (g.moe_args.empty()) fail(gw, "moe_args is empty");
                    // the shared expert over the whole block: up|gate then down. mx is built
                    // routed-only, so a MoE route without these two steps has no shared expert
                    // at all -- required, not optional.
                    g.shared_ff = get<uint64_t>(gj, "shared_ff", gw);
                    g.shared_program = parse_program(need(gj, "shared_program", gw), gw + ".shared_program");
                    if (g.shared_program.size() != 2)
                        fail(gw, "shared_program has exactly 2 steps (up|gate, down), has " + std::to_string(g.shared_program.size()));
                    for (const auto& s : g.shared_program) {
                        check_step(m, s, gw, "gemm_block.shared_program");
                        if (s.op != "run" || s.args.size() != 3)
                            fail(gw, "gemm_block.shared_program step " + s.kernel + " must be a run with exactly 3 args, has " +
                                         std::to_string(s.args.size()));
                    }
                    parse_weights("shared_weights", g.shared_weights);
                    // the token-batched expert kernel: optional (an older set runs mx per token)
                    if (gj.contains("moe_batch")) {
                        const json& bj = gj["moe_batch"];
                        const std::string bw = gw + ".moe_batch";
                        MoeBatch& b = g.moe_batch;
                        b.nt = get<uint64_t>(bj, "nt", bw);
                        b.args = get<std::vector<std::string>>(bj, "args", bw);
                        if (b.nt == 0 || b.args.size() != 4 || b.args[0] != "pool")
                            fail(bw, "wants nt > 0 and four args (pool, x, h, y)");
                        for (const auto& [slots_s, kname] : need(bj, "kernels", bw).items()) {
                            const size_t slots = static_cast<size_t>(std::stoull(slots_s));
                            if (slots == 0 || slots % 8) fail(bw, "slot count " + slots_s + " is not a positive multiple of 8");
                            auto it = m.kernels.find(kname.get<std::string>());
                            if (it == m.kernels.end()) fail(bw, "names unknown kernel " + kname.get<std::string>());
                            if (it->second.patch != "moebatch") fail(bw, "kernel " + it->first + " is not built with the moebatch patch table");
                            b.kernels[slots] = it->first;
                        }
                        if (b.kernels.empty()) fail(bw, "names no streams");
                    }
                }
                if (g.kind == "linear") {
                    g.qkv_dim = get<uint64_t>(gj, "qkv_dim", gw);
                    g.vw = get<uint64_t>(gj, "vw", gw);
                    g.key_heads = get<uint64_t>(gj, "key_heads", gw);
                    g.value_heads = get<uint64_t>(gj, "value_heads", gw);
                    const std::string mapping = gj.value("key_head_mapping", "grouped");
                    if (mapping != "grouped" && mapping != "tiled")
                        fail(gw, "key_head_mapping must be grouped or tiled");
                    g.key_head_tiled = mapping == "tiled";
                    if (!g.key_heads || !g.value_heads || g.value_heads % g.key_heads)
                        fail(gw, "linear value_heads must be a positive multiple of key_heads");
                    g.head_dim = get<uint64_t>(gj, "head_dim", gw);
                    g.conv_kernel = get<uint64_t>(gj, "conv_kernel", gw);
                    g.state_s_off = get<uint64_t>(gj, "state_s_off", gw);
                    g.s_head_bytes = get<uint64_t>(gj, "s_head_bytes", gw);
                    g.s_rows = get<uint64_t>(gj, "s_rows", gw);
                    const std::string conv_dtype = gj.value("conv_dtype", "bfloat16");
                    if (conv_dtype != (m.linear_conv_f32 ? "float32" : "bfloat16"))
                        fail(gw, "conv dtype disagrees with the linear state ABI");
                    g.conv_f32 = m.linear_conv_f32;
                    if (g.conv_kernel < 2 || g.state_s_off != (g.conv_kernel - 1) * g.qkv_dim * (g.conv_f32 ? 4 : 2) ||
                        g.s_rows < g.head_dim || g.s_head_bytes != g.s_rows * g.head_dim * 4 ||
                        t.state_bytes < g.state_s_off + g.value_heads * g.s_head_bytes)   // t2 keeps a DMA tail past S
                        fail(gw, "linear state offsets/size disagree with conv dtype and recurrence geometry");
                    g.out_split = gj.value("out_split", false);
                    // the flag predates per-step `split` and means the same thing for the out step
                    if (g.out_split) g.program.at(1).split = true;
                    if (t.state_kind != "linear") fail(gw, "a linear route on a layer type whose state is not linear");
                    if (g.qkv_dim != 2 * g.key_heads * g.head_dim + g.value_heads * g.head_dim || g.vw != g.value_heads * g.head_dim)
                        fail(gw, "qkv_dim / vw disagree with the head counts");
                } else {
                    g.qw = get<uint64_t>(gj, "qw", gw);
                    g.kvw = get<uint64_t>(gj, "kvw", gw);
                    g.nh = get<uint64_t>(gj, "nh", gw);
                    g.kvh = get<uint64_t>(gj, "kvh", gw);
                    g.hd = get<uint64_t>(gj, "hd", gw);
                    g.rot = get<uint64_t>(gj, "rot", gw);
                    if (t.state_kind != "kv") fail(gw, "a full route on a layer type whose state is not kv");
                    if (g.qw != g.nh * g.hd || g.kvw != g.kvh * g.hd || g.rot > g.hd || g.rot != m.rotary_dim)
                        fail(gw, "qw / kvw / rot disagree with the heads and the layout rotary dim");
                }
            } else {
                fail(gw, "unknown kind " + g.kind + " (dense | linear | full | gemma4)");
            }
            // K2's grouped host norms (Stage 2.2): 1 -- also the default when the
            // field is absent -- keeps the plain whole-row RMSNorm byte for byte.
            // Only the dense route's host chain norms; linear/full routes have no
            // grouped host norm site, so they refuse the field rather than accept
            // a manifest whose norms would silently compute wrong.
            g.norm_groups = gj.value("norm_groups", 1ull);
            if (g.norm_groups == 0 || m.hidden % g.norm_groups)
                fail(gw, "norm_groups " + std::to_string(g.norm_groups) + " must divide hidden " +
                            std::to_string(m.hidden));
            if (g.kind != "dense" && g.norm_groups != 1)
                fail(gw, "kind " + g.kind + " has no grouped host norms (norm_groups must be 1)");
            for (const auto& s : g.program)
                if (!g.weights.count(s.args[0]))
                    fail(gw, "step " + s.kernel + " reads weight buffer " + s.args[0] + ", which weights does not define");
            for (const auto& s : g.shared_program)
                if (!g.shared_weights.count(s.args[0]))
                    fail(gw, "shared step " + s.kernel + " reads weight buffer " + s.args[0] + ", which shared_weights does not define");
            for (const auto& s : g.ffn_program)
                if (!g.ffn_weights.count(s.args[0]))
                    fail(gw, "ffn step " + s.kernel + " reads weight buffer " + s.args[0] + ", which ffn_weights does not define");
            // A split step reads [hi | lo] of a q8 projection's exact q4_1 split and the host adds
            // the halves; any other step adds nothing. The two have to agree, or a step's output
            // would be half a weight, or a weight's two halves stacked as if they were rows.
            auto is_split = [](const GemmWeight& w) {
                if (w.from != "pack" || w.pack.empty() || w.pack.size() % 2) return false;
                const size_t n = w.pack.size() / 2;
                for (size_t i = 0; i < n; ++i) {
                    const PackOp& h = w.pack[i];
                    const PackOp& l = w.pack[n + i];
                    if (h.split != "hi" || l.split != "lo" || h.tensor != l.tensor || h.nch != l.nch ||
                        h.in_dim != l.in_dim || h.chunk0 != l.chunk0)
                        return false;
                }
                return true;
            };
            // `out_split` predates manifest_version 2 and every engine that reads it folds that step.
            const Step* out_step = g.out_split ? &g.program.at(1) : nullptr;
            auto check_split = [&](const std::vector<Step>& prog, const std::map<std::string, GemmWeight>& ws,
                                   const char* what) {
                for (const auto& s : prog) {
                    const GemmWeight& w = ws.at(s.args[0]);
                    bool any = false;
                    for (const auto& o : w.pack) any = any || !o.split.empty();
                    if (s.split && g.kind == "dense")
                        fail(gw, std::string(what) + " step " + s.kernel + " is split, and the dense route's "
                                     "GEMMs do not add split halves");
                    if (s.split && &s != out_step && m.version < 2)
                        fail(gw, std::string(what) + " step " + s.kernel + " is split in a manifest_version " +
                                     std::to_string(m.version) + " manifest; an engine that reads only 1 "
                                     "would use its hi half alone, so a split step needs version 2");
                    if (s.split && !is_split(w))
                        fail(gw, std::string(what) + " step " + s.kernel + " is split, but its weight " + s.args[0] +
                                     " is not a hi / lo split (every op's hi half, then the same ops' lo halves)");
                    if (s.split) {
                        // the host adds rows N.. into rows 0.., so the lo halves must start exactly
                        // where the hi halves end, and nothing may overlap or leave a gap
                        uint64_t off = 0;
                        for (const auto& o : w.pack) {
                            if (o.dst != off)
                                fail(gw, std::string(what) + " step " + s.kernel + ": split weight " + s.args[0] +
                                             " op " + o.tensor + " (" + o.split + ") packs at dst " +
                                             std::to_string(o.dst) + ", not " + std::to_string(off) +
                                             " -- the halves must lie end to end from 0");
                            off += o.nch * m.chunk_bytes;
                        }
                    }
                    if (!s.split && any)
                        fail(gw, std::string(what) + " step " + s.kernel + " reads the split weight " + s.args[0] +
                                     " without `split`");
                }
            };
            // the 9-bit dit_gemm layout is read by nothing but a dense dit route; the q4 and bf16 GEMMs would misread it
            for (const auto* ws : {&g.weights, &g.shared_weights, &g.ffn_weights})
                for (const auto& [wn, w] : *ws)
                    if (w.from == "pack" && w.pack.front().op == "bfp16_dit" && !(g.kind == "dense" && g.gemm == "dit"))
                        fail(gw, "weight " + wn + " packs bfp16_dit, which only a dense route with gemm \"dit\" reads");
            check_split(g.program, g.weights, "program");
            check_split(g.shared_program, g.shared_weights, "shared");
            check_split(g.ffn_program, g.ffn_weights, "ffn");
            if (gj.contains("low_kernels")) {
                g.low_kernels = get<std::map<std::string, std::string>>(gj, "low_kernels", gw);
                if (g.low_kernels.empty()) fail(gw, "low_kernels must be nonempty when present");
            }
            prefill_precision_policy::validate(m, g);
            // OPEN-PREFILL-BFP16: a bfp16 step reads a bfp16_gemm weight and nothing else does (the q4 GEMMs
            // would read its 9-byte blocks as q4_1 chunks); only the dense route's chain packs its x and
            // reads its c-tiled y
            auto check_bfp16 = [&](const std::vector<Step>& prog, const std::map<std::string, GemmWeight>& ws,
                                   const char* what) {
                for (const auto& s : prog) {
                    const GemmWeight& w = ws.at(s.args[0]);
                    const bool packed = w.from == "pack" && !w.pack.empty() && w.pack.front().op == "bfp16_gemm";
                    if ((s.fmt == "bfp16") != packed)
                        fail(gw, std::string(what) + " step " + s.kernel + (packed ? " reads the bfp16_gemm weight " + s.args[0] +
                                                                                       " without fmt bfp16"
                                                                                 : " is fmt bfp16, but its weight " + s.args[0] +
                                                                                       " is not packed by bfp16_gemm"));
                    if (s.fmt == "bfp16" && g.kind != "dense")
                        fail(gw, std::string(what) + " step " + s.kernel + ": only the dense route runs bfp16 steps");
                    if (packed)
                        for (const auto& o : w.pack) {
                            if (o.n_total != s.n_pad)
                                fail(gw, std::string(what) + " step " + s.kernel + ": n_pad " + std::to_string(s.n_pad) +
                                             ", but " + o.tensor + " packs into a " + std::to_string(o.n_total) + "-row weight");
                            if ((o.ksplit == 3) != (s.a_from == "split3"))
                                fail(gw, std::string(what) + " step " + s.kernel + ": a split3 step reads a ksplit 3 weight, "
                                             "and only it; " + o.tensor + " has ksplit " + std::to_string(o.ksplit));
                        }
                }
            };
            check_bfp16(g.program, g.weights, "program");
            check_bfp16(g.shared_program, g.shared_weights, "shared");
            check_bfp16(g.ffn_program, g.ffn_weights, "ffn");
        };
        if (v.contains("gemm_block")) parse_gemm_block(v["gemm_block"], tw + " gemm_block", t.gemm_block);
        // OPEN-PREFILL-MODE: whole routes the engine may load in place of gemm_block
        if (v.contains("gemm_block_variants")) {
            if (!t.gemm_block.t) fail(tw, "gemm_block_variants without a gemm_block");
            for (const auto& [vname, vj] : v["gemm_block_variants"].items()) {
                const std::string vw = tw + " gemm_block_variants." + vname;
                GemmBlockProgram g;
                parse_gemm_block(vj, vw, g);
                // the host stages and every buffer around the GEMMs are sized for gemm_block's
                const bool dit = g.kind == "dense" && (g.gemm == "dit" || t.gemm_block.gemm == "dit");
                if ((g.t != t.gemm_block.t && !dit) || g.kind != t.gemm_block.kind)
                    fail(vw, "is a " + g.kind + " route at t " + std::to_string(g.t) + ", gemm_block a " +
                                 t.gemm_block.kind + " route at t " + std::to_string(t.gemm_block.t));
                t.gemm_block_variants[vname] = std::move(g);
            }
        }
        const json& pk = need(v, "pack", tw);
        for (const auto& o : need(pk, "pool", tw)) t.pool.push_back(parse_op(o, tw + " pack.pool"));
        for (const auto& o : need(pk, "consts", tw)) t.consts.push_back(parse_op(o, tw + " pack.consts"));
        for (const GemmBlockProgram* g : routes(t))
        for (const auto* ws : {&g->weights, &g->shared_weights, &g->ffn_weights})
            for (const auto& [name, w] : *ws) {
                if (w.from == "pack") {
                    for (const auto& o : w.pack)
                        if (!o.glu.empty() && m.version < 5)
                            fail(tw, "gemm_block weight " + name + " packs a glu half in a manifest_version " +
                                         std::to_string(m.version) + " manifest; it needs version 5");
                        else if (o.op == "bfp16_gemm" && m.version < 4)
                            fail(tw, "gemm_block weight " + name + " packs " + o.op + " in a manifest_version " +
                                         std::to_string(m.version) + " manifest; an engine that reads 3 cannot pack it, so it needs version 4");
                        else if (o.op == "bfp16_dit" && m.version < 7)
                            fail(tw, "bfp16_dit needs version 7");
                        else if ((o.op == "bf16_gemm" || o.op == "q35_bf16") && m.version < 3)
                            fail(tw, "gemm_block weight " + name + " packs " + o.op + " in a manifest_version " +
                                         std::to_string(m.version) + " manifest; an engine that reads 2 cannot pack it, so it needs version 3");
                    continue;
                }
                const size_t n = w.from == "pool" ? t.pool.size() : t.consts.size();
                for (size_t idx : w.ops)
                    if (idx >= n) fail(tw, "gemm_block weight " + name + " names " + w.from + " op " + std::to_string(idx) + " of " + std::to_string(n));
            }
        m.layer_types[name] = std::move(t);
    }
    for (const auto& l : m.layers)
        if (!m.layer_types.count(l)) fail(where, "layers names unknown layer type " + l);
    // a variant replaces the route on every layer or on none
    auto variant_names = [](const LayerType& x) {
        std::vector<std::string> n;
        for (const auto& [k, g] : x.gemm_block_variants) n.push_back(k);
        return n;
    };
    const LayerType* first = nullptr;
    for (const auto& [name, t] : m.layer_types) {
        if (!t.gemm_block.t) continue;
        if (!first) { first = &t; continue; }
        if (variant_names(t) != variant_names(*first))
            fail(where, "layer types " + first->name + " and " + name + " carry different gemm_block_variants");
    }
    // A dense route's attn_kernel must be the attention-only dx_attn stream. attnpos alone
    // does not say so -- the sequential dx is attnpos-patched too and takes the same six
    // arguments -- so refuse any attn_kernel whose instruction stream a sequential program
    // runs: it would execute the whole layer once per token of the block.
    for (const auto& [name, t] : m.layer_types)
    for (const GemmBlockProgram* gp : routes(t)) {
        const GemmBlockProgram& g = *gp;
        if (!g.t || g.kind != "dense") continue;
        const std::string& ai = m.kernels.at(g.attn_kernel).insts;
        for (const auto& [on, ot] : m.layer_types)
            for (const auto& s : ot.program)
                if (m.kernels.at(s.kernel).insts == ai)
                    fail(where + " layer type " + name + " gemm_block",
                         "attn_kernel " + g.attn_kernel + " runs " + ai + ", the sequential layer stream of " + on +
                             "'s " + s.kernel + ", not the attention-only dx_attn one");
    }
    m.tail = parse_program(need(j, "tail", where), where + " tail");
    for (const auto& s : m.tail) check_step(m, s, where, "tail");
    if (j.contains("verify_tail")) {
        m.verify_tail = parse_program(j.at("verify_tail"), where + " verify_tail");
        for (const auto& s : m.verify_tail) check_step(m, s, where, "verify_tail");
    }
    if (j.contains("verify_narrow_tails")) {
        for (const auto& [rows, tj] : j.at("verify_narrow_tails").items()) {
            const std::string tw = where + " verify_narrow_tails." + rows;
            uint64_t r = 0;
            try { r = std::stoull(rows); } catch (...) { fail(tw, "key must be a row count"); }
            auto& tail = m.verify_narrow_tails[r];
            tail = parse_program(tj, tw);
            for (const auto& s : tail) check_step(m, s, where, "verify_narrow_tails");
        }
    }
    for (const auto& [k, v] : need(j, "globals", where).items()) {
        if (v.is_number()) {
            m.globals[k] = v.get<uint64_t>();
        } else if (v.is_object() && v.contains("per_row")) {
            RowGlobal rg;
            rg.per_row = v["per_row"].get<uint64_t>();
            rg.inv_freq = v.value("inv_freq", m.rope_inv_freq);
            rg.scale = v.value("scale", 1.0);
            rg.window = v.value("window", 0ull);
            rg.rotary_dim = v.value("rotary_dim", static_cast<uint64_t>(m.rotary_dim));
            rg.cs_off = v.value("cs_off", 512ull);
            if (rg.inv_freq.size() != rg.rotary_dim / 2) fail(where, "global " + k + ": inv_freq has " + std::to_string(rg.inv_freq.size()) + " values");
            if (rg.cs_off + 8 * (rg.rotary_dim / 2) > rg.per_row)
                fail(where, "global " + k + ": " + std::to_string(rg.rotary_dim) + " rotated dims at offset " +
                     std::to_string(rg.cs_off) + " do not fit a " + std::to_string(rg.per_row) + "-byte record");
            const bool has_long = v.contains("long_inv_freq"), has_switch = v.contains("switch_row");
            if (has_long != has_switch)
                fail(where, "global " + k + ": long_inv_freq and switch_row must be given together");
            if (has_long) {
                rg.long_inv_freq = v["long_inv_freq"].get<std::vector<double>>();
                rg.switch_row = v["switch_row"].get<uint64_t>();
                if (rg.long_inv_freq.size() != rg.rotary_dim / 2)
                    fail(where, "global " + k + ": long_inv_freq has " + std::to_string(rg.long_inv_freq.size()) + " values");
            }
            m.per_row_globals[k] = rg;
        } else {
            fail(where, "global " + k + " is neither a size nor {per_row}");
        }
    }
    // OPEN-DECODE-SPECULATIVE-VERIFY: the verify image's block becomes each layer type's verify pass
    if (j.contains("verify")) {
        const json& v = j["verify"];
        const std::string vw = where + " verify";
        const uint64_t width = get<uint64_t>(v, "width", vw), slot = get<uint64_t>(v, "slot_bytes", vw),
                       act = get<uint64_t>(v, "act_bytes", vw);
        if (width < 2) fail(vw, "width must be 2 or more");
        if (get<std::string>(v, "xres", vw) != "vxres" || get<std::string>(v, "logits", vw) != "vlogits")
            fail(vw, "xres / logits must be vxres / vlogits");
        for (auto& [lt, t] : m.layer_types) {
            const json& pj = need(need(v, "programs", vw), lt.c_str(), vw);
            if (t.verify.rows) fail(vw, lt + " already has a verify pass");
            if (t.state_kind == "linear" && t.state_bytes > slot) fail(vw, "slot_bytes is smaller than " + lt + "'s state");
            t.verify.rows = width;
            t.verify.act_bytes = width * act;
            t.verify.shared_act = true;
            t.verify.state_slots = t.state_kind == "linear" ? width + 1 : 0;
            t.verify.slot_bytes = t.state_kind == "linear" ? slot : 0;
            t.verify.program = parse_program(pj, vw + " " + lt);
            for (const auto& s : t.verify.program) check_step(m, s, vw, lt.c_str());
        }
        if (!m.verify_tail.empty()) fail(vw, "both verify and verify_tail");
        m.verify_tail = parse_program(need(v, "tail", vw), vw + " tail");
        for (const auto& s : m.verify_tail) check_step(m, s, vw, "tail");
        for (const char* g : {"vxres", "vlogits"})
            if (!m.globals.count(g)) fail(vw, std::string(g) + " is not a declared global");
    }
    if (m.gptoss.present())
        for (const std::string& b : {m.gptoss.x, m.gptoss.y})
            if (!m.globals.count(b)) fail(where + " gptoss_prefill", "global " + b + " is not declared");
    // the globals come after the layer types, so the batched expert kernel's x / h / y are checked here
    for (const auto& [name, t] : m.layer_types)
    for (const GemmBlockProgram* g : routes(t)) {
        for (size_t i = 1; i < g->moe_batch.args.size(); ++i)
            if (!m.globals.count(g->moe_batch.args[i]))
                fail(where, "layer type " + name + " gemm_block.moe_batch: arg " + g->moe_batch.args[i] + " is not a declared global");
        for (const auto& a : g->attn_block.args)
            if (!m.globals.count(a))
                fail(where, "layer type " + name + " gemm_block.attn_block: arg " + a + " is not a declared global");
        if (!g->qwen_prompt_fa.empty()) {
            const size_t rows = g->qwen_prompt_fa.rbegin()->first;
            for (const char* b : {"qwen_prompt_q", "qwen_prompt_o"}) {
                const auto it = m.globals.find(b);
                if (it == m.globals.end() || it->second / (2 * rows) < g->qw)
                    fail(where, "layer type " + name + " qwen_prompt_fa: " + b + " does not fit the largest tier");
            }
        }
    }
    const json& pack = need(j, "pack", where);
    const json& embed = need(pack, "embed", where);
    m.embed_tensor = get<std::string>(embed, "tensor", where + " pack.embed");
    m.embed_scale = embed.value("scale", 1.0);
    if (!(m.embed_scale > 0.0) || !std::isfinite(m.embed_scale))
        fail(where, "pack.embed.scale must be finite and positive");
    m.norm_tensor = get<std::string>(need(pack, "norm", where), "tensor", where + " pack.norm");
    m.norm_bytes = get<size_t>(need(pack, "norm", where), "bytes", where + " pack.norm");
    for (const auto& o : need(need(pack, "lm_head", where), "ops", where + " pack.lm_head")) m.lmhead_ops.push_back(parse_op(o, where + " pack.lm_head"));
    if (m.lmhead_ops.empty()) fail(where, "pack.lm_head has no ops");
    if (pack.contains("lm_head_q6")) {
        const auto& q6 = pack["lm_head_q6"];
        for (const auto& o : need(q6, "ops", where + " pack.lm_head_q6"))
            m.lmhead_q6_ops.push_back(parse_op(o, where + " pack.lm_head_q6"));
        m.lmhead_q6_pool_bytes = get<size_t>(q6, "pool_bytes", where + " pack.lm_head_q6");
        m.lmhead_q6_chunk_bytes = get<size_t>(q6, "chunk_bytes", where + " pack.lm_head_q6");
        if (m.lmhead_q6_ops.empty()) fail(where, "pack.lm_head_q6 has no ops");
        if (!m.kernels.count("lm_q6")) fail(where, "pack.lm_head_q6 without an lm_q6 kernel");
    }
    m.hf_config_check = need(j, "hf_config_check", where);
    if (j.contains("hf_config_defaults")) {
        if (!j["hf_config_defaults"].is_object()) fail(where, "hf_config_defaults is not an object");
        m.hf_config_defaults = j["hf_config_defaults"];
    }
    // ---- Gemma 4's host stages (recipes/gemma4.py host_stages); absent on every other family
    if (j.contains("kv_source")) {
        m.kv_source = j["kv_source"].get<std::vector<int>>();
        if (m.kv_source.size() != m.layers.size())
            fail(where, "kv_source has " + std::to_string(m.kv_source.size()) + " entries for " +
                            std::to_string(m.layers.size()) + " layers");
    }
    for (size_t l = 0; l < m.layers.size(); ++l) {
        const LayerType& t = m.layer_types.at(m.layers[l]);
        const int s = l < m.kv_source.size() ? m.kv_source[l] : -1;
        if ((t.state_kind == "kv_shared") != (s >= 0))
            fail(where, "layer " + std::to_string(l) + ": a kv_shared state and a kv_source entry go together");
        if (s < 0) continue;
        if (static_cast<size_t>(s) >= l) fail(where, "layer " + std::to_string(l) + " shares the cache of a later layer");
        const LayerType& src = m.layer_types.at(m.layers[static_cast<size_t>(s)]);
        if (src.state_kind != "kv" || src.state_row != t.state_row)
            fail(where, "layer " + std::to_string(l) + " shares layer " + std::to_string(s) + "'s cache, which is not a kv state of its row");
    }
    if (j.contains("ple")) {
        const json& p = j["ple"];
        const std::string pw = where + " ple";
        m.ple.dim = get<size_t>(p, "dim", pw);
        m.ple.embed = get<std::string>(p, "embed", pw);
        m.ple.model_proj = get<std::string>(p, "model_proj", pw);
        m.ple.model_norm = get<std::string>(p, "model_norm", pw);
        m.ple.gate = get<std::string>(p, "gate", pw);
        m.ple.proj = get<std::string>(p, "proj", pw);
        m.ple.norm = get<std::string>(p, "norm", pw);
        m.ple.act = get<std::string>(p, "act", pw);
        m.ple.embed_scale = get<double>(p, "embed_scale", pw);
        m.ple.model_proj_scale = get<double>(p, "model_proj_scale", pw);
        m.ple.input_scale = get<double>(p, "input_scale", pw);
        m.ple.eps = get<double>(p, "eps", pw);
        if (m.ple.act != "gelu_tanh") fail(pw, "act " + m.ple.act + " (gelu_tanh only)");
    }
    size_t n_npu = 0;
    for (const auto& [name, t] : m.layer_types) {
        if (t.scalar_in_program) {
            if (m.ple.present()) fail(where, "layer type " + name + ": scalar_in_program is for a model without per-layer inputs");
            ++n_npu;
            continue;
        }
        if (t.ple_in < 0) continue;
        ++n_npu;
        if (!m.ple.present()) fail(where, "layer type " + name + " has ple_in but the manifest has no ple");
        if (static_cast<uint64_t>(t.ple_in) + m.ple.dim * 4 > t.act_bytes)
            fail(where, "layer type " + name + ": ple_in runs past its act buffer");
    }
    if (n_npu && n_npu != m.layer_types.size())
        fail(where, "ple_in on some layer types only: the per-layer inputs run on the host or in every program");
    m.ple.on_npu = n_npu != 0;
    for (const auto& [name, t] : m.layer_types)
        for (const GemmBlockProgram* g : routes(t)) {
            if (!g->t || g->kind != "gemma4") continue;
            if (g->ple_dim != m.ple.dim)
                fail(where, "layer type " + name + " gemma4 route: ple_dim " + std::to_string(g->ple_dim) +
                                " disagrees with the manifest's per-layer input width " + std::to_string(m.ple.dim));
            const auto pt = m.per_row_globals.find(g->ptab);
            if (pt == m.per_row_globals.end() || pt->second.inv_freq.size() != g->rot / 2)
                fail(where, "layer type " + name + " gemma4 route: ptab " + g->ptab + " is not a position table of " +
                                std::to_string(g->rot / 2) + " rotary pairs");
            if (t.state_row < (t.state_bfp ? g->kvh * (2 * g->hd + 16) : 4 * g->kvh * g->hd))
                fail(where, "layer type " + name + " gemma4 route: its kv state row cannot hold [k | v] of " + std::to_string(g->kvh) +
                                " heads of " + std::to_string(g->hd) + " in bf16");
        }
    m.ple.scalar = j.value("layer_scalar", "");
    if (j.contains("gguf")) m.gguf = std::make_unique<Manifest>(parse(j["gguf"], where + " gguf"));
    return m;
}

const LayerType& Manifest::layer_type(size_t layer) const {
    if (layer >= layers.size()) throw std::runtime_error("open_qwen36: layer " + std::to_string(layer) + " beyond the manifest");
    return layer_types.at(layers[layer]);
}

bool Manifest::select_prefill_route(const std::string& name) {
    std::set<std::string> dropped, kept;
    auto names_of = [](const GemmBlockProgram& g, std::set<std::string>& into) {
        for (const auto* p : {&g.program, &g.shared_program, &g.ffn_program})
            for (const auto& s : *p) into.insert(s.args.begin(), s.args.end());
        for (const auto* a : {&g.moe_args, &g.moe_batch.args, &g.attn_block.args, &g.attn_args})
            into.insert(a->begin(), a->end());
    };
    bool found = false;
    for (auto& [n, t] : layer_types) {
        auto it = name.empty() ? t.gemm_block_variants.end() : t.gemm_block_variants.find(name);
        if (it != t.gemm_block_variants.end()) {
            names_of(t.gemm_block, dropped);
            t.gemm_block = std::move(it->second);
            t.gemm_block_variants.erase(it);
            found = true;
        }
        for (const auto& [vn, g] : t.gemm_block_variants) names_of(g, dropped);
        t.gemm_block_variants.clear();
    }
    for (const auto& [n, t] : layer_types) {
        names_of(t.gemm_block, kept);
        for (const auto& s : t.program) kept.insert(s.args.begin(), s.args.end());
    }
    for (const auto& s : tail) kept.insert(s.args.begin(), s.args.end());
    for (const auto& g : dropped)
        if (!kept.count(g)) globals.erase(g);
    return found;
}

std::vector<std::string> Manifest::files() const {
    std::vector<std::string> f;
    for (const auto& [k, v] : contexts) f.push_back(v);
    for (const auto& [k, v] : kernels) f.push_back(v.insts);
    if (gguf) {
        // The GGUF view shares the builds with the main view (it only swaps the
        // pack ops), so most of these are the same paths again. A file named
        // twice is still one file; dedupe, keeping first-seen order.
        auto nested = gguf->files();
        f.insert(f.end(), nested.begin(), nested.end());
        std::vector<std::string> seen;
        std::unordered_set<std::string> have;
        for (auto& s : f)
            if (have.insert(s).second) seen.push_back(std::move(s));
        return seen;
    }
    return f;
}

std::string Manifest::host_attention_refusal() const {
    // Granite joins because recipes/spec.py requires its attention_multiplier to equal head_dim**-0.5, the host's scale
    if (family != "k2" && family != "granite")
        return "host attention implements K2's attention (no q/k norm, no bias, no gate, no window, "
               "full rotation; Granite with attention_multiplier == head_dim**-0.5) and nothing else; this kernel set "
               "is family '" + family + "'";
    auto num = [&](const char* key) -> size_t {
        return hf_config_check.contains(key) ? hf_config_check[key].get<size_t>() : 0;
    };
    const size_t nh = num("num_attention_heads"), kvh = num("num_key_value_heads"), hd = num("head_dim");
    // the same invariants host_attn_layer re-checks per layer at dispatch, so a manifest that would throw there is refused at load
    bool widths = true;
    for (size_t l = 0; l < layers.size(); ++l) {
        const GemmBlockProgram& gb = layer_type(l).gemm_block;
        widths &= gb.qw == nh * hd && gb.kvw == kvh * hd;
    }
    if (!nh || !kvh || !hd || nh % kvh || rotary_dim > hd || rotary_dim != hd || rotary_dim % 2 ||
        rope_inv_freq.size() != rotary_dim / 2 || !widths)
        return "host attention needs K2's geometry (full rotary over head_dim, whole GQA groups); "
               "this manifest has heads " + std::to_string(nh) + "/" + std::to_string(kvh) + ", head_dim " +
               std::to_string(hd) + ", rotary_dim " + std::to_string(rotary_dim);
    return "";
}

bool Manifest::reads_gguf_only() const {
    auto direct = [](const std::vector<PackOp>& ops) {
        for (const PackOp& p : ops)
            if (p.op == "std_perm_gguf") return true;
        return false;
    };
    if (direct(lmhead_ops)) return true;
    for (const auto& [name, t] : layer_types)
        if (direct(t.pool) || direct(t.consts)) return true;
    return false;
}

void Manifest::check_model(const json& config, const std::string& where, bool model_type) const {
    if (!config.is_object()) fail(where, "config.json is not an object");
    auto lacks = [&](const std::string& key) { fail(where, "config.json lacks '" + key + "'"); };
    // A VLM config nests the text tower's fields under "text_config" (Qwen3.5's
    // published form: the model_type says qwen3_5, the tower says qwen3_5_text).
    // The recipes read both forms, so the check does too: the field is looked up
    // at the top level first, then in the text tower.
    const json* text = (config.contains("text_config") && config["text_config"].is_object())
                           ? &config["text_config"] : nullptr;
    auto find = [&](const std::string& key) -> const json* {
        if (config.contains(key)) return &config[key];
        if (text && text->contains(key)) return &(*text)[key];
        return nullptr;
    };
    for (const auto& [key, want] : hf_config_check.items()) {
        const json* got_ptr = find(key);
        if (key == "model_type") {
            if (!model_type) continue;                 // a GGUF's arch is not a model_type
            if (!got_ptr) lacks(key);
            bool ok = false;
            for (const auto& t : want) ok |= (*got_ptr == t);
            if (!ok) fail(where, "config.json model_type " + got_ptr->dump() + " is not one this kernel set serves (" + want.dump() + ")");
        } else if (key == "layer_types") {
            std::vector<std::string> got;
            if (got_ptr) {
                got = got_ptr->get<std::vector<std::string>>();
            } else {
                const json* iv_j = find("full_attention_interval");
                const json* n_j = find("num_hidden_layers");
                if (iv_j && n_j) {
                    int iv = iv_j->get<int>(), n = n_j->get<int>();
                    if (iv <= 0) fail(where, "config.json full_attention_interval must be positive");
                    for (int l = 0; l < n; ++l) got.push_back((l + 1) % iv == 0 ? "full_attention" : "linear_attention");
                } else {
                    lacks("layer_types");
                }
            }
            if (got != want.get<std::vector<std::string>>())
                fail(where, "config.json layer_types differ from the kernel set's (" + std::to_string(got.size()) + " layers)");
        } else if (key == "vocab_size") {
            // The head kernel is COMPILED for the set's row count (its bands and their
            // split), and the pack zero-fills the rows past the model's own
            // (pools.cpp: "padded rows: zeroed scales/codes"). So a set built from a
            // container whose vocabulary was padded serves a model whose head is
            // narrower -- a GGUF of the same family, where llama.cpp writes the
            // model's own token count (Gemma 3 4B: 262144 against the set's 262208).
            // Wider is still a refusal: those rows are not in the kernels.
            if (!got_ptr) lacks(key);
            const size_t got = got_ptr->get<size_t>(), rows = want.get<size_t>();
            if (got > rows)
                fail(where, "config.json vocab_size " + std::to_string(got) +
                                " is wider than the kernel set's head (" + std::to_string(rows) +
                                " rows; the set cannot carry rows it was not built for)");
        } else {
            // an absent key means its default when the manifest names one (Phi-3's optional
            // fields); the comparison is the same either way, so the check stays two-way
            const bool present = got_ptr != nullptr;
            if (!present && !hf_config_defaults.contains(key)) lacks(key);
            const json& got = present ? *got_ptr : hf_config_defaults[key];
            // A key whose value can legitimately be written two ways: Granite's
            // attention_multiplier is folded into q_proj at conversion (a container
            // says 1/sqrt(HD)) and NOT folded in a raw GGUF (it says the original).
            // The kernel set serves both -- the plan folds the GGUF's weights at pack
            // time -- so the check accepts any value the manifest lists.
            if (want.is_array()) {
                bool any = false;
                for (const auto& w : want) any |= (got == w);
                if (!any)
                    fail(where, "config.json " + key + " = " + got.dump() +
                                     " is none of the values this kernel set accepts (" + want.dump() + ")");
                continue;
            }
            if (got != want)
                fail(where, "config.json " + key + " = " + got.dump() + (present ? "" : " (absent: its default)") +
                                 ", the kernel set was built for " + want.dump());
        }
    }
}

}  // namespace open_qwen36
