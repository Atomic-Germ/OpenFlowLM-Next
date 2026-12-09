//===- kernels.cpp -------------------------------------------*- C++ -*-===//
// open_whisper -- see kernels.hpp. SPDX-License-Identifier: MIT
#include "kernels.hpp"
#include "resident_cache.hpp"
#include "weights.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "nlohmann/json.hpp"

namespace ow {
namespace {

std::string read_file(const std::string &path) {
  std::ifstream fs(path, std::ios::binary);
  if (!fs) throw std::runtime_error("cannot open " + path);
  std::stringstream ss;
  ss << fs.rdbuf();
  return ss.str();
}

double now_s() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool exists(const std::string &path) {
  std::ifstream fs(path);
  return static_cast<bool>(fs);
}

}  // namespace

std::string KernelSet::resolve_dir(const std::string &kernels_dir_hint,
                                   const std::string &model_dir) {
  if (!kernels_dir_hint.empty()) return kernels_dir_hint;
  if (const char *env = std::getenv("PHLEGM_WHISPER_KERNELS_DIR"))
    if (*env) return env;
  const std::string alongside = model_dir + "/open_kernels";
  if (exists(alongside + "/whisper_kernels.json")) return alongside;
  throw std::runtime_error(
      "no whisper kernel set found: pass --kernels DIR, set "
      "PHLEGM_WHISPER_KERNELS_DIR, or place one at " + alongside);
}

std::string KernelSet::one_context_path(const std::string &dir, bool required) {
  const auto marker = nlohmann::json::parse(read_file(dir + "/whisper_kernels.json"));
  const std::string path = dir + "/whisper.elf";
  if (marker.contains("encoder_elf") && marker.at("encoder_elf") == "whisper.elf" && exists(path))
    return path;
  if (required)
    throw std::runtime_error(dir + ": export the complete kernel set with --one-context");
  return {};
}

KernelSet::KernelSet(npue::npu::Device &dev, const std::string &kernels_dir_hint,
                     const std::string &model_dir, int64_t weights_tile_k,
                     int64_t weights_tile_n, int64_t weights_mac_s,
                     int64_t weights_mac_t, bool allow_native_only, bool use_device_layout) {
  dir_ = resolve_dir(kernels_dir_hint, model_dir);

  const nlohmann::json marker = nlohmann::json::parse(read_file(dir_ + "/whisper_kernels.json"));
  resident_package_ = marker.value("resident_decoder", std::string()) == "guarded_v1";
  const std::string format = marker.value("format", std::string());
  if (format != "oflm-open-whisper-kernels-v1")
    throw std::runtime_error(dir_ + "/whisper_kernels.json: format is '" + format +
                             "', expected 'oflm-open-whisper-kernels-v1'");
  if (!marker.value("complete", false))
    throw std::runtime_error(dir_ + "/whisper_kernels.json: 'complete' is not true -- "
                             "this kernel set was not finished exporting");

  // hf_config_check: every key must agree with model_dir/config.json, by
  // value, as text -- a kernel set built for a different checkpoint (fewer
  // layers, a different head count, ...) would otherwise dispatch happily
  // and return a plausible, wrong forward pass.
  const nlohmann::json cfg = nlohmann::json::parse(read_file(model_dir + "/config.json"));
  if (!marker.contains("hf_config_check") || !marker["hf_config_check"].is_object())
    throw std::runtime_error(dir_ + "/whisper_kernels.json: no hf_config_check object");
  for (const auto &kv : marker["hf_config_check"].items()) {
    const std::string &key = kv.key();
    if (!cfg.contains(key))
      throw std::runtime_error(dir_ + "/whisper_kernels.json: hf_config_check names '" +
                               key + "', which " + model_dir + "/config.json does not have");
    const std::string want = kv.value().dump();
    const std::string got = cfg[key].dump();
    if (want != got)
      throw std::runtime_error(dir_ + "/whisper_kernels.json: hf_config_check['" + key +
                               "'] = " + want + " but " + model_dir + "/config.json has " +
                               got + " -- this kernel set does not match this model");
  }

  const nlohmann::json design_js = nlohmann::json::parse(read_file(dir_ + "/design.json"));
  if (!design_js.contains("b_layout"))
    throw std::runtime_error(dir_ + "/design.json: no b_layout");
  const auto &bl = design_js["b_layout"];
  auto want_eq = [&](const char *key, int64_t want) {
    const int64_t got = bl.value(key, int64_t{-1});
    if (got != want)
      throw std::runtime_error(dir_ + "/design.json: b_layout['" + key + "'] = " +
                               std::to_string(got) + ", but the weights were tiled with " +
                               std::to_string(want) + " -- refusing to dispatch a design "
                               "whose B layout the loaded weights do not match");
  };
  want_eq("tile_k", weights_tile_k);
  want_eq("tile_n", weights_tile_n);
  want_eq("mac_s", weights_mac_s);
  want_eq("mac_t", weights_mac_t);
  const std::string order = bl.value("order", std::string());
  if (order.rfind("k,n", 0) != 0)
    throw std::runtime_error(dir_ + "/design.json: b_layout['order'] = '" + order +
                             "', expected it to begin 'k,n' (kb outer, nb inner) -- "
                             "the weights were tiled with that order and no other");

  if (!design_js.contains("streams") || !design_js["streams"].is_array() ||
      design_js["streams"].empty())
    throw std::runtime_error(dir_ + "/design.json: no streams array");
  // The exporter writes streams in binding order. Slot zero is insts.bin
  // in the xclbin route and the corresponding named kernel in the ELF.
  design_ = std::make_unique<npue::npu::Design>(
      dev, dir_, design_js["streams"][0].value("op", std::string()));
  for (const auto &s : design_js["streams"]) {
    const std::string op = s.value("op", std::string());
    Op which;
    if (op == "conv1") which = Op::Conv1;
    else if (op == "conv2") which = Op::Conv2;
    else if (op == "qkv") which = Op::Qkv;
    else if (op == "o") which = Op::O;
    else if (op == "fc1") which = Op::Fc1;
    else if (op == "fc2") which = Op::Fc2;
    else if (op == "xkv") which = Op::Xkv;
    else throw std::runtime_error(dir_ + "/design.json: unknown stream op '" + op + "'");

    StreamShape &sh = shapes_[static_cast<size_t>(which)];
    sh.M = s.value("M", int64_t{0});
    sh.K = s.value("K", int64_t{0});
    sh.N = s.value("N", int64_t{0});
    check_stream_shape(dir_ + "/design.json", which, sh.M, sh.K, sh.N);
    const int64_t declared_slot = s.value("slot", int64_t{-1});

    if (declared_slot == 0) {
      sh.instr_slot = 0;   // the design's own insts.bin
    } else {
      const std::string file = s.value("file", std::string());
      if (file.empty())
        throw std::runtime_error(dir_ + "/design.json: stream '" + op + "' has no file");
      const bool panel_replay = which == Op::Fc2 && marker.value("encoder_fc2_panel_replay", false);
      const size_t got_slot = design_->load_instr(dir_ + "/" + file, op,
                                                panel_replay ? "fc2_panel" : "");
      if (static_cast<int64_t>(got_slot) != declared_slot)
        throw std::runtime_error(dir_ + "/design.json: stream '" + op +
                                 "' declares slot " + std::to_string(declared_slot) +
                                 " but loading its file in the recorded order gave slot " +
                                 std::to_string(got_slot));
      sh.instr_slot = got_slot;
    }
  }
  for (size_t i = 0; i < shapes_.size(); ++i)
    if (shapes_[i].M == 0)
      throw std::runtime_error(dir_ + "/design.json: stream '" +
                               op_name(static_cast<Op>(i)) + "' never appeared in streams[]");

  // WHICH DATAPATH, read from the set rather than assumed. bfp16 emulation runs
  // the bf16 matmul on the MMAC unit instead of the fp32 vector unit: 1.71x on
  // the array, and it costs 2 of 6 golden token paths, so it is not shipped.
  // A set built before the field existed reads UNRECORDED -- never a guess,
  // because two sets that differ only in this are otherwise indistinguishable.
  datapath_ =
      marker.contains("emulate_bfp16")
          ? (marker["emulate_bfp16"].get<bool>() ? "bf16 via bfp16 emulation" : "bf16")
          : "UNRECORDED";
  std::fprintf(stderr, "  kernels    %s (mlir-aie %s, peano %s)\n", dir_.c_str(),
             design_->info().mlir_aie_version.c_str(),
             design_->info().peano_version.c_str());
  const auto device_attention = marker.value("encoder_device_attention", std::string());
  if (dev.has_encoder_elf() && !device_attention.empty()) {
    if (device_attention != "bf16_qkv_and_rowmajor_o_v1")
      throw std::runtime_error(dir_ + ": incompatible device attention layout");
    device_attention_available_ = true;
  }
  const auto qkv_fused = marker.value("encoder_fused_qkv", std::string());
  const char *use_fused_qkv = std::getenv("OW_FUSED_ENCODER_QKV");
  const char *double_check_qkv = std::getenv("OW_DOUBLE_CHECK");
  if (!qkv_fused.empty() && device_attention_available_ &&
      (!use_fused_qkv || std::strcmp(use_fused_qkv, "0") != 0) &&
      (!double_check_qkv || !*double_check_qkv || *double_check_qkv == '0')) {
    if (qkv_fused != "fp32_bias_bf16_head_major_v1" || weights_tile_k != 64 || weights_tile_n != 32 ||
        weights_mac_s != 8 || weights_mac_t != 8 || !design_->info().emulate_bfp16)
      throw std::runtime_error(dir_ + ": incompatible fused encoder QKV stream");
    const auto &qkv = shape(Op::Qkv);
    const size_t input_bytes = qkv.M * qkv.K * sizeof(uint16_t);
    const auto weights_layout = marker.value("encoder_qkv_native_weights", std::string());
    if (!weights_layout.empty() && weights_layout != "bfp16ebs8_panel_replay_v1")
      throw std::runtime_error(dir_ + ": incompatible native encoder QKV format");
    qkv_native_weights_ = !weights_layout.empty();
    qkv_native_only_ = qkv_native_weights_ && resident_package_ && allow_native_only;
    const auto attention_layout = marker.value("encoder_qk_attention_layout", std::string());
    if (!attention_layout.empty() &&
        (attention_layout != "bfp16ebs8_pair_v1" || !qkv_native_weights_))
      throw std::runtime_error(dir_ + ": incompatible packed encoder Q/K layout");
    const char *packed_qk = std::getenv("OW_ENCODER_PACKED_QK");
    packed_qk_attention_ = use_device_layout && !attention_layout.empty() &&
                           (!packed_qk || std::strcmp(packed_qk, "0") != 0);
    const size_t weight_elements = (qkv.K + 64) * qkv.N;
    const size_t weight_bytes = qkv_native_weights_ ? weight_elements * 9 / 8
                                                    : weight_elements * sizeof(uint16_t);
    const char *family = packed_qk_attention_ ? "qkv_native_attention" :
                         qkv_native_weights_ ? "qkv_native" : "qkv_fused";
    qkv_fused_ = std::make_unique<npue::npu::Design>(
        dev, std::vector<size_t>{input_bytes, weight_bytes, qkv.M * qkv.N * sizeof(uint16_t)},
        family, "project");
    qkv_fused_->bind(0, qkv_fused_->stage_alias(0, *design_, 0, 0, input_bytes));
  }
  const auto fused = marker.value("encoder_fc1_gelu", std::string());
  const char *use_fused = std::getenv("OW_FUSED_ENCODER_FC1");
  const auto norm = marker.value("encoder_npu_norm", std::string());
  const char *use_norm = std::getenv("OW_ENCODER_NPU_NORM");
  const bool use_resident_norm = !norm.empty() && (!use_norm || std::strcmp(use_norm, "0") != 0);
  if (!fused.empty() && dev.has_encoder_elf() && (!use_fused || std::strcmp(use_fused, "0") != 0)) {
    if (fused != "fp32_bias_bf16_v1" || weights_tile_k != 64 || weights_tile_n != 32 ||
        weights_mac_s != 8 || weights_mac_t != 8 || !design_->info().emulate_bfp16)
      throw std::runtime_error(dir_ + ": incompatible fused encoder FC1 stream");
    const auto &fc1 = shape(Op::Fc1);
    const auto activation_layout = marker.value("encoder_ffn_activation_layout", std::string());
    const auto compact_input = marker.value("encoder_fc1_compact_input", std::string());
    if (!compact_input.empty() && (compact_input != "bf16_k1280_v1" || activation_layout.empty()))
      throw std::runtime_error(dir_ + ": incompatible compact encoder FC1 input");
    compact_fc1_input_ = !compact_input.empty();
    fused_fc2_instr_slot_ = shape(Op::Fc2).instr_slot;
    if (!activation_layout.empty()) {
      if (activation_layout != "bf16_m96k64_v1" || !marker.value("encoder_fc2_panel_replay", false))
        throw std::runtime_error(dir_ + ": incompatible fused encoder FFN activation layout");
      fused_fc2_instr_slot_ = design_->load_instr({}, "fc2_tile", "fc2_panel");
      std::fprintf(stderr, "  encoder    tile-major FC1-to-FC2 activations\n");
    }
    const auto operand_layout = marker.value("encoder_fc1_operand_layout", std::string());
    // Version 2 also specifies FC1's packed output. Older readers must
    // reject it rather than passing BFP16 bytes to their BF16 FC2 stream.
    const bool handoff = operand_layout == "bfp16ebs8_pair_v2";
    if (!operand_layout.empty() &&
        ((!handoff && operand_layout != "bfp16ebs8_pair_v1") || !compact_fc1_input_ || norm.empty()))
      throw std::runtime_error(dir_ + ": incompatible native encoder FC1 operand layout");
    const char *use_native = std::getenv("OW_ENCODER_NATIVE_FC1");
    const bool native = use_device_layout && use_resident_norm && !operand_layout.empty() &&
                        (!use_native || std::strcmp(use_native, "0") != 0);
    const size_t bf16_input_bytes = fc1.M * fc1_input_stride() * sizeof(uint16_t);
    const size_t weight_elements = (fc1.K + 64) * fc1.N;
    const size_t packed_input_bytes = fc1.M * fc1.K * 9 / 8;
    const bool native_output = native && handoff;
    const size_t activation_elements = fc1.M * fc1.N;
    const size_t activation_bytes = native_output ? activation_elements * 9 / 8 :
                                                    activation_elements * sizeof(uint16_t);
    const auto shared_ffn = marker.value("encoder_ffn_dispatch", std::string());
    if (!shared_ffn.empty() && (shared_ffn != "shared_native_v1" || !handoff))
      throw std::runtime_error(dir_ + ": incompatible shared native FFN layout");
    const char *use_shared = std::getenv("OW_ENCODER_SHARED_FFN");
    const char *double_check = std::getenv("OW_DOUBLE_CHECK");
    shared_native_ffn_ = native_output && !shared_ffn.empty() &&
                         (!use_shared || std::strcmp(use_shared, "0") != 0) &&
                         (!double_check || !*double_check || *double_check == '0');
    if (shared_native_ffn_) {
      const auto &fc2 = shape(Op::Fc2);
      const size_t output_bytes = fc2.M * fc2.N * sizeof(float);
      const size_t packed_weight_bytes = fc2.K * fc2.N * 9 / 8;
      fc1_gelu_ = std::make_unique<npue::npu::Design>(
          dev, std::vector<size_t>{packed_input_bytes, weight_elements * 9 / 8, activation_bytes,
                                    packed_weight_bytes, output_bytes},
          "ffn_native", "project");
      native_fc2_output_slot_ = fc1_gelu_->stage_alias(4, *design_, 2, 0, output_bytes);
      std::fprintf(stderr, "  encoder    one resident native FC1 and FC2 dispatch\n");
    } else {
      fc1_gelu_ = std::make_unique<npue::npu::Design>(
          dev, std::vector<size_t>{native ? packed_input_bytes : bf16_input_bytes,
                                   native ? weight_elements * 9 / 8 : weight_elements * sizeof(uint16_t),
                                   activation_bytes},
          native ? "fc1_native" : (compact_fc1_input_ ? "fc1_compact" : "fc1_gelu"),
          compact_fc1_input_ || activation_layout.empty() ? "fc1" : "fc1_tile");
    }
    if (native) {
      fc1_pack_ = std::make_unique<npue::npu::Design>(
          dev, std::vector<size_t>{bf16_input_bytes, packed_input_bytes}, "fc1_pack", "pack");
      fc1_pack_->bind(1, fc1_pack_->stage_alias(1, *fc1_gelu_, 0, 0, packed_input_bytes));
      fc1_native_only_ = resident_package_ && allow_native_only;
      std::fprintf(stderr, "  encoder    native FC1 operands with device activation packing\n");
    }
    if (native_output && !shared_native_ffn_) {
      const auto &fc2 = shape(Op::Fc2);
      const size_t output_bytes = fc2.M * fc2.N * sizeof(float);
      const size_t packed_weight_bytes = fc2.K * fc2.N * 9 / 8;
      fc2_native_ = std::make_unique<npue::npu::Design>(
          dev, std::vector<size_t>{activation_bytes, packed_weight_bytes, output_bytes},
          "fc2_native", "fc2");
      native_fc2_output_slot_ = fc2_native_->stage_alias(2, *design_, 2, 0, output_bytes);
      std::fprintf(stderr, "  encoder    direct native FC1-to-FC2 activations\n");
    }
    if (!shared_native_ffn_) {
      auto &fc2_input = fc2_native_ ? *fc2_native_ : *design_;
      gelu_output_slot_ = fc1_gelu_->stage_alias(2, fc2_input, 0, 0, activation_bytes);
    }
    std::fprintf(stderr, "  encoder    fused FC1 bias and GELU\n");
  }
  if (fused_fc1() && use_resident_norm) {
    if (norm != "residual_layernorm_v1")
      throw std::runtime_error(dir_ + ": incompatible resident encoder normalization");
    const auto &proj = shape(Op::O);
    const size_t raw_bytes = proj.M * proj.N * sizeof(float);
    const size_t packed_bytes = proj.M * proj.N * sizeof(uint16_t);
    const size_t fc1_input_bytes = proj.M * fc1_input_stride() * sizeof(uint16_t);
    const size_t param_bytes = 4 * proj.N * sizeof(float);
    encoder_norm_ = std::make_unique<npue::npu::Design>(
        dev, std::vector<size_t>{raw_bytes, raw_bytes, param_bytes, raw_bytes, fc1_input_bytes},
        "encoder_norm", "packed");
    auto &design = *encoder_norm_;
    if (!compact_fc1_input_) norm_instr_slots_[1] = design.load_instr({}, "padded");
    norm_input_slots_[1] = design.stage_alloc(0, raw_bytes);
    for (size_t i = 0; i < norm_input_slots_.size(); ++i)
      norm_output_slots_[i] = design.stage_alias(3, design, 0, norm_input_slots_[i], raw_bytes);
    std::memset(design.host_ptr(1), 0, raw_bytes);  // Zero projection for the stem seed.
    design.sync_to_device(1);
    norm_projection_slot_ = design.stage_alias(1, *design_, 2, 0, raw_bytes);
    norm_bf16_slots_[0] = design.stage_alias(4, *design_, 0, 0, packed_bytes);
    norm_bf16_slots_[1] = design.stage_alias(4, fc1_pack_ ? *fc1_pack_ : *fc1_gelu_, 0, 0,
                                            fc1_input_bytes);
    std::fprintf(stderr, "  encoder    device-resident residual and normalization\n");
  }
  const auto stem = marker.value("encoder_npu_stem", std::string());
  const char *use_stem = std::getenv("OW_ENCODER_NPU_STEM");
  if (!stem.empty() && resident_norm() && (!use_stem || std::strcmp(use_stem, "0") != 0)) {
    if (stem != "bias_gelu_position_v1")
      throw std::runtime_error(dir_ + ": incompatible resident encoder stem");
    const auto &first = shape(Op::Conv1);
    const auto &second = shape(Op::Conv2);
    const size_t bias_bytes = first.N * sizeof(float);
    const size_t conv1_c = first.M * first.N * sizeof(float);
    const size_t conv2_a = second.M * second.K * sizeof(uint16_t);
    const size_t conv2_c = second.M * second.N * sizeof(float);
    const size_t positions = Geometry::max_src_pos * second.N * sizeof(float);
    stem_conv1_ = std::make_unique<npue::npu::Design>(
        dev, std::vector<size_t>{conv1_c, bias_bytes, conv2_a}, "stem_conv1", "activate");
    stem_conv2_ = std::make_unique<npue::npu::Design>(
        dev, std::vector<size_t>{conv2_c, bias_bytes, positions, conv2_c}, "stem_conv2", "activate");
    stem_conv1_->bind(0, stem_conv1_->stage_alias(0, *design_, 2, 0, conv1_c));
    stem_conv1_->bind(2, stem_conv1_->stage_alias(2, *design_, 0, 0, conv2_a));
    stem_conv2_->bind(0, stem_conv2_->stage_alias(0, *design_, 2, 0, conv2_c));
    stem_conv2_->bind(3, stem_conv2_->stage_alias(3, *encoder_norm_, 0, norm_input_slots_[0], conv2_c));
    std::fprintf(stderr, "  encoder    device-resident convolution bias, GELU and positions\n");
  }
  const auto frontend = marker.value("encoder_npu_frontend", std::string());
  const char *use_frontend = std::getenv("OW_ENCODER_NPU_FRONTEND");
  if (!frontend.empty() && device_stem() && (!use_frontend || std::strcmp(use_frontend, "0") != 0)) {
    if (frontend != "pcm_logmel_v1")
      throw std::runtime_error(dir_ + ": incompatible Whisper NPU audio frontend");
    frontend_ = std::make_unique<NpuFrontend>(dev, *design_);
    std::fprintf(stderr, "  encoder    device-resident PCM to log-mel and Conv1 input\n");
  }
  const auto cross_cache = marker.value("encoder_npu_cross_cache", std::string());
  const char *use_cross_cache = std::getenv("OW_ENCODER_NPU_CROSS_CACHE");
  if (!cross_cache.empty() && dev.has_encoder_elf() &&
      (!use_cross_cache || std::strcmp(use_cross_cache, "0") != 0)) {
    if (cross_cache != "resident_int8_v1")
      throw std::runtime_error(dir_ + ": incompatible cross-attention cache");
    const auto &xkv = shape(Op::Xkv);
    const size_t projection = xkv.M * xkv.N * sizeof(float);
    const size_t bias = xkv.N * sizeof(float);
    const size_t cache = resident_cache::layers * resident_cache::cache_words * sizeof(uint16_t);
    cross_cache_ = std::make_unique<npue::npu::Design>(
        dev, std::vector<size_t>{projection, bias, cache}, "xkv_pack", "pack");
    cross_cache_->bind(0, cross_cache_->stage_alias(0, *design_, 2, 0, projection));
  }
  std::fprintf(stderr, "  datapath   %s\n", datapath_.c_str());
}

size_t KernelSet::stage_b(const uint16_t *tiled, size_t elems) {
  return design_->stage(1, tiled, elems * sizeof(uint16_t));
}

int64_t KernelSet::fc1_input_stride() const { return shape(Op::Fc1).K + (compact_fc1_input_ ? 0 : 64); }

uint16_t *KernelSet::fc1_input_buffer() {
  auto &input_design = fc1_pack_ ? *fc1_pack_ : *fc1_gelu_;
  return static_cast<uint16_t *>(input_design.host_ptr(0));
}

std::pair<size_t, size_t> KernelSet::stage_fc1(const std::vector<uint16_t> &tiled,
                                             const std::vector<float> &bias) {
  if (fc1_pack_) {
    const auto packed = pack_fc1_bfp16(tiled, bias);
    const size_t native = fc1_gelu_->stage(1, packed.data(), packed.size());
    const size_t regular = fc1_native_only_ ? 0 : stage_b(tiled.data(), tiled.size());
    return {regular, native};
  }
  return stage_b_with_bias(*fc1_gelu_, tiled, bias);
}

std::pair<size_t, size_t> KernelSet::stage_fc2(const std::vector<uint16_t> &tiled) {
  const auto packed = pack_fc2_bfp16(tiled);
  const size_t native = shared_native_ffn_ ? fc1_gelu_->stage(3, packed.data(), packed.size()) :
                                             fc2_native_->stage(1, packed.data(), packed.size());
  const size_t regular = fc1_native_only_ ? 0 : stage_b(tiled.data(), tiled.size());
  return {regular, native};
}

std::pair<size_t, size_t> KernelSet::stage_qkv(const std::vector<uint16_t> &tiled,
                                             const std::vector<float> &bias) {
  if (!qkv_native_weights_) return stage_b_with_bias(*qkv_fused_, tiled, bias);
  const auto packed = pack_qkv_bfp16(tiled, bias, packed_qk_attention_);
  const size_t native = qkv_fused_->stage(1, packed.data(), packed.size());
  const size_t regular = qkv_native_only_ ? 0 : stage_b(tiled.data(), tiled.size());
  return {regular, native};
}

std::pair<size_t, size_t> KernelSet::stage_b_with_bias(npue::npu::Design &fused_design,
                                                     const std::vector<uint16_t> &tiled,
                                                     const std::vector<float> &bias) {
  constexpr size_t k_tile = 64, n_tile = 32;
  auto packed = tiled;
  packed.resize(tiled.size() + k_tile * bias.size());
  // Append one tile row after the original B prefix. The fused core
  // reads the FP32 bias as four eight-channel groups, repeated for the
  // four row subvectors of each group in the accumulator tile.
  for (size_t col = 0; col < bias.size(); col += n_tile) {
    auto *tile = packed.data() + tiled.size() + col * k_tile;
    pack_encoder_bias_tile(tile, bias.data() + col);
  }
  const size_t regular = stage_b(packed.data(), packed.size());
  const size_t fused = fused_design.stage_alias(1, *design_, 1, regular, packed.size() * sizeof(uint16_t));
  return {regular, fused};
}

void KernelSet::run_fused_qkv(const uint16_t *input, size_t slot, double &t_in, double &t_dispatch) {
  if (input) {
    const double start = now_s();
    auto *mapped = input_buffer();
    const size_t bytes = qkv_fused_->info().buffer_bytes.at(0);
    if (input != mapped)
      std::memcpy(mapped, input, bytes);
    design_->sync_to_device(0, bytes);
    t_in += now_s() - start;
  }
  const double start = now_s();
  qkv_fused_->bind(1, slot);
  qkv_fused_->dispatch_only();
  t_dispatch += now_s() - start;
}

bool KernelSet::share_cross_cache(npue::npu::Design &decoder, size_t arg) const {
  if (!cross_cache_) return false;
  decoder.share_encoder_buffer(arg, *cross_cache_, 2);
  return true;
}

void KernelSet::stage_cross_cache(const Weights &weights) {
  const size_t bytes = weights.xkv_bias.size() * sizeof(float);
  if (bytes != cross_cache_->info().buffer_bytes.at(1))
    throw std::runtime_error("unexpected Whisper cross-K/V bias size");
  std::memcpy(cross_cache_->host_ptr(1), weights.xkv_bias.data(), bytes);
  cross_cache_->sync_to_device(1);
}

void KernelSet::pack_cross_cache() {
  cross_cache_->dispatch_only();
}

void KernelSet::stage_encoder_stem(const Weights &weights) {
  auto upload = [](npue::npu::Design &design, size_t arg, const std::vector<float> &data) {
    const size_t bytes = data.size() * sizeof(float);
    if (bytes != design.info().buffer_bytes.at(arg))
      throw std::runtime_error("unexpected Whisper stem parameter size");
    std::memcpy(design.host_ptr(arg), data.data(), bytes);
    design.sync_to_device(arg);
  };
  upload(*stem_conv1_, 1, weights.conv1_bias);
  upload(*stem_conv2_, 1, weights.conv2_bias);
  upload(*stem_conv2_, 2, weights.pos);
}

void KernelSet::run_device_stem(const uint16_t *input, const Weights &weights, double &t_in,
                               double &t_conv1, double &t_conv2, double &t_activation) {
  run(Op::Conv1, input, weights.conv1_slot, &t_in, &t_conv1, nullptr, false);
  double t0 = now_s();
  stem_conv1_->dispatch_only();
  t_activation += now_s() - t0;
  run(Op::Conv2, nullptr, weights.conv2_slot, &t_in, &t_conv2, nullptr, false);
  t0 = now_s();
  stem_conv2_->dispatch_only();
  t_activation += now_s() - t0;
}

void KernelSet::stage_encoder_norm(const Weights &weights) {
  constexpr size_t width = Geometry::d_model;
  auto stage = [&](const float *bias, const float *weight, const float *shift, bool final) {
    std::vector<float> p(4 * width, 0.f);
    if (bias) std::memcpy(p.data(), bias, width * sizeof(float));
    std::memcpy(p.data() + width, weight, width * sizeof(float));
    std::memcpy(p.data() + 2 * width, shift, width * sizeof(float));
    p[3 * width] = final ? 1.f : 0.f;
    return encoder_norm_->stage(2, p.data(), p.size() * sizeof(float));
  };
  const auto &layers = weights.layers;
  norm_seed_slot_ = stage(nullptr, layers.front().ln1_w.data(), layers.front().ln1_b.data(), false);
  for (size_t i = 0; i < layers.size(); ++i) {
    const auto &layer = layers[i];
    const bool last = i + 1 == layers.size();
    const auto &next_weight = last ? weights.ln_w : layers[i + 1].ln1_w;
    const auto &next_bias = last ? weights.ln_b : layers[i + 1].ln1_b;
    norm_layer_slots_.push_back({
        stage(layer.o_bias.data(), layer.ln2_w.data(), layer.ln2_b.data(), false),
        stage(layer.fc2_bias.data(), next_weight.data(), next_bias.data(), last)});
  }
}

void KernelSet::dispatch_encoder_norm(size_t projection, size_t params, bool to_fc1, double &seconds) {
  const double start = now_s();
  auto &design = *encoder_norm_;
  design.bind_instr(norm_instr_slots_[to_fc1]);
  design.bind(0, norm_input_slots_[norm_current_]);
  design.bind(1, projection);
  design.bind(2, params);
  const size_t next = norm_current_ ^ 1u;
  design.bind(3, norm_output_slots_[next]);
  design.bind(4, norm_bf16_slots_[to_fc1]);
  design.dispatch_only();
  norm_current_ = next;
  seconds += now_s() - start;
}

void KernelSet::begin_encoder_norm(const float *stem, double &upload, double &dispatch) {
  norm_current_ = 0;
  if (stem) {
    const double start = now_s();
    const auto &shape = this->shape(Op::O);
    const size_t bytes = shape.M * shape.N * sizeof(float);
    auto &design = *encoder_norm_;
    std::memcpy(design.slot_ptr(0, norm_input_slots_[0]), stem, bytes);
    design.sync_slot_to_device(0, norm_input_slots_[0], bytes);
    upload += now_s() - start;
  }
  dispatch_encoder_norm(0, norm_seed_slot_, false, dispatch);
}

void KernelSet::run_encoder_norm(size_t layer, bool after_attention, double &dispatch) {
  const auto &slots = norm_layer_slots_.at(layer);
  dispatch_encoder_norm(norm_projection_slot_, slots[after_attention ? 0 : 1], after_attention, dispatch);
}

void KernelSet::read_encoder_norm(float *output, size_t elements) {
  auto &design = *encoder_norm_;
  const auto slot = norm_input_slots_[norm_current_];
  design.sync_slot_from_device(0, slot, elements * sizeof(float));
  std::memcpy(output, design.slot_ptr(0, slot), elements * sizeof(float));
}

const float *KernelSet::run_fused_ffn(size_t fc1_slot, size_t fc2_slot, double *t_in,
                                      double *t_fc1, double *t_fc2, double *t_out,
                                      bool device_input, bool read_output) {
  using Clock = std::chrono::steady_clock;
  const auto start = Clock::now();
  if (!device_input) {
    auto &input_design = fc1_pack_ ? *fc1_pack_ : *fc1_gelu_;
    input_design.sync_to_device(0);
  }
  const auto dispatch = Clock::now();
  *t_in += std::chrono::duration<double>(dispatch - start).count();
  if (fc1_pack_) fc1_pack_->dispatch_only();
  fc1_gelu_->bind(1, fc1_slot);
  if (shared_native_ffn_) {
    fc1_gelu_->bind(3, fc2_slot);
    fc1_gelu_->bind(4, native_fc2_output_slot_);
    fc1_gelu_->dispatch_only();
    const auto done = Clock::now();
    *t_fc1 += std::chrono::duration<double>(done - dispatch).count();
    if (!read_output) return nullptr;
    const auto &fc2 = shape(Op::Fc2);
    fc1_gelu_->sync_from_device(4, fc2.M * fc2.N * sizeof(float));
    *t_out += std::chrono::duration<double>(Clock::now() - done).count();
    return static_cast<const float *>(fc1_gelu_->host_ptr(4));
  }
  fc1_gelu_->bind(2, gelu_output_slot_);
  fc1_gelu_->dispatch_only();
  *t_fc1 += std::chrono::duration<double>(Clock::now() - dispatch).count();
  if (fc2_native_)
    return run_projection(*fc2_native_, Op::Fc2, 0, nullptr, fc2_slot, native_fc2_output_slot_,
                          t_in, t_fc2, t_out, read_output);
  // FC1's BF16 output is the regular GEMM A buffer. FC2 reads it directly.
  return run_stream(Op::Fc2, fused_fc2_instr_slot_, nullptr, fc2_slot, t_in, t_fc2, t_out, read_output);
}

uint16_t *KernelSet::input_buffer() {
  return static_cast<uint16_t *>(design_->host_ptr(0));
}

const float *KernelSet::run(Op op, const uint16_t *a_bf16, size_t b_slot, double *t_in,
                           double *t_disp, double *t_out, bool read_output) {
  return run_stream(op, shape(op).instr_slot, a_bf16, b_slot, t_in, t_disp, t_out, read_output);
}

const float *KernelSet::run_stream(Op op, size_t instr_slot, const uint16_t *a_bf16, size_t b_slot,
                                  double *t_in, double *t_disp, double *t_out, bool read_output) {
  if (op == Op::Qkv && qkv_native_only_)
    throw std::runtime_error("regular QKV weights are unavailable in the resident worker");
  if (op == Op::Fc1 && fc1_native_only_)
    throw std::runtime_error("regular FC1 weights are unavailable in the resident worker");
  if (op == Op::Fc2 && native_ffn_handoff() && fc1_native_only_)
    throw std::runtime_error("regular FC2 weights are unavailable in the resident worker");
  return run_projection(*design_, op, instr_slot, a_bf16, b_slot, 0, t_in, t_disp, t_out, read_output);
}

const float *KernelSet::run_projection(npue::npu::Design &projection, Op op, size_t instr_slot,
                                       const uint16_t *a_bf16, size_t b_slot, size_t c_slot,
                                       double *t_in, double *t_disp, double *t_out, bool read_output) {
  const auto &sh = shape(op);
  const size_t a_bytes = static_cast<size_t>(sh.M) * static_cast<size_t>(sh.K) * 2;
  const size_t c_bytes = static_cast<size_t>(sh.M) * static_cast<size_t>(sh.N) * 4;

  auto now = []() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  };
  double t0 = now();
  auto *input = a_bf16 ? static_cast<uint16_t *>(projection.host_ptr(0)) : nullptr;
  if (a_bf16) {
    if (input != a_bf16)
      std::memcpy(input, a_bf16, a_bytes);
    projection.sync_to_device(0, a_bytes);
    if (t_in) *t_in += now() - t0;
  }

  t0 = now();
  projection.bind_instr(instr_slot);
  projection.bind(0, 0);
  projection.bind(1, b_slot);
  projection.bind(2, c_slot);
  projection.dispatch_only();
  if (t_disp) *t_disp += now() - t0;

  // OW_DOUBLE_CHECK=1: dispatch the same bound buffers a second time and
  // compare the two results. A real encode's dispatches differ from the
  // stress loop's only in that A changes every time, so this catches a bad
  // dispatch in the act rather than inferring it from a wrong transcript.
  static const bool double_check = [] {
    const char *e = std::getenv("OW_DOUBLE_CHECK");
    return e && *e && *e != '0';
  }();
  if (double_check) {
    std::vector<float> c1(c_bytes / 4);
    projection.sync_from_device(2, c_bytes);
    std::memcpy(c1.data(), projection.host_ptr(2), c_bytes);
    projection.dispatch_only();
    projection.sync_from_device(2, c_bytes);
    const float *c2 = static_cast<const float *>(projection.host_ptr(2));
    size_t bad = 0, first = 0;
    for (size_t i = 0; i < c1.size(); ++i)
      if (c1[i] != c2[i]) { if (!bad) first = i; ++bad; }
    if (bad)
      std::fprintf(stderr, "  [double-check] %s: %zu of %zu C elements differ between two "
                  "dispatches of the SAME input; first at row %zu col %zu (%.6f vs %.6f)\n",
                  op_name(op), bad, c1.size(), first / static_cast<size_t>(sh.N),
                  first % static_cast<size_t>(sh.N), (double)c1[first], (double)c2[first]);
  }

  if (read_output) {
    t0 = now();
    projection.sync_from_device(2, c_bytes);
    if (t_out) *t_out += now() - t0;
  }

  // OW_VERIFY_A=1: read A back off the device and compare it with what we
  // handed over. The array is bit-deterministic (512 dispatches cycling four
  // streams and 32 weight slots agree byte for byte), and the corruption that
  // shows up in a real encode is a handful of WRONG ROWS -- so the question
  // this answers is whether the row the core computed from is the row we
  // uploaded. Diagnostic only: it costs a full A read-back per dispatch.
  static const bool verify_a = [] {
    const char *e = std::getenv("OW_VERIFY_A");
    return e && *e && *e != '0';
  }();
  if (verify_a && a_bf16 && input != a_bf16) {
    std::vector<uint16_t> back(a_bytes / 2);
    projection.sync_from_device(0, a_bytes);
    std::memcpy(back.data(), projection.host_ptr(0), a_bytes);
    size_t bad_rows = 0, first_bad = 0, first_elem = 0;
    for (int64_t r = 0; r < sh.M; ++r) {
      const size_t off = static_cast<size_t>(r) * static_cast<size_t>(sh.K);
      if (std::memcmp(back.data() + off, a_bf16 + off,
                      static_cast<size_t>(sh.K) * 2) != 0) {
        if (bad_rows == 0) {
          first_bad = static_cast<size_t>(r);
          for (int64_t c = 0; c < sh.K; ++c)
            if (back[off + c] != a_bf16[off + c]) { first_elem = static_cast<size_t>(c); break; }
        }
        ++bad_rows;
      }
    }
    if (bad_rows)
      std::fprintf(stderr, "  [verify A] %s: %zu of %lld rows read back changed; first row %zu col %zu\n",
                  op_name(op), bad_rows, (long long)sh.M, first_bad, first_elem);
  }

  return read_output ? static_cast<const float *>(projection.host_ptr(2)) : nullptr;
}

}  // namespace ow
