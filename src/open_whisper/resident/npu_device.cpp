//===- npu_device.cpp ---------------------------------------*- C++ -*-===//
//
// NpuEmbeddings -- XRT dispatch. See npu_device.hpp.
// SPDX-License-Identifier: MIT
//
// The buffer-object group ids are not arbitrary: for the mlir-aie DPU kernel,
// argument 1 is the instruction stream and arguments 3.. are the data buffers.
// xrt::kernel::group_id(i) maps those to memory banks, and getting it wrong
// produces a silent wrong answer rather than an error.
//
// Every host write is followed by an explicit sync to the device and every read
// by a sync from it. research/notes/0003 records what happens otherwise on the
// Python side: writes that never reached the device, with only the first
// dispatch looking right.

#include "npu_device.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "xrt/experimental/xrt_ext.h"
#include "xrt/experimental/xrt_elf.h"
#include "xrt/experimental/xrt_kernel.h"
#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_kernel.h"

// INSIDE npue, not at global scope. A host application can
// legitimately have its own `npu` -- OpenFlowLM-Next does,
// and MSVC refuses this declaration outright there (C2757).
// A three-letter top-level namespace from a library is a
// name nobody else can use. tasks/0156 B2.
namespace npue {
namespace npu {
namespace {

// -- buffer allocation flavour ---------------------------------------------
BoMode g_bo_mode = BoMode::host_only;
size_t g_last_align = 0;

// Largest power of two that divides p, capped at 2 MB (the large-page size we
// would care about).
size_t alignment_of(const void *p) {
  auto v = reinterpret_cast<uintptr_t>(p);
  if (!v) return 0;
  size_t a = 1;
  while (a < (1u << 21) && (v & a) == 0) a <<= 1;
  return a;
}

double now_s() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::vector<uint8_t> read_file(const std::string &path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::streamsize n = f.tellg();
  f.seekg(0);
  std::vector<uint8_t> buf(static_cast<size_t>(n));
  if (!f.read(reinterpret_cast<char *>(buf.data()), n))
    throw std::runtime_error("cannot read " + path);
  return buf;
}

// Minimal field extraction from design.json. Same reasoning as the .npue
// directory scanner: the file is written by our own build step, so a
// dependency-free reader is the right size of tool for it.
size_t find_key(const std::string &t, const std::string &key) {
  size_t i = t.find("\"" + key + "\"");
  if (i == std::string::npos)
    throw std::runtime_error("design.json: missing " + key);
  return t.find(':', i) + 1;
}

int64_t json_int(const std::string &t, const std::string &key,
                 int64_t fallback, bool required = false) {
  size_t i = t.find("\"" + key + "\"");
  if (i == std::string::npos) {
    if (required) throw std::runtime_error("design.json: missing " + key);
    return fallback;
  }
  return std::stoll(t.substr(t.find(':', i) + 1));
}

std::string json_str(const std::string &t, const std::string &key,
                     const std::string &fallback) {
  size_t i = t.find("\"" + key + "\"");
  if (i == std::string::npos) return fallback;
  i = t.find('"', t.find(':', i) + 1) + 1;
  return t.substr(i, t.find('"', i) - i);
}

bool json_bool(const std::string &t, const std::string &key, bool fallback) {
  size_t i = t.find("\"" + key + "\"");
  if (i == std::string::npos) return fallback;
  i = t.find(':', i) + 1;
  while (i < t.size() && (t[i] == ' ' || t[i] == '\n' || t[i] == '\t')) ++i;
  return t.compare(i, 4, "true") == 0;
}

std::vector<size_t> json_size_array(const std::string &t,
                                    const std::string &key) {
  std::vector<size_t> out;
  size_t i = t.find("\"" + key + "\"");
  if (i == std::string::npos) return out;
  i = t.find('[', i) + 1;
  while (true) {
    while (i < t.size() && (t[i] == ' ' || t[i] == '\n' || t[i] == ',')) ++i;
    if (i >= t.size() || t[i] == ']') break;
    out.push_back(static_cast<size_t>(std::stoull(t.substr(i))));
    while (i < t.size() && t[i] != ',' && t[i] != ']') ++i;
  }
  return out;
}


// One place that decides how a data buffer is allocated, so the four modes
// differ in exactly one call each.
//
// ext::bo takes no group id. On npu2 there is a single memory group for the
// data arguments, so this is not a lost constraint -- but if a future device
// had more, ext mode would need revisiting.
xrt::bo make_data_bo(const xrt::device &dev, size_t bytes, int group) {
  constexpr size_t kMB = 1024 * 1024;
  const size_t padded = (bytes + kMB - 1) / kMB * kMB;
  xrt::bo b = [&]() -> xrt::bo {
    if (group < 0) {  // Full ELF argument buffers are device-wide ext BOs.
      const bool pad = g_bo_mode == BoMode::host_only_1m || g_bo_mode == BoMode::ext_1m;
      return xrt::ext::bo(dev, pad ? padded : bytes);
    }
    switch (g_bo_mode) {
      case BoMode::host_only:
        return xrt::bo(dev, bytes, XRT_BO_FLAGS_HOST_ONLY, group);
      case BoMode::host_only_1m:
        return xrt::bo(dev, padded, XRT_BO_FLAGS_HOST_ONLY, group);
      case BoMode::ext:
        return xrt::ext::bo(dev, bytes);
      case BoMode::ext_1m:
        return xrt::ext::bo(dev, padded);
    }
    return xrt::bo(dev, bytes, XRT_BO_FLAGS_HOST_ONLY, group);
  }();
  g_last_align = alignment_of(b.map<void *>());
  return b;
}

// XRT requires distinct run objects for repeated invocations in one runlist.
class LayerRuns {
public:
  xrt::run &next(const xrt::kernel &kernel, uint64_t layer_id) {
    if (layer_id_ != layer_id) {
      layer_id_ = layer_id;
      used_ = 0;
    }
    if (used_ == runs_.size()) runs_.emplace_back(kernel);
    return runs_[used_++];
  }

private:
  std::vector<xrt::run> runs_;
  uint64_t layer_id_ = 0;
  size_t used_ = 0;
};

class EncoderElf {
public:
  EncoderElf(const xrt::device &dev, const std::string &path)
      : context_(dev, xrt::elf(path)) {}

  xrt::kernel kernel(const std::string &family, const std::string &stream) {
    prepare(family);
    return xrt::ext::kernel(context_, family + ":" + stream);
  }

  void reset() {
    invalidate();
    configuration = {};
  }

  void invalidate() { active_.reset(); }

  EncoderConfiguration configuration;

  void configure(const std::string &family) {
    if (active_ == family) return;
    // Firmware skips a repeated load of the same empty PDI. Alternate the
    // two variants so every real family change resets the array.
    auto &stream = configure_.at(family)[next_variant_];
    next_variant_ ^= 1;
    if (recording_) {
      layer_runlist_->add(stream.batch.next(stream.kernel, layer_recording_id_));
      ++recording_->configures;
      active_ = family;
      return;
    }
    active_.reset();
    const double start = now_s();
    stream.immediate.start();
    if (stream.immediate.wait() != ERT_CMD_STATE_COMPLETED)
      throw std::runtime_error("Whisper ELF could not configure " + family);
    configuration.seconds += now_s() - start;
    ++configuration.runs;
    active_ = family;
  }

  bool recording() const { return static_cast<bool>(recording_); }
  uint64_t layer_recording_id() const { return layer_recording_id_; }

  void add_to_encoder_layer(const xrt::run &run) { layer_runlist_->add(run); }

  void record_encoder_layer() {
    if (recording_) throw std::logic_error("Whisper encoder layer already recording");
    if (!layer_runlist_) layer_runlist_.emplace(context_);
    recording_ = LayerRecording{active_, next_variant_};
    ++layer_recording_id_;
  }

  void finish_encoder_layer() {
    if (!recording_) throw std::logic_error("Whisper encoder layer was not recorded");
    const uint64_t configures = recording_->configures;
    recording_.reset();
    const double start = now_s();
    try {
      layer_runlist_->execute();
      layer_runlist_->wait();
    } catch (...) {
      active_.reset();
      layer_runlist_.reset();
      throw;
    }
    configuration.layer_batch_seconds += now_s() - start;
    ++configuration.layer_batches;
    configuration.batched_runs += configures;
    configuration.runs += configures;
    layer_runlist_->reset();
  }

  void cancel_encoder_layer() {
    if (!recording_) return;
    active_ = recording_->start_family;
    next_variant_ = recording_->start_variant;
    recording_.reset();
    layer_runlist_->reset();
  }

private:
  struct LayerRecording {
    std::optional<std::string> start_family;
    size_t start_variant;
    uint64_t configures = 0;
  };

  struct ConfigureStream {
    explicit ConfigureStream(xrt::kernel k) : kernel(std::move(k)), immediate(kernel) {}
    xrt::kernel kernel;
    xrt::run immediate;
    LayerRuns batch;
  };

  void prepare(const std::string &family) {
    if (configure_.count(family)) return;
    const std::string name = "main:cfg_" + family;
    configure_.emplace(family, std::array<ConfigureStream, 2>{
        ConfigureStream(xrt::ext::kernel(context_, name + "_a")),
        ConfigureStream(xrt::ext::kernel(context_, name + "_b"))});
  }

  xrt::hw_context context_;
  std::map<std::string, std::array<ConfigureStream, 2>> configure_;
  std::optional<xrt::runlist> layer_runlist_;
  std::optional<LayerRecording> recording_;
  uint64_t layer_recording_id_ = 0;
  std::optional<std::string> active_;
  size_t next_variant_ = 0;
};

}  // namespace

struct Device::Impl {
  xrt::device device{0};
  std::unique_ptr<EncoderElf> encoder;
};

void set_bo_mode(BoMode m) { g_bo_mode = m; }
BoMode bo_mode() { return g_bo_mode; }
size_t last_bo_alignment() { return g_last_align; }
const char *bo_mode_name() {
  switch (g_bo_mode) {
    case BoMode::host_only:    return "host_only";
    case BoMode::host_only_1m: return "host_only_1m";
    case BoMode::ext:          return "ext";
    case BoMode::ext_1m:       return "ext_1m";
  }
  return "?";
}

Device::Device() : Device(std::string{}) {}

Device::Device(const std::string &encoder_elf) : impl_(std::make_unique<Impl>()) {
  if (!encoder_elf.empty())
    impl_->encoder = std::make_unique<EncoderElf>(impl_->device, encoder_elf);
}
Device::~Device() = default;

bool Device::has_encoder_elf() const { return static_cast<bool>(impl_->encoder); }

void Device::reset_encoder_configuration() {
  if (impl_->encoder) impl_->encoder->reset();
}

void Device::invalidate_encoder_configuration() {
  if (impl_->encoder) impl_->encoder->invalidate();
}

void Device::record_encoder_layer() { impl_->encoder->record_encoder_layer(); }
void Device::finish_encoder_layer() { impl_->encoder->finish_encoder_layer(); }
void Device::cancel_encoder_layer() { impl_->encoder->cancel_encoder_layer(); }

EncoderConfiguration Device::encoder_configuration() const {
  return impl_->encoder ? impl_->encoder->configuration : EncoderConfiguration{};
}

struct Design::Impl {
  xrt::hw_context ctx;
  xrt::kernel kernel;
  EncoderElf *encoder = nullptr;
  struct ElfStream {
    xrt::kernel kernel;
    std::string family;
    LayerRuns layer_runs;
  };
  std::vector<ElfStream> elf_streams;

  void add_elf_stream(const std::string &family, const std::string &stream) {
    elf_streams.push_back({encoder->kernel(family, stream), family});
  }

  xrt::bo bo_instr;
  std::vector<xrt::bo> alt_instr;        // slots 1..n
  std::vector<size_t> alt_instr_words;
  size_t active_instr = 0;
  std::vector<xrt::bo> backing;          // parent buffers for staged views
  std::vector<xrt::bo> bos;               // slot 0 for each argument
  std::vector<std::vector<xrt::bo>> alt;  // per argument, slots 1..n
  std::vector<size_t> active;             // per argument, which slot is bound
  size_t n_instr_words = 0;

  // T61-1 (tasks/0152): the wait happens outside the caller's NPU mutex now,
  // so several lanes charge these concurrently. One small lock, held for a
  // couple of additions -- measured cost is below the noise of a 5 ms
  // dispatch, and the alternative (atomic<double>) is C++20.
  std::mutex stat_mu;
  int inflight = 0;         // dispatches submitted and not yet reaped
  double occupied_since = 0.0;

  int data_group(size_t i) const {
    return encoder ? -1 : kernel.group_id(static_cast<int>(3 + i));
  }

  void load_xclbin(xrt::device &device, const std::string &path,
                   const std::string &insts, const std::string &prefix) {
    const auto xclbin = xrt::xclbin(path);
    ctx = xrt::hw_context(device, device.register_xclbin(xclbin));
    for (const auto &entry : xclbin.get_kernels()) {
      const std::string name = entry.get_name();
      if (name.rfind(prefix, 0) != 0) continue;
      kernel = xrt::kernel(ctx, name);
      const auto instr = read_file(insts);
      n_instr_words = instr.size() / sizeof(uint32_t);
      bo_instr = xrt::bo(device, instr.size(), XCL_BO_FLAGS_CACHEABLE, kernel.group_id(1));
      std::memcpy(bo_instr.map<void *>(), instr.data(), instr.size());
      bo_instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      return;
    }
    throw std::runtime_error(path + ": no '" + prefix + "' kernel in the xclbin");
  }

  // Every access goes through here, so host_ptr/sync/dispatch can never
  // disagree about which buffer is live.
  xrt::bo &live(size_t i) {
    size_t s = active.at(i);
    return s == 0 ? bos.at(i) : alt.at(i).at(s - 1);
  }
};

Design::Design(Device &dev, const std::string &dir) : Design(dev, dir, {}) {}

Design::Design(Device &dev, const std::string &dir, const std::string &first_stream)
    : impl_(std::make_unique<Impl>()) {
  std::ifstream jf(dir + "/design.json");
  if (!jf) throw std::runtime_error("cannot open " + dir + "/design.json");
  std::stringstream ss;
  ss << jf.rdbuf();
  const std::string js = ss.str();

  info_.name = json_str(js, "name", dir);
  info_.kind = json_str(js, "kind", "gemm");
  info_.M = json_int(js, "M", 0);
  info_.K = json_int(js, "K", 0);
  info_.N = json_int(js, "N", 0);
  info_.seq = json_int(js, "seq", 0);
  info_.b_layout_hash = json_str(js, "b_layout_hash", "");

  // See DesignInfo::c_elem_bytes. Anything other than the two known spellings
  // is a refusal, not a fallback: an unrecognised dtype means this binary is
  // older than the artifact and cannot know how wide C is.
  {
    const std::string cd = json_str(js, "c_dtype", "f32");
    if (cd == "bf16") info_.c_elem_bytes = 2;
    else if (cd == "f32") info_.c_elem_bytes = 4;
    else if (cd == "i32") info_.c_elem_bytes = 4;
    else throw std::runtime_error(dir + ": unknown c_dtype '" + cd + "'");
    info_.c_is_int = (cd == "i32");
    // THE OPERAND DATAPATH (tasks/0078). Absent in every artifact exported
    // before it, and every one of those is bf16 -- so silence reads as bf16
    // rather than as a default nobody chose. i8 changes what the host must do
    // on BOTH sides of the dispatch (quantise A in, dequantise C out), so a
    // runtime that guessed would move the right number of bytes and compute
    // nonsense.
    const std::string ad = json_str(js, "a_dtype", "bf16");
    if (ad == "bf16") info_.a_elem_bytes = 2;
    else if (ad == "i8") info_.a_elem_bytes = 1;
    else throw std::runtime_error(dir + ": unknown a_dtype '" + ad + "'");

    // THE MMAC DATAPATH (tasks/0104, T23). Absent means false -- every
    // artifact exported before this field existed is plain bf16.
    info_.emulate_bfp16 = json_bool(js, "emulate_bfp16", false);
    // Absent != false. See DesignInfo::datapath_recorded -- a pre-0104
    // set that really is bfp16 has no key, and reporting it as bf16 is a
    // claim we cannot support.
    info_.datapath_recorded =
        js.find("\"emulate_bfp16\"") != std::string::npos;
    // T61-2 (tasks/0152), same ABSENT-IS-NOT-A-VALUE discipline as the
    // datapath just above.
    info_.tb_max_n_rows = json_int(js, "tb_max_n_rows", 4);
    info_.tg_depth = json_int(js, "tg_depth", 1);
    info_.schedule_recorded =
        js.find("\"tg_depth\"") != std::string::npos;

    // THE TILE GEOMETRY (T47, tasks/0124). "tile_n" is b_layout's key and
    // "cols" is top-level; both are unique exact-key matches in every
    // design.json this project's exporters write, which is what the naive
    // reader above requires. 0 = an export that predates the fields, and a
    // consumer that needs them must refuse rather than substitute a guess.
    info_.tile_n = json_int(js, "tile_n", 0);
    info_.cols = json_int(js, "cols", 0);
  }

  // TOOLCHAIN PROVENANCE (T39, tasks/0106). A SEPARATE file from design.json,
  // written by the same export step -- absence is normal (every design built
  // before tasks/0106 has none) and must read as UNRECORDED, not as a parse
  // failure. Reuses the same dependency-free string readers as design.json
  // above; the fields inside are as fail-open as the export tool that wrote
  // them (an unavailable git HEAD is a recorded "unavailable" string, not a
  // missing key).
  {
    std::ifstream tf(dir + "/toolchain.json");
    if (tf) {
      std::stringstream tss;
      tss << tf.rdbuf();
      const std::string ts = tss.str();
      info_.mlir_aie_version = json_str(ts, "mlir_aie_version", "unavailable");
      info_.peano_version = json_str(ts, "peano_version", "unavailable");
      info_.mlir_aie_git_head = json_str(ts, "mlir_aie_git_head", "unavailable");
      info_.toolchain_recorded = true;
    }
  }

  info_.buffer_bytes = json_size_array(js, "buffers");
  if (info_.buffer_bytes.empty()) {
    // The GEMM designs describe their buffers individually.
    info_.buffer_bytes = {
        static_cast<size_t>(json_int(js, "bytes_a", 0, true)),
        static_cast<size_t>(json_int(js, "bytes_b", 0, true)),
        static_cast<size_t>(json_int(js, "bytes_c", 0, true))};
  }
  if (info_.buffer_bytes.size() < 2)
    throw std::runtime_error(dir + ": fewer than two buffers");
  output_index_ = info_.buffer_bytes.size() - 1;   // output is always last

  auto &d = *dev.impl();
  if (d.encoder) {
    impl_->encoder = d.encoder.get();
    impl_->add_elf_stream("gemm", first_stream);
  } else {
    impl_->load_xclbin(d.device, dir + "/final.xclbin", dir + "/insts.bin", "MLIR_AIE");
  }

  for (size_t i = 0; i < info_.buffer_bytes.size(); ++i)
    impl_->bos.push_back(make_data_bo(d.device, info_.buffer_bytes[i], impl_->data_group(i)));
  impl_->alt.resize(info_.buffer_bytes.size());
  impl_->active.assign(info_.buffer_bytes.size(), 0);
  dev_ = &dev;
}

// The raw xclbin/insts constructor -- see npu_device.hpp. No design.json, so
// none of the provenance/datapath fields above get filled in; `info_` stays
// at its struct defaults (c_elem_bytes=4, a_elem_bytes=2, etc.) except `name`
// and `buffer_bytes`, which are the only two anything here reads.
Design::Design(Device &dev, const std::string &xclbin_path,
               const std::string &insts_path,
               const std::vector<size_t> &buffer_bytes,
               const std::string &kernel_name_prefix)
    : impl_(std::make_unique<Impl>()) {
  info_.name = xclbin_path;
  info_.kind = "raw";
  info_.buffer_bytes = buffer_bytes;
  if (info_.buffer_bytes.size() < 2)
    throw std::runtime_error(xclbin_path + ": fewer than two buffers");
  output_index_ = info_.buffer_bytes.size() - 1;

  auto &d = *dev.impl();
  if (d.encoder) {
    impl_->encoder = d.encoder.get();
    impl_->add_elf_stream("fa", "attention");
  } else {
    impl_->load_xclbin(d.device, xclbin_path, insts_path, kernel_name_prefix);
  }

  for (size_t i = 0; i < info_.buffer_bytes.size(); ++i)
    impl_->bos.push_back(make_data_bo(d.device, info_.buffer_bytes[i], impl_->data_group(i)));
  impl_->alt.resize(info_.buffer_bytes.size());
  impl_->active.assign(info_.buffer_bytes.size(), 0);
  dev_ = &dev;
}

Design::Design(Device &dev, const std::vector<size_t> &buffer_bytes,
               const std::string &family, const std::string &stream)
    : impl_(std::make_unique<Impl>()), dev_(&dev) {
  auto &d = *dev.impl();
  if (!d.encoder || buffer_bytes.size() < 2)
    throw std::runtime_error("Whisper named stream requires an encoder ELF and data buffers");
  info_.name = family + ":" + stream;
  info_.buffer_bytes = buffer_bytes;
  output_index_ = buffer_bytes.size() - 1;
  impl_->encoder = d.encoder.get();
  impl_->add_elf_stream(family, stream);
  for (size_t bytes : buffer_bytes)
    impl_->bos.push_back(make_data_bo(d.device, bytes, -1));
  impl_->alt.resize(buffer_bytes.size());
  impl_->active.assign(buffer_bytes.size(), 0);
}

Design::~Design() = default;

size_t Design::load_instr(const std::string &path) { return load_instr(path, {}); }

size_t Design::load_instr(const std::string &path, const std::string &stream,
                          const std::string &family) {
  if (impl_->encoder) {
    const std::string selected_family = family.empty() ? impl_->elf_streams.front().family : family;
    impl_->add_elf_stream(selected_family, stream);
    return impl_->elf_streams.size() - 1;
  }
  auto &d = *dev_->impl();
  auto instr = read_file(path);
  xrt::bo bo(d.device, instr.size(), XCL_BO_FLAGS_CACHEABLE,
             impl_->kernel.group_id(1));
  std::memcpy(bo.map<void *>(), instr.data(), instr.size());
  bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  impl_->alt_instr.push_back(std::move(bo));
  impl_->alt_instr_words.push_back(instr.size() / sizeof(uint32_t));
  return impl_->alt_instr.size();       // slot 0 is the original stream
}

void Design::bind_instr(size_t slot) {
  const size_t count = impl_->encoder ? impl_->elf_streams.size() : impl_->alt_instr.size() + 1;
  if (slot >= count)
    throw std::runtime_error(info_.name + ": no instr slot " +
                             std::to_string(slot));
  impl_->active_instr = slot;
}

void Design::patch_instr(size_t slot,
                         std::initializer_list<std::pair<size_t, uint32_t>> patches) {
  if (impl_->encoder || slot == 0 || slot > impl_->alt_instr.size() || !patches.size())
    throw std::invalid_argument(info_.name + ": expected a loaded XCLBIN instruction slot and patches");
  auto &bo = impl_->alt_instr[slot - 1];
  const size_t words = impl_->alt_instr_words[slot - 1];
  size_t first = words, last = 0;
  for (const auto& patch : patches) {
    const size_t index = patch.first;
    if (index >= words) throw std::out_of_range(info_.name + ": instruction patch outside stream");
    first = std::min(first, index);
    last = std::max(last, index);
  }
  auto *data = bo.map<uint32_t *>();
  for (auto [index, value] : patches) data[index] = value;
  bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, (last - first + 1) * sizeof(uint32_t), first * sizeof(uint32_t));
}

size_t Design::stage(size_t arg_index, const void *data, size_t bytes) {
  // A LARGER buffer than the design declares would mean DMA descriptors
  // reading past what the caller staged -- refuse. SMALLER is legitimate for
  // the unified gemm_rtp design, whose declared sizes are the maximum over
  // its streams: each stream's descriptors only address that stream's bytes.
  if (bytes > info_.buffer_bytes.at(arg_index))
    throw std::runtime_error(info_.name + ": staged buffer for argument " +
                             std::to_string(arg_index) + " is " +
                             std::to_string(bytes) + " bytes, design allows " +
                             std::to_string(info_.buffer_bytes[arg_index]));
  auto &d = *dev_->impl();
  auto &slots = impl_->alt.at(arg_index);
  slots.push_back(make_data_bo(d.device, bytes, impl_->data_group(arg_index)));
  std::memcpy(slots.back().map<void *>(), data, bytes);
  slots.back().sync(XCL_BO_SYNC_BO_TO_DEVICE);
  return slots.size();     // slot 0 is the design's own buffer
}

size_t Design::probe_alloc(size_t chunk_bytes, size_t count, bool verbose) {
  auto &d = *dev_->impl();
  const int group = impl_->data_group(0);
  std::vector<xrt::bo> held;
  held.reserve(count);
  size_t ok = 0;
  for (size_t i = 0; i < count; ++i) {
    try {
      const double t0 = now_s();
      xrt::bo b = make_data_bo(d.device, chunk_bytes, group);
      // TOUCH it. A buffer that is allocated but never written may not have
      // committed pages, so an untouched probe would report a ceiling that
      // does not exist.
      std::memset(b.map<void *>(), 0, chunk_bytes);
      b.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      const double ms = (now_s() - t0) * 1e3;
      held.push_back(std::move(b));
      ++ok;
      if (verbose)
        std::fprintf(stderr, "    %3zu: %6.1f MB cumulative %7.1f MB  (%6.1f ms)\n",
                    i + 1, chunk_bytes / 1e6, (i + 1) * chunk_bytes / 1e6, ms);
    } catch (const std::exception &e) {
      std::fprintf(stderr, "    FAILED at buffer %zu (%.1f MB cumulative): %s\n",
                  i + 1, (i + 1) * chunk_bytes / 1e6, e.what());
      break;
    }
  }
  return ok;
}

size_t Design::stage_alloc(size_t arg_index, size_t bytes) {
  if (bytes > info_.buffer_bytes.at(arg_index))
    throw std::runtime_error(info_.name + ": stage_alloc for argument " +
                             std::to_string(arg_index) + " is " +
                             std::to_string(bytes) + " bytes, design allows " +
                             std::to_string(info_.buffer_bytes[arg_index]));
  auto &d = *dev_->impl();
  auto &slots = impl_->alt.at(arg_index);
  slots.push_back(make_data_bo(d.device, bytes, impl_->data_group(arg_index)));
  return slots.size();
}

size_t Design::stage_alias(size_t arg_index, Design &source, size_t source_arg,
                           size_t source_slot, size_t bytes) {
  if (!impl_->encoder || impl_->encoder != source.impl_->encoder ||
      bytes > info_.buffer_bytes.at(arg_index))
    throw std::runtime_error(info_.name + ": incompatible shared ELF buffer");
  const auto &bo = source_slot == 0 ? source.impl_->bos.at(source_arg)
                                  : source.impl_->alt.at(source_arg).at(source_slot - 1);
  if (bo.size() < bytes)
    throw std::runtime_error(info_.name + ": shared ELF buffer is too small");
  auto &slots = impl_->alt.at(arg_index);
  slots.push_back(bo);
  return slots.size();
}

size_t Design::stage_slices(size_t arg_index, const void *data, size_t count) {
  const size_t stride = info_.buffer_bytes.at(arg_index);
  if (!impl_->encoder || !stride || stride % 4096 || !count || count > SIZE_MAX / stride)
    throw std::runtime_error(info_.name + ": invalid staged buffer slices");
  auto &parent = impl_->backing.emplace_back(make_data_bo(dev_->impl()->device, count * stride, -1));
  std::memcpy(parent.map<void *>(), data, count * stride);
  parent.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  auto &slots = impl_->alt.at(arg_index);
  const size_t first = slots.size() + 1;
  slots.reserve(slots.size() + count);
  for (size_t i = 0; i < count; ++i)
    slots.emplace_back(parent, stride, i * stride);
  return first;
}

size_t Design::stage_views(size_t arg_index, const Design &source, size_t source_arg,
                           size_t stride, size_t bytes, size_t count) {
  const auto &parent = source.impl_->bos.at(source_arg);
  if (!source.impl_->encoder || !stride || stride % 4096 ||
      !count || !bytes || bytes > info_.buffer_bytes.at(arg_index) || parent.size() < bytes ||
      count - 1 > (parent.size() - bytes) / stride)
    throw std::runtime_error(info_.name + ": invalid views of a shared ELF buffer");
  // Device-wide ELF buffers also serve legacy xclbin arguments, as with
  // share_encoder_buffer. Keep the backing BO alive for every staged view.
  impl_->backing.push_back(parent);
  auto &slots = impl_->alt.at(arg_index);
  const size_t first = slots.size() + 1;
  slots.reserve(slots.size() + count);
  for (size_t i = 0; i < count; ++i)
    slots.emplace_back(parent, bytes, i * stride);
  return first;
}

void Design::share_encoder_buffer(size_t arg, const Design &source, size_t source_arg) {
  if (!source.impl_->encoder ||
      info_.buffer_bytes.at(arg) != source.info_.buffer_bytes.at(source_arg))
    throw std::runtime_error(info_.name + ": incompatible cross-context encoder buffer");
  impl_->bos.at(arg) = source.impl_->bos.at(source_arg);
}

void *Design::slot_ptr(size_t arg_index, size_t slot) {
  return (slot == 0 ? impl_->bos.at(arg_index)
                    : impl_->alt.at(arg_index).at(slot - 1))
      .map<void *>();
}

void Design::bind(size_t arg_index, size_t slot) {
  if (slot > impl_->alt.at(arg_index).size())
    throw std::runtime_error(info_.name + ": no staged slot " +
                             std::to_string(slot));
  impl_->active.at(arg_index) = slot;
}

void *Design::host_ptr(size_t index) {
  return impl_->live(index).map<void *>();
}

uint64_t Design::buffer_address(size_t index) {
  return impl_->live(index).address();
}

void Design::sync_to_device(size_t index, size_t bytes, size_t offset) {
  xrt::bo &b = impl_->live(index);
  if (offset > b.size() || bytes > b.size() - offset)
    throw std::out_of_range(info_.name + ": device upload outside buffer");
  if (bytes == 0) bytes = b.size() - offset;
  b.sync(XCL_BO_SYNC_BO_TO_DEVICE, bytes, offset);
}

void Design::sync_from_device(size_t index, size_t bytes, size_t offset) {
  xrt::bo &b = impl_->live(index);
  if (offset > b.size() || bytes > b.size() - offset)
    throw std::out_of_range(info_.name + ": device read outside buffer");
  if (bytes == 0) bytes = b.size() - offset;
  b.sync(XCL_BO_SYNC_BO_FROM_DEVICE, bytes, offset);
}

// The slot-addressed pair. Deliberately NOT routed through live(): the whole
// point is that they do not read `active`, so two lanes may call them at the
// same time and while a third lane's dispatch is in flight. Same addressing as
// slot_ptr() -- slot 0 is the design's own buffer, 1.. are staged.
void Design::sync_slot_to_device(size_t arg_index, size_t slot, size_t bytes) {
  xrt::bo &b = slot == 0 ? impl_->bos.at(arg_index)
                         : impl_->alt.at(arg_index).at(slot - 1);
  if (bytes == 0) bytes = b.size();
  b.sync(XCL_BO_SYNC_BO_TO_DEVICE, bytes, 0);
}

void Design::sync_slot_from_device(size_t arg_index, size_t slot,
                                   size_t bytes) {
  xrt::bo &b = slot == 0 ? impl_->bos.at(arg_index)
                         : impl_->alt.at(arg_index).at(slot - 1);
  if (bytes == 0) bytes = b.size();
  b.sync(XCL_BO_SYNC_BO_FROM_DEVICE, bytes, 0);
}

struct Dispatch::Impl {
  xrt::run run;
};

Dispatch::Dispatch() = default;
Dispatch::~Dispatch() = default;
Dispatch::Dispatch(Dispatch &&) noexcept = default;
Dispatch &Dispatch::operator=(Dispatch &&) noexcept = default;

Dispatch Design::submit() {
  const double t_enter = now_s();
  const size_t ai = impl_->active_instr;
  xrt::run r;
  if (impl_->encoder) {
    const auto &stream = impl_->elf_streams[ai];
    impl_->encoder->configure(stream.family);
    r = xrt::run(stream.kernel);
    for (size_t i = 0; i < impl_->bos.size(); ++i)
      r.set_arg(static_cast<int>(i), impl_->live(i));
    r.start();
  } else {
    xrt::bo &instr = ai == 0 ? impl_->bo_instr : impl_->alt_instr[ai - 1];
    const uint32_t n_words = static_cast<uint32_t>(
        ai == 0 ? impl_->n_instr_words : impl_->alt_instr_words[ai - 1]);
    // Opcode 3 runs a DPU instruction sequence in the mlir-aie host contract.
    switch (impl_->bos.size()) {
      case 2:
        r = impl_->kernel(3, instr, n_words, impl_->live(0), impl_->live(1));
        break;
      case 3:
        r = impl_->kernel(3, instr, n_words, impl_->live(0), impl_->live(1),
                          impl_->live(2));
        break;
      case 4:
        r = impl_->kernel(3, instr, n_words, impl_->live(0), impl_->live(1),
                          impl_->live(2), impl_->live(3));
        break;
      case 8:
        r = impl_->kernel(3, instr, n_words, impl_->live(0), impl_->live(1),
                          impl_->live(2), impl_->live(3), impl_->live(4),
                          impl_->live(5), impl_->live(6), impl_->live(7));
        break;
      case 9:
        r = impl_->kernel(3, instr, n_words, impl_->live(0), impl_->live(1),
                          impl_->live(2), impl_->live(3), impl_->live(4),
                          impl_->live(5), impl_->live(6), impl_->live(7), impl_->live(8));
        break;
      default:
        throw std::runtime_error(info_.name + ": unsupported buffer count");
    }
  }
  Dispatch h;
  h.impl_ = std::make_unique<Dispatch::Impl>();
  h.impl_->run = std::move(r);
  // Submit and wait are charged separately: 0010 measured ~150 us of hardware
  // per dispatch and this path costs 1313 us, so the question "is the command
  // expensive to build, or is the kernel actually slow?" decides what to fix.
  const double t_done = now_s();
  {
    std::lock_guard<std::mutex> g(impl_->stat_mu);
    t_submit += t_done - t_enter;
    // Occupancy is a UNION, so the clock starts only when the queue goes from
    // empty to non-empty and stops when it empties again.
    if (impl_->inflight++ == 0) impl_->occupied_since = t_done;
  }
  return h;
}

void Design::wait(Dispatch &h) {
  if (!h.valid())
    throw std::runtime_error(info_.name + ": wait on an empty dispatch");
  const double t_wait0 = now_s();
  auto state = h.impl_->run.wait();
  const double t_end = now_s();
  {
    std::lock_guard<std::mutex> g(impl_->stat_mu);
    t_wait += t_end - t_wait0;
    ++n_dispatch;
    if (--impl_->inflight == 0) t_occupied += t_end - impl_->occupied_since;
  }
  h.impl_.reset();
  if (state != ERT_CMD_STATE_COMPLETED)
    throw std::runtime_error(info_.name + ": kernel state " +
                             std::to_string(static_cast<int>(state)));
}

void Design::dispatch_only() {
  if (impl_->encoder && impl_->encoder->recording()) {
    auto &stream = impl_->elf_streams[impl_->active_instr];
    impl_->encoder->configure(stream.family);
    auto &run = stream.layer_runs.next(stream.kernel, impl_->encoder->layer_recording_id());
    for (size_t i = 0; i < impl_->bos.size(); ++i)
      run.set_arg(static_cast<int>(i), impl_->live(i));
    impl_->encoder->add_to_encoder_layer(run);
    return;
  }
  Dispatch h = submit();
  wait(h);
}

void Design::run(const std::vector<const void *> &inputs, void *output) {
  if (inputs.size() != output_index_)
    throw std::runtime_error(info_.name + ": expected " +
                             std::to_string(output_index_) + " inputs");
  for (size_t i = 0; i < inputs.size(); ++i) {
    std::memcpy(host_ptr(i), inputs[i], info_.buffer_bytes[i]);
    sync_to_device(i);
  }
  dispatch_only();
  sync_from_device(output_index_);
  std::memcpy(output, host_ptr(output_index_),
              info_.buffer_bytes[output_index_]);
}

}  // namespace npu
}  // namespace npue
