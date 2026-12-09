// SPDX-License-Identifier: MIT
// Count the bytes produced by miniz_oxide's default, single-block zlib
// compression. The matching and Huffman rules follow miniz_oxide 0.9.1.
// See LICENSE-miniz_oxide.md for its copyright and license.
#include <stdint.h>

namespace {
constexpr unsigned max_input = 15360;
constexpr unsigned max_tokens = 448;
constexpr unsigned max_match = 258;
constexpr unsigned number_of_buckets = 256;
constexpr unsigned lit_codes = 286;
constexpr unsigned dist_codes = 30;
constexpr unsigned order[] = {16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15};

unsigned min(unsigned a, unsigned b) { return a < b ? a : b; }

unsigned hash3(const uint8_t* text) {
  return ((unsigned(text[0]) << 10) ^ (unsigned(text[1]) << 5) ^ text[2]) & 0x7fff;
}

void hash_predecessors(const uint8_t* text, unsigned size, uint16_t* previous, uint16_t* position_order) {
  uint16_t offsets[number_of_buckets + 1]{};
  for (unsigned i = 0; i + 2 < size; ++i)
    ++offsets[(hash3(text + i) >> 7) + 1];
  for (unsigned i = 1; i <= number_of_buckets; ++i)
    offsets[i] += offsets[i - 1];
  for (unsigned i = 0; i + 2 < size; ++i)
    position_order[offsets[hash3(text + i) >> 7]++] = i;
  unsigned first = 0;
  for (unsigned bucket = 0; bucket < number_of_buckets; ++bucket) {
    const unsigned past = offsets[bucket];
    if (first == past) continue;
    uint16_t heads[128]{};
    for (; first < past; ++first) {
      const unsigned i = position_order[first];
      const unsigned key = hash3(text + i) & 127;
      previous[i] = heads[key];
      heads[key] = i;
    }
  }
}

struct Match { unsigned length, distance; };

Match find_match(const uint8_t* text, unsigned size, const uint16_t* previous, unsigned at, unsigned length) {
  const unsigned limit = min(max_match, size - at);
  Match best{length, 0};
  if (limit <= length) return best;
  const unsigned groups = length < 32 ? 43 : 11;
  unsigned candidate = at;
  for (unsigned group = 0; group < groups; ++group) {
    for (unsigned slot = 0; slot < 3; ++slot) {
      candidate = previous[candidate];
      if (candidate == 0) return best;
      const unsigned last = best.length - 1;
      if (text[candidate + last] != text[at + last] || text[candidate + last + 1] != text[at + last + 1])
        continue;
      if (text[candidate] == text[at] && text[candidate + 1] == text[at + 1]) {
        unsigned matched = 2;
        while (matched < limit && text[candidate + matched] == text[at + matched])
          ++matched;
        if (matched > best.length) {
          best = {matched, at - candidate};
          if (matched == limit) return best;
        }
      }
      break;
    }
  }
  return best;
}

struct Frequencies {
  uint16_t literal[lit_codes]{};
  uint16_t distance[dist_codes]{};
  unsigned extra_bits = 0;

  void add(Match match) {
    constexpr unsigned length_base[] = {3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258};
    unsigned length_code = 0;
    while (length_code < 28 && match.length >= length_base[length_code + 1])
      ++length_code;
    const unsigned d = match.distance - 1;
    const unsigned top = d ? 31 - __builtin_clz(d) : 0;
    const unsigned distance_code = d < 4 ? d : 2 * top + ((d >> (top - 1)) & 1);
    ++literal[257 + length_code];
    ++distance[distance_code];
    if (length_code >= 8 && length_code < 28) extra_bits += (length_code >> 2) - 1;
    if (distance_code >= 4) extra_bits += (distance_code >> 1) - 1;
  }
};

void count_lz(const uint8_t* text, unsigned size, uint16_t* previous, uint16_t* order, Frequencies& counts) {
  hash_predecessors(text, size, previous, order);
  Match saved{0, 0};
  for (unsigned at = 0; at < size;) {
    Match current = find_match(text, size, previous, at, saved.length ? saved.length : 2);
    if (current.length == 3 && current.distance >= 8192) current = {};
    if (saved.length != 0) {
      if (current.length <= saved.length) {
        counts.add(saved);
        at += saved.length - 1;
        saved = {};
        continue;
      }
      ++counts.literal[text[at - 1]];
    }
    if (current.distance == 0) {
      ++counts.literal[text[at++]];
    } else if (current.length >= 128) {
      counts.add(current);
      at += current.length;
      saved = {};
    } else {
      saved = current;
      ++at;
    }
  }
  counts.literal[256] = 1;
}

struct Symbol { uint16_t weight, index; };

void sort_symbols(Symbol* symbols, unsigned size) {
  Symbol swap[lit_codes];
  for (unsigned shift = 0; shift <= 8; shift += 8) {
    uint16_t offset[256]{};
    for (unsigned i = 0; i < size; ++i)
      ++offset[(symbols[i].weight >> shift) & 255];
    unsigned start = 0;
    for (unsigned i = 0; i < 256; ++i) {
      const unsigned count = offset[i];
      offset[i] = start;
      start += count;
    }
    for (unsigned i = 0; i < size; ++i) {
      const unsigned key = (symbols[i].weight >> shift) & 255;
      swap[offset[key]++] = symbols[i];
    }
    for (unsigned i = 0; i < size; ++i)
      symbols[i] = swap[i];
  }
}

// Compute leaf depths in the sorted in-place Huffman tree. Like miniz,
// take a leaf first on a tie with an internal node.
void code_depths(Symbol* symbols, unsigned size) {
  symbols[0].weight += symbols[1].weight;
  unsigned root = 0, leaf = 2;
  for (unsigned next = 1; next + 1 < size; ++next) {
    unsigned sum = 0;
    for (unsigned branch = 0; branch < 2; ++branch) {
      if (leaf >= size || (root < next && symbols[root].weight < symbols[leaf].weight)) {
        sum += symbols[root].weight;
        symbols[root++].weight = next;
      } else {
        sum += symbols[leaf++].weight;
      }
    }
    symbols[next].weight = sum;
  }
  symbols[size - 2].weight = 0;
  for (int i = static_cast<int>(size) - 3; i >= 0; --i)
    symbols[i].weight = symbols[symbols[i].weight].weight + 1;
  unsigned remaining = 1, depth = 0;
  int next = static_cast<int>(size) - 1, root_index = next - 1;
  while (remaining) {
    unsigned internal = 0;
    while (root_index >= 0 && symbols[root_index].weight == depth) {
      ++internal;
      --root_index;
    }
    for (unsigned leaves = internal; leaves < remaining; ++leaves)
      symbols[next--].weight = depth;
    remaining = 2 * internal;
    ++depth;
  }
}

void huffman(const uint16_t* counts, unsigned size, unsigned max_depth, uint8_t* depths) {
  Symbol symbols[lit_codes];
  unsigned used = 0;
  for (unsigned i = 0; i < size; ++i) {
    depths[i] = 0;
    if (counts[i]) symbols[used++] = {counts[i], static_cast<uint16_t>(i)};
  }
  if (used < 2) {
    if (used == 1) depths[symbols[0].index] = 1;
    return;
  }
  sort_symbols(symbols, used);
  code_depths(symbols, used);
  unsigned num_at_depth[16]{};
  for (unsigned i = 0; i < used; ++i)
    ++num_at_depth[min(max_depth, symbols[i].weight)];
  unsigned remaining = 0;
  for (unsigned i = 1; i <= max_depth; ++i)
    remaining += num_at_depth[i] << (max_depth - i);
  for (; remaining > (1u << max_depth); --remaining) {
    --num_at_depth[max_depth];
    unsigned shallow = max_depth - 1;
    while (!num_at_depth[shallow]) --shallow;
    --num_at_depth[shallow];
    num_at_depth[shallow + 1] += 2;
  }
  for (unsigned i = 1; i <= max_depth; ++i)
    for (unsigned j = 0; j < num_at_depth[i]; ++j)
      depths[symbols[--used].index] = i;
}

unsigned fixed_size(const Frequencies& counts) {
  unsigned bits = 3 + counts.extra_bits;
  for (unsigned i = 0; i < lit_codes; ++i) {
    const unsigned width = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
    bits += counts.literal[i] * width;
  }
  for (unsigned i = 0; i < dist_codes; ++i)
    bits += counts.distance[i] * 5;
  return bits;
}

unsigned dynamic_size(const Frequencies& counts) {
  uint8_t depths[lit_codes + dist_codes];
  unsigned literals = lit_codes, distances = dist_codes;
  huffman(counts.literal, literals, 15, depths);
  while (literals > 257 && depths[literals - 1] == 0) --literals;
  huffman(counts.distance, distances, 15, depths + literals);
  while (distances > 1 && depths[literals + distances - 1] == 0) --distances;
  uint16_t rle[19]{};
  unsigned bits = 3 + 5 + 5 + 4 + counts.extra_bits;
  for (unsigned i = 0; i < literals; ++i) bits += counts.literal[i] * depths[i];
  for (unsigned i = 0; i < distances; ++i) bits += counts.distance[i] * depths[literals + i];
  for (unsigned i = 0; i < literals + distances;) {
    const uint8_t value = depths[i++];
    unsigned run = 1;
    while (i < literals + distances && depths[i] == value) {
      ++run;
      ++i;
    }
    if (value == 0) {
      while (run >= 138) { ++rle[18]; run -= 138; }
      if (run >= 11) ++rle[18];
      else if (run >= 3) ++rle[17];
      else rle[0] += run;
    } else {
      ++rle[value];
      --run;
      while (run >= 6) { ++rle[16]; run -= 6; }
      if (run >= 3) ++rle[16];
      else rle[value] += run;
    }
  }
  uint8_t code_depth[19];
  huffman(rle, 19, 7, code_depth);
  unsigned used = 19;
  while (used > 4 && code_depth[order[used - 1]] == 0) --used;
  bits += 3 * used;
  for (unsigned i = 0; i < 19; ++i)
    bits += rle[i] * (code_depth[i] + (i == 16 ? 2 : i == 17 ? 3 : i == 18 ? 7 : 0));
  return bits;
}
bool whitespace(unsigned point) {
  return (point >= 9 && point <= 13) || point == 0x20 || point == 0x85 || point == 0xa0 ||
         point == 0x1680 || (point >= 0x2000 && point <= 0x200a) || point == 0x2028 ||
         point == 0x2029 || point == 0x202f || point == 0x205f || point == 0x3000;
}

struct Utf8 {
  unsigned point, consumed;
  bool valid;
};

Utf8 decode_utf8(const uint8_t* text, unsigned remaining) {
  const unsigned first = text[0];
  if (first < 0x80) return {first, 1, true};
  if (first < 0xc2 || first > 0xf4) return {0xfffd, 1, false};
  const unsigned width = first < 0xe0 ? 2 : first < 0xf0 ? 3 : 4;
  unsigned point = first & (0x7f >> width);
  for (unsigned i = 1; i < width; ++i) {
    if (i == remaining) return {0xfffd, i, false};
    const unsigned c = text[i];
    if ((c & 0xc0) != 0x80)
      return {0xfffd, i, false};
    if (i == 1 && ((first == 0xe0 && c < 0xa0) || (first == 0xed && c >= 0xa0) ||
                   (first == 0xf0 && c < 0x90) || (first == 0xf4 && c >= 0x90)))
      return {0xfffd, 1, false};
    point = (point << 6) | (c & 0x3f);
  }
  return {point, width, true};
}

// Match ByteLevel's single UTF-8 lossy decode of the concatenated token
// pieces, followed by Rust's Unicode White_Space trim.
unsigned normalize(const uint8_t* raw, unsigned size, uint8_t* text) {
  unsigned written = 0, past_text = 0;
  for (unsigned at = 0; at < size;) {
    const auto part = decode_utf8(raw + at, size - at);
    const bool space = whitespace(part.point);
    if (written || !space) {
      const unsigned append = part.valid ? part.consumed : 3;
      if (!space && written + append > max_input)
        return max_input + 1;
      if (written + append <= max_input) {
        if (part.valid) {
          for (unsigned j = 0; j < append; ++j) text[written + j] = raw[at + j];
        } else {
          text[written] = 0xef;
          text[written + 1] = 0xbf;
          text[written + 2] = 0xbd;
        }
      }
      written += append;
      if (!space) past_text = written;
    }
    at += part.consumed;
  }
  return past_text;
}

}

static unsigned zlib_size(const uint8_t* text, unsigned size, uint16_t* previous, uint16_t* order) {
  if (size > max_input) return 0;
  Frequencies counts;
  count_lz(text, size, previous, order, counts);
  const unsigned compressed_bits = size < 48 ? fixed_size(counts) : dynamic_size(counts);
  // BFINAL starts at a byte boundary. A stored block adds five bytes.
  if (size > 32 && compressed_bits / 8 + 1 >= size) return size + 11;
  return (compressed_bits + 7) / 8 + 6;
}

#if !defined(__AIE_ARCH__)
extern "C" unsigned whisper_zlib_size(const uint8_t* text, unsigned size) {
  uint16_t scratch[2 * max_input];
  return zlib_size(text, size, scratch, scratch + max_input);
}
#endif

namespace {
enum Action : unsigned { accept, retry, skip, invalid, inspect_text };

Action score_policy(const uint32_t* input, const uint32_t* score_bits) {
  const unsigned score_count = input[1];
  const unsigned length = input[2];
  if (score_count > max_tokens || length == 0 || length < score_count || length > score_count + 1)
    return invalid;
  double sum = 0.0;
#pragma clang loop unroll(disable)
  for (unsigned i = 0; i < score_count; ++i)
    sum += static_cast<double>(__builtin_bit_cast(float, score_bits[i]));
  const auto no_speech = __builtin_bit_cast(float, input[3]);
  const double threshold = -static_cast<double>(length);
  // 0.6f is the smallest FP32 probability greater than the host's FP64 0.6.
  if (no_speech >= 0.6f && sum <= threshold) return skip;
  return sum < threshold ? retry : inspect_text;
}

void compression_policy(const uint8_t* text, unsigned size, uint16_t* previous, uint16_t* order,
                        uint8_t* normalized, bool raw, uint32_t* output) {
  output[1] = invalid;
  if (size > max_input)
    return;
  if (raw) {
    size = normalize(text, size, normalized);
    if (size > max_input)
      return;
    text = normalized;
  }
  const unsigned compressed = zlib_size(text, size, previous, order);
  output[0] = compressed;
  output[2] = size;
  output[1] = 5 * size > 12 * compressed ? retry : accept;
}
}

extern "C" void whisper_adaptive_deflate(const uint32_t* input, uint16_t* previous, uint16_t* order,
                                         uint8_t* normalized, uint32_t* output) {
#if defined(WHISPER_DEFLATE_DMA_ONLY)
  output[0] = input[0];
#else
  output[0] = 0;
  const auto action = score_policy(input, input + 16 + max_input / sizeof(uint32_t));
  output[1] = action;
  if (action == inspect_text)
    compression_policy(reinterpret_cast<const uint8_t*>(input + 16), input[0], previous, order,
                       normalized, input[4] != 0, output);
#endif
}

extern "C" void whisper_adaptive_records(const uint32_t* input, const uint32_t* pieces,
                                          uint16_t* previous, uint16_t* order, uint8_t* raw,
                                          uint8_t* normalized, uint32_t* output) {
#if defined(WHISPER_DEFLATE_DMA_ONLY)
  output[0] = input[0];
#else
  output[0] = 0;
#if defined(WHISPER_RESIDENT_RETRY_SCORES)
  const auto action = static_cast<Action>(input[15]);
#else
  const auto action = score_policy(input, input + 16);
#endif
  output[1] = action;
  if (action != inspect_text) return;
  output[1] = invalid;
  const unsigned first_piece = input[0], piece_count = input[4];
  constexpr unsigned record_words = 10, max_piece = 33;
  if (first_piece > max_tokens || piece_count > max_tokens - first_piece || piece_count > input[1]) return;
  unsigned bytes = 0;
  for (unsigned i = first_piece; i < first_piece + piece_count; ++i) {
    const auto* record = pieces + i * record_words;
    const unsigned count = record[0];
    if (count > max_piece) return;
    __builtin_memcpy(raw + bytes, record + 1, count);
    bytes += count;
  }
  compression_policy(raw, bytes, previous, order, normalized, true, output);
#endif
}

extern "C" void whisper_adaptive_score_start(const uint32_t* metadata, uint32_t* state) {
  __builtin_memcpy(state, metadata, 16 * sizeof(uint32_t));
  state[14] = 0;
  state[15] = 0;
}

extern "C" void whisper_adaptive_score_batch(const uint32_t* records, uint32_t* state, int block) {
#if !defined(WHISPER_DEFLATE_DMA_ONLY)
  // Each position supplies the three result fields from each of eight columns.
  const unsigned first = state[0] - 1, count = state[1], sot = state[5];
  if (state[0] == 0 || first >= max_tokens || count > max_tokens - first || sot >= first) {
    state[14] = 1;
    return;
  }
  const unsigned begin = block * 64;
  for (unsigned i = 0; i < 64; ++i) {
    const unsigned position = begin + i;
    if (position != sot && (position < first || position >= first + count)) continue;
    const auto* row = records + i * 8 * 3;
    const uint32_t* selected = nullptr;
    for (unsigned col = 0; col < 8; ++col) {
      // The selector writes -1.0f for empty columns and nonnegative integral IDs.
      if (row[col * 3] == __builtin_bit_cast(uint32_t, -1.0f)) continue;
      if (selected) state[14] = 1;
      selected = row + col * 3;
    }
    if (!selected) {
      state[14] = 1;
      continue;
    }
    if (position == sot) state[3] = selected[2];
    else state[16 + position - first] = selected[1];
  }
#endif
}

extern "C" void whisper_adaptive_score_finish(uint32_t* state, uint32_t* metadata) {
#if !defined(WHISPER_DEFLATE_DMA_ONLY)
  state[15] = state[14] ? invalid : score_policy(state, state + 16);
#endif
  __builtin_memcpy(metadata, state, 16 * sizeof(uint32_t));
}
