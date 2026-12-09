#pragma once
// A gated attention launch (shared_decode.py `merged`; query header word 10 set): one decode row whose head cores
// hand the output projection its input, so the same launch goes on to the projection.
//
// The host puts the row's gate factors (the sigmoid of the gate) for the core's head in the last 512 bytes of
// the query record: 16 groups of 16 BF16, a group's eight values first and zeros after them, as the row's sums
// lie in the first lanes of each 32 in the result. inkling_shared_gate then turns the start of the result, which
// the first result frame carries, into the head's four activation tiles: sums * factor as int16 codes below 2^14,
// and 2^-shift / mass as the BF16 scale of every tile (pools.cpp pack_quantized_input's layout for one row, where
// the scale is the power of two alone). The other rows' lanes of the sums are zero, so theirs of the codes are.
//
// The factors, 1 / mass and the projection's product of the scale with a weight scale are rounded to BF16, which
// the host's own packing does not do: a part in 500 at most each, on values that come from 4-bit K/V codes.
#include <stdint.h>

namespace inkling_gated {
constexpr unsigned factors_at = 128 + 4 * (128 + 16) * 16 - 16 * 16 * 2;  // QUERY_BYTES - 512
constexpr unsigned mass_at = 16 * (128 + 1);
// The query record's int16 Q, 2,048 bytes from here, is free once the launch's chunks are done.
constexpr unsigned scratch_at = 128;
static_assert(factors_at % 64 == 0);
}  // namespace inkling_gated
