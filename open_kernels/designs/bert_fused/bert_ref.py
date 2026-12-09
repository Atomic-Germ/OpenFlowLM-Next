"""CPU model of the fused BERT encoder, its weight packer and its buffer layouts; see README.md (2026-11-29)."""
from pathlib import Path

import numpy as np

F32 = np.float32
ROWS = 8                        # token rows a core
PACKET, ELEMENT = 4096, 8192


class Geometry:
    """A model width's graph: 384 on 32 cores (bert_design.py), or 768 and 1024 on 16 cores (bert_wide.py)."""

    def __init__(self, d, heads, cores):
        self.d, self.heads, self.dh, self.ffn, self.cores = d, heads, d // heads, 4 * d, cores
        self.tokens = ROWS * cores          # tokens of a dispatch (of a slot in bert_slots.py)
        self.head_bytes = 18 * self.dh      # a head's K, V and their exponents in a core's output packet
        self.out = heads * self.head_bytes  # a core's output packet
        self.wide = d > 384


NARROW, WIDE, LARGE = Geometry(384, 12, 32), Geometry(768, 12, 16), Geometry(1024, 16, 16)
D, HEADS, FFN, TOKENS, OUT = NARROW.d, NARROW.heads, NARROW.ffn, NARROW.tokens, NARROW.out
GROUPS = 4                      # FFN groups: a group's up channels equal the width
PROJECTIONS = ('q', 'k', 'v', 'o') + tuple(f'{n}{g}' for g in range(GROUPS) for n in ('up', 'down'))

GGUF_TOP = {
    'token_embd.weight': 'word', 'position_embd.weight': 'position', 'token_types.weight': 'type',
    'token_embd_norm.weight': 'norm.weight', 'token_embd_norm.bias': 'norm.bias',
}
GGUF_LAYER = {'attn_q': 'q', 'attn_k': 'k', 'attn_v': 'v', 'attn_output': 'o', 'attn_output_norm': 'norm1',
              'ffn_up': 'up', 'ffn_down': 'down', 'layer_output_norm': 'norm2'}


def bf16_bits(v):
    """bf16 bit patterns of fp32 values, rounded to nearest even."""
    u = np.asarray(v, F32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def bf16(v):
    return (bf16_bits(v).astype(np.uint32) << 16).view(F32)


def bfp(v):
    """bf16 -> bfp16ebs8 and back, as the cores convert: blocks of 8 along the last axis share an exponent."""
    v = bf16(v)
    b = v.reshape(-1, 8).astype(np.float64)
    m = np.abs(b).max(1, keepdims=True)
    q = np.exp2(np.floor(np.log2(np.where(m > 0, m, 1.0))) - 6)
    r = np.rint(b / q)
    q = np.where(((r > 127) | (r < -128)).any(1, keepdims=True), q * 2, q)
    return (np.clip(np.rint(b / q), -128, 127) * q).astype(F32).reshape(v.shape)


def quantize_rows(w):
    """[N, K] fp32 -> int8 codes and bf16-exact row scales; a row's sum of |codes| stays under 2^15."""
    w = np.asarray(w, F32)
    top = np.abs(w).max(1)
    scale = np.where(top > 0, top / 127, 1).astype(F32)
    bits = bf16_bits(scale).astype(np.uint32)
    bits += ((bits << 16).view(F32) < scale)          # round up: codes stay within 127
    while True:
        scale = (bits << 16).view(F32)
        codes = np.rint(w / scale[:, None])
        over = np.abs(codes).sum(1) >= 1 << 15
        if not over.any():
            assert np.abs(codes).max() <= 127
            return codes.astype(np.int8), scale
        bits[over] += 1


def quant16(v):
    """The kernels' quant: per token (row) hi and lo digits [T, D] and the scale exponent e [T]."""
    v = np.asarray(v, F32)
    bits = np.maximum(np.abs(v).max(1).view(np.int32), 0x3727c5ac)
    e = (bits >> 23) - 141 + ((bits & 0x7fffff) > 0x7e0000)
    magic = ((e + 150) * (1 << 23) + 0x400000).astype(np.int32)
    c = (v + magic.view(F32)[:, None]).astype(F32).view(np.int32) - magic[:, None]
    hi = np.clip(np.rint(c / 256), -128, 127).astype(np.int32)
    lo = np.clip(c - 256 * hi, -128, 127)
    return hi, lo, e


def gelu_pieces(silu=False):
    import gelu_lut
    slopes, offsets, _ = gelu_lut.pieces(gelu_lut.silu, True) if silu else gelu_lut.pieces()
    return np.asarray(slopes, F32), np.asarray(offsets, F32)


def row_positions(seg):
    """A row's position in its text: texts are runs of one odd segment ID (layout)."""
    pos = np.zeros(len(seg), np.int64)
    for i in range(1, len(seg)):
        if seg[i] % 2 and seg[i] == seg[i - 1]:
            pos[i] = pos[i - 1] + 1
    return pos


def rope_frequencies(theta, factor=1.0, dh=64):
    """A head's rotary frequencies as the publishers hold them (fp32): theta^(-2j / dh), over a linear scale factor."""
    return (float(theta) ** (-np.arange(dh // 2) * 2 / dh) / float(factor)).astype(F32)


def rope_angles(seg, frequencies):
    return row_positions(seg)[:, None] * np.asarray(frequencies, np.float64)[None, :]


def rope_table(seg, frequencies):
    """The cores' rotary tables, [core][4096] bytes, in the layout that bert_wide.h project reads (README.md)."""
    ang = rope_angles(seg, frequencies).reshape(-1, ROWS, 4, 8).transpose(0, 2, 1, 3)    # [core][chunk][token][8]
    parts = []
    for v in (np.cos(ang), np.sin(ang), -np.sin(ang)):
        hi = bf16(v.astype(F32))
        parts += [bf16_bits(hi), bf16_bits((v - hi.astype(np.float64)).astype(F32))]
    table = np.stack(parts, axis=2).reshape(len(ang), 4 * 6 * 64)                    # [core][chunk][part][64]
    out = np.zeros((len(ang), PACKET // 2), np.uint16)
    out[:, :table.shape[1]] = table
    return out.view(np.uint8)


class Linear:
    """A square projection: int8 codes, a bf16 scale per output row, an fp32 bias."""

    def __init__(self, codes, scale, bias):
        self.codes, self.scale, self.bias = codes, scale, np.asarray(bias, F32)

    @classmethod
    def quantize(cls, weight, bias):
        return cls(*quantize_rows(weight), bias)

    def __call__(self, hi, lo, e):
        """The projection of quant16's codes, [T, N] fp32 (the kernels' project)."""
        w = self.codes.astype(np.float64).T        # float64 holds these integer sums exactly
        ah, al = hi.astype(np.float64) @ w, lo.astype(np.float64) @ w
        assert max(np.abs(ah).max(), np.abs(al).max()) < 1 << 22
        s = np.ldexp(F32(1), e)[:, None].astype(F32)
        u = ((ah * (s * F32(256))).astype(F32) + (al * s).astype(F32)).astype(F32)
        uh = bf16(u)
        ul = bf16((u - uh).astype(F32))
        return (((self.bias + uh * self.scale).astype(F32)) + ul * self.scale).astype(F32)


class Model:
    def __init__(self, tensors):
        """tensors: fp32 arrays by name ('word', 'norm.weight', '0.q.weight', ...) or load()'s quantized ones."""
        self.t = t = dict(tensors)
        self.layers = 1 + max(int(k.split('.')[0]) for k in t if k[0].isdigit())
        self.g = g = {384: NARROW, 768: WIDE, 1024: LARGE}[t['word'].shape[1]]
        self.rope = t.get('rope_frequencies')                                # rotary positions on Q and K
        self.gate = str(t['gate']) if 'gate' in t else None                  # gated FFN: 'silu' or 'gelu'
        self.projections = PROJECTIONS + (tuple(f'gate{n}' for n in range(GROUPS)) if self.gate else ())
        self.lin = []
        for i in range(self.layers):
            if f'{i}.q.codes' in t:
                row = {n: Linear(*(t.pop(f'{i}.{n}.{part}') for part in ('codes', 'scale', 'bias'))) for n in self.projections}
            else:
                row = {n: Linear.quantize(t.pop(f'{i}.{n}.weight'), t.pop(f'{i}.{n}.bias')) for n in ('q', 'k', 'v', 'o')}
                up, down = t.pop(f'{i}.up.weight'), t.pop(f'{i}.down.weight')
                up_bias, down_bias = t.pop(f'{i}.up.bias'), t.pop(f'{i}.down.bias')
                assert up.shape == (g.ffn, g.d) and down.shape == (g.d, g.ffn)
                for n in range(GROUPS):
                    # An FFN group: as many up channels as the width, and their down columns with row scales of their own.
                    part = slice(n * g.d, (n + 1) * g.d)
                    row[f'up{n}'] = Linear.quantize(up[part], up_bias[part])
                    row[f'down{n}'] = Linear.quantize(down[:, part], down_bias if n == 0 else np.zeros(g.d, F32))
                if self.gate:
                    gate, gate_bias = t.pop(f'{i}.gate.weight'), t.pop(f'{i}.gate.bias')
                    for n in range(GROUPS):
                        row[f'gate{n}'] = Linear.quantize(gate[n * g.d:(n + 1) * g.d], gate_bias[n * g.d:(n + 1) * g.d])
            self.lin.append(row)
        self.gelu = gelu_pieces(self.gate == 'silu')

    @classmethod
    def from_gguf(cls, path):
        import gguf
        reader = gguf.GGUFReader(str(path))
        src = {t.name: t for t in reader.tensors}

        def tensor(name):
            t = src[name]
            if t.tensor_type.name not in ('Q8_0', 'F16', 'F32'):
                raise ValueError(f'unsupported tensor type for {name}')
            return gguf.dequantize(t.data, t.tensor_type).reshape(tuple(reversed(t.shape))).astype(F32)

        layers = 1 + max(int(n.split('.')[1]) for n in src if n.startswith('blk.'))
        arch = reader.fields['general.architecture'].contents()
        if arch == 'nomic-bert':
            return cls(cls.nomic_tensors(tensor, layers))
        if arch == 'new':
            rope = [reader.fields[f'new.rope.{key}'].contents() for key in ('scaling.type', 'freq_base', 'scaling.factor')]
            if rope[0] != 'linear':
                raise ValueError('GTE rotary positions must use linear scaling')
            return cls(cls.gte_tensors(tensor, layers, *rope[1:]))
        names = dict(GGUF_TOP)
        for i in range(layers):
            names.update((f'blk.{i}.{a}.{p}', f'{i}.{b}.{p}') for a, b in GGUF_LAYER.items() for p in ('weight', 'bias'))
        return cls({key: tensor(name) for name, key in names.items()})

    @staticmethod
    def nomic_tensors(tensor, layers):
        """Nomic v1.5: one fused QKV tensor, no biases and no position table, a SiLU-gated FFN, rotary base 1000."""
        out = {'word': tensor('token_embd.weight'), 'type': tensor('token_types.weight'),
               'norm.weight': tensor('token_embd_norm.weight'), 'norm.bias': tensor('token_embd_norm.bias'),
               'rope_frequencies': rope_frequencies(1000.0), 'gate': np.str_('silu')}
        d = out['word'].shape[1]
        for i in range(layers):
            p = f'blk.{i}.'
            qkv = tensor(p + 'attn_qkv.weight')
            weights = {'q': qkv[:d], 'k': qkv[d:2 * d], 'v': qkv[2 * d:], 'o': tensor(p + 'attn_output.weight'),
                       'up': tensor(p + 'ffn_up.weight'), 'gate': tensor(p + 'ffn_gate.weight'), 'down': tensor(p + 'ffn_down.weight')}
            for n, w in weights.items():
                out[f'{i}.{n}.weight'], out[f'{i}.{n}.bias'] = w, np.zeros(len(w), F32)
            for a, b in (('attn_output_norm', 'norm1'), ('layer_output_norm', 'norm2')):
                out[f'{i}.{b}.weight'], out[f'{i}.{b}.bias'] = tensor(p + a + '.weight'), tensor(p + a + '.bias')
        return out

    @staticmethod
    def gte_tensors(tensor, layers, theta, factor):
        """GTE multilingual base: fused QKV and up-then-gate tensors, a GELU gate, scaled rotary positions, a sparse head."""
        out = {'word': tensor('token_embd.weight'), 'type': tensor('token_types.weight'),
               'norm.weight': tensor('token_embd_norm.weight'), 'norm.bias': tensor('token_embd_norm.bias'),
               'rope_frequencies': rope_frequencies(theta, factor), 'gate': np.str_('gelu'),
               'sparse.weight': tensor('cls.output.weight'), 'sparse.bias': tensor('cls.output.bias')}
        d = out['word'].shape[1]
        for i in range(layers):
            p = f'blk.{i}.'
            qkv, bias, up = tensor(p + 'attn_qkv.weight'), tensor(p + 'attn_qkv.bias'), tensor(p + 'ffn_up.weight')
            for k, n in enumerate('qkv'):
                out[f'{i}.{n}.weight'], out[f'{i}.{n}.bias'] = qkv[k * d:(k + 1) * d], bias[k * d:(k + 1) * d]
            out[f'{i}.o.weight'], out[f'{i}.o.bias'] = tensor(p + 'attn_output.weight'), tensor(p + 'attn_output.bias')
            out[f'{i}.up.weight'], out[f'{i}.gate.weight'] = up[:len(up) // 2], up[len(up) // 2:]
            out[f'{i}.up.bias'] = out[f'{i}.gate.bias'] = np.zeros(len(up) // 2, F32)
            out[f'{i}.down.weight'], out[f'{i}.down.bias'] = tensor(p + 'ffn_down.weight'), tensor(p + 'ffn_down.bias')
            for a, b in (('attn_output_norm', 'norm1'), ('layer_output_norm', 'norm2')):
                out[f'{i}.{b}.weight'], out[f'{i}.{b}.bias'] = tensor(p + a + '.weight'), tensor(p + a + '.bias')
        return out

    @classmethod
    def load(cls, directory):
        with np.load(Path(directory) / 'model.npz') as z:
            return cls({k: z[k] for k in z.files})

    def save(self, directory):
        """weights.bin: the NPU's weight stream. model.npz: the tables, norms and quantized projections."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.weight_stream().tofile(directory / 'weights.bin')
        t = dict(self.t)
        for i, row in enumerate(self.lin):
            for n, lin in row.items():
                t[f'{i}.{n}.codes'], t[f'{i}.{n}.scale'], t[f'{i}.{n}.bias'] = lin.codes, lin.scale, lin.bias
        np.savez(directory / 'model.npz', **t)

    # The weight stream.

    @staticmethod
    def parameter_packet(weight, bias):
        """A width-384 LayerNorm packet: gamma as bf16 hi and lo halves at bytes 0 and 768, beta fp32 at 2048."""
        g = np.asarray(weight, F32)
        gh = bf16_bits(g)
        gl = bf16_bits(g - (gh.astype(np.uint32) << 16).view(F32))
        p = np.zeros(PACKET // 4, F32)
        p[512:512 + len(g)] = bias
        u = p.view(np.uint16)
        u[:len(g)], u[len(g):2 * len(g)] = gh, gl
        return p.view(np.uint8)

    @staticmethod
    def wide_parameter_pair(weight, bias):
        """A wide LayerNorm pair: gamma hi and lo (bf16, lo at word D) in one element, beta fp32 in the other."""
        g = np.asarray(weight, F32)
        gh = bf16_bits(g)
        gl = bf16_bits(g - (gh.astype(np.uint32) << 16).view(F32))
        pair = np.zeros((2, PACKET), np.uint8)
        pair[0].view(np.uint16)[:2 * len(g)] = np.concatenate([gh, gl])
        pair[1].view(F32)[:len(g)] = bias
        return pair

    @staticmethod
    def weight_packets(codes, scale, bias):
        """A projection's packets of 8 output channels (README.md, Weight packet): one element each at width 384,
        an element pair at width 768 (K blocks 0 to 63, then the rest with the bias and scale). At width 1024
        the weights fill the pairs, and a pair of all biases (fp32) and all scales (bf16) comes first."""
        d = codes.shape[1]
        assert codes.shape == (d, d)
        blocks = codes.reshape(d // 8, 8, d // 8, 8).transpose(0, 2, 3, 1).reshape(d // 8, d * 8).view(np.uint8)
        if d == 1024:
            first = np.zeros((2, PACKET), np.uint8)
            first[0] = np.asarray(bias, F32).view(np.uint8)
            first[1, :2 * d] = bf16_bits(scale).view(np.uint8)
            return np.concatenate([first.reshape(-1), blocks.reshape(-1)])
        wide = d > 384
        out = np.zeros((d // 8, 2 if wide else 1, PACKET), np.uint8)
        out[:, 0, :min(d * 8, PACKET)] = blocks[:, :PACKET]
        out[:, -1, :d * 8 - PACKET if wide else 0] = blocks[:, PACKET:] if wide else 0
        out[:, -1, 3072:3328] = np.tile(np.asarray(bias, F32).reshape(d // 8, 1, 8), (1, 8, 1)).reshape(d // 8, 64).view(np.uint8)
        out[:, -1, 3328:3456] = np.tile(bf16_bits(scale).reshape(d // 8, 1, 8), (1, 8, 1)).reshape(d // 8, 64).view(np.uint8)
        return out

    def weight_stream(self):
        """The input LayerNorm's element pair, then a layer's pairs in the order the step kernel consumes them."""
        if self.g.wide:
            norm = lambda name: [self.wide_parameter_pair(self.t[name + '.weight'], self.t[name + '.bias'])]
        else:
            pad = np.zeros(PACKET, np.uint8)
            norm = lambda name: [self.parameter_packet(self.t[name + '.weight'], self.t[name + '.bias']), pad]
        parts = norm('norm')
        for i, lin in enumerate(self.lin):
            ffn = [f'{n}{g}' for g in range(GROUPS) for n in (('gate', 'up', 'down') if self.gate else ('up', 'down'))]
            for n in ['k', 'v', 'q', 'o', None] + ffn:
                parts += norm(f'{i}.norm1') if n is None else [self.weight_packets(lin[n].codes, lin[n].scale, lin[n].bias)]
            parts += norm(f'{i}.norm2')
        return np.concatenate([p.reshape(-1) for p in parts])

    # The arithmetic.

    def embed(self, ids, positions):
        if 'position' not in self.t:
            return (self.t['word'][ids] + self.t['type'][0]).astype(F32)
        return (self.t['word'][ids] + self.t['position'][positions] + self.t['type'][0]).astype(F32)

    def rotate(self, x, seg):
        """Rotary positions on a projection's output: each head's dims in pairs (i, i + dh / 2)."""
        g = self.g
        ang = rope_angles(seg, self.rope)[:, None, :]
        c, s = np.cos(ang).astype(F32), np.sin(ang).astype(F32)
        h = x.reshape(len(x), g.heads, g.dh)
        a, b = h[..., :g.dh // 2], h[..., g.dh // 2:]
        return np.concatenate([a * c - b * s, b * c + a * s], axis=2).reshape(x.shape).astype(F32)

    @staticmethod
    def norm(x, weight, bias):
        x = x.astype(np.float64)
        m = x.mean(1, keepdims=True)
        v = ((x - m) ** 2).mean(1, keepdims=True)
        return ((x - m) / np.sqrt(v + 1e-12) * weight + bias).astype(F32)

    def gelu_table(self, y):
        slopes, offsets = self.gelu
        x = bf16(y)
        i = np.clip(np.floor(x.astype(np.float64) * 8).astype(np.int64) + 64, 0, 127)
        return bf16((offsets[i] + slopes[i] * x).astype(F32))

    @staticmethod
    def exp2(x):
        """The kernels' exp2_64 without its saturation: 2^round(x) times a cubic in the bf16 fraction."""
        r = np.rint(x)
        f = bf16((x - r).astype(F32)).astype(np.float64)
        return np.exp2(r) * (1 + 0.69328289 * f + f * f * (0.24221029 + 0.05500855 * f))

    def attention(self, q, k, v, seg):
        """q bf16, k and v fp32, [T, D]; seg [T]. Returns the heads' outputs, bf16 [T, D]."""
        g = self.g
        allowed = (seg[:, None] == seg[None, :]) & (seg[None, :] != 0)
        bias = np.where(allowed, 0.0, -1000.0)
        tokens = len(seg)
        out = np.zeros((tokens, g.d), F32)
        for h in range(g.heads):
            sl = slice(h * g.dh, (h + 1) * g.dh)
            scale = F32(1.4426950408889634 / np.sqrt(g.dh))   # the score scale and log2(e), as kScoreLog2
            kh = bf16(scale)
            qs = bfp((q[:, sl] * kh).astype(F32) + q[:, sl] * bf16(scale - kh))
            kb = bfp(k[:, sl])                                              # blocks: a token's 8 dims
            vb = bfp(v[:, sl].reshape(-1, ROWS, g.dh).transpose(0, 2, 1))   # blocks: a core's 8 tokens of a dim
            vb = vb.transpose(0, 2, 1).reshape(tokens, g.dh)
            s = (qs.astype(np.float64) @ kb.T.astype(np.float64) + bias).astype(F32)
            p = bfp(self.exp2(s - np.rint(s.max(1, keepdims=True))).astype(F32)).astype(np.float64)   # blocks: a core's 8 keys
            out[:, sl] = (p @ vb.astype(np.float64)) / np.maximum(p.sum(1, keepdims=True), 1e-20)
        return bf16(out)

    def layer(self, i, x, seg):
        t, lin = self.t, self.lin[i]
        code = quant16(x)
        q, k, v = lin['q'](*code), lin['k'](*code), lin['v'](*code)
        if self.rope is not None:
            q, k = self.rotate(q, seg), self.rotate(k, seg)
        a = self.attention(bf16(q), k, v, seg)
        x = self.norm(x + lin['o'](*quant16(a)), t[f'{i}.norm1.weight'], t[f'{i}.norm1.bias'])
        code = quant16(x)
        y = x
        for n in range(GROUPS):
            if self.gate:
                hidden = bf16(lin[f'up{n}'](*code) * self.gelu_table(lin[f'gate{n}'](*code)))
            else:
                hidden = self.gelu_table(lin[f'up{n}'](*code))
            y = (y + lin[f'down{n}'](*quant16(hidden))).astype(F32)
        return self.norm(y, t[f'{i}.norm2.weight'], t[f'{i}.norm2.bias'])

    def states(self, x, seg, layers=None):
        """A dispatch: input states [T, D] (the embedding sums) and segment IDs -> final states."""
        x = self.norm(x, self.t['norm.weight'], self.t['norm.bias'])
        for i in range(self.layers if layers is None else layers):
            x = self.layer(i, x, seg)
        return x

    def encode(self, texts, layers=None, cls=False, tokens=None):
        """Token-id lists (one dispatch) -> unit vectors [n, D] and the final states [tokens, D]."""
        x, seg, spans = layout(self, texts, tokens)
        final = self.states(x, seg, layers)
        return pool(final, spans, cls), final


def layout(model, texts, tokens=None):
    """Input states [tokens, D], segment IDs and (start, end) spans, laid out as the worker does (README.md)."""
    g = getattr(model, 'g', NARROW)
    tokens = tokens or g.tokens
    x, seg, spans, at = np.zeros((tokens, g.d), F32), np.zeros(tokens, np.int32), [], 0
    for n, ids in enumerate(texts):
        end = at + len(ids)
        if end > tokens:
            raise ValueError(f'the texts exceed one {tokens}-token dispatch')
        x[at:end] = model.embed(np.asarray(ids), np.arange(len(ids)))
        seg[at:end] = 2 * n + 1
        spans.append((at, end))
        at = -(-end // ROWS) * ROWS
        seg[end:at] = 2 * n + 2
    return x, seg, spans


def pool(states, spans, cls=False):
    """Unit vectors: each span's mean state, or its first (CLS) state; cls='nomic' normalizes the mean first."""
    v = np.stack([states[a:a + 1 if cls is True else b].astype(np.float64).mean(0) for a, b in spans])
    if cls == 'nomic':
        v = (v - v.mean(1, keepdims=True)) / np.sqrt(v.var(1, keepdims=True) + 1e-5)
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(F32)


def pack_states(x):
    """[T, D] fp32 -> the cores' layout, [core][k/8][token][8]."""
    return np.ascontiguousarray(x.reshape(-1, ROWS, x.shape[1] // 8, 8).transpose(0, 2, 1, 3))


def unpack_out(raw):
    """bert_design's output buffer ([half][core][OUT] bytes, tokens in natural order) -> final states [256, 384]."""
    t = np.frombuffer(raw, F32).reshape(2, NARROW.cores, OUT // 4)[:, :, :4 * D].reshape(2, NARROW.cores, 4, D)
    return t.transpose(1, 0, 2, 3).reshape(TOKENS, D)


def unpack_wide_out(raw, g=WIDE):
    """bert_wide's output buffer ([half][core][OUT] bytes: a core's states in its own layout, split) -> [128, D]."""
    halves = np.frombuffer(raw, np.uint8).reshape(2, g.cores, g.out)
    cores = np.concatenate([halves[0], halves[1, :, :ROWS * g.d * 4 - g.out]], axis=1)
    return np.ascontiguousarray(cores).view(F32).reshape(g.cores, g.d // 8, ROWS, 8).transpose(0, 2, 1, 3).reshape(g.tokens, g.d)


def pack_slot_states(x, g=NARROW):
    """[T, D] fp32 -> a slots design's states buffer, [slot][core][2 * g.out] bytes: the states, then padding."""
    cores = pack_states(x).reshape(-1, ROWS * g.d).view(np.uint8)
    out = np.zeros((len(cores), 2 * g.out), np.uint8)
    out[:, :ROWS * g.d * 4] = cores
    return out


def unpack_slot_states(raw, g=NARROW):
    cores = np.frombuffer(raw, np.uint8).reshape(-1, 2 * g.out)[:, :ROWS * g.d * 4]
    return np.ascontiguousarray(cores).view(F32).reshape(-1, g.d // 8, ROWS, 8).transpose(0, 2, 1, 3).reshape(-1, g.d)


def wide_slot_control(seg, g=WIDE):
    """bert_wide_slots.py control elements [first layer or not][slot]: slot, flag, the slot's segment IDs at byte 64."""
    slots = len(seg) // g.tokens
    out = np.zeros((2, slots, PACKET // 4), np.int32)
    for first in range(2):
        for slot in range(slots):
            out[first, slot, :2] = slot, first
            out[first, slot, 16:16 + g.tokens] = seg[slot * g.tokens:(slot + 1) * g.tokens]
    return out


def key_segments(seg, g=WIDE):
    """bert_wide_slots.py K/V buffer [head][slot][core][2048] with each place's 8 segment IDs after its head."""
    slots = len(seg) // g.tokens
    out = np.zeros((g.heads, slots, g.cores, 512), np.int32)
    out[:, :, :, g.head_bytes // 4:g.head_bytes // 4 + ROWS] = np.asarray(seg, np.int32).reshape(1, slots, g.cores, ROWS)
    return out


def slot_control(seg, g=NARROW):
    """The control elements [first layer or not][slot]: slot, flag, then the segment IDs at byte 64."""
    slots = len(seg) // g.tokens
    out = np.zeros((2, slots, PACKET // 4), np.int32)
    for first in range(2):
        for slot in range(slots):
            out[first, slot, :2] = slot, first
            out[first, slot, 16:16 + len(seg)] = seg
    return out
