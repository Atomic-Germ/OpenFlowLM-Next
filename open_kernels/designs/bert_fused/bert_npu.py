"""Run the fused BERT encoder on the NPU through pyxrt: the development host (2026-11-29)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent.parent / 'harness'))
from bert_ref import (ELEMENT, Model, key_segments, layout, pack_slot_states, pack_states, pool, rope_table,  # noqa: E402
                      slot_control, unpack_out, unpack_slot_states, unpack_wide_out, wide_slot_control)


class BertNpu:
    def __init__(self, build, packed, model=None):
        from npu_host import COMPLETED, Npu, Stream
        self.completed = COMPLETED
        build, packed = Path(build), Path(packed)
        self.meta = json.loads((build / 'build.json').read_text())
        self.model = model or Model.load(packed)
        self.npu = Npu()
        kernels = self.npu.kernel_set('bert_fused', build)
        self.stream = Stream(kernels, 'encoder', build / 'insts.bin')
        m = self.meta
        self.slots = m.get('slots', 1)
        self.tokens = m['tokens']
        self.weights = self.npu.buf('weights', m['weight_bytes'])
        rope = 16 * ELEMENT // 2 if m.get('rope') else 0      # a rotary table of 4096 bytes a core after the mask
        self.control = 2 * self.slots * ELEMENT // 2          # the slot graphs' control elements; tables follow
        self.mask = self.npu.buf('mask', ELEMENT + rope if self.slots == 1 else self.control + self.slots * rope)
        self.x = self.npu.buf('x', m['x_bytes'])
        self.kv = self.npu.buf('kv', m['kv_bytes'])
        self.out = self.npu.buf('out', m['out_bytes']) if self.slots == 1 else None
        stream = np.fromfile(packed / 'weights.bin', np.uint8, m['weight_bytes'])
        if stream.size != m['weight_bytes']:
            raise ValueError('weights.bin is shorter than the build needs')
        self.weights.write(stream)
        self.mask.zero()
        self.kv.zero()

    def dispatch(self, x, seg):
        """Input states [tokens, 384] and segment IDs -> final states, and the run's milliseconds in self.ms."""
        import time
        x = np.asarray(x, np.float32)
        if self.slots == 1:
            self.mask.write(np.asarray(seg, np.int32))
            if self.meta.get('rope'):
                self.mask.write(rope_table(np.asarray(seg), self.model.rope), ELEMENT)
            self.x.write(pack_states(x))
            buffers = [self.weights.bo, self.mask.bo, self.x.bo, self.kv.bo, self.out.bo]
        else:
            seg = np.asarray(seg, np.int32)
            if self.model.g.wide:
                self.mask.write(wide_slot_control(seg, self.model.g))
                self.kv.write(key_segments(seg, self.model.g))
            else:
                self.mask.write(slot_control(seg, self.model.g))
            if self.meta.get('rope'):
                self.mask.write(rope_table(np.asarray(seg), self.model.rope), self.control)
            self.x.write(pack_slot_states(x, self.model.g))
            buffers = [self.weights.bo, self.mask.bo, self.x.bo, self.kv.bo]
        start = time.perf_counter()
        state = self.stream.start(*buffers).wait()
        self.ms = 1000 * (time.perf_counter() - start)
        if state != self.completed:
            raise RuntimeError(f'incomplete dispatch: {state}')
        if self.slots == 1:
            raw = self.out.read(np.uint8)
            return (unpack_wide_out(raw, self.model.g) if self.model.g.wide else unpack_out(raw)).copy()
        return unpack_slot_states(self.x.read(np.uint8), self.model.g).copy()

    def encode(self, texts, cls=False):
        x, seg, spans = layout(self.model, texts, self.tokens)
        final = self.dispatch(x, seg)
        return pool(final, spans, cls), final
