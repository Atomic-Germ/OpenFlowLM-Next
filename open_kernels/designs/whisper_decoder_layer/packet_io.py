"""Explicit DMA queues for decoder phases that reuse a physical shim."""
from aie.dialects import arith
from aie.dialects.aie import DMAChannelDir
from aie.dialects.aiex import dma_await_task, dma_free_task, dma_start_task, shim_dma_single_bd_task
from aie.iron import Acquire, Bd, Buffer, DmaChannel, Lock, PacketFlow, Release, TileDma


class CoreQueue:
    def __init__(self, tile, dtype, depth, counters, index, name, *, outgoing=False):
        self.slots = [Buffer(dtype, tile=tile, name=f"{name}_{i}") for i in range(depth)]
        self.free = Lock(tile, init=depth, name=f"{name}_free")
        self.full = Lock(tile, name=f"{name}_full")
        self.outgoing = outgoing
        self.counters = counters
        self.index = index

    def acquire(self, count, *, slot=None):
        assert count == 1
        (self.free if self.outgoing else self.full).acquire()
        if slot is not None:
            return self.slots[slot]
        if len(self.slots) == 1:
            return self.slots[0]
        return arith.select(self.counters[self.index] == 0, self.slots[0].op, self.slots[1].op)

    def release(self, count, *, advance=True):
        assert count == 1
        if advance and len(self.slots) == 2:
            self.counters[self.index] = 1 - self.counters[self.index]
        (self.full if self.outgoing else self.free).release()

    def dma(self, channel, packet):
        acquire, release = (self.full, self.free) if self.outgoing else (self.free, self.full)
        direction = DMAChannelDir.MM2S if self.outgoing else DMAChannelDir.S2MM
        return DmaChannel(direction, channel, [
            Bd(slot, acquires=[Acquire(acquire)], releases=[Release(release)],
               packet=(0, packet) if self.outgoing else None, next=(i + 1) % len(self.slots))
            for i, slot in enumerate(self.slots)
        ])


class ShimPort:
    def __init__(self, shim, core, channel, packet, name, outgoing=False, declare=True):
        self.name = name
        self.packet = packet
        self.flow = PacketFlow(packet, core if outgoing else shim, shim if outgoing else core,
                               src_channel=channel, dst_channel=channel,
                               shim_symbol=name if declare else None)

    def fill(self, data, tap, group, *, wait=False):
        task = shim_dma_single_bd_task(self.name, data.op, tap=tap, packet=(0, self.packet), issue_token=wait)
        dma_start_task(task)
        group._actions.append((dma_await_task if wait else dma_free_task, [task]))

    def drain(self, data, tap, *, wait, group):
        assert wait
        task = shim_dma_single_bd_task(self.name, data.op, tap=tap, issue_token=True)
        dma_start_task(task)
        group._actions.append((dma_await_task, [task]))


def wire_core(runtime, core, queues, ports):
    runtime.add_tile_dma(TileDma(core, [q.dma(channel, port.packet)
                                       for q, (channel, port) in zip(queues, ports, strict=True)]))
    for queue, (_, port) in zip(queues, ports, strict=True):
        runtime.add_flow(port.flow)
        runtime.add_lock(queue.free)
        runtime.add_lock(queue.full)
