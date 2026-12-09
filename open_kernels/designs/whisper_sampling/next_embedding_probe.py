"""Select and fetch a native sampled embedding using the shim DDR-bounce path."""
import argparse
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path, help="directory for the generated MLIR streams")
root = parser.parse_args().output
root.mkdir(parents=True, exist_ok=True)
lengths = dict(base=8, selected=256, position=1280, slab=8720, packet=8, result=1312)
types = dict(base="8xi32", selected="256xi32", position="1344xf32",
             slab="34880xui8", packet="8xi32", result="1344xf32")
directions = dict(base="in", selected="in", position="in", slab="in", packet="out", result="out")
s = '''module {
  aie.device(npu2_1col) {
    %shim = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_type = 0, pkt_id = 4>}
    %core = aie.tile(0, 2)
    func.func private @whisper_sampled_embedding_address(memref<256xi32>, memref<8xi32>, memref<8xi32>, memref<16xf32>) attributes {link_with = "next_embedding.o"}
    func.func private @whisper_embed_next(memref<34880xui8>, memref<1344xf32>, memref<16xf32>) attributes {link_with = "embedding.o"}
    func.func private @whisper_sampled_embedding_metadata(memref<34880xui8>, memref<16xf32>, memref<1344xf32>) attributes {link_with = "next_embedding.o"}
    %choice = aie.buffer(%core) {sym_name = "choice"} : memref<16xf32>
'''
# Round up to whole 32-token slabs.
SIZE = ((51866+31)//32) * 40960 // 4
for name,typ in types.items():
    i=list(types).index(name)*2
    if name!="result":
        s+=f'    %{name} = aie.buffer(%core) {{sym_name = "{name}"}} : memref<{typ}>\n'
        s+=f'    %{name}_empty = aie.lock(%core, {i}) {{init = 1 : i32}}\n'
    s+=f'    %{name}_full = aie.lock(%core, {i+1}) {{init = 0 : i32}}\n'
s+='''    aie.flow(%shim, DMA : 1, %core, DMA : 0)
    aie.flow(%core, DMA : 0, %shim, DMA : 0)
    aie.flow(%core, DMA : 1, %shim, DMA : 1)
    aie.packet_flow(0x1) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%shim, TileControl : 0>
    }
    aie.shim_dma_allocation @out0 (%shim, S2MM, 0)

    aie.core(%core) {
      %one = arith.constant 1 : i32
      %zero = arith.constant 0 : index
      %step = arith.constant 1 : index
      %max = arith.constant 2147483647 : index
      scf.for %iteration = %zero to %max step %step {
        aie.use_lock(%base_full, AcquireGreaterEqual, %one)
        aie.use_lock(%selected_full, AcquireGreaterEqual, %one)
        aie.use_lock(%packet_empty, AcquireGreaterEqual, %one)
        func.call @whisper_sampled_embedding_address(%selected, %base, %packet, %choice) : (memref<256xi32>, memref<8xi32>, memref<8xi32>, memref<16xf32>) -> ()
        aie.use_lock(%base_empty, Release, %one)
        aie.use_lock(%selected_empty, Release, %one)
        aie.use_lock(%packet_full, Release, %one)
        aie.use_lock(%position_full, AcquireGreaterEqual, %one)
        aie.use_lock(%slab_full, AcquireGreaterEqual, %one)
        func.call @whisper_embed_next(%slab, %position, %choice) : (memref<34880xui8>, memref<1344xf32>, memref<16xf32>) -> ()
        func.call @whisper_sampled_embedding_metadata(%slab, %choice, %position) : (memref<34880xui8>, memref<16xf32>, memref<1344xf32>) -> ()
        aie.use_lock(%slab_empty, Release, %one)
        aie.use_lock(%result_full, Release, %one)
      }
      aie.end
    } {stack_size = 4096 : i32}

    aie.mem(%core) {
      %s2mm = aie.dma_start(S2MM, 0, ^base, ^n1)
    ^n1:
      %mm2s0 = aie.dma_start(MM2S, 0, ^result, ^n2)
    ^n2:
      %mm2s1 = aie.dma_start(MM2S, 1, ^packet, ^end)
'''
next_bd=dict(base="selected",selected="position",position="slab",slab="base",packet="packet",result="result")
for name,typ in types.items():
    src,dst=("empty","full") if directions[name]=="in" else ("full","empty")
    n=34880 if name=="slab" else lengths[name]
    buffer_name = "position" if name=="result" else name
    release_name = "position" if name=="result" else name
    s+=f'''    ^{name}:
      %{name}_one = arith.constant 1 : i32
      aie.use_lock(%{name}_{src}, AcquireGreaterEqual, %{name}_one)
      aie.dma_bd(%{buffer_name} : memref<{typ}> offset = 0 len = {n})
      aie.use_lock(%{release_name}_{dst}, Release, %{name}_one)
      aie.next_bd ^{next_bd[name]}
'''
s+='''    ^end:
      aie.end
    }
'''
# These BD words and the control-port format come from expert_fetch/ddr_bounce_fetch.mlir.
bds = [("control",0,3),("result",1,1312),("slab",2,8720),("base",3,8),
       ("packet",4,8),("selected",5,256),("position",6,1280)]
for name,_,size in bds:
    other = "0x40090000, 0, 0x40000000, 0" if name=="control" else "0, 0, 0xc0000000, 0x2000000"
    s+=f'    memref.global "private" constant @bd_{name} : memref<8xi32> = dense<[{size}, 0, {other}, 0, 0x2000000]>\n'
s+=f'''    aie.runtime_sequence @seq(%weights: memref<{SIZE}xi32>, %selected_records: memref<256xi32>, %scratch: memref<16xi32>, %position_vector: memref<1280xf32>, %output: memref<1312xf32>) {{
      %zero = arith.constant 0 : i32
      %one = arith.constant 1 : i32
      %packet_offset = arith.constant 32 : i32
      %queue_packet_offset = arith.constant 44 : i32
      %controller_value = arith.constant 0x400 : i32
      %controller_mask = arith.constant 0x00000F00 : i32
'''
arg = dict(weights=0, selected=1, scratch=2, position=3, output=4)
arg_of=dict(control="scratch",result="output",slab="weights",base="scratch",packet="scratch",selected="selected",position="position")
for name,i,_ in bds:
    addr=0x1d000+32*i
    offset="packet_offset" if name in ("control","packet") else "zero"
    s+=f'''      %desc_{name} = memref.get_global @bd_{name} : memref<8xi32>
      aiex.npu.blockwrite(%desc_{name}) {{address = {addr:#x} : ui32, column = 0 : i32, row = 0 : i32}} : memref<8xi32>
      aiex.npu.address_patch(%{offset} : i32) {{addr = {addr+4:#x} : ui32, arg_idx = {arg[arg_of[name]]} : i32}}
'''
channels=dict(s2mm0=0x1d200,s2mm1=0x1d208,mm2s0=0x1d210,mm2s1=0x1d218)
for name,addr in channels.items():
    s+=f'''      %{name}_control = arith.constant {addr:#x} : i32
      %{name}_queue = arith.constant {addr+4:#x} : i32
      aiex.npu.maskwrite32(%{name}_control, %controller_value, %controller_mask) {{column = 0 : i32, row = 0 : i32}} : i32, i32, i32
'''
for name,i,_ in bds:
    if name!="slab":
        s+=f"      %push_{name} = arith.constant {0x80000000|i:#x} : i32\n"
def push(channel,name):
    return f"      aiex.npu.write32(%{channel}_queue, %push_{name}) {{column = 0 : i32, row = 0 : i32}} : i32, i32\n"
for ch,name in (("s2mm0","result"),("s2mm1","packet"),("mm2s1","base"),("mm2s1","selected"),("mm2s1","position")):
    s+=push(ch,name)
s+="      aiex.npu.sync(%zero, %zero, %zero, %one, %one, %one) : i32, i32, i32, i32, i32, i32\n"
s+=push("mm2s0","control")
s+='''      aiex.npu.sync(%zero, %zero, %one, %zero, %one, %one) : i32, i32, i32, i32, i32, i32
      %control_len = arith.constant 0x1d000 : i32
      %two = arith.constant 2 : i32
      aiex.npu.write32(%control_len, %two) {column = 0 : i32, row = 0 : i32} : i32, i32
      aiex.npu.address_patch(%queue_packet_offset : i32) {addr = 0x1d004 : ui32, arg_idx = 2 : i32}
'''
s+=push("mm2s0","control")
s+='''      aiex.npu.sync(%zero, %zero, %one, %zero, %one, %one) : i32, i32, i32, i32, i32, i32
      aiex.npu.dma_wait {symbol = @out0}
    }
  }
}
'''
(root / "design.mlir").write_text(s)

# Keep the core image and output DMA the same. The direct control binds a
# view of the chosen slab and queues its preconfigured descriptor.
address_patch = s.index("      aiex.npu.write32(%mm2s0_queue, %push_control)")
finish = s.index("      aiex.npu.dma_wait {symbol = @out0}", address_patch)
direct = s[:address_patch] + """      %push_slab = arith.constant 0x80000002 : i32
      aiex.npu.write32(%mm2s1_queue, %push_slab) {column = 0 : i32, row = 0 : i32} : i32, i32
""" + s[finish:]
(root / "direct.mlir").write_text(direct)
