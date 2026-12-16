# Black-Box Volcanic Verification Proof (`VK_KHR_pipeline_binary` & Live GPU Execution)

> **Provenance**: Generated cleanly from public Khronos Vulkan API captures (`VK_KHR_pipeline_binary` / `vkGetPipelineCacheData`) and real `vkQueueSubmit` GPU execution readbacks — zero proprietary binary disassembly.

## 1. Device & Driver Environment

- **GPU**: `PowerVR C-Series CXTP-48-1536 MC1` (vendor `0x1010`, device `0x70061042`, `subgroupSize = 128`)
- **Driver**: `PowerVR C-Series Vulkan Driver` `26.1@6967606` (Vulkan `1.4.344`, `driverVersion = 0x006a5136`)
- **Capture Surface**: `VK_KHR_pipeline_binary=True`, `compressed=False`, `BDA=True`, `shaderInt64=True`, `dot8=True`

## 2. Corpus & Execution Summary

| Verification Suite | Result | Notes |
| --- | --- | --- |
| Compute `VK_KHR_pipeline_binary` USC Extraction | **56 / 56** decoded | `55` paired-twin differential bit-diffs |
| Graphics `VK_KHR_pipeline_binary` Shader Pairs | **14 / 14** decoded | `16` differential stage diffs, `11` fixed-function state twins |
| Live Vulkan GPU Execution (`vkQueueSubmit`) | **18 PASS / 0 FAIL / 0 SKIP** | Compute + 64x64 offscreen 3D render passes with host readback |

## 3. Mesa-Emitted Volcanic ISA Family Coverage (`[V-PROBE]`)

| Family | Observed? | Decoded Insts | Observed Opcodes / Modes |
| --- | --- | ---: | --- |
| `CTRL` | YES (`[V-PROBE]`) | 131 | `END` (84), `NOP` (19), `OLCHK` (16), `BR` (12) |
| `COND` | YES (`[V-PROBE]`) | 9 | `CNDST` (5), `CNDEND` (3), `CNDLT` (1) |
| `FOP` | YES (`[V-PROBE]`) | 123 | `FMOV` (53), `FADD` (24), `FMUL` (19), `FMAD` (7), `FDSX_FINE` (4), `FDSY_FINE` (4), `FMOVC_PRED` (4), `FOP5` (3), `FCOMP` (2), `FOP6` (2), `FMOVC` (1) |
| `AF32` | YES (`[V-PROBE]`) | 6 | `FCOS` (1), `FEXP` (1), `FLOG` (1), `FRCP` (1), `FRSQ` (1), `FSIN` (1) |
| `INT` | YES (`[V-PROBE]`) | 187 | `ALU:IMOV` (133), `CMP:IMAD64_OR_GT_OR_MIN` (22), `ALU:IMAD64_OR_GT_OR_MIN` (15), `ALU:IMAD_OR_LT` (10), `ALU:GTE` (2), `ALU:IADD` (2), `ALU:MOV_OR_TIMER` (2), `CMP:IMOV` (1) |
| `DOT8` | YES (`[V-PROBE]`) | 1 | `udot8_sm=0` (1) |
| `BIT_LUT32` | Not emitted by stock probes | 0 | — |
| `BIT_LUT16` | YES (`[V-PROBE]`) | 79 | `sh_c=0` (71), `sh_c=2` (3), `sh_c=3` (3), `sh_c=6` (2) |
| `MOV` | YES (`[V-PROBE]`) | 137 | `mode=0:fmt=#0:bst=#1` (62), `mode=1:fmt=#0:bst=#1` (41), `mode=0:fmt=#90:bst=#1` (14), `mode=1:fmt=#0:bst=#2` (13), `mode=2:fmt=#0:bst=#1` (3), `mode=0:fmt=#95:bst=#4` (2), `mode=0:fmt=#0:bst=#3` (1), `mode=0:fmt=#59:bst=#4` (1) |
| `DMA` | YES (`[V-PROBE]`) | 156 | `LD` (91), `ST` (55), `ATOM32.XCHG` (3), `ATOM32.ADD` (1), `ATOM32.AND` (1), `ATOM32.CMPXCHG` (1), `ATOM32.OR` (1), `ATOM32.UMAX` (1), `ATOM32.XOR` (1), `MEMBARRIER3` (1) |
| `EMI` | YES (`[V-PROBE]`) | 100 | `op=14` (84), `op=20` (14), `op=4` (1), `op=6` (1) |
| `ITR` | YES (`[V-PROBE]`) | 14 | `mode=0` (14) |
| `SMP` | YES (`[V-PROBE]`) | 3 | `dmn=1:lodm=0` (1), `dmn=1:lodm=1` (1), `dmn=1:lodm=3` (1) |
| `PSB_WR` | YES (`[V-PROBE]`) | 15 | `mode=1:64b=1` (14), `mode=1:64b=0` (1) |
| `PSB_RD` | YES (`[V-PROBE]`) | 1 | `64b=0` (1) |
| `AP` | YES (`[V-PROBE]`) | 2 | `op=0` (2) |

- **Canonical Banks Observed**: `BIT_PRED_DST` (2), `CF` (32), `CS` (65), `IMM` (965), `INTERNAL` (288), `NONE` (986), `SC` (881), `SH` (431), `SLOT` (194), `SR` (18), `TEMP` (373), `VI` (663)
- **Special Registers Observed**: `sr14` (15), `sr27` (1), `sr29` (1), `sr8` (1)
- **Special Constants Observed**: `25` distinct SC entries referenced

## 4. Graphics Fixed-Function State Twin Observation (`s00`..`s11`)

| State Twin | Base | Pipeline Binary Diff? | Pipeline Cache Diff? | Delta Description |
| --- | --- | --- | --- | --- |
| `s01_cull_back` | `s00_base_tri_nocull` | identical | identical | 1-state twin: CULL_MODE_BACK_BIT (PPP_CTRL.cullmode) |
| `s02_cull_front_cw` | `s00_base_tri_nocull` | identical | identical | 1-state twin: CULL_MODE_FRONT_BIT + FRONT_FACE_CLOCKWISE (PPP_CTRL.cullmode + winding) |
| `s03_topo_strip` | `s00_base_tri_nocull` | identical | 8 word diffs | 1-state twin: PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP (DCE_DRAW0.primitive_topology) |
| `s04_topo_line` | `s00_base_tri_nocull` | differs | 9 word diffs | 1-state twin: PRIMITIVE_TOPOLOGY_LINE_LIST (DCE_DRAW0.primitive_topology) |
| `s05_depth_less_write` | `s00_base_tri_nocull` | identical | 8 word diffs | 1-state twin: depthTestEnable=1, depthWriteEnable=1, LESS (ISPA.dcmpmode/dwritedisable) |
| `s06_depth_greater_nowrite` | `s05_depth_less_write` | identical | 8 word diffs | 1-state twin: depthWriteEnable=0, GREATER (ISPA.dcmpmode/dwritedisable) |
| `s07_depth_bias` | `s05_depth_less_write` | identical | 8 word diffs | 1-state twin: depthBiasEnable=1 (ISPCTL.dbenable + DCE_DEPTH_BIAS0/1) |
| `s08_stencil_two_sided` | `s05_depth_less_write` | identical | identical | 1-state twin: stencilTestEnable=1 front/back distinct ops (ISPCTL.two_sided + ISPB) |
| `s09_blend_alpha` | `s00_base_tri_nocull` | differs | 12 word diffs | 1-state twin: SRC_ALPHA/ONE_MINUS_SRC_ALPHA color blend (PSB_WR blend / PBE) |
| `s10_msaa_4x` | `s00_base_tri_nocull` | differs | 12 word diffs | 1-state twin: VK_SAMPLE_COUNT_4_BIT (ISP_AA / TE_AA / DCE_SAMPLE_MASK) |
| `s11_fmt_rgba16f` | `s00_base_tri_nocull` | differs | 12 word diffs | 1-state twin: R16G16B16A16_SFLOAT color attachment (PBE packmode / PSB_WR fmt) |

## 5. Live Hardware Execution Matrix (`[V-HW]`)

| Test ID | Status | Checksum | Coverage |
| --- | --- | --- | --- |
| `hw_compute_int_alu` | **PASS** | `0x44c89475` | 6 INT probes x 128 lanes bit-exact |
| `hw_compute_fp_alu_pack` | **PASS** | `0xe812b476` | 7 FOP + F16/UNORM8 pack probes x 128 lanes |
| `hw_compute_af32` | **PASS** | `0xf5755abf` | 6 AF32 transcendentals (rcp/rsq/log2/exp2/sin/cos) |
| `hw_compute_bitwise_bitfield` | **PASS** | `0x33374488` | 9 BIT probes (logic/shifts/ubfe/ibfe/bfi) bit-exact |
| `hw_compute_control_flow` | **PASS** | `0xcf947135` | csel + divergent if/else + dynamic loop bit-exact |
| `hw_compute_shared_mem_barrier` | **PASS** | `0xd56a8e7c` | CS shared-mem reverse + WGBARRIER + memoryBarrierBuffer |
| `hw_compute_dma_atomics_bda` | **PASS** | `0xb42cf95f` | DMA 1/2/4dw + 7 atomics + BDA u32/u64 bit-exact |
| `hw_compute_sr_wgid_indirect` | **PASS** | `0x59fd6cda` | 3D workgroup (2,2,2) direct + vkCmdDispatchIndirect |
| `hw_compute_subgroup_128` | **PASS** | `0xafae5c3e` | 128-wide laneID + ballot + add + shuffle/xor |
| `hw_compute_dot8` | **PASS** | `0x3ce7ae10` | dotPacked4x8AccSatEXT x 128 lanes bit-exact |
| `hw_gfx_vdm_draw_indexed_indirect` | **PASS** | `0x36be6de0` | DrawIndexed + primRestart + DrawIndirect + VTX attrib |
| `hw_gfx_ppp_cull_winding` | **PASS** | `0x19353091` | SR_FACE_ORIENT + SR_PIX_X/Y + PPP cull/winding |
| `hw_gfx_ppp_varyings_deriv` | **PASS** | `0x8a8cad9b` | ITR linear/flat/noperspective + FOP dFdx/dFdy |
| `hw_gfx_isp_depth_stencil_zls` | **PASS** | `0xa69f4489` | ZLS D32S8 store/load + gl_FragDepth + discard ATST + stencil |
| `hw_gfx_dce_scissor_viewport` | **PASS** | `0x46617435` | Scissor rect [20..44] clips outside pixels |
| `hw_gfx_pbe_formats_mrt_blend_subpass` | **PASS** | `0x0eaafd9c` | MRT 2-RT + alpha blend + 2-subpass PSB_RD |
| `hw_gfx_msaa_4x_resolve` | **PASS** | `0x4610a445` | 4x MSAA sampleMask=0x5 + resolve attachment |
| `hw_gfx_texstate_sample2d` | **PASS** | `0xdb152beb` | 4-mip TEXSTATE + ISA_SMP normal/lod/bias |
