# Target Hardware Profiles & Configurable Parameters

## 1. Core Idea: Fixed ISA, Parameterized Microarchitecture

To keep the GPU core portable across consumer FPGAs—from a modest **Lattice ECP5** to a mid-range **AMD/Xilinx Artix-7 or UltraScale+**—we strictly separate the **Architectural Contract (ISA)** from the **Microarchitectural Profile (Target Parameters)**.

- **What stays fixed (Binary Compatibility):** The 64-bit instruction encoding, 8-thread logical warp size ($W = 8$), untyped 32-bit register semantics, `EXEC`-mask divergence model, and memory-space semantics never change. A `.hex` binary compiled for Stage $N$ runs identically on every target that supports Stage $N$ (subject only to per-workgroup `vgpr_count` and `lds_bytes` launch limits).
- **What scales (Hardware Profile):** Physical lane count (beats per warp), BRAM/EBR sizing, DSP multiplier sharing/pipelining, LDS bank count, and cache/coalescer complexity are parameterized. On smaller or slower 4-LUT FPGAs like ECP5, the core trades peak single-cycle width for **time-sliced multi-beat execution** and **deeper pipelining**—hiding the extra latency with resident warps while preserving the exact same software and verification flow.

---

## 2. Configurable Architecture Parameters

These parameters define a hardware build (and are passed into both the Python simulator's resource/limit checker and future SystemVerilog top-level `parameter`s).

### 2.1 Execution & Warp Topology
| Parameter | Type / Range | Description |
| :--- | :--- | :--- |
| `STAGE_MAX` | `0..3` | Highest supported ISA stage (`0`: minimal int, `1`: SIMT/LDS, `2`: fixed-point FMA, `3`: FP16/SFU/SHFL). |
| `WARP_SIZE` | `8` (fixed v1) | Logical threads per warp ($W$). Fixed in v1 so `EXEC` and `VOTE` masks stay 8-bit. |
| `PHYS_LANES` | `1, 2, 4, 8` | Physical SIMD execution lanes. Logical warps are pumped over $\text{BEATS} = W / \text{PHYS\_LANES}$ cycles. |
| `MAX_WARPS` | `4, 8, 16` | Maximum resident warps per core (hides EBR/BRAM, DSP, and DRAM latency). |

### 2.2 Register File & On-Chip Memory (BRAM / EBR)
| Parameter | Type / Range | Description |
| :--- | :--- | :--- |
| `VGPR_POOL_PER_LANE` | `256, 512, 1024` | Vector registers per *logical* lane (`512` matches 18 Kb EBRs; `1024` matches 36 Kb BRAMs). Limits $\sum \text{vgpr\_count}$ across resident warps. |
| `VGPR_READ_PORTS` | `2, 3` | Physical read ports per lane bank. `2` avoids 3x BRAM duplication (fetching `rs3` on a staggered beat for `FMA`). |
| `REG_RAM_OUTREG` | `0, 1` | Enables built-in BRAM/EBR output pipeline register (`1` adds 1 cycle read latency for higher $F_{\max}$). |
| `IMEM_DEPTH` | `512, 1024, 2048` | Instruction memory depth in 64-bit words (`512` = 4 KB = 1x 36 Kb BRAM or 2x 18 Kb EBRs). |
| `LDS_BYTES` | `8192, 16384` | Workgroup-private Shared Memory (LDS) capacity in bytes. |
| `LDS_BANKS` | `2, 4, 8` | Number of 32-bit LDS banks (`bank = (addr >> 2) % LDS_BANKS`). Narrower banks shrink the crossbar. |

### 2.3 Arithmetic & Special Units (DSP & LUTs)
| Parameter | Type / Range | Description |
| :--- | :--- | :--- |
| `FMA_UNITS` | `1, 2, 4` | Number of 32x32 fixed-point `FMA` units shared across physical lanes (Stage 2). |
| `FMA_MODE` | `PIPE`, `ITER4` | `PIPE`: 4x `18x18` DSPs per unit, 1 result/cycle (5–6 stages). `ITER4`: 1x `18x18` DSP per unit, 4 cycles/result. |
| `HAS_FP16` | `0, 1` | Enables Stage 3 `f16` / `f16x2` execution pipe (1x `18x18` DSP per `f16` lane). |
| `HAS_FP32` | `0` (dropped) | Dropped from v1; wide barrel shifters and LZC are prohibitive on 4-LUT consumer FPGAs. |
| `HAS_SFU` | `0, 1` | Enables single shared BRAM-LUT `SFU` (`RCP`, `RSQ`, `SIN`, `COS`) in Stage 3. |

### 2.4 External Memory Interface
| Parameter | Type / Range | Description |
| :--- | :--- | :--- |
| `L1_MODE` | `BYPASS`, `DM_2KB`, `DM_4KB` | `BYPASS`: 1-warp coalescing request buffer only; `DM_*`: direct-mapped L1 data cache. |
| `MEM_BUS_WIDTH` | `32, 64, 128` | External AXI/Wishbone memory bus width in bits (matches board SDRAM/DDR3/DDR4 controller). |
| `COALESCE_LINE_BYTES` | `16, 32, 64` | Burst/coalescing line size used by the LSU and analytic simulator counters. |

---

## 3. Lattice ECP5 Target Specification

Lattice ECP5 devices feature **4-input LUTs**, **18 Kb EBRs** (`512 x 36` SDP), and **`sysDSP` slices** (each packing two `18x18` multipliers and a 54-bit ALU), with realistic open-source (`yosys` + `nextpnr-ecp5`) core clocks of **60–90 MHz**.

To fit cleanly without routing congestion:
1. **Narrow to 2 physical lanes (`BEATS = 4`):** Halves ALU/crossbar area and cuts the LDS crossbar to `2 x 4`.
2. **Match 18 Kb EBRs (`VGPR_POOL_PER_LANE = 512`):** Still provides 8 warps $\times$ 64 vGPRs (or 4 warps $\times$ 128 vGPRs) using half the EBRs.
3. **Register EBR outputs & pipeline `FMA`:** `REG_RAM_OUTREG = 1` and a 5–6 stage `FMA` keep logic depth short for 4-LUT timing closure.
4. **Drop `FP32`:** Rely on Stage 2 fixed-point (`Q16.16`/`Q8.24`) and Stage 3 `FP16`.

### 3.1 ECP5 Profile Definitions (vs. Default 7-Series / US+ Reference)

| Parameter | **ECP5-45F / 85F (Primary ECP5)** | **ECP5-25F (Minimal)** | **Artix-7 / US+ (Reference)** |
| :--- | :--- | :--- | :--- |
| `STAGE_MAX` | `2` (45F) / `3` (85F) | `2` | `3` |
| `WARP_SIZE` | `8` | `8` | `8` |
| `PHYS_LANES` | `2` (4 beats/warp) | `1` (8 beats/warp) | `4` (2 beats/warp) |
| `MAX_WARPS` | `8` | `4` | `8` (up to `16`) |
| `VGPR_POOL_PER_LANE` | `512` (8 $\times$ 64 or 4 $\times$ 128) | `256` (4 $\times$ 64) | `1024` (8 $\times$ 128) |
| `VGPR_READ_PORTS` | `2` (staggered `rs3`) | `2` (staggered `rs3`) | `2` or `3` |
| `REG_RAM_OUTREG` | `1` | `1` | `1` |
| `IMEM_DEPTH` | `1024` (8 KB, 4 EBRs) | `512` (4 KB, 2 EBRs) | `1024` (8 KB, 2 BRAMs) |
| `LDS_BYTES` | `16384` (16 KB, 8 EBRs) | `8192` (8 KB, 4 EBRs) | `16384` (16 KB, 4 BRAMs) |
| `LDS_BANKS` | `4` (`2 x 4` crossbar) | `2` (`1 x 2` mux) | `8` (`4 x 8` crossbar) |
| `FMA_UNITS` | `2` (85F) / `1` (45F) | `1` | `4` |
| `FMA_MODE` | `PIPE` (4 DSPs/unit) | `ITER4` (1 DSP/unit) | `PIPE` (4 DSPs/unit) |
| `HAS_FP16` | `1` (85F) / `0` (45F) | `0` | `1` |
| `HAS_FP32` | `0` | `0` | `0` |
| `HAS_SFU` | `1` (85F) / `0` (45F) | `0` | `1` |
| `L1_MODE` | `DM_2KB` (or `BYPASS`) | `BYPASS` | `DM_4KB` |
| `MEM_BUS_WIDTH` | `32` or `64` | `32` | `64` or `128` |
| `COALESCE_LINE_BYTES` | `32` | `16` | `64` |
| **Target $F_{\max}$** | **60–90 MHz** | **60–80 MHz** | **120–180 MHz** |

### 3.2 Estimated ECP5-45F / 85F Resource Footprint (Primary Profile)
- **EBRs (18 Kb):** ~16 (vGPRs, 2R1W) + 2 (`sGPR`s) + 4 (IMEM) + 8 (16 KB LDS) + 2 (L1/SFU) $\approx$ **32 EBRs** (~30% of 45F, ~15% of 85F).
- **`18x18` Multipliers:** 4–8 (`FMA`) + 2–4 (optional `FP16` on 85F) $\approx$ **4–12 multipliers** (~6–16% of 45F, ~8% of 85F).
- **4-LUTs:** Narrow 2-lane datapath + `2 x 4` LDS crossbar keeps core logic well under 25K LUTs, leaving ample headroom for a DDR3/SDRAM controller and HDMI/VGA scanout DMA.

---

## 4. Simulator Integration Note
The Python functional simulator (`sim/core.py`) should load a target profile (e.g., `--target ecp5_45f` or `--target reference`) to:
1. Enforce `STAGE_MAX`, `MAX_WARPS`, `VGPR_POOL_PER_LANE`, and `LDS_BYTES` at kernel launch.
2. Parameterize analytic counters (`LDS_BANKS` for bank-conflict reporting and `COALESCE_LINE_BYTES` for global memory coalescing ratios) so kernel authors can profile directly for ECP5 before synthesizing RTL.