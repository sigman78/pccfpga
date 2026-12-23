# Target Hardware Profiles & Configurable Parameters

Rev: 0.4
Last changed: 2026.12.22

IDs follow `docs/conventions.md`. The tables are generated from `spec/targets.yaml`.

## 1. Core Idea: Fixed ISA, Parameterized Microarchitecture

To keep the GPU core portable across consumer FPGAs—from a modest **Lattice ECP5** to a mid-range **AMD/Xilinx Artix-7 or UltraScale+**—we strictly separate the **Architectural Contract (ISA)** from the **Microarchitectural Profile (Target Parameters)**. (DEC-048)

- **TGT-001** **What stays fixed (Binary Compatibility):** The 64-bit instruction encoding, 8-thread logical warp size ($W = 8$), untyped 32-bit register semantics, `EXEC`-mask divergence model, and memory-space semantics never change. A `.hex` binary compiled for Stage $N$ computes the same results on every target that supports Stage $N$ and accepts its launch (TGT-002), provided it has no races and does not depend on `sr_clock` or on the order of atomics.
- **What scales (Hardware Profile):** Physical lane count (beats per warp), BRAM/EBR sizing, DSP multiplier sharing/pipelining, LDS bank count, and cache/coalescer complexity are parameterized. On smaller or slower 4-LUT FPGAs like ECP5, the core trades peak single-cycle width for **time-sliced multi-beat execution** and **deeper pipelining**—hiding the extra latency with resident warps while preserving the exact same software and verification flow.

**TGT-002** **Launch limits:** A target refuses a launch that exceeds any of these. Nothing else about a target may make a valid program fail.

| Parameter | Must cover |
| :--- | :--- |
| `STAGE_MAX` | The stage of the program |
| `IMEM_DEPTH` | The program length in instruction words |
| `MAX_WARPS` | The warps of one workgroup: `bx * by / 8`. So 8 warps allow 64 threads |
| `VGPR_POOL_PER_LANE` | The warps of one workgroup times `vgpr_count` |
| `LDS_BYTES` | `lds_bytes` of one workgroup |

A kernel that must run on every profile below therefore stays within Stage 2, 512 instructions, 64 threads per workgroup, 8 KB of `LDS`, and 256 `vGPR`s for all warps of a workgroup, such as 32 for each of 8. (DEC-052)

---

## 2. Configurable Architecture Parameters

These parameters define a hardware build. They are passed to the Python simulator and to future SystemVerilog top-level `parameter`s. The "Simulator" column says what the simulator uses each one for (SIM-012).

### 2.1 Execution & Warp Topology
<!-- gen:params_topology -->
| Parameter | Values | Simulator | Description |
| :--- | :--- | :--- | :--- |
| `STAGE_MAX` | `0`, `1`, `2`, `3` | Limits | Highest supported ISA stage (`0`: minimal int, `1`: SIMT/LDS, `2`: fixed-point, `3`: FP16/SFU/SHFL) |
| `WARP_SIZE` | `8` | Limits | Logical threads per warp ($W$). Fixed in v1 so `EXEC` and `VOTE` masks stay 8-bit |
| `PHYS_LANES` | `1`, `2`, `4`, `8` | Counters | Physical SIMD execution lanes. A warp is pumped over `WARP_SIZE / PHYS_LANES` beats |
| `MAX_WARPS` | `4`, `8`, `16` | Limits | Maximum resident warps per core (hides BRAM, DSP and DRAM latency) |
<!-- /gen -->

### 2.2 Register File & On-Chip Memory (BRAM / EBR)
<!-- gen:params_memory -->
| Parameter | Values | Simulator | Description |
| :--- | :--- | :--- | :--- |
| `VGPR_POOL_PER_LANE` | `256`, `512`, `1024` | Limits | Vector registers per *logical* lane (`512` matches 18 Kb EBRs; `1024` matches 36 Kb BRAMs). Limits the sum of `vgpr_count` over resident warps |
| `VGPR_READ_PORTS` | `2`, `3` | — | Physical read ports per lane bank. `2` fetches `rs3` on a staggered beat (TGT-004) |
| `REG_RAM_OUTREG` | `0`, `1` | — | Use the BRAM/EBR output register (`1` adds a cycle of read latency for higher $F_{max}$) |
| `IMEM_DEPTH` | `512`, `1024`, `2048` | Limits | Instruction memory depth in 64-bit words (`512` = 4 KB = 1x 36 Kb BRAM or 2x 18 Kb EBRs) |
| `LDS_BYTES` | `8192`, `16384` | Limits | Shared Memory (LDS) capacity per core, in bytes |
| `LDS_BANKS` | `2`, `4`, `8` | Counters | Number of 32-bit LDS banks (`bank = (addr >> 2) % LDS_BANKS`). Fewer banks shrink the crossbar |
<!-- /gen -->

**TGT-004** **Two read ports:** With `VGPR_READ_PORTS = 2`, `FMA` and other instructions with three register sources fetch `rs3` on a staggered beat. This avoids a third copy of the register file.

### 2.3 Arithmetic & Special Units (DSP & LUTs)
<!-- gen:params_arithmetic -->
| Parameter | Values | Simulator | Description |
| :--- | :--- | :--- | :--- |
| `FMA_UNITS` | `1`, `2`, `4` | — | Number of 32x32 fixed-point `FMA` units shared across the physical lanes (Stage 2) |
| `FMA_MODE` | `PIPE`, `ITER4` | — | `PIPE`: 4x `18x18` DSPs per unit, 1 result/cycle (5–6 stages). `ITER4`: 1x `18x18` DSP per unit, 4 cycles/result |
| `HAS_FP16` | `0`, `1` | — | Stage 3 `f16` / `f16x2` execution pipe (1x `18x18` DSP per `f16` lane) |
| `HAS_FP32` | `0`, `1` | — | Single-precision `f32` pipe, for larger targets. The ISA has no `f32` yet (ISS-031) |
| `HAS_SFU` | `0`, `1` | — | Single shared BRAM-LUT `SFU` (`RCP`, `RSQ`, `SIN`, `COS`) in Stage 3 |
<!-- /gen -->

No current profile sets `HAS_FP32`, because wide barrel shifters and leading-zero counters are prohibitive on 4-LUT consumer FPGAs. The parameter is there for larger targets. The ISA has no `f32` type yet, so setting it has no effect on software. (DEC-049, ISS-031)

### 2.4 External Memory Interface
<!-- gen:params_external -->
| Parameter | Values | Simulator | Description |
| :--- | :--- | :--- | :--- |
| `L1_MODE` | `BYPASS`, `DM_2KB`, `DM_4KB` | — | `BYPASS`: 1-warp coalescing request buffer only; `DM_*`: direct-mapped L1 data cache |
| `MEM_BUS_WIDTH` | `32`, `64`, `128` | — | External AXI/Wishbone memory bus width in bits (matches the board's memory controller) |
| `COALESCE_LINE_BYTES` | `16`, `32`, `64` | Counters | Burst/coalescing line size used by the LSU |
<!-- /gen -->

### 2.5 Rules Between Parameters
**TGT-003** Every profile must satisfy these rules. (DEC-054)
- `FMA_UNITS` is at least 1, at most `PHYS_LANES`, and divides it. A warp never issues more than `PHYS_LANES` lanes per beat, in either `FMA_MODE`, and lanes share units evenly.
- `LDS_BANKS` is a power of 2 and at least `PHYS_LANES`. A unit-stride access then never conflicts within a beat, and the bank index is a bit slice.
- `HAS_FP16` and `HAS_SFU` are both 1 when `STAGE_MAX = 3`, and both 0 otherwise. A Stage 3 binary can then rely on both.
- If a texture unit flag (`HAS_TMU`) is added, it will require `STAGE_MAX = 3`, but Stage 3 will not require it.

---

## 3. Target Profiles

**TGT-005** `ecp5_85f` is the default target of the tools and the specs. `reference` describes a larger Artix-7 or UltraScale+ build. (DEC-049)

<!-- gen:profiles -->
| Parameter | `ecp5_85f` | `ecp5_45f` | `ecp5_25f` | `reference` |
| :--- | :--- | :--- | :--- | :--- |
| Device | ECP5-85F | ECP5-45F | ECP5-25F (Minimal) | Artix-7 / US+ (Reference) |
| `STAGE_MAX` | `3` | `2` | `2` | `3` |
| `WARP_SIZE` | `8` | `8` | `8` | `8` |
| `PHYS_LANES` | `2` (4 beats/warp) | `2` (4 beats/warp) | `1` (8 beats/warp) | `4` (2 beats/warp) |
| `MAX_WARPS` | `8` | `8` | `8` | `8` |
| `VGPR_POOL_PER_LANE` | `512` (8 × 64 or 4 × 128) | `512` (8 × 64 or 4 × 128) | `256` (8 × 32 or 4 × 64) | `1024` (8 × 128) |
| `VGPR_READ_PORTS` | `2` (staggered `rs3`) | `2` (staggered `rs3`) | `2` (staggered `rs3`) | `2` |
| `REG_RAM_OUTREG` | `1` | `1` | `1` | `1` |
| `IMEM_DEPTH` | `1024` (8 KB, 4 EBRs) | `1024` (8 KB, 4 EBRs) | `512` (4 KB, 2 EBRs) | `1024` (8 KB, 2 BRAMs) |
| `LDS_BYTES` | `16384` (16 KB, 8 EBRs) | `16384` (16 KB, 8 EBRs) | `8192` (8 KB, 4 EBRs) | `16384` (16 KB, 4 BRAMs) |
| `LDS_BANKS` | `4` (2 × 4 crossbar) | `4` (2 × 4 crossbar) | `2` (1 × 2 mux) | `8` (4 × 8 crossbar) |
| `FMA_UNITS` | `2` | `1` | `1` | `4` |
| `FMA_MODE` | `PIPE` (4 DSPs/unit) | `PIPE` (4 DSPs/unit) | `ITER4` (1 DSP/unit) | `PIPE` (4 DSPs/unit) |
| `HAS_FP16` | `1` | `0` | `0` | `1` |
| `HAS_FP32` | `0` | `0` | `0` | `0` |
| `HAS_SFU` | `1` | `0` | `0` | `1` |
| `L1_MODE` | `DM_2KB` | `DM_2KB` | `BYPASS` | `DM_4KB` |
| `MEM_BUS_WIDTH` | `32` | `32` | `32` | `64` |
| `COALESCE_LINE_BYTES` | `32` | `32` | `16` | `64` |
| Target $F_{max}$ (MHz) | 60–90 | 60–90 | 60–80 | 120–180 |
<!-- /gen -->

Where the original proposal gave a choice, such as `VGPR_READ_PORTS` of 2 or 3, the profile uses the first value. (DEC-053)

### 3.1 Why the ECP5 Profiles Look Like This

Lattice ECP5 devices feature **4-input LUTs**, **18 Kb EBRs** (`512 x 36` SDP), and **`sysDSP` slices** (each packing two `18x18` multipliers and a 54-bit ALU), with realistic open-source (`yosys` + `nextpnr-ecp5`) core clocks of **60–90 MHz**.

To fit cleanly without routing congestion, the primary profiles (`ecp5_45f`, `ecp5_85f`):
1. **Narrow to 2 physical lanes (4 beats per warp):** Halves ALU/crossbar area and cuts the LDS crossbar to `2 x 4`.
2. **Match 18 Kb EBRs (`VGPR_POOL_PER_LANE = 512`):** Still provides 8 warps $\times$ 64 vGPRs (or 4 warps $\times$ 128 vGPRs) using half the memory.
3. **Register EBR outputs & pipeline `FMA`:** `REG_RAM_OUTREG = 1` and a 5–6 stage `FMA` keep logic depth short for 4-LUT timing closure.
4. **Leave out `FP32`:** Rely on Stage 2 fixed-point (`Q16.16`/`Q8.24`) and Stage 3 `FP16`.

### 3.2 Estimated ECP5-45F / 85F Resource Footprint (Primary Profile)
- **EBRs (18 Kb):** ~16 (vGPRs, 2R1W) + 2 (`sGPR`s) + 4 (IMEM) + 8 (16 KB LDS) + 1 (L1) + 3 (SFU, 85F only) $\approx$ **31 EBRs** on 45F (~29%) and **34** on 85F (~16%).
- **`18x18` Multipliers:** 4–8 (`FMA`) + 2–4 (optional `FP16` on 85F) $\approx$ **4–12 multipliers** (~6–16% of 45F, ~8% of 85F).
- **4-LUTs:** Narrow 2-lane datapath + `2 x 4` LDS crossbar keeps core logic well under 25K LUTs, leaving ample headroom for a DDR3/SDRAM controller and HDMI/VGA scanout DMA.

---

## 4. Simulator Integration

`uv run python -m sim.core kernel.hex --target ecp5_45f` checks the launch limits of that target and reports its counters. SIM-012 defines what a target changes in the simulator.

---

## Changelog
- **0.4** (2026.12.22): The `SFU` tables take 3 EBRs (DEC-059).
- **0.3** (2026.12.22): Applied DEC-049 and DEC-051 to DEC-054: new default target, `HAS_FP32` restored, 8 warps on `ecp5_25f`, and stricter rules between parameters.
- **0.2** (2026.12.22): Applied DEC-048. Added requirement IDs, launch limits for program length and workgroup size, the rules between parameters, and separate columns for the 45F and 85F. Moved the parameters to `spec/targets.yaml`. Removed `HAS_FP32`, which had one value.
- **0.1** (2026.12.22): Original proposal.
