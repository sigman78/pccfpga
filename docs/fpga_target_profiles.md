# Target Hardware Profiles & Configurable Parameters

Rev: 0.6
Last changed: 2026.12.24

IDs follow `docs/conventions.md`. The tables are generated from `spec/targets.yaml`.

## 1. Core Idea: Fixed ISA, Parameterized Microarchitecture

To keep the GPU core portable across consumer FPGAs—from a modest **Lattice ECP5** to a mid-range **AMD/Xilinx Artix-7 or UltraScale+**—we strictly separate the **Architectural Contract (ISA)** from the **Microarchitectural Profile (Target Parameters)**. (DEC-048)

- **TGT-001** **What stays fixed (Binary Compatibility):** The 64-bit instruction encoding, 8-thread warp size ($W = 8$), untyped 32-bit register semantics, `EXEC`-mask divergence model, and memory-space semantics never change. A `.hex` binary compiled for Stage $N$ computes the same results on every target that supports Stage $N$ and accepts its launch (TGT-002), provided it has no races and does not depend on `sr_clock` or on the order of atomics.
- **What scales (Hardware Profile):** Physical lane count (beats per warp), BRAM/EBR sizing, DSP multiplier sharing/pipelining, LDS bank count, and the cache are parameterized. The RTL does not support every value yet (section 2.6). On smaller or slower 4-LUT FPGAs like ECP5, the core trades peak single-cycle width for **time-sliced multi-beat execution** and **deeper pipelining**—hiding the extra latency with resident warps while preserving the exact same software and verification flow.

**TGT-002** **Launch limits:** A target refuses a launch that exceeds any of these. Nothing else about a target may make a valid program fail.

| Parameter | Must cover |
| :--- | :--- |
| `STAGE_MAX` | The stage of the program |
| `IMEM_DEPTH` | The program length in instruction words |
| `MAX_WARPS` | The warps of one workgroup: `bx * by / 8`. So 8 warps allow 64 threads |
| `VGPR_POOL_PER_LANE` | The warps of one workgroup times `vgpr_count` |
| `LDS_BYTES` | `lds_bytes` of one workgroup |

A kernel that must run on every profile below therefore stays within 1024 instructions, 64 threads per workgroup, 16 KB of `LDS`, and 512 `vGPR`s for all warps of a workgroup, such as 64 for each of 8. Every profile has Stage 3. (DEC-070)

---

## 2. Configurable Architecture Parameters

These parameters define a hardware build. The Python simulator and the RTL (`rtl/target_pkg.sv`) both take them. The "Simulator" column says what the simulator uses each one for (SIM-012).

### 2.1 Execution & Warp Topology
<!-- gen:params_topology -->
| Parameter | Values | Simulator | Description |
| :--- | :--- | :--- | :--- |
| `STAGE_MAX` | `0`, `1`, `2`, `3` | Limits | Highest supported ISA stage (`0`: minimal int, `1`: SIMT/LDS, `2`: fixed-point, `3`: FP16/SFU/SHFL) |
| `WARP_SIZE` | `8` | Limits | Threads per warp ($W$). Fixed in v1 so `EXEC` and `VOTE` masks stay 8-bit |
| `PHYS_LANES` | `1`, `2`, `4`, `8` | Counters | Physical SIMD execution lanes. A warp is pumped over `WARP_SIZE / PHYS_LANES` beats |
| `MAX_WARPS` | `4`, `8`, `16` | Limits | Maximum resident warps per core (hides BRAM, DSP and DRAM latency) |
<!-- /gen -->

### 2.2 Register File & On-Chip Memory (BRAM / EBR)
<!-- gen:params_memory -->
| Parameter | Values | Simulator | Description |
| :--- | :--- | :--- | :--- |
| `VGPR_POOL_PER_LANE` | `256`, `512`, `1024` | Limits | Vector registers per lane (`512` matches 18 Kb EBRs; `1024` matches 36 Kb BRAMs). Limits the sum of `vgpr_count` over resident warps |
| `VGPR_READ_PORTS` | `2`, `3` | — | Physical read ports per lane bank. `2` reads `rs3` in advance if no port is free (TGT-004) |
| `REG_RAM_OUTREG` | `0`, `1` | — | A register behind the BRAM/EBR output (`1` adds a cycle of read latency for higher $F_{max}$) |
| `IMEM_DEPTH` | `512`, `1024`, `2048` | Limits | Instruction memory depth in 64-bit words (`512` = 4 KB = 1x 36 Kb BRAM or 2x 18 Kb EBRs) |
| `LDS_BYTES` | `8192`, `16384` | Limits | `LDS` capacity per core, in bytes |
| `LDS_BANKS` | `2`, `4`, `8` | Counters | Number of 32-bit LDS banks (`bank = (addr >> 2) % LDS_BANKS`). Lanes of a beat that use different banks are served in one cycle (DEC-093). Also for the bank conflict counter (SIM-006) |
<!-- /gen -->

**TGT-004** **Two read ports:** With `VGPR_READ_PORTS = 2`, an instruction reads `rs3` through a port that `rs1` or `rs2` leaves free. A port is free for `rs3` if its own operand is in another register file, or is the same register. If neither port is free, the instruction first reads `rs3` through both, for two beats per cycle. That takes half as many extra cycles as it has beats, but at least 1. This avoids a third copy of the register file.

### 2.3 Arithmetic & Special Units (DSP & LUTs)
<!-- gen:params_arithmetic -->
| Parameter | Values | Simulator | Description |
| :--- | :--- | :--- | :--- |
| `FMA_UNITS` | `1`, `2`, `4` | — | Number of 32x32 fixed-point `FMA` units shared across the physical lanes (Stage 2). The RTL always has one in each lane |
| `FMA_MODE` | `PIPE`, `ITER4` | — | `PIPE`: 4x `18x18` DSPs per unit, 1 result/cycle. `ITER4`: 1x `18x18` DSP per unit, 4 cycles/result |
| `HAS_FP16` | `0`, `1` | — | Stage 3 `f16` / `f16x2` units, two in each physical lane (1x `18x18` DSP each) |
| `HAS_FP32` | `0`, `1` | — | Single-precision `f32` pipe, for larger targets. The ISA has no `f32` yet (ISS-031) |
| `HAS_SFU` | `0`, `1` | — | BRAM-LUT `SFU` (`RCP`, `RSQ`, `SIN`, `COS`) in Stage 3, one result per physical lane and cycle |
<!-- /gen -->

No current profile sets `HAS_FP32`, because wide barrel shifters and leading-zero counters are prohibitive on 4-LUT consumer FPGAs. The parameter is there for larger targets. The ISA has no `f32` type yet, so setting it has no effect on software. (DEC-049, ISS-031)

### 2.4 External Memory Interface
<!-- gen:params_external -->
| Parameter | Values | Simulator | Description |
| :--- | :--- | :--- | :--- |
| `L1_MODE` | `BYPASS`, `DM_2KB`, `DM_4KB` | — | Direct-mapped L1 data cache. `DM_*`: this size for `GLOB` and again for `CONST`. `BYPASS`: 2 KB for `CONST`, and loads from `GLOB` always miss |
| `MEM_BUS_WIDTH` | `32`, `64`, `128` | — | External AXI/Wishbone memory bus width in bits (matches the board's memory controller) |
| `COALESCE_LINE_BYTES` | `16`, `32`, `64` | Counters | Line size of the L1 cache, and of the coalescing ratio (SIM-006). The LSU does not merge lanes in `GLOB` (ISS-044) |
<!-- /gen -->

### 2.5 Rules Between Parameters
**TGT-003** Every profile must satisfy these rules. (DEC-054)
- `FMA_UNITS` is at least 1, at most `PHYS_LANES`, and divides it. A warp never issues more than `PHYS_LANES` lanes per beat, in either `FMA_MODE`, and lanes share units evenly.
- `LDS_BANKS` is a power of 2 and at least `PHYS_LANES`. A unit-stride access then never conflicts within a beat, and the bank index is a bit slice.
- `HAS_FP16` and `HAS_SFU` are both 1 when `STAGE_MAX = 3`, and both 0 otherwise. A Stage 3 binary can then rely on both.
- If a texture unit flag (`HAS_TMU`) is added, it will require `STAGE_MAX = 3`, but Stage 3 will not require it.

### 2.6 What the RTL Supports
The parameters describe more than `rtl/` can build today:

| Parameter | In the RTL |
| :--- | :--- |
| `PHYS_LANES` | `2` or more. `1` is an error |
| `VGPR_READ_PORTS`, `REG_RAM_OUTREG`, `FMA_MODE` | Only `2`, `1` and `PIPE`. Other values are an error |
| `LDS_BANKS` | `2` or more. Only for loads and stores: an `ATOM_ADD` takes a cycle for each lane (DEC-093) |
| `FMA_UNITS` | No effect. Every physical lane has its own unit |
| `HAS_FP32` | No effect |
| `MEM_BUS_WIDTH` | A line must have at least 4 bus words, and several cores need `32` |

---

## 3. Target Profiles

**TGT-005** `ecp5_85f` is the default target of the tools and the specs. `reference` describes a larger Artix-7 or UltraScale+ build. Smaller builds are still possible with the parameters above, but none has a profile. (DEC-049, DEC-070)

<!-- gen:profiles -->
| Parameter | `ecp5_85f` | `reference` |
| :--- | :--- | :--- |
| Device | ECP5-85F | Artix-7 / US+ (Reference) |
| `STAGE_MAX` | `3` | `3` |
| `WARP_SIZE` | `8` | `8` |
| `PHYS_LANES` | `2` (4 beats/warp) | `4` (2 beats/warp) |
| `MAX_WARPS` | `8` | `8` |
| `VGPR_POOL_PER_LANE` | `512` (8 × 64 or 4 × 128) | `1024` (8 × 128) |
| `VGPR_READ_PORTS` | `2` (`rs3` in advance) | `2` |
| `REG_RAM_OUTREG` | `1` | `1` |
| `IMEM_DEPTH` | `1024` (8 KB, 4 EBRs) | `1024` (8 KB, 2 BRAMs) |
| `LDS_BYTES` | `16384` (16 KB, 8 EBRs) | `16384` (16 KB, 4 BRAMs) |
| `LDS_BANKS` | `4` | `8` |
| `FMA_UNITS` | `2` | `4` |
| `FMA_MODE` | `PIPE` (4 DSPs/unit) | `PIPE` (4 DSPs/unit) |
| `HAS_FP16` | `1` | `1` |
| `HAS_FP32` | `0` | `0` |
| `HAS_SFU` | `1` | `1` |
| `L1_MODE` | `DM_2KB` | `DM_4KB` |
| `MEM_BUS_WIDTH` | `32` | `64` |
| `COALESCE_LINE_BYTES` | `32` | `64` |
| Target $F_{max}$ (MHz) | 60–90 | 120–180 |
<!-- /gen -->

Where the original proposal gave a choice, such as `VGPR_READ_PORTS` of 2 or 3, the profile uses the first value. (DEC-053)

### 3.1 Why the ECP5 Profile Looks Like This

Lattice ECP5 devices feature **4-input LUTs**, **18 Kb EBRs** (`512 x 36` SDP), and **`sysDSP` slices** (each packing two `18x18` multipliers and a 54-bit ALU), with realistic open-source (`yosys` + `nextpnr-ecp5`) core clocks of **60–90 MHz**.

To fit cleanly without routing congestion, `ecp5_85f` has these choices:
1. **Narrow to 2 physical lanes (4 beats per warp):** Halves the area of the execution lanes.
2. **Match 18 Kb EBRs (`VGPR_POOL_PER_LANE = 512`):** Still provides 8 warps $\times$ 64 vGPRs (or 4 warps $\times$ 128 vGPRs) using half the memory.
3. **Register EBR outputs & pipeline `FMA`:** `REG_RAM_OUTREG = 1` and 7 execute stages for all arithmetic (DEC-084) keep logic depth short for 4-LUT timing closure.
4. **Leave out `FP32`:** Rely on Stage 2 fixed-point (`Q16.16`/`Q8.24`) and Stage 3 `FP16`.

### 3.2 ECP5-85F Resource Footprint
Measured for the core alone, as in `docs/targets/ecp5/README.md`. The shader unit on the board has 4 physical lanes and two cores, and is larger.
- **EBRs (18 Kb):** 16 (vGPRs, 2R1W) + 2 (`sGPR`s) + 4 (IMEM) + 8 (16 KB LDS) + 2 (L1, both halves) + 4 (SFU) = **36 EBRs** (17%).
- **`18x18` Multipliers:** 8 (`FMA`) + 4 (`FP16`) = **12 multipliers** (8%).
- **4-LUTs:** **16,109** (19%), leaving ample headroom for an SDRAM controller and display scanout.

---

## 4. Simulator Integration

`uv run python -m sim.core kernel.hex --target reference` checks the launch limits of that target and reports its counters. SIM-012 defines what a target changes in the simulator.

---

## Changelog
- **0.6** (2026.12.24): Corrected to match the RTL: added section 2.6, how TGT-004 reads `rs3`, and measured sizes instead of estimates. No parameter or profile value changed.
- **0.5** (2026.12.23): Applied DEC-070: removed `ecp5_45f` and `ecp5_25f`, so programs for every profile may use Stage 3 and more memory.
- **0.4** (2026.12.22): The `SFU` tables take 3 EBRs (DEC-059).
- **0.3** (2026.12.22): Applied DEC-049 and DEC-051 to DEC-054: new default target, `HAS_FP32` restored, 8 warps on `ecp5_25f`, and stricter rules between parameters.
- **0.2** (2026.12.22): Applied DEC-048. Added requirement IDs, launch limits for program length and workgroup size, the rules between parameters, and separate columns for the 45F and 85F. Moved the parameters to `spec/targets.yaml`. Removed `HAS_FP32`, which had one value.
- **0.1** (2026.12.22): Original proposal.
