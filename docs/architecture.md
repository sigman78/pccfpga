# Architecture Specification

Rev: 0.20
Last changed: 2026.12.28

IDs follow `docs/conventions.md`.

## 1. Design Philosophy
This GPU core is a **narrow, deep, BRAM-native SIMT processor** designed for consumer FPGAs. It targets parts such as Artix-7, Lattice ECP5-85F and mid-range UltraScale+. The ISA is a clean-sheet, fixed 64-bit design shaped around Block RAM and integer DSP slices, rather than a clone of a desktop core or SIMT added to a scalar RISC-V core. Instead of wide 32-lane execution units that cause routing congestion and BRAM port bottlenecks, a core time-shares a few physical execution lanes (**4** on the board) between **8-thread warps**, and keeps several warps resident (**8** on the board) to hide memory and DSP pipeline latency.

The ISA and the execution model are fixed. Names in capitals, such as `MAX_WARPS`, are parameters of the target, listed with their profiles in `docs/fpga_target_profiles.md`. (DEC-048, TGT-001)

Graphics rendering is performed via **tile-based compute rasterization** on the generalized SIMT pipeline (vertex transform & tile binning in Pass 1; per-tile rasterization, early-Z, and shading in on-chip `LDS` in Pass 2), eliminating hardware rasterizers and ROPs. A lightweight Texture Mapping Unit (`TEX`) and decoupled Display Scanout DMA are optional external helpers.

---

## 2. Core Topology & Resource Budget (as it runs on the ULX3S)
These are the values of the default bitstream for the ULX3S, with a Lattice ECP5-85F. Each core is the target `ecp5_85f`, and there are two of them (DEC-091). Other sizes run the same programs (TGT-001).

| ID | Parameter | On the board, for each core | FPGA Rationale |
| :--- | :--- | :--- | :--- |
| **ARCH-001** | **Physical Lanes** | `PHYS_LANES = 4` | A warp takes 2 beats. Each lane has one 32-bit integer unit with a multiplier, two `f16` units and two `SFU` lookups, so `ADD`, `SUB` and `FMA` of `f16` and `SFU` take 1 beat as vector instructions (DEC-100) |
| **ARCH-008** | **Warp Size ($W$)** | `WARP_SIZE = 8` threads on every target | Pumped over `WARP_SIZE / PHYS_LANES` back-to-back beats; amortizes instruction fetch & decode |
| **ARCH-002** | **Resident warps / core** | `MAX_WARPS = 8` | Interleaving warps hides DSP/BRAM latency and DDR stalls without out-of-order logic |
| **ARCH-003** | **Vector Register File (`vGPR`)** | `VGPR_POOL_PER_LANE = 512` 32-bit words per lane | For 8 warps with 64 registers, or 4 with 128. 8 $\times$ 18Kb EBR (`512 x 36`) per read port. The 1024-word option uses 8 $\times$ 36Kb BRAM (`1024 x 36`) on Artix-7 and UltraScale+ |
| **ARCH-004** | **Scalar Register File (`sGPR`)** | 64 $\times$ 32-bit / warp | One small file for all lanes, in two BRAM copies (one per read port), for uniform pointers, loop bounds, and saved `EXEC` masks |
| **ARCH-005** | **Predicate Registers** | 8 $\times$ $W$-bit / warp | `p0` hardwired to all-1s (unconditional); `p1`–`p7` writable per-lane bitmasks |
| **ARCH-006** | **Shared memory (`LDS`)** | `LDS_BYTES = 16384` | Holds a full $16 \times 16$ pixel tile (color + Z-buffer) on-chip. `LDS_BANKS = 4` memories of 32 bits: lanes of a beat that use different ones are served in one cycle (DEC-093) |
| **ARCH-007** | **Instruction Memory** | `IMEM_DEPTH = 2048` words of 64 bits (DEC-132) | Eight 18Kb EBRs, or four 36Kb BRAMs in `512 x 72` SDP mode, deliver 1 instruction/cycle |

**Around these, on the board:**

| Part | Value |
| :--- | :--- |
| Cores | 2, which share the workgroups of each launch (DEC-090) |
| Clock | 80 MHz for the cores (DEC-109), 100 MHz for the SDRAM, or 125 as an option (DEC-136) |
| Issue | At most one instruction per cycle and core, in order within a warp. Round robin among the warps that are ready |
| Cache for `GLOB`, per core | 4 KB in 2 ways (`L1_MODE = SA_4KB`, DEC-105), lines of 32 bytes, stores write through |
| Cache for `CONST`, per core | 2 KB, direct-mapped, lines of 32 bytes |
| Memory instructions on their way, per core | 8 (DEC-088) |
| SDRAM, for both cores and the display | 32 MB, 16 bits wide, at most 200 MB/s |

| Resource | Whole system on the board | Of the ECP5-85F |
| :--- | ---: | ---: |
| LUTs | 70,323 | 84% |
| Flip-flops | 33,214 | 40% |
| 18Kb EBRs | 114 | 55% |
| `18x18` multipliers | 48 | 31% |

A core uses 54 of the EBRs: 16 for vGPRs, 2 for sGPRs, 8 for instructions, 8 for `LDS`, 4 for the caches and 16 for the `SFU` tables. It uses 24 multipliers, 6 in each lane. How these were measured is in `docs/targets/ecp5/README.md`, and how the parts work together in `docs/microarchitecture.md`.

---

## 3. Execution Model

### 3.1 Hierarchy
- **Grid:** All workgroups of one launch. The kernel descriptor gives its size.
- **ARCH-010** **Workgroup:** Up to 8 warps (64 threads), and at most `MAX_WARPS`, executing on one core, sharing a single LDS allocation and synchronizing via `BAR`.
- **ARCH-011** **Warp:** 8 threads executing in lockstep under a single PC and an 8-bit `EXEC` mask.
- **ARCH-012** **Thread mapping:** Threads fill warps in row-major order: `tid.y * bdim.x + tid.x = sr_warp_id * 8 + sr_lane_id`. `sr_warp_id` is the warp's index within its workgroup, not its hardware slot. Kernels that want $2 \times 2$ quads swizzle `lane_id` in software. (DEC-022, DEC-032)

### 3.2 Scalar vs. Vector Split
Inspired by AMDGCN/RDNA:
- **ARCH-020** **Vector instructions** execute across all lanes and write a register, predicate or memory location only where `(EXEC & pred_mask)[lane] == 1`. Other lanes keep their old value. There are no exceptions. (DEC-013, DEC-020)
- **ARCH-021** **Scalar instructions** are those whose `rd` is an `sGPR`. They execute once per warp, ignore `EXEC`, need uniform sources, and must have `pred = 0`. `LD` into an `sGPR` is a scalar load. `sr_zero` as `rd` counts as vector. There is no separate scalar ALU: a scalar instruction takes one beat in the pipeline of the vector instructions, on physical lane 0. (DEC-004)
- **ARCH-022** **Uniform broadcast:** When a vector instruction reads an `sGPR`, a uniform special register, an inline constant or a number (ISA-090), the value is broadcast to all lanes. `sr_lane_id`, `sr_tid_x` and `sr_tid_y` are *varying*: they differ per lane, and scalar instructions reject them. (DEC-012)

### 3.3 Windowed `vGPR` Addressing
**ARCH-023** At kernel launch, each warp is assigned a `warp_base` and `warp_vgpr_count` (on the board, 8 warps $\times$ 64 regs or 4 warps $\times$ 128 regs). The address within each lane's pool is:
$$\text{phys\_addr} = \text{warp\_base}[\text{warp\_id}] + \text{v\_idx}$$
Accesses with $\text{v\_idx} \ge \text{warp\_vgpr\_count}$ are illegal and must fault in simulation. The counts of all resident warps must fit in `VGPR_POOL_PER_LANE`. (DEC-010)

### 3.4 Divergence & Reconvergence
**ARCH-030** There is no hardware IPDOM stack. Structured `if/else` divergence is managed explicitly by saving and restoring `EXEC` in `sGPR`s:
1. `SAVEXEC s_save, p_cond, .else`: Saves current `EXEC` into `s_save`, then sets `EXEC = EXEC & p_cond`. Skips the `then` block if `EXEC` is now 0.
2. `.else: SETEXEC.xor s_save, .end`: Flips to the inactive lanes *within* `s_save`. Skips the `else` block if `EXEC` is now 0.
3. `.end: SETEXEC s_save`: Restores original `EXEC` at reconvergence.

Without an `else` block, step 1 branches to `.end` and step 2 is left out. ISA-044 defines the branches. (DEC-068)

**ARCH-031** `SETEXEC` and `SETEXEC.xor` execute whatever the current `EXEC`, so a warp can recover from `EXEC == 0`. Hardware uses bits 7:0 of the source. A result with any bit outside the launch mask, before the source is cut to 8 bits, is a program error that the simulator reports. (DEC-004, DEC-038, DEC-068)

**ARCH-032** `EXIT` ends the whole warp, including inactive lanes. A warp launches with `launch_mask = (1 << active_threads_in_warp) - 1`, and exiting with any other `EXEC` is a program error that the simulator reports. Every warp launches full, so the mask is `0xFF`. (DEC-019, DEC-036)

---

## 4. Memory Architecture & Address Spaces
**ARCH-040** Instructions select the address space via the 2-bit `space` field on `LD`, `ST` and `ATOM_ADD`:

| `space` | Name | Scope | Notes |
| :---: | :--- | :--- | :--- |
| `00` | **Global (`GLOB`)** | All warps / Host | Flat 32-bit byte-addressed DRAM. Loads go through a cache with lines of `COALESCE_LINE_BYTES`; stores are not merged (DEC-078) |
| `01` | **Shared (`LDS`)** | Workgroup | On-chip SRAM of `LDS_BYTES`, in `LDS_BANKS` banks (DEC-093) |
| `10` | **Constant (`CONST`)** | Read-only Grid | Uniform broadcast cache for kernel parameters, matrices, and LUTs. `LD` only |
| `11` | **Local (`LOCAL`)** | Per-thread (rsvd) | Reserved for thread-private stack spills (backed by Global memory) |

- **ARCH-041** **Constant addressing:** Hardware computes `phys_addr = const_base + byte_offset` into global memory and checks the offset against `const_size`. (DEC-014)
- **ARCH-042** **Layout:** Memory is little-endian. An address that is not a multiple of the access size faults. (DEC-018)
- **ARCH-043** **Barrier:** `BAR` orders both `LDS` and `GLOB` accesses within the workgroup. Every warp of the workgroup must reach it, with `EXEC` equal to the launch mask. Ordering `GLOB` accesses between workgroups requires a kernel boundary, whatever barriers either one passes. (DEC-023, DEC-042)
- **ARCH-044** **Atomics:** `ATOM_ADD` works on 32-bit words in `GLOB` and `LDS`. Lanes that target the same address apply in ascending lane order. Concurrent `ATOM_ADD`s do not race with each other. With an `sGPR` destination it adds once per warp, even when `EXEC == 0`. (DEC-021, DEC-035, DEC-042)
- **ARCH-045** **Shared addressing:** `LDS` addresses start at 0 for each workgroup and must stay below its `lds_bytes`. Its contents are undefined at launch. The allocations of all resident workgroups must fit in `LDS_BYTES`. (DEC-037)

- **ARCH-046** **Constants do not change during a launch:** A `ST` or `ATOM_ADD` in `GLOB` that touches the `CONST` region of its own launch is a program error that the simulator reports. Hardware empties the `CONST` cache at every launch, so a launch sees what earlier launches and the host wrote there. (DEC-064)

---

## 5. Kernel Launch Contract (ABI)
**ARCH-050** To keep software, Python simulation, and future FPGA host drivers aligned, every kernel launch passes a **Kernel Descriptor**:
- `entry_pc`: Starting instruction address, in instruction words.
- `grid_dim`: `(gx, gy)` number of workgroups.
- `block_dim`: `(bx, by)` threads per workgroup (multiple of warp size $W=8$).
- `vgpr_count`: Number of `vGPR`s allocated per warp ($\le 128$).
- `lds_bytes`: `LDS` allocation per workgroup ($\le$ `LDS_BYTES`).
- `const_base`: Global address of the kernel arguments and constants (multiple of 4).
- `const_size`: Size of the constant region in bytes.

A launch that exceeds the limits of the target is refused (TGT-002). The host has to check this before it launches, because the core does not (DEC-079).

**ARCH-051** **Host port:** The host controls the core through these signals. (DEC-075)
- It writes the program into the instruction memory, one 64-bit word per cycle, while no launch runs.
- A launch starts in a cycle in which `launch_valid` and `launch_ready` are both 1. The descriptor is read in that cycle. Each of its fields has 32 bits.
- `launch_ready` is 0 from the next cycle until every warp has exited and global memory has answered every request. So it also tells the host that the results are in memory.
- `rst` is synchronous. It ends a launch at once and keeps the instruction memory. What is behind the memory bus must be reset with it, so that no answer to an old request is left.

**ARCH-052** **Faults:** `fault_valid` is 1 from the first fault until `rst`. `fault` then has its cause, pc, workgroup and `sr_warp_id`. (DEC-079)
- Causes are an illegal instruction word (ISA-003), a misaligned address (ARCH-042), and an access outside `CONST` (ARCH-041) or outside the `LDS` of the workgroup (ARCH-045). If an access is both misaligned and outside, the second counts.
- Within a warp, the first wrong instruction in program order counts. An illegal word is reported only when all instructions before it have finished.
- The wrong instruction writes no register, and its warp stops. In a store, other lanes may have stored already. Other warps go on, so memory may still change. The launch does not end, and the host has to use `rst`.
- Hardware does not find other program errors, such as a register number above `vgpr_count` or an address that nobody allocated. The simulator does.

### Command processor
`rtl/shader/command_processor.sv` in the hardware, and `sim/command.py` in the simulator. It starts the cores through ARCH-051.

**ARCH-053** **Entries:** One command processor starts all launches. It has a table of 32 kernels, and takes entries from the host and from kernels. (DEC-135)
- **Table:** the host writes the fields of the kernel descriptor (ARCH-050) that all launches of a kernel share: `entry_pc`, `block_dim`, `vgpr_count`, `lds_bytes` and `const_size`. It checks them against the target (TGT-002). All kernels of the table are in the program memory together.
- **A launch** names a kernel by its number, and brings its own `grid_dim` and `const_base`. A grid with a 0 does nothing. Each side of a grid is at most 4,095.
- **Images of a shader:** the hardware can also launch kernel 0 of the table once, or for one image after the other, with a grid and a `const_base` that are in the table for this. It does so only when no entry waits. What this kernel launches belongs to the image, which the display only gets when all of it is done. (DEC-137, DEC-138)
- **An image:** the host can also hand over the address of an image for the display. Kernels cannot.
- **Waiting:** 32 entries of the host, and 32 of kernels. The host never has more than 32 that are not done.

**ARCH-054** **Order:** One launch runs at a time. An entry of the host is done when everything that came out of it is done. The host sees how many of its entries are done. (DEC-135)
- Launches of kernels go first, in the order in which they arrive. Only when none is left, the next entry of the host starts.
- `LAUNCH`es of one warp keep their order. Those of different warps may arrive in any order, and a program must not depend on it.
- A launch starts when the one before it has ended and all its accesses to memory are done. So it sees what its parent wrote, also after the `LAUNCH`. The parent may write the arguments of a launch that waits, but not its own `CONST` (ARCH-046).

**ARCH-055** **Faults:** A `LAUNCH` faults if its kernel is not in the table, or if 32 launches of kernels already wait. It never waits for room, because the queue only empties after the running launch. (DEC-135)
- A fault ends all work until `rst`, as in ARCH-052. The entry of the host after the last one that is done is the one at fault.
- **Report:** a cause of its own for each of the two, and the number of the kernel that was refused. The pc is not known. A kernel that is not in the table is a fault even with a grid that has a 0. (DEC-138)
- **Stop:** the host can drop all entries that wait or arrive, its own and those of kernels. The running launch ends as usual, and then all entries of the host are done. This ends kernels that launch each other for ever. A launch or an image whose entry is already being read counts as running. An image of a shader that loses a launch in this way is not finished, so the display does not get it, and `FRAME` and `FINISHED` stay as they were. (DEC-138, DEC-141)
- Kernels may launch each other for ever. The host can end such a chain after the running launch. How it does that comes with the RTL, too.

---

## Changelog
- **0.20** (2026.12.28): Applied DEC-141 to ARCH-055: what a stop does to a launch that starts at that moment, and to an image.
- **0.19** (2026.12.27): Applied DEC-138: ARCH-053 to ARCH-055 are all in the hardware. ARCH-055 says how a refused `LAUNCH` is reported, and how the host stops.
- **0.18** (2026.12.27): Applied DEC-137: the hardware has the command processor for entries of the host, and ARCH-053 says how shaders fit in.
- **0.17** (2026.12.27): Applied DEC-135: added ARCH-053 to ARCH-055, the command processor.
- **0.16** (2026.12.26): Applied DEC-132: programs may have 2,048 instructions.
- **0.15** (2026.12.25): Applied DEC-119: ARCH-022 also names the number in an instruction.
- **0.14** (2026.12.24): Section 2 has the values of the bitstream for the ULX3S, with two cores, caches, clock and resources. Applied DEC-106: 4 physical lanes. Nothing changes for programs.
- **0.13** (2026.12.24): Wording only, for version 2 of the ISA.
- **0.12** (2026.12.24): Applied DEC-093: `LDS` has banks. In a store with a wrong address, any other lane may have stored already, not only those before the wrong one.
- **0.11** (2026.12.24): Corrected to match the RTL, without a change to what programs see: scalar instructions use lane 0, `LDS` has no banks (ISS-044), `GLOB` accesses are cached but not coalesced (DEC-078), and the block RAMs of the `sGPR`s and the instruction memory.
- **0.10** (2026.12.23): Applied DEC-079: added ARCH-052, and said who checks the launch limits.
- **0.9** (2026.12.23): Applied DEC-075: added ARCH-051.
- **0.8** (2026.12.23): Applied DEC-068: `if/else` uses the branches of `SAVEXEC` and `SETEXEC.xor`.
- **0.7** (2026.12.22): Applied DEC-064: added ARCH-046. Wording follows `docs/glossary.md` (DEC-065).
- **0.6** (2026.12.22): Applied DEC-049: section 2 now gives the values of the default target.
- **0.5** (2026.12.22): Applied DEC-048: sizes are now parameters of the target.
- **0.4** (2026.12.22): Added ARCH-045 and the alignment of `const_base`. Applied DEC-035 to DEC-038 and DEC-042.
- **0.3** (2026.12.22): Applied DEC-030 and DEC-032. Moved the target parts and ISA rationale into section 1 (DEC-033).
- **0.2** (2026.12.22): Added requirement IDs. Applied DEC-004, DEC-010, DEC-012 to DEC-014 and DEC-018 to DEC-023.
- **0.1** (2026.12.22): Seed draft.
