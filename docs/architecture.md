# Architecture Specification (Seed Draft)

Rev: 0.1 
Last changed: 2026.12.22

## 1. Design Philosophy
This GPU core is a **narrow, deep, BRAM-native SIMT processor** designed for consumer FPGAs. Instead of wide 32-lane execution units that cause routing congestion and BRAM port bottlenecks, the core uses **4 physical execution lanes** time-sharing **8-thread logical warps** across **8 resident warps** to hide memory and DSP pipeline latency.

Graphics rendering is performed via **tile-based compute rasterization** on the generalized SIMT pipeline (vertex transform & tile binning in Pass 1; per-tile rasterization, early-Z, and shading in on-chip Shared Memory in Pass 2), eliminating hardware rasterizers and ROPs. A lightweight Texture Mapping Unit (`TEX`) and decoupled Display Scanout DMA are optional external helpers.

---

## 2. Core Topology & Resource Budget (Default Slice)

| Parameter | Default Value | FPGA Rationale |
| :--- | :--- | :--- |
| **Physical Lanes** | 4 | Keeps crossbars, coalescers, and BRAM register files compact for timing closure |
| **Logical Warp Size ($W$)** | 8 threads | Pumped over 2 back-to-back 4-lane beats; amortizes instruction fetch & decode |
| **Resident Warps / Core** | 8 warps | Interleaving warps hides DSP/BRAM latency and DDR stalls without out-of-order logic |
| **Vector Register File (`vGPR`)** | 1024 $\times$ 32-bit / lane | Maps to 1 $\times$ 36Kb BRAM (`1024 x 36`) per lane; dynamically windowed per warp |
| **Scalar Register File (`sGPR`)** | 64 $\times$ 32-bit / warp | Shared single BRAM across all lanes for uniform pointers, loop bounds, and `EXEC` masks |
| **Predicate Registers** | 8 $\times$ $W$-bit / warp | `p0` hardwired to all-1s (unconditional); `p1`–`p7` writable per-lane bitmasks |
| **Shared Memory (LDS)** | 16 KB (8 banks $\times$ 32b) | Holds a full $16 \times 16$ pixel tile (color + Z-buffer) on-chip |
| **Instruction Memory** | 64-bit fixed width | Maps natively to 36Kb BRAM in `512 x 72` SDP mode (1 instruction/cycle) |

---

## 3. Execution Model

### 3.1 Hierarchy
- **Grid:** Collection of Workgroups dispatched via a Kernel Descriptor.
- **Workgroup (Thread Block):** Up to 8 warps (64 threads) executing on one core, sharing a single 16 KB LDS allocation and synchronizing via `BAR`.
- **Warp:** 8 threads executing in lockstep under a single PC and an 8-bit `EXEC` mask.

### 3.2 Scalar vs. Vector Split
Inspired by AMDGCN/RDNA:
- **Vector instructions** write to `v0`–`v127` and execute across all active lanes where `(EXEC & pred_mask)[lane] == 1`.
- **Scalar instructions** write to `s0`–`s63` and execute once per warp on a lightweight scalar ALU (independent of `EXEC`, though still gated by scalar/vote conditions where applicable).
- **Uniform broadcast:** When a vector instruction reads an `sGPR` (`128`–`191`) or special register (`192`–`255`) as a source operand, the value is broadcast to all lanes.

### 3.3 Windowed `vGPR` Addressing
At kernel launch, each warp is assigned a `warp_base` and `warp_vgpr_count` (e.g., 8 warps $\times$ 128 regs, or 16 warps $\times$ 64 regs). Physical BRAM address is computed as:
$$\text{phys\_addr} = \text{warp\_base}[\text{warp\_id}] + \text{v\_idx}$$
Accesses with $\text{v\_idx} \ge \text{warp\_vgpr\_count}$ are illegal and must fault in simulation.

### 3.4 Divergence & Reconvergence
v1 omits a hardware IPDOM stack. Structured `if/else` divergence is managed explicitly by saving and restoring `EXEC` in `sGPR`s:
1. `SAVEXEC s_save, p_cond`: Saves current `EXEC` into `s_save`, then sets `EXEC = EXEC & p_cond`.
2. `BRA.NONE .else`: Skips the `then` block if `EXEC == 0`.
3. `XOR s_else, s_save, exec` + `SETEXEC s_else`: Flips to the inactive lanes *within* `s_save`.
4. `SETEXEC s_save`: Restores original `EXEC` at reconvergence.

---

## 4. Memory Architecture & Address Spaces
Instructions select the address space via the 2-bit `space` field on `LD`/`ST`:

| `space` | Name | Scope | Notes |
| :---: | :--- | :--- | :--- |
| `00` | **Global (`GLOB`)** | All warps / Host | Flat 32-bit byte-addressed DRAM; coalesced into 64B bursts |
| `01` | **Shared (`LDS`)** | Workgroup | 16 KB on-chip SRAM, 8 banks of 32-bit words (`bank = (addr >> 2) % 8`) |
| `10` | **Constant (`CONST`)** | Read-only Grid | Uniform broadcast cache for kernel parameters, matrices, and LUTs |
| `11` | **Local (`LOCAL`)** | Per-thread (rsvd) | Reserved for thread-private stack spills (backed by Global memory) |

---

## 5. Kernel Dispatch Contract (ABI)
To keep software, Python simulation, and future FPGA host drivers aligned, every kernel launch passes a **Kernel Descriptor**:
- `entry_pc`: Starting 64-bit instruction address.
- `grid_dim`: `(gx, gy)` number of workgroups.
- `block_dim`: `(bx, by)` threads per workgroup (multiple of warp size $W=8$).
- `vgpr_count`: Number of `vGPR`s allocated per warp ($\le 128$).
- `lds_bytes`: Shared memory allocation per workgroup ($\le 16384$).
- `const_base`: Base address of kernel arguments in `CONST` / `GLOB` memory.