# 64-Bit SIMT ISA Specification (Seed Draft)

Rev: 0.1
Last changed: 2026.12.22

## 1. Instruction Word Format
All instructions are fixed **64-bit** words aligned to 8-byte boundaries.

```text
63    57 56  53 52 50 49 48 47   40 39   32 31   24 23   16 15            0
+-------+------+-----+-----+-------+-------+-------+-------+--------------+
|  op   | pred |type |space|  rd   |  rs1  |  rs2  |  rs3  |    imm16     |
| 7 bit |4 bit |3 bit|2 bit| 8 bit | 8 bit | 8 bit | 8 bit |   16 bit     |
+-------+------+-----+-----+-------+-------+-------+-------+--------------+
```

- **`op` `[63:57]` (7 bits):** Primary opcode (128 slots).
- **`pred` `[56:53]` (4 bits):** `[56]` = invert predicate; `[55:53]` = predicate register `p0`–`p7` (`p0` is hardwired true / all-1s).
- **`type` `[52:50]` (3 bits):** Operand data format or memory element width.
- **`space` `[49:48]` (2 bits):** Context-dependent modifier (memory address space on `LD`/`ST`, comparison op on `CMP`, round/saturate on fixed-point math, `op_sel` on scalar `f16`, sub-op on `SFU`).
- **`rd`, `rs1`, `rs2`, `rs3` `[47:16]` (4 $\times$ 8 bits):** Unified register IDs (`0`–`255`).
- **`imm16` `[15:0]` (16 bits):** Signed/unsigned 16-bit immediate, branch offset, or fixed-point shift `S`.
- **32-bit Immediate Rule (`MOVI`):** Concatenates `rs2:rs3:imm16` (`[31:0]`) into a single 32-bit literal.

---

## 2. Unified 8-Bit Register Space (`0`–`255`)

| ID Range | Mnemonic | Bank | Access | Description |
| :---: | :--- | :--- | :---: | :--- |
| `0`–`127` | `v0`–`v127` | Vector GPR | R/W | Windowed per-thread 32-bit registers (`warp_base + id`) |
| `128`–`191` | `s0`–`s63` | Scalar GPR | R/W | Warp-uniform 32-bit registers |
| `192` | `sr_zero` | Special | R/Discard | Reads as `0`; writes are discarded |
| `193`–`207` | `sr_*` | Special | R-Only | `lane_id`, `warp_id`, `tid.x`, `tid.y`, `bid.x`, `bid.y`, `bdim.x`, `bdim.y`, `exec`, `clock` |
| `208`–`255` | `c_*` | Inline Const | R-Only | Common literals (`1`, `-1`, `0.5`, `1.0`, `-1.0`, etc.) |

---

## 3. Data Types & Typing Rules
Registers are **untyped** 32-bit words in hardware. The 3-bit `type` field defines how the instruction interprets them:

| `type` | Mnemonic | Description |
| :---: | :--- | :--- |
| `000` | `u32` | Unsigned 32-bit integer, pointers, and raw bit patterns (assembler alias: `b32`) |
| `001` | `i32` | Signed 32-bit two's-complement integer |
| `010` | `q16.16` | Signed fixed-point (16 integer, 16 fractional bits) |
| `011` | `q8.24` | Signed fixed-point (8 integer, 24 fractional bits) |
| `100` | `f16` | Scalar IEEE-754 half-precision float (selected half via `space` `op_sel`) |
| `101` | `f16x2` | Packed SIMD: two `f16` values in `[15:0]` and `[31:16]` |
| `110` | `rsvd0` | Reserved (optional `f32` or `q24.8`) |
| `111` | `rsvd1` | Reserved (optional `u8x4` / `unorm16x2`) |

### Fixed-Point `FMA` Shift Rule
For signed fixed-point `FMA rd, rs1, rs2, rs3, #S`:
- Given fractional widths $f_1, f_2$ for `rs1, rs2` and $f_d$ for `rs3` / `rd`, the assembler computes:
  $$S = f_1 + f_2 - f_d, \quad S \in \{0, 8, 16, 24, 32\}$$
- Hardware computes the 64-bit accumulator:
  $$\text{acc} = (\text{rs1} \times \text{rs2}) + (\text{sext}(\text{rs3}) \ll S) + \text{round\_bit}$$
  where $\text{round\_bit} = 1 \ll (S - 1)$ if rounding is enabled and $S \ge 1$.
- Result is extracted from `acc[31 + S : S]`. If saturation is enabled (`space[1] == 1`) and any bit above `31 + S` differs from `acc[63]`, clamp to `0x7FFFFFFF` or `0x80000000`.

---

## 4. Staged Instruction Set Summary

### Stage 0: Minimal SIMT Core
| Opcode | Operands | Semantics |
| :--- | :--- | :--- |
| `ADD`, `SUB` | `rd, rs1, rs2` | 32-bit wrap-around add/sub (`u32`/`i32`) |
| `MUL` | `rd, rs1, rs2` | Low 32 bits of $32 \times 32$ multiply |
| `AND`, `OR`, `XOR` | `rd, rs1, rs2` | Bitwise logic (`u32`) |
| `SHL`, `SHR` | `rd, rs1, rs2` | Shift left / right (`u32` = logical, `i32` = arithmetic) |
| `MOVI` | `rd, imm32` | Load 32-bit immediate (`[31:0]`) |
| `LD` | `rd, [rs1 + rs2 + imm16]` | Load from `space` (`GLOB` in Stage 0); `type` sets width |
| `ST` | `[rs1 + rs2 + imm16], rs3` | Store to `space` (`GLOB` in Stage 0); `type` sets width |
| `BRA` | `imm16` | Unconditional or scalar-conditional PC-relative branch |
| `EXIT` | — | Terminate warp execution |

### Stage 1: Full SIMT & Cooperation
| Opcode | Operands | Semantics |
| :--- | :--- | :--- |
| `CMP` | `pd, rs1, rs2` | Per-lane compare (`space`: `EQ`, `NE`, `LT`, `LE`); writes `p1`–`p7` |
| `PLOG` | `pd, ps1, ps2` | Predicate mask logic (`AND`, `OR`, `XOR`, `NOT`) |
| `SEL` | `rd, rs1, rs2` | Per-lane select: `pred ? rs1 : rs2` |
| `VOTE` | `sd, ps1` | Warp vote (`ANY`, `ALL`, `BALLOT`) into scalar `sd` |
| `SAVEXEC` | `sd, ps1` | `sd = EXEC; EXEC = EXEC & ps1` |
| `SETEXEC` | `rs1` | `EXEC = rs1` (typically from `sGPR`) |
| `CALL`, `RET` | `sd, imm16` / `rs1` | Scalar link-register call and return |
| `MIN`, `MAX` | `rd, rs1, rs2` | Signed (`i32`) or unsigned (`u32`) min/max |
| `LD`/`ST` (LDS/CONST) | `space = 01 / 10` | Shared memory (16 KB LDS) and Constant memory access |
| `ATOM_ADD` | `rd, [rs1 + imm16], rs2` | Atomic 32-bit add (returns old value) for tile binning |
| `BAR` | — | Workgroup barrier + LDS memory visibility |

### Stage 2: Fixed-Point Graphics & Compute
| Opcode | Operands | Semantics |
| :--- | :--- | :--- |
| `FMA` | `rd, rs1, rs2, rs3, #S` | Signed fixed-point MAC with shift $S \in \{0, 8, 16, 24, 32\}$, round/sat in `space` |
| `MULHI` | `rd, rs1, rs2` | High 32 bits of $32 \times 32$ multiply (`u32` or `i32`) |
| `CVT` | `rd, rs1, imm16` | Convert between `u32`, `i32`, `q16.16`, `q8.24` (explicit shift/round/sat in `imm16`) |
| `PACK`, `UNPACK` | `rd, rs1, rs2` | Pack/unpack 8-bit/16-bit channels (e.g., RGBA8888, Z16) |

### Stage 3: FP16, SFU & Helpers
| Opcode | Operands | Semantics |
| :--- | :--- | :--- |
| `FMA` / `ADD` / `SUB` (`f16`, `f16x2`) | `rd, rs1, rs2, [rs3]` | Scalar or packed half-precision float math (FTZ denormals) |
| `SFU` | `rd, rs1` | Shared lookup unit (`space`: `RCP`, `RSQ`, `SIN`, `COS`) |
| `SHFL` | `rd, rs1, rs2` | Intra-warp lane shuffle (for $2 \times 2$ quad derivatives & reductions) |
| `TEX` | `rd, rs1, rs2, imm16` | Optional Texture Mapping Unit (TMU) bilinear sample request |