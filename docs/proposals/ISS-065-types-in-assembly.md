# Proposal: One way to write types in assembly text

Issue: ISS-065.
Status: proposed. The suffix `_f16` is built (DEC-118), the rest is not.

**Goal:** no `:type` in assembly text. A type stands in the name of an instruction, on a number, or in `.bits(...)`, as in
the kernel language.

## 1. The change
| Meaning | Today | Proposed |
| :--- | :--- | :--- |
| The value of a constant | `MOVI:f16 v0, 0x00003E00`, or `MOVI v0, 1.5_f16` | `MOVI v0, 1.5_f16`, and also `7_u32` and `-1_i32` |
| The type of a loaded word | `LD.b32.glob:i32 v1, [s0]` | `LD.i32.glob v1, [s0]` |
| The same bits as another type | `v0:u32` | `u32.bits(v0)` |

- **No encoding changes.** `LD.i32` and `LD.u32` are the same word as `LD.b32`. The disassembler and the listing go on writing
  `LD.b32`, because the word does not have the type.
- **One gap:** `LD.f16` already loads 2 bytes. A word of 32 bits with an `f16` stays `LD.b32`, and its first use decides
  the type, as today.
- **A mark on any other instruction goes away.** Its result has a type already.

## 2. Why not `f16(...)`
In the kernel language, `f16(n)` converts a number, so `f16(3)` is 3.0. In assembly text, `f16(v0)` would look like an
instruction, `ITOF`, but the mark only says how to read the bits. The language calls that `f16.bits(...)`.

## 3. What it costs
Little. The marks are in ISA-083 and ISA-084, `sim/asm.py`, and about 30 lines of tests, most of them in
`tests/test_typecheck.py`. Kernels in Python give types to registers, and do not change.

## 4. Done when
- The assembler does not accept `:type`, and says what to write.
- Every program keeps its words.
