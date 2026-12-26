# Proposal: Names for what an instruction is used for

Issue: ISS-069.
Status: proposed.

**Goal:** assembly text that says what happens, where the name of the instruction hides it and the order of the operands is
easy to get wrong. No encoding and no hardware changes.

## 1. Recommendation
**Add four aliases, and let the disassembler and the listings print them.** Do it together with ISS-065, which changes the same
text.

| Alias | Encoded as | In all compiled programs |
| :--- | :--- | ---: |
| `MUL.f16 rd, a, b` | `FMA.f16 rd, a, b, sr_zero` | 320 |
| `MULSHR.i32[.rnd] rd, a, b, S` | `FMA.i32[.rnd] rd, a, b, sr_zero, S` with `S` > 0. Also for `u32` | 143 |
| `MOV.type rd, a` | `SEL.type rd, a, a, p0` for a vGPR, and `ADD.type rd, a, sr_zero` for an sGPR | 45 |
| `SHRADD.i32 rd, a, S, b` | `FMA.i32 rd, a, c_one, b, S` with `S` > 0. Also for `u32` | 25 |

Counted on 2026-12-25 in the 4,539 instructions of all `.pcc` files, after ISS-068.

- **`SHRADD` is the one that is easy to get wrong.** Its shift stands last, behind the number that is added after the shift.
- **`MUL.f16` is by far the most common.** It is 119 of the 883 instructions of `cistern`. A reader has to look at the last
  operand to see that nothing is added.
- **They read like the source:** `MULSHR.i32.rnd v0, a, b, 24` is a product of two `q24`.

## 2. The rules
- **One printed form for each word.** The disassembler prints the alias whenever the word fits, and never the long form. The
  assembler accepts both. So text and words still belong together (ISA-080).
- **`MOV` keeps every bit.** The compiler also copies with `SUB.f16 rd, a, sr_zero`, which takes one beat and not two, but
  changes subnormal numbers and some NaNs (ISS-068). It stays `SUB.f16`, and so does the copy of an `f16` to an sGPR, `UNPACK.f16`.
- **The cost stays visible.** `docs/targets/ecp5/instructions.md` names the alias next to its instruction. An alias must not
  look like a new unit.
- **No more than these.** Each further name is one more to learn, and somebody has to know that it is not an instruction.
- **`CMP.gt` and `CMP.ge` stay as they are:** accepted, but not printed. Nothing in the word says which one was meant.

`MUL.f16` adds +0 to its product, so a product of -0 gives +0, as `FMA` does today.

## 3. Named arguments in Python
Aliases do not help if two operands of the same type change places. For kernels by hand, names would:

```python
k.FMA.i32(rd, a, b, add=c, shift=3)  # today: k.FMA.i32(rd, a, b, c, 3)
k.SEL.i32(rd, yes, no, where=p)
```

Both forms would work, so no kernel has to change.

## 4. What it costs
- **`spec/isa.yaml` and `sim/asm.py`:** today an alias is another sub-op of the same instruction (ISA-050). These need another
  name for the instruction, an operand that stands twice, and a condition on `S`.
- **`sim/disasm.py`** prints them, which changes ISA-080 and the text in many tests, but no words.
- **Tools that search text for `FMA` or `SEL`,** such as the tests of the compiler, have to look at the words.

## 5. Open questions
1. Are `MULSHR` and `SHRADD` good names? The alternatives are `MULS` and `ADDSHR`.
2. Should `MOV` exist for predicates, too, for `PLOG.and p1, p2, p2`?

## 6. Done when
- Every program keeps its words.
- Text goes to words and back without a change, for all programs and for random instructions.
- `docs/isa.md` lists the aliases in ISA-050.
