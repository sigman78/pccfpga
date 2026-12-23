# Proposal: `SAVEXEC` and `SETEXEC` with a branch

Issue: ISS-036
Status: working draft. Not approved, and nothing here is applied. It came from point 7 of `ISS-034-design-review.md`, which describes the measurements.

Today, changing `EXEC` and testing it for 0 are separate instructions. Both `SAVEXEC` and `SETEXEC` leave `imm16` unused, so they can hold a branch offset:

- `SAVEXEC sd, ps, target` and `SETEXEC rs1, target`: if the new `EXEC` is 0, `pc = pc + 1 + imm16`.
- `SETEXEC.xor rs1, target` (`space = 01`): sets `EXEC = rs1 ^ EXEC`, which selects the lanes of the else part.
- Without a target, `imm16` is 0. The jump then leads to the next instruction, which is today's behavior.

```text
today                                        with this proposal
    SAVEXEC s0, p1                               SAVEXEC s0, p1, else
    BRA.none else
    ...then...                                   ...then...
else:                                        else:
    XOR.u32 s1, s0, sr_exec                      SETEXEC.xor s0, end
    SETEXEC s1
    BRA.none end
    ...else...                                   ...else...
end:                                         end:
    SETEXEC s0                                   SETEXEC s0
```

- **Benefit:** an `if/else` takes 3 control instructions instead of 6 and one sGPR less. An `if` takes 2 instead of 3. A loop with early exit, as in `mandelbrot`, takes 12 instructions per iteration instead of 13. On average this saves 3.3% of the instructions and 1.3% of the beats, and in the nested if/else 23% and 10%.
- **Hardware:** a test for 0 on the 8 new `EXEC` bits, and the branch adder that `BRA` already needs.
- **Work:** the assembler, `warp_if`, the type checker rule ISA-085 and the trace tools must learn the new form.

## To settle before approval
1. **Order:** `EXEC` is written first, and the new value decides the branch. A trace record then holds the `EXEC` write, and the next record of the warp shows whether it jumped, as for `BRA`.
2. **Syntax:** the target is an optional last operand, as in `SAVEXEC s0, p1, else`.
3. **`SETEXEC.xor` and the launch mask:** the check of ARCH-031 applies to the result, not to `rs1`.
4. **A target of `pc + 1`** encodes as 0 and equals no target. The disassembler shows no target.
5. **Latency:** the branch depends on a value computed by the same instruction. RTL must show that this costs no more than `BRA` does (ISS-037).
