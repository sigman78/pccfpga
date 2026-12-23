# Proposal: Adjustments before RTL, based on traces

Issue: ISS-034
Status: decided as DEC-063. The review covers `ecp5_85f`, the only board at hand (user, 2026-12-22).

| Point | Outcome |
| :--- | :--- |
| 1 to 3: smaller targets | Dropped from the review |
| 4: beats of scalar and control instructions | Not decided. Open as ISS-037, to be answered with RTL |
| 5: `CONST` does not change during a launch | Applied as DEC-064 (ARCH-046) |
| 6: registers for the position in the grid | Future proposal, `ISS-035-grid-position.md` |
| 7: `SAVEXEC` and `SETEXEC` with a branch | Approved later as DEC-068, `ISS-036-exec-branch.md` |
| 8: final opcode numbers | Not yet. ISS-001 stays open |

## 1. How this was measured
- **Kernels:** the 4 examples and the 11 proof kernels of `tests/test_targets.py`. A mean gives each kernel the same weight. `gradient`, `mandelbrot` and `plasma` ran at 64 × 48.
- **Extra kernels:** a software bilinear texture and an `LDS` histogram, for access patterns that the 15 lack. They are not part of any mean.
- **Tuned versions:** `matmul_tuned` and `tile_rasterizer_tuned` do the same work within today's ISA. A cost that disappears this way is a habit of our kernels, not a flaw of the ISA. They are not part of any mean.
- **Beats:** the simulator has no timing (SIM-009). Where this text compares beats, it adds up how long each instruction occupies the lanes of `ecp5_85f`: 4 beats for a vector instruction, and 1 for a scalar or control instruction. The 1 is an assumption (point 4). Stalls, latency and cache misses are not included, so this is not a speed prediction.
- **Limits:** all kernels have the same author, and most are small. There is no sorting, no pointer chasing, no large scene and no use of `CALL`. The scripts were temporary and are not in the repository.

## 2. What works well
| Design choice | Evidence |
| :--- | :--- |
| Two vGPR read ports (TGT-004) | Only 4.2% of vector instructions read three different vGPRs. The highest is 18%, in `matmul` |
| Inline constants (ISA-012) | 37% of integer ALU and compare operations use one. Immediates on ALU instructions would save only 0.6% more |
| Explicit `EXEC` masks (ARCH-030) | No vector instruction ran with an empty mask. Lane utilization is 92% on average, and lowest in `tile_binner` (46%) |
| Row-major threads and coalescing (ARCH-012) | On `ecp5_85f`, 14 of 15 kernels need about one line per `GLOB` access. `tile_binner` needs 1.9 |
| 64-bit instructions | The longest kernel has 215 words. The smallest `IMEM_DEPTH` is 512 |
| Fixed-point `FMA` (ISA-061) | Used by 5 of 15 kernels, and with `S = 0` it is also the integer multiply-add |
| 64 vGPRs per warp on `ecp5_85f` | Kernels allocate at most 25 and hold at most 10 live values at once |
| 8 resident warps | 44% of instructions use a result of the previous one. On average 6.8 warps can issue, so other warps can fill the gap |

## 3. Weak points
1. **A third of the instructions are scalar or control (34%).** The specs do not say how long these occupy the pipeline.
2. **Position code is repeated everywhere.** 12 of 15 kernels compute `bid * bdim + tid`.
3. **Branches on `EXEC` need several instructions.** An `if` takes 3 control instructions and an `if/else` takes 6.
4. **There is no way to move one lane of a vGPR to an sGPR.** No kernel needed it. 29% of vector results are the same in all active lanes, but mostly because our kernels keep uniform values in vGPRs.

## 4. Details of the open and approved points
Points 6 and 7 are in their own files.

### Point 4: beats of scalar and control instructions
The first draft asked for one beat each. That mixed up two things:
- **Occupancy** is how many beats an instruction keeps the lanes busy, so that no other warp can issue there.
- **Latency** is how long its own warp must wait before the next instruction. A pipelined branch may occupy one beat and still have a latency of several cycles, which other warps can fill.

Neither is known before there is RTL, and they may differ between scalar, branch and `EXEC` instructions. The occupancy does matter: at 4 beats instead of 1, the 15 kernels would need 37% more beats on average. `matmul_tuned` needs 31% fewer beats than `matmul` at an occupancy of 1, and 14% fewer at 4. The design should therefore keep it low, but no number is fixed. ISS-037 tracks this.

### Point 5: `CONST` does not change during a launch
**The problem:** `CONST` is ordinary global memory, read through its own cache (ARCH-041). Suppose a kernel does this:

```text
LD.b32.const s0, [sr_zero + sr_zero + 0]     // the line enters the CONST cache
@p1 ST.b32.glob [s1 + sr_zero + 0], v0       // one lane; s1 points at the same word
LD.b32.const s2, [sr_zero + sr_zero + 0]     // new value in the simulator, old one from a cache
```

The simulator has no cache and returns the new value. Hardware returns the old one, or the new one if the line was evicted in between. The RTL comparison would then fail for a program that no check complains about.

**The rule:**
- A `ST` or `ATOM_ADD` into the launch's own `CONST` region is a program error, and the simulator reports it.
- The hardware empties the `CONST` cache at every launch. One launch may therefore write a table that the next one reads as `CONST`.

**The alternative** is a cache that watches every store. That costs a second tag lookup per store and brings no benefit to these kernels: none stores into `CONST`, and each warp loads a constant only once. Closes ISS-023.

## 5. Considered and not recommended
| Idea | Why not now |
| :--- | :--- |
| Decrement and branch in one instruction | Saves 3.8% of the instructions, but the tuned `matmul` no longer needs it. `BRA` keeps a free code for it |
| Second multiplier unit on `ecp5_45f` | Would save about 13% of its beats. Decide when there is a board. No longer relevant: the target was dropped (DEC-070) |
| Index scaling in addresses | Saves 3.0%, mostly in short kernels. It adds a shifter before every address adder and needs scarce encoding space |
| Multiply for narrow operands | 85% of the integer multiplies fit 18 × 18 bits, but `ecp5_85f` already has one full multiplier per lane |
| Immediates on ALU instructions | Saves 0.6% |
| Arguments preloaded into sGPRs | Saves 4.2% of the instructions, but the hardware must still copy them for every warp |
| `FMA` shifts that are not a multiple of 8 | Would help one kernel, and needs a full shifter |
| `MAX_WARPS = 16` on `ecp5_85f` | The registers would fit, as every kernel needs 32 or fewer. Whether it helps depends on DRAM latency, so decide with RTL measurements |
| Move from one lane to an sGPR | A real gap, but no kernel shows a need yet. Opcode space is free |
| Removing unused features | `MULHI`, `SEL`, `VOTE`, `CALL` and `RET` appear in no kernel. They cost little, and the kernels are too few to prove that they are useless |

**Texture unit (ISS-031):** the software bilinear texture takes 78 instructions per pixel and 4.5 lines per texel load. This supports a texture unit later, but does not decide how it reaches the ISA.

**`LDS` banks:** random histogram updates cause 1.0 extra beats each on `ecp5_85f`, and the 15 kernels cause none. This is too little evidence for a change.

## 6. Improvements without any design change
- **Kernels (done):** `matmul_tuned` runs 14% fewer instructions and needs 31% fewer beats than `matmul`. For `tile_rasterizer_tuned` it is 22% and 30%. They use these patterns:
  - **Scalar indices:** an address is a vGPR base plus an sGPR index, so only the index moves. It counts up to 0 and also ends the loop.
  - **Work moved out of a loop:** `a * px + c` changes per triangle, not per row.
  - **A guarded `CMP` narrows a predicate:** `@p1 CMP p1` clears lanes of `p1`, which replaces `PLOG.and`.
  - **`FMA.i32` with `S = 0`** computes addresses in one instruction instead of two.
- **Assembler:** `Kernel` reuses a register only after `free`. The texture kernel allocates 51 vGPRs for 13 live values, which is close to the limit of 64 for 8 warps. Automatic reuse would fix that.
