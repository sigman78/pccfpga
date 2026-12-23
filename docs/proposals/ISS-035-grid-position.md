# Proposal: Registers for the position in the grid

Issue: ISS-035
Status: future. Not planned yet, and nothing here is applied. It came from point 6 of `ISS-034-design-review.md`, which describes the measurements.

`sr_gid_x` and `sr_gid_y` (IDs 203 and 204, varying, Stage 0) hold `bid * bdim + tid`, wrapping at 32 bits. For a kernel that draws pixels, this is the pixel position.

```text
today                                        with this proposal
MUL.i32 s1, sr_bid_x, sr_bdim_x              nothing: sr_gid_x and sr_gid_y
ADD.i32 v0, s1, sr_tid_x                     are used directly as operands
MUL.i32 s2, sr_bid_y, sr_bdim_y
ADD.i32 v1, s2, sr_tid_y
```

- **Benefit:** 10 beats and 2 vGPRs for each warp. 12 of 15 kernels compute at least one of the two. The saving is 7% of the beats on average, but only about 1% in long kernels such as `matmul` and `mandelbrot`. It is mainly a convenience for short kernels.
- **Hardware:** the dispatcher launches workgroups in order (SIM-010), so it can keep `bid * bdim` by adding `bdim` for each new workgroup. It stores two words per workgroup, and one adder per lane adds `tid`. No multiplier is needed.
- **Limit:** scalar instructions cannot read these registers, because they differ per lane.

Extends DEC-005 and DEC-012.

**When to take it up:** when short kernels matter, or together with another change to the special registers.
