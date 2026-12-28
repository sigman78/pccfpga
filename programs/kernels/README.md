# Stress Kernels

Small versions of real workloads that look for weak points of the ISA. The problem
sizes are small, but the structure of each kernel is the usual one: its instruction mix, memory accesses
and divergence are realistic.

```text
just stress                            run all of them on the default target
just stress bfs --seed 1 --mix         one of them, with random scheduling and its instruction mix
just stress raster --report            also analyze the run in the browser
just stress sobel sobel.hand           both versions of one
just stress --target reference
```

Every output is compared with a NumPy reference. The exit code is 1 if one differs.

| Name | Workload | Looks at |
| :--- | :--- | :--- |
| `sad` | Block motion search, 32 × 32 frame | Byte loads at every alignment, absolute differences, a minimum over a workgroup |
| `histogram` | 256 saturating bins, 64 × 64 image | `ATOM_ADD` in `LDS` and `GLOB`, crowded banks |
| `bfs` | Breadth-first search, 128 nodes | Loads through a loaded index, uneven loops, claiming with `ATOM_ADD` |
| `scan` | Blelloch prefix sum, 64 values | Power-of-2 strides in `LDS`, many barriers, idle warps |
| `scan_shuffle` | The same with `SHFL` | What `SHFL` saves |
| `bitonic` | Sort of 128 keys with a payload | `CMP` and `SEL` without branches, constant `LDS` traffic |
| `bitonic_shuffle` | Sort of 64 keys with `SHFL` | `SHFL.xor`, `MIN` and `MAX`, `CALL` and `RET` |
| `sobel` | 3 × 3 edge filter, 64 × 64 image | Tile border in `LDS`, fixed-point `FMA` with several shifts, `PACK` |
| `raster` | Triangle bins and 16 × 16 tiles, 64 × 64 image | Append with `ATOM_ADD`, `q24` × `q16`, Z16 in `LDS`, skipped shading |
| `sphere_trace` | Ball on a floor, 24 × 24 image | `f16` precision, `SFU.rsq`, uneven loops, normals from quads |
| `particles` | 256 particles with mass, pulled and pushed by 4 centers, 64 × 48 image with trails | `SFU.rsq` in nested loops, bounces that few lanes take, `ATOM_ADD` on crowded pixels |
| `mesh` | 288 textured triangles in perspective with Gouraud shading, 64 × 64 image | Long programs, 32 words per triangle, reciprocals with Newton's method, bilinear loads that depend on the image |
| `spectral` | Light in a flat world: a prism that moves, a lens, a ball, mirrors and rough walls, 48 × 36 image | The longest program, paths that wait in memory for the next launch, materials that send lanes different ways, six `ATOM_ADD`s for each pixel of a line |

Six more are in `STUDY` in `__init__.py`. They exist only in the kernel language, and are not in the baseline of the counters. All but
`fft` and `search` come from the study of other cores on the branch `core-v2-study`. `just stress study` runs them:

| Kernel | Workload | Stresses |
| :--- | :--- | :--- |
| `feedback` | The last 64 × 64 image, turned and enlarged, with new light, four times | Gathers of 4 pixels along a turned grid, two channels in one integer |
| `spmv` | A sparse 512 × 512 matrix times a vector, twice | Loads whose address was just loaded, rows of unequal length |
| `join` | 1024 keys looked up in a hash table | Random loads, an `if` with two sides |
| `adpcm` | 192 blocks of compressed sound | Signed loads of 8 and 16 bits, long chains of dependent integers |
| `fft` | The spectrum of a sound: 32 transforms of 256 samples, two at a time, and the loudest tone of each | Complex numbers in `f16` between loads and stores in `LDS`, whose strides change with each of 4 passes |
| `search` | The search of `bfs`. A small kernel launches the next level and then itself, without the host | `launch` (ISA-077), a grid that a kernel computes |

In `fft`, the arithmetic of `f16` is only 23% of the beats. `PACK` and `UNPACK` of the pairs take 21%, because they need two
beats for a warp, and most `f16` instructions one (DEC-100). Most of the rest computes addresses. With two cores it is 1.7
times as fast.

`search` has the graph and the reference of `bfs`. Its launches cannot run one by one, because only the command processor
knows what comes next. So `just stress search --board PORT` hands all of it over at once and counts the cycles of all launches
together, and `just measure` does not know it. In simulation of the RTL it takes 39,516 cycles with two cores, and 36,836 with
both kernels by hand. The board needs 39,690 to 39,874 cycles, or 0.5 ms at 80 MHz, and found the right levels in 7 of 7 runs.

`histogram`, `raster` and `sobel` exist in the kernel language ([`lang/README.md`](../../lang/README.md)) and by hand, as
`histogram.hand` and so on. `particles`, `mesh` and `spectral` exist only in that language. All others are written by hand,
and so are those that the findings below are about.

`just run mesh` shows it in motion at 320 × 240, on the board with `--board PORT` and else as images from the
simulator. `particles` and `spectral` can do that too. The demo has its own scene for `spectral`, so that it can change
without changing what is measured.

**`spectral` is unbiased,** as renderers call it: with more paths, the image comes ever closer to the right one, up to
the last point below.
- **No path is cut off.** It ends only at a surface that absorbs it. If a launch ends first, the path waits in memory.
- **What a pixel gets is rounded at random,** so that dim light does not get lost.
- **All paths of an image end before the prism moves,** so none sees two scenes. The film then fades a little, and the
  display shows the mean of the last images, in which older ones count less.
- **What is left:** 256 wavelengths stand for all of them, their colors have 10 bits, positions have 24 bits behind
  the point, and `f16` decides how much is reflected. A line could slip through a corner, but none of 37 million did.

**An idea for `spectral`, not built: draw in tiles.** Paths are independent, but they add light all over the image. On the
board, the demo is 1.5 times as fast with two cores: `show` 1.9 times, but the main launch of `trace` only 1.35 times.
Probably the `ATOM_ADD`s in `GLOB` hold it back. In the loop that draws, 43% of the lanes are busy, because lines next to
each other differ in length.
1. `trace` only stores its lines in a list, without atomics.
2. A second kernel lists the lines that cross each tile of 16 × 16 pixels, as `raster` and `mesh` do for triangles.
3. A workgroup for each tile adds up its light in `LDS`, and writes each pixel once. No line has more than 16 steps there.

The image stays unbiased. Sorting costs an extra pass, so the gain has to be measured. The version of today would stay as
the case with scattered atomics.

## Columns
| Column | Meaning |
| :--- | :--- |
| `words` | Program length of each kernel. The limit is 150 for those written by hand |
| `steps` | Instructions run by all warps |
| `scalar` | Share of scalar and control instructions |
| `lanes` | Lane utilization (SIM-006) |
| `lines` | Lines per `GLOB` instruction |
| `conflicts` | Bank conflicts per `LDS` instruction |
| `3 vGPRs` | Share of vector instructions that read three different vGPRs, which two read ports cannot do at once (TGT-004) |
| `seconds` | Time the simulator took. It says nothing about hardware (SIM-009) |

## Findings on `ecp5_85f`
These are from version 1 of the ISA, and led to parts of version 2 (`docs/proposals/ISS-054-isa-v2.md`).
Shares are shares of the steps of that kernel, not of time. No instruction below has been added. `just usage` shows what the
kernels use today.

**Costs of the ISA**
- **No absolute value.** `sad` needs `SUB`, `SUB` and `MAX` per pixel. An `ABS` would save 12% of its steps,
  and an absolute difference in one instruction 25%. In `sobel`, `ABS` would save 3%.
- **Uniform records are loaded word by word.** `raster` reads 16 words per triangle into sGPRs, which is 15%
  of its steps. A scalar load of 4 words at once would save 11%.
- **`ATOM_ADD` is the only atomic.** `sad` needs a tree with 5 barriers for a minimum, and `histogram` a second
  launch to clamp. `bfs` can claim nodes with `ATOM_ADD`, so it does not need a compare-and-swap.

**Limits to know about**
- **`f16` range:** the normal in `sphere_trace` first came out wrong. A step between pixels is about 0.05, so the
  squared length of their cross product was below the smallest `f16` and became 0. Normalizing both sides
  first fixes it for 14 more instructions.
- **Power-of-2 strides:** the trees of `scan` cause 1.5 conflicts per access, out of at most 4. `histogram` causes
  1.9 per `ATOM_ADD`. All other kernels cause none.
- **Idle warps:** 75% of the steps in `scan` are scalar or control instructions, many of them in warps that only
  go from one barrier to the next.

**What holds up**
- **Two read ports:** less than 1% of all vector instructions read three different vGPRs.
- **`SHFL`:** `scan_shuffle` needs 3.9 times fewer steps than `scan`, and has no conflicts.
- **`bitonic` has no conflicts,** because neighboring lanes always use neighboring words or pairs.
- **Uneven work is correct but costly:** `bfs` uses 29% of its lanes, and a quarter of its steps change `EXEC`.
- **Coverage:** together the kernels use every instruction except `NOP`, `PLOG` and `VOTE`.

## Examples
Five simple images, which are the place to start. A reference in plain Python has every pixel:

```text
just run mandelbrot
just run examples --target reference
just run plasma_blocks --size 256 192 --seed 1 -o plasma.png
just run matmul --report               also analyze the run and open the result
```

| Name | Level | Shows |
| :--- | :--- | :--- |
| `gradient_blocks` | Basic | Thread and workgroup IDs, arguments in `CONST`, integer arithmetic |
| `matmul` | Medium | A loop over `GLOB`, mixed `q24` and `q16`, three launches that share buffers |
| `matmul_tuned` | Medium | The same image with a shorter loop: scalar indices, and `FMA.i32` for addresses |
| `mandelbrot` | Advanced | A loop in which lanes finish at different times, fixed-point with 24 fraction bits, `PACK` |
| `plasma_blocks` | Advanced | `f16`, `SFU`, `PACK.f16`, NaN handling |

All of them run on every target. `matmul` exists in the kernel language and as `matmul.hand`. `gradient_blocks` and
`plasma_blocks` draw blocks of 8 × 8 pixels, unlike the shaders `gradient` and `plasma`.

### Framebuffer
- It starts at address `0x1000`, the first buffer of the launch. `python -m sim.core` uses the same address.
- A pixel is one 32-bit word in the byte order of `PACK.rgb8`: red, green, blue, alpha (ISA-063).
- Pixel `(x, y)` is word `y * width + x`, and row 0 is at the top.
- A pixel that no kernel writes is a fault, not black (SIM-002).
- Width and height must be multiples of 8, because a workgroup draws 8 × 8 pixels.

## Adding a kernel
Add a module with `ABOUT` (what it does, in plain words, for the reports), `run(host)` and
`reference()`, and list it in `programs/kernels/__init__.py`. Both functions return named arrays that must be equal. The reference must not use the arithmetic in `sim/`. For `f16`, use
`host/half.py`, because `np.float16` keeps denormals (ISA-071), and for fixed-point `host/fixed.py`.

A kernel in the kernel language is `NAME.pcc` next to the module. List it in `COMPILED_ONLY` if there is no version by
hand. With an exact reference, write `fma` instead of `a * b + c` in `f16`, because the compiler may round that once or
twice. The reference repeats the formulas of the kernel, so also test the result in a way that does not:
`tests/test_stress.py` follows rays to the floor of `mesh`, and moves `particles` in `float64`. `tests/test_spectral.py`
checks the light of `spectral` with the laws of optics.

An example has `SIZE`, `draw(host)` and `reference(width, height)` instead. List it in `IMAGES`, and in `SIZES` in
`tests/test_examples.py`. For both kinds, add a row to [`../README.md`](../README.md).
