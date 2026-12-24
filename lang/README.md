# Kernel Language

A small language with a syntax like C, for pixel shaders on the shader unit and for general kernels (DEC-087). The
compiler picks instructions and registers, and finds out what has to run only once for 8 threads.

**Status:** both work in the simulator, in simulation of the RTL and on the board. The plan is
`docs/proposals/ISS-050-kernel-language.md`.

```c
// A colorful pattern of three moving waves: along x, along y and around the middle.
pixel u32 plasma(f16 x, f16 y) {
    f16 distance = sqrt(x*x + y*y);
    f16 wave = sin(x * 1.5 + phase(0.17))
             + sin(y * 1.25 + phase(0.11))
             + sin(distance * -3.0 + phase(0.31));
    return rainbow(wave * 0.25 + phase(0.05));
}
```

```text
just shader shader/plasma.pcc --time 3                       draw one image with the simulator
just shader shader/plasma.pcc --board /dev/ttyUSB0           run it on the board
just compile shader/plasma.pcc                               show its instructions, next to the source
just compile stress/histogram.pcc                            the same for each kernel of a file
```

## A pixel shader
- One function `pixel u32 name(f16 x, f16 y)` computes the color of a pixel. `x` and `y` are 0 in the middle, and the
  image is 1 high.
- Other functions, before or after it. Each call is inlined, so a function must not call itself. Every way through a
  function must end with `return`, unless it is `void`.
- `param f16 zoom = 1.5;` is a shader parameter: a value that the host may change at any time.
- A comment in the first line says what the shader shows.

## A kernel
```c
kernel void count(global u8 *pixels, global u32 *bins) {
    shared u32 mine[256];
    for (i32 n = 0; n < 4; n++) mine[thread + 64 * n] = 0;
    barrier();
    for (i32 n = 0; n < 16; n++)
        atomic_add(mine[pixels[workgroup_x * 1024 + 64 * n + thread]], 1);
    barrier();
    for (i32 n = 0; n < 4; n++) atomic_add(bins[thread + 64 * n], mine[thread + 64 * n]);
}
```

- **A file** holds one or more functions `kernel void name(...)`, and other functions as above. Those may be `void` too.
- **Parameters** are the words that the host passes, in this order: arrays as `global T *name`, and single numbers. A
  number is the same for all threads.
- **`shared T name[N];`** is an array in `LDS` that a workgroup shares. It stands in the kernel itself, and `N` is a
  constant. It holds nothing at the start.
- **Elements** are `u32`, `i32`, `q16_16`, `q8_24`, `f16`, and `u16`, `i16`, `u8`, `i8`. The last four are read as `u32`
  or `i32`, and only their low bits are written.
- **An array is no value.** It can be passed to a function, but there is no arithmetic with pointers.
- **`atomic_add(a[i], b)`** adds to a `u32` or `i32`, and gives the old value.
- **`barrier()`** waits for all threads of the workgroup. All of them must get there, so it is an error below a varying
  condition, or after some threads may have left with `return` or `break`.
- **The compiler does not check an index.** The simulator stops at an access outside of all buffers. The hardware
  notices it only for `shared` arrays, at the end of the workgroup's `LDS` (ARCH-052).

| Values that every function can read | Meaning |
| :--- | :--- |
| `column`, `row` | Position of the thread in the whole grid |
| `thread_x`, `thread_y`, `thread` | Position in its workgroup, and its number there |
| `workgroup_x`, `workgroup_y` | Position of the workgroup in the grid |
| `workgroup_width`, `workgroup_height` | Size of a workgroup in threads |

All of them are `i32`. Python launches a kernel like one written by hand:

```python
count = CompiledKernel.load(Path("stress/histogram.pcc"), "count")
host.launch(count, [pixels, bins], (8, 8), (4, 1), lds=count.lds_bytes)
```

## Types
`u32`, `i32`, `f16`, fixed-point `q16_16` and `q8_24`, and `bool`. Nothing is converted by itself: write `a != 0` for a
condition, and `c ? 1 : 0` for a number.

| Write | For |
| :--- | :--- |
| `i32(a)`, `i32.rnd(a)`, `i32.sat(a)`, `i32.rnd.sat(a)` | A conversion that rounds down or half up, and wraps or clamps |
| `u32.bits(a)` | The same bits as another type |
| `uniform f16 a = ...;` | A promise that `a` is the same for 8 neighboring pixels. The compiler checks it. Without `uniform`, it finds out by itself |

## Vectors
`vec2`, `vec3` and `vec4` hold 2 to 4 `f16`:

```c
vec3 normal = normalize(from - center);
f16 shade = max(dot(normal, light), 0.0);
vec2 floor_xz = to.xz * s + from.xz;
color.r += 0.5;
```

- **Make one** with `vec3(x, y, 1.0)`, `vec3(a.xy, 1.0)`, or `vec3(0.0)` for the same number three times.
- **Elements** are `.xyzw` or `.rgba`, one or more in any order. An assignment can change some of them.
- **`+ - * /` and the functions for `f16`** work on each element. A single number goes with every element: `v * 2.0`.
- **They cost nothing.** Each element is a value of its own, and those that nobody reads are not computed.

## Control flow
`if`, `else`, `for`, `while`, `do`, `break`, `continue` and `return` work as in C, also when neighboring pixels go
different ways:

```c
u32 count = 0;
while (count < 32) {
    q8_24 xx = zx * zx;
    q8_24 yy = zy * zy;
    if (xx + yy > 4.0) break;        // some pixels stop here, and the others go on
    zy = (zx + zx) * zy + imaginary;
    zx = xx - yy + real;
    count++;
}
```

- **What it costs:** 8 pixels run together. If they disagree about an `if`, both sides run one after the other. A loop
  runs until the last of the 8 pixels leaves it.
- **`uniform` after a varying condition:** a variable that only some pixels change is varying from there on. So is a
  counter after a loop that pixels leave in different rounds, although it is uniform inside the loop.
- **A variable needs a value on every way** to the place that reads it. The compiler checks this.
- **There is no code after** `return`, `break` or `continue` in the same block.

## Literals
| Type | Suffix |
| :--- | :--- |
| `u32`, `i32`, `f16` | `7_u32`, `255_i32`, `1.5_f16` |
| `q16_16` | `3.2_q16`, `3.2_q16.16` or `3.2_q16_16` |
| `q8_24` | `0.25_q8`, `0.25_q8.24` or `0.25_q8_24` |

- **Without a suffix,** a literal takes the type that is needed: `x * 1.5`. If nothing says which, it needs a suffix.
- **Constants without a type are exact:** `1.0 / 3.0` is a third, and `7 / 2` is 3.5. They are rounded once, to the
  nearest value of the type they get. A fraction as an integer and a value out of range are errors.

## Functions and other files
```c
#include "shapes.pcc"      // next to this file
#include <texture.pcc>     // from the library, lang/library/

q16_16 half_of(q16_16 a) { return a * 0.5; }

kernel void draw(global u32 *image, global u32 *bricks) {
    image[column] = bilinear(bricks, 0, 32, half_of(q16_16(column)), 0.25);
}
```

- **A function** can call any other of the program, also one that comes later. It may take arrays and vectors, and
  `uniform` in front of a parameter demands a value that is the same for all threads.
- **There is no call at run time.** The compiler puts the body of a function in the place of each call. So a small function
  costs nothing, a large one that is called often makes the program long, and a function must not call itself.
- **An included file** has only functions, and may include others. Each file counts once, however often it is included.
- **Two functions must not have the same name,** in whatever files they are.
- **Only what is called** ends up in the program. The compiler reports syntax errors in all of an included file, but other
  mistakes only in the functions that are used.
- **There is no other preprocessor:** no `#define`, and no `#if`.

| Library | Functions |
| :--- | :--- |
| [`reciprocal.pcc`](library/reciprocal.pcc) | `rcp_q8`, `rcp_q16`: 1 / a with about 20 bits, where `rcp` has 11 |
| [`texture.pcc`](library/texture.pcc) | `bilinear`, `nearest`: the color of a texture at a point. `mix_colors`, `lit`: arithmetic with `u32` colors |

`tests/test_lang_include.py` must test every function of the library.

## Values that every function of a pixel shader can read
| Name | Type | Meaning |
| :--- | :--- | :--- |
| `column`, `row` | `i32` | The pixel, counted from the top left |
| `width`, `height` | exact constant | Size of the image |
| `frame`, `buttons` | `u32` | Number of the image, and the buttons of the board |
| `time` | `q16_16` | Seconds |

## Operators and functions
Operators are those of C: `+ - * / % & | ^ ~ << >>`, `== != < <= > >=`, `&& || !` and `c ? a : b`. Assignments with
`=`, `+=`, `++` and so on are statements.

| Function | Result |
| :--- | :--- |
| `min(a, b)`, `max(a, b)`, `clamp(a, low, high)`, `abs(a)` | For every type |
| `floor(a)`, `fract(a)` | For `f16` and fixed-point |
| `sin(a)`, `cos(a)`, `sqrt(a)`, `rcp(a)`, `rsq(a)` | `f16`. `rcp` is 1 / a and `rsq` is 1 / sqrt(a) |
| `mix(a, b, t)`, `fma(a, b, c)` | `f16`: from `a` to `b`, and `a * b + c` rounded once |
| `q8_24.mul(a, b)`, `i32.fma.rnd(a, b, c)` | Fixed-point with mixed formats. The name says the type of the result |
| `dot(a, b)`, `length(a)`, `normalize(a)` | For vectors. `normalize` of a vector with length 0 is NaN |
| `rgb8(r, g, b)` | A color from three `i32`, cut off at 0 and 255 |
| `phase(speed)`, `wave(speed, size, middle, turn)` | Values that change with the time |
| `rgb(color)`, `levels(r, g, b)` | A color from a `vec3` between 0 and 1, or from three `f16` between 0 and 255 |
| `rainbow(a)`, `palette(a, r, g, b)` | A color that goes around with `a` |

The last three rows are written in the language itself: [`prelude.pcc`](prelude.pcc).

## Where it differs from C
| Topic | Rule |
| :--- | :--- |
| `sin`, `cos` | Take turns, not radians: `sin(0.25)` is 1 |
| `i32(a)` | Rounds down: `i32(-0.5_f16)` is -1 |
| `7 / 2` | Is 3.5, because constants are exact. `floor(7 / 2)` is 3 |
| `a / b` | `f16`, rounded twice, or `u32` by a constant. There is no divider for anything else |
| `a % b` | Only `u32` by a power of 2 |
| `a * b + c`, `a * b - c`, `c - a * b` | May be rounded once, as one `FMA`. `fma` always is |
| `a + 0.0`, `a - 0.0`, `a * 1.0` | Are `a`, with no instruction. For `f16`, C would turn -0.0 into 0.0 in the first one, and the instruction would turn denormals into 0 and change the bits of a NaN |
| Fixed-point `a * b` | Rounds half up. `T.mul` rounds down without `.rnd` |
| `a << b` | Uses the low 5 bits of `b` |
| `c ? a : b`, `a && b` | Both sides are computed, unless one uses memory. This changes no result, and `i < n && a[i] > 0` never reads out of range |

## What the compiler does for speed
| Where | What |
| :--- | :--- |
| Everywhere | Computes equal values once, drops what nobody reads, and does once for 8 threads what is the same for all of them |
| Loops | Moves what does not change in front of the loop. Writes out up to 8 short rounds. Lets a pointer follow the counter. Adds a constant in each round instead of computing something like `y + q16_16(4 * n)` again. Counts down to 0 if nothing else in the loop reads the counter |
| Pixels | Draws 16 pixels in each round instead of 8, if the shader has no branches and the width is a multiple of 16. Each step in `f16` is then one `f16x2` instruction for both blocks |
| Sums | Forms `FMA`, also for a difference if only a uniform value or a constant has to be negated for it. For integers, any product or `x << n` will do that nothing else needs, wherever it was computed. Adds the fixed and uniform parts of an integer or fixed-point sum first |
| `if` | Uses predicates for up to 4 instructions. Moves in front what both sides compute |
| `&&`, `\|\|` | Lets each comparison run only for the lanes that it can still decide, which needs no instruction to combine them |
| Order | Starts loads early, and puts something else between a value and its first use. How long each takes comes from a profile of `spec/costs.yaml` |
| `f16` | Does two equal operations with one `f16x2` instruction, if they do not need each other. Two values may share a register |

**To help with `f16` pairs,** write the same steps for each value, as vectors do. Multiplying both by the same varying
number needs one instruction more, to have that number twice. Constants cost nothing.

**To stay without branches,** write `c ? a : b`, `min`, `max` and `clamp` instead of `if`. One `if` or loop
that stays in the program makes the whole shader draw 8 pixels at a time.

**To give common pixels a short way,** return early for them, or for the others. In `shader/ball.pcc`, most rays miss the
ball. If they went on together with the reflected ones, everything after that would be varying. On their own, their
colors are computed once per row. This took away 29% of its cycles. Pixels that go different ways run one after the
other, so it pays only if neighbors mostly agree.

**To repeat a pattern in fixed-point,** choose the unit so that the pattern repeats where the 32 bits wrap around. Then
nothing has to cut positions off. `shader/lattice.pcc` does this with `q8_24` and saves 6 of 25 instructions in each
step.

**The profile** is `four_lanes`, the board, unless you name another: `just compile FILE.pcc --costs ecp5_85f`, or
`CompiledKernel(source, name, costs)`. Only the order of instructions depends on it, so a program gives the same result
on every target. After new measurements in `spec/costs.yaml`, the compiler uses them by itself.

## How the compiler is tested
`tests/test_lang.py` compares three things on every bit: the compiled program in the simulator, an interpreter that knows
nothing of warps and registers, and the same shader written by hand. Random programs do the first two, for operators and
nested control flow in combinations that nobody would write. `tests/test_lang_kernels.py` does the same for kernels, and
compares all of memory.

**How fast it is:** cycles on the board, compared with the version by hand, with small images.
`just measure --compiled --board PORT` repeats this, and without `--board` it does so in simulation of the RTL. The
board gave the right results for all of these programs, and at 320 × 240 pixels the same images as the simulator.

| Program | By hand, one core | Compiled | Change | Estimated change (SIM-014) | By hand, two cores | Compiled | Change |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gradient` (simulation) | 15,303 | 15,345 | +0.3% | +0.5% | 14,845 | 14,720 | -0.8% |
| `plasma` | 57,452 | 41,680 | -27.5% | -27.8% | 32,127 | 23,526 | -26.8% |
| `blobs` | 68,576 | 46,976 | -31.5% | -31.7% | 38,296 | 26,261 | -31.4% |
| `julia` | 106,597 | 97,747 | -8.3% | -8.3% | 58,400 | 53,549 | -8.3% |
| `ball` | 110,082 | 60,735 | -44.8% | -45.0% | 60,371 | 32,751 | -45.8% |
| `lattice` | 776,837 | 559,013 | -28.0% | -28.0% | 417,684 | 300,665 | -28.0% |
| `matmul` | 184,839 | 182,247 | -1.4% | -1.5% | 98,117 | 96,395 | -1.8% |
| `histogram` | 24,713 | 24,596 | -0.5% | -0.4% | 14,213 | 14,066 | -1.0% |
| `sobel` | 92,533 | 87,883 | -5.0% | -4.4% | 47,517 | 44,850 | -5.6% |
| `raster` (simulation) | 96,673 | 96,116 | -0.6% | -0.6% | 53,082 | 51,967 | -2.1% |

- **The estimates are good** for all of them, so `just trace cost` can judge a change without the RTL.
- **Kernels that use memory gain little.** `histogram` waits for memory in 53% of all cycles, mostly for `ATOM_ADD`, and
  `matmul` in 23%. No order of instructions changes that.
- **`raster` is as fast as by hand.** Its loop over the rows of a triangle has nearly the same instructions.
- **`gradient` and `raster` are from simulation,** because the compiler has changed their code since the last run on the
  board. In that run, one core differed from the simulation by 0.2% at most, and two by 1% for these programs.
- **`julia`, `ball` and `lattice` also use better math** than their versions by hand, which could do the same.
- **The order of instructions** alone saves 0% to 3% of the cycles.

`ball` rounds in other places than its version by hand, and `lattice` measures positions in other units. At 64 × 48
pixels, at most 40 of 3072 in `ball` and 10 in `lattice` differ by more than 4 of 255. The other four are equal on every
bit.
