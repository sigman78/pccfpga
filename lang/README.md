# Kernel Language

A small language with a syntax like C, for shaders that run on the shader unit (DEC-085). The compiler picks
instructions and registers, and finds out what has to run only once per row.

**Status:** straight-line code works. `if`, loops, comparisons, vectors and general kernels are still missing, and the
compiler says so. The plan is `docs/proposals/ISS-046-kernel-language.md`.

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
```

## A file
- One function `pixel u32 name(f16 x, f16 y)` computes the color of a pixel. `x` and `y` are 0 in the middle, and the
  image is 1 high.
- Other functions, before or after it. Each call is inlined, so a function must not call itself. `return` is its last
  statement.
- `param f16 zoom = 1.5;` is a shader parameter: a value that the host may change at any time.
- A comment in the first line says what the shader shows.

## Types
`u32`, `i32`, `f16`, and fixed-point `q16_16` and `q8_24`. Nothing is converted by itself.

| Write | For |
| :--- | :--- |
| `i32(a)`, `i32.rnd(a)`, `i32.sat(a)`, `i32.rnd.sat(a)` | A conversion that rounds down or half up, and wraps or clamps |
| `u32.bits(a)` | The same bits as another type |
| `uniform f16 a = ...;` | A promise that `a` is the same for 8 neighboring pixels. The compiler checks it. Without `uniform`, it finds out by itself |

## Literals
| Type | Suffix |
| :--- | :--- |
| `u32`, `i32`, `f16` | `7_u32`, `255_i32`, `1.5_f16` |
| `q16_16` | `3.2_q16`, `3.2_q16.16` or `3.2_q16_16` |
| `q8_24` | `0.25_q8`, `0.25_q8.24` or `0.25_q8_24` |

- **Without a suffix,** a literal takes the type that is needed: `x * 1.5`. If nothing says which, it needs a suffix.
- **Constants without a type are exact:** `1.0 / 3.0` is a third, and `7 / 2` is 3.5. They are rounded once, to the
  nearest value of the type they get. A fraction as an integer and a value out of range are errors.

## Values that every function can read
| Name | Type | Meaning |
| :--- | :--- | :--- |
| `column`, `row` | `i32` | The pixel, counted from the top left |
| `width`, `height` | exact constant | Size of the image |
| `frame`, `buttons` | `u32` | Number of the image, and the buttons of the board |
| `time` | `q16_16` | Seconds |

## Operators and functions
Operators are those of C: `+ - * / % & | ^ ~ << >>`, and the assignments `=`, `+=`, `++` and so on as statements.

| Function | Result |
| :--- | :--- |
| `min(a, b)`, `max(a, b)`, `clamp(a, low, high)`, `abs(a)` | For every type |
| `floor(a)`, `fract(a)` | For `f16` and fixed-point |
| `sin(a)`, `cos(a)`, `sqrt(a)`, `rcp(a)`, `rsq(a)` | `f16`. `rcp` is 1 / a and `rsq` is 1 / sqrt(a) |
| `mix(a, b, t)`, `fma(a, b, c)` | `f16`: from `a` to `b`, and `a * b + c` rounded once |
| `q8_24.mul(a, b)`, `i32.fma.rnd(a, b, c)` | Fixed-point with mixed formats. The name says the type of the result |
| `rgb8(r, g, b)` | A color from three `i32`, cut off at 0 and 255 |
| `phase(speed)`, `wave(speed, size, middle, turn)` | Values that change with the time |
| `levels(r, g, b)`, `rainbow(a)`, `palette(a, r, g, b)` | Colors from `f16` |

The last two rows are written in the language itself: [`prelude.pcc`](prelude.pcc).

## Where it differs from C
| Topic | Rule |
| :--- | :--- |
| `sin`, `cos` | Take turns, not radians: `sin(0.25)` is 1 |
| `i32(a)` | Rounds down: `i32(-0.5_f16)` is -1 |
| `7 / 2` | Is 3.5, because constants are exact. `floor(7 / 2)` is 3 |
| `a / b` | `f16`, rounded twice, or `u32` by a constant. There is no divider for anything else |
| `a % b` | Only `u32` by a power of 2 |
| `a * b + c` | May be rounded once, as one `FMA`. `fma` always is |
| Fixed-point `a * b` | Rounds half up. `T.mul` rounds down without `.rnd` |
| `a << b` | Uses the low 5 bits of `b` |

## How the compiler is tested
`tests/test_lang.py` compares three things on every bit: the compiled program in the simulator, an interpreter that knows
nothing of warps and registers, and the same shader written by hand. Random programs do the first two for operators in
combinations that nobody would write.
