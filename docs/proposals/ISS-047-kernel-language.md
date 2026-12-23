# Proposal: a kernel language and its compiler

Issue: ISS-047
Status: approved as DEC-086, with all recommendations. The names in choice 7 are provisional.

Kernels are written today as Python functions that emit one instruction per line. The author picks registers, converts
types, saves `EXEC` and decides what runs once per row. This proposal adds a small language that does this work, and a
compiler from it to the `Program` of `sim/asm.py`.

```c
// The same picture as `plasma` in shader/gallery.py
pixel u32 plasma(f16 x, f16 y) {
    f16 distance = sqrt(x*x + y*y);
    f16 wave = sin(x * 1.5 + phase(0.17))
             + sin(y * 1.25 + phase(0.11))
             + sin(distance * -3.0 + phase(0.31));
    return rainbow(wave * 0.25 + phase(0.05));
}
```

**Why not GLSL, WGSL or C:** the ISA has no `f32`, so existing sources would not compile unchanged. A standard language
would bring only its syntax, and its rules for numbers would be wrong here.

**Scope of the first version:** pixel shaders for the shader unit (DEC-081). Buffers, `LDS`, atomics and barriers come
later (part F). No instruction is added or changed (DEC-071).

## Part A: the language

### A.1 Types
| Type | Meaning |
| :--- | :--- |
| `u32`, `i32` | Integers. They wrap |
| `q16_16`, `q8_24` | Fixed-point, spelled as in the assembler |
| `f16` | Half precision, with the number rules of ISA-071 |
| `bool` | The result of a comparison: a predicate if it is varying, an sGPR that is 0 or not if it is uniform |
| `vec2`, `vec3`, `vec4` | Short vectors of `f16`. Operators work on each element. `.x`, `.yz` and so on select elements |

- **No implicit conversion** between types. `f16 a = 1;` is fine, because a literal without a suffix has no type of its
  own yet (A.2).
- **Conversions** follow the suffixes of the assembler: `i32(a)`, `i32.rnd(a)`, `i32.sat(a)`, `i32.rnd.sat(a)`.
  `u32.bits(a)` reads the bits unchanged.
- **Short vectors** use one register per element at first, so they are not the `f16x2` of the ISA, which is two halves of
  one register. Packing them that way is a later optimization that changes no source.

### A.2 Literals
A suffix gives a literal its type. The user asked for this on 2026-12-23.

| Type | Suffix | Example |
| :--- | :--- | :--- |
| `u32`, `i32` | `_u32`, `_i32` | `255_i32`, `0xFF00_u32` |
| `f16` | `_f16` | `1.5_f16`, `1e-3_f16` |
| `q16_16` | `_q16`, or in full `_q16.16` or `_q16_16` | `3.2_q16` |
| `q8_24` | `_q8`, or in full `_q8.24` or `_q8_24` | `0.25_q8` |

- **With a suffix,** the type is fixed. `f16 a = 1.5_q16;` is an error, like any other mix of types.
- **Without one,** a literal takes the type of its context: the variable, the argument, or the other side of an operator.
  `x * 1.5` needs no suffix.
- **Without a context,** as in `u32.bits(1.5)`, a missing suffix is an error. There is no default type to remember. The
  factors of `T.mul` and `T.fma` are such a place, because their formats may differ.
- **Constants without a type are exact** until they get one: `1.0 / 3.0` is a third, and `width` and `height` are such
  constants. So `7 / 2` is 3.5 and not 3 as in C. `floor(7 / 2)` is 3.
- **Rounding:** the exact decimal value is rounded once, to the nearest value of the type. A value out of range is an
  error, and so are a fraction in an integer (`1.5_i32`) and a value that is not 0 but would become 0.
- **A minus sign** in front counts for the range, so `-128_q8` is legal although `128_q8` is not.
- **A suffix never reinterprets bits.** `0x3C00_f16` is 15360. The number with these bits is `f16.bits(0x3C00_u32)`.
- `_` does not group digits, and the suffixes of C, such as `1.5f` and `1u`, are errors that name the right one.

Suffixes also choose between formats. A color channel `c` in `q8_24` becomes 0 to 255 with one `FMA`:

```c
i32 level = i32.mul.rnd(c, 255_i32);   // 255 as q8_24 would be out of range
```

### A.3 Uniform and varying
A value without a qualifier is **inferred**: it is uniform if the compiler can prove it, and otherwise varying. Writing
`uniform` before a declaration is a promise that the compiler checks:

```c
uniform f16 speed = y * 2.0;   // fine: y is the same for the whole row
uniform f16 wrong = x * 2.0;   // error: x is varying
```

This differs from ISPC, where a missing qualifier means `varying`. There, a forgotten `uniform` only makes a program
slower, and nobody notices.

A variable that is assigned under a varying condition becomes varying. So does a loop counter that is used after a loop
that lanes leave at different times. Inside the loop it stays uniform.

### A.4 Inputs and output
- **Entry:** `pixel u32 name(f16 x, f16 y)` returns the color in the byte order of `PACK.rgb8`. `x` and `y` are those of
  `shader/toy.py`: 0 in the middle, and the image is 1 high.
- **Built-in values:** `column`, `row`, `width`, `height`, `frame`, `time` (`q16_16`, in seconds) and `buttons`.
- **Shader parameters:** `param f16 zoom = 1.5;` takes the next word of `CONST` after the first 8. The host sets it by
  name. There is room for 56.

### A.5 Statements and functions
- `if`, `else`, `for`, `while`, `do`, `break`, `continue`, `return` and blocks, as in C. There is no `goto` or `switch`.
- Every function is inlined. Recursion is an error, because there is no stack (`LOCAL` is reserved, ARCH-040).
- Reading a variable that some path did not set is an error at compile time. The simulator would report poison (SIM-002).
- There are no pointers, and no arrays in the first version.

### A.6 Operators
Precedence and grouping are those of C. Both sides must have the same type, except where the table says otherwise.

| Operator | Types | Instructions |
| :--- | :--- | :--- |
| `a + b`, `a - b` | All numbers | `ADD`, `SUB` |
| `a * b` | Integers | `MUL` |
| | `f16` | `FMA.f16` with `sr_zero`, or with the sum around it |
| | Fixed-point, or one side `i32` | `FMA.rnd`, with `S` from the formats (ISA-060) |
| `a / b` | `f16`; `u32` by a constant | `SFU.rcp` and `FMA`; `SHR` or `MULHI` |
| `a % b` | `u32` by a power of 2 | `AND` |
| `-a` | `i32`, fixed-point, `f16` | `SUB` from `sr_zero` |
| `& \| ^ ~` | Integers | `AND`, `OR`, `XOR` |
| `<< >>` | Integers; the right side is an integer of either type | `SHL`, `SHR`. `>>` on `i32` keeps the sign |
| `== != < <= > >=` | All numbers | `CMP`, or the uniform forms of part B |
| `&& \|\| !` | `bool` | `PLOG`, or an inverted guard. As in C, the right side has no effect if the left one decides |
| `c ? a : b` | Any type | `SEL`, or a branch if `c` is uniform |
| `=`, `+=` and so on, `++`, `--` | As above | Statements only, not inside an expression |

The full grammar is written with the parser, in L1.

### A.7 Built-in functions
| Group | Functions |
| :--- | :--- |
| One instruction | `min`, `max`, `rcp`, `rsq`, `sin`, `cos`, `fma(a, b, c)`, `rgb8(r, g, b)` |
| A few instructions | `abs`, `clamp`, `sqrt`, `floor`, `fract`, `mix`, `dot`, `length`, `normalize` |
| Fixed-point with mixed formats | `T.mul(a, b)`, `T.fma(a, b, c)`, also with `.rnd` and `.sat`. `T` is the type of the result |
| From `shader/toy.py` | `phase`, `wave`, `rainbow`, `levels`, written in the language itself |

### A.8 Where it differs from C
These need to be prominent in the documentation, because they would surprise a C programmer:

| Topic | Rule | Reason |
| :--- | :--- | :--- |
| `i32(a)` from a fraction | Rounds down: `i32(-0.5)` is -1. C gives 0 | `CVT` (ISA-062, ISA-073) |
| `sin`, `cos` | Angles are in turns: `sin(0.25)` is 1 | `SFU` (ISA-074) |
| `a / b` | `f16`: `a * rcp(b)`, rounded twice. `u32`: only by a constant. Other types: an error | There is no divider |
| `a * b + c` in one expression | May be rounded once, as one `FMA`. `fma` guarantees it | As `FP_CONTRACT` in C |
| Fixed-point `a * b` | Both have the same type, or one is `i32`. Rounds half up. `T.mul` and `T.fma` do exactly what their suffix says, so without `.rnd` they round down | `FMA.rnd` costs the same as `FMA` |
| `-a` for `f16` | Is `0 - a`, so the result is never `-0.0` | There is no negation |
| `!(a < b)` for `f16` | Is not `a >= b` if one is NaN, as in C | ISA-072 |
| `a << b` | Uses the low 5 bits of `b` | ISA-023 |

## Part B: from control flow to `EXEC`
Conditions are uniform or varying, and that decides everything:

| Source | Uniform condition | Varying condition |
| :--- | :--- | :--- |
| `if`, `else` | `BRA.z` and `BRA` | `SAVEXEC s, p, .else`, `SETEXEC.xor s, .end`, `SETEXEC s` (ARCH-030) |
| Short `if` without loads or loops | | Guards or `SEL`, without touching `EXEC` |
| Loop condition | `BRA.nz` | `SAVEXEC t, p, .done` narrows `EXEC` for the rest of the loop. `SETEXEC s` after the loop restores it |
| `a ? b : c` | `BRA`, because `SEL` cannot write an `sGPR` | `SEL` |

**Uniform comparisons need care,** because `CMP` is always a vector instruction and `BRA` tests a register for 0:
- **Integers and fixed-point:** `MAX s, a, b` and `SUB s, s, a` leave a value that is 0 unless `a < b`. Both are scalar.
  `SUB` alone does the same for `==` and `!=`. This was tried on the simulator for all four types at the limits of their
  ranges.
- **`f16`:** `CMP`, `VOTE.any` and `BRA.nz`.
- **Loops with a known number of rounds** test their counter with `!=`, if it cannot jump over the limit. That needs
  only `SUB` and `BRA.nz`.

**`break`, `continue` and `return` below a varying condition.** Each enclosing `if`, loop round, loop and function has an
sGPR with the lanes that it will restore. The lanes that leave are taken out of all of them, up to the construct they
leave:

```text
XOR.u32 s_if, s_if, sr_exec      // one for each construct that is left
XOR.u32 s_round, s_round, sr_exec
SETEXEC sr_zero, .end_of_if      // no lane is left here
```

At its end, each construct restores what remains and branches onward if that is 0: `SETEXEC s_if, .end_of_round`. A
loop round or a function needs its sGPR only if some lanes leave it early. This was tried by hand on the simulator with
one loop that had all three, nested in uniform and varying conditions. All 8 lanes gave the result of the same loop in
Python.

`EXIT` and `BAR` need the full `EXEC` (ARCH-032, ARCH-043). A `SAVEXEC s, p0` at the start provides the mask that restores
it, which the static checker also recognizes (ISA-085).

## Part C: the compiler
It is written in Python, without new dependencies, and has these steps:

| Step | Work |
| :--- | :--- |
| 1. Parse | Hand-written recursive descent. Errors show file, line, column and the source line |
| 2. Check | Types, literals, initialization. Inlines all functions |
| 3. Build the IR | Values with one definition each (SSA). Loops and `if` stay nested blocks, so no pass has to find them again. `f16` products and sums become `FMA` here, so no later step changes a result |
| 4. Uniformity | Marks each value as uniform or varying, and each condition too |
| 5. Optimize | Constants, common subexpressions, dead code, short `if`, and moving work out of loops |
| 6. Select and order | Instructions, with inline constants (ISA-012) and the scalar form for uniform values |
| 7. Allocate registers | See below |
| 8. Emit | Lines for `sim.asm.Program`. `check_types` and the encoder then check the result |

**Work per row.** The compiler makes the loop over the row that `Toy.draw` makes today (DEC-082). Whatever does not
depend on `x` moves in front of it, by the same step that empties any other loop. This replaces `with t.setup():`.

**Register allocation:**
- **Limits:** 64 vGPRs, so that 8 warps fit (`VGPR_POOL_PER_LANE / MAX_WARPS`), 64 sGPRs and 7 predicates. If there are
  more conditions than predicates, some are kept as 0 or 1 in a vGPR. Running out of vGPRs or sGPRs is an error that
  names a source line.
- **vGPRs and predicates** are written only in active lanes. So the two sides of a varying `if` may use the same
  registers, and lanes that left a loop keep their values while others go on. The compiler follows the way of each
  lane here, and the way of the warp for sGPRs. In `ball` this saves 7 vGPRs and 5% of the cycles.
- **sGPRs** have no lanes. Both sides of a varying `if` run one after the other, so for sGPRs the `else` side follows
  the `then` side. Treating them like vGPRs would destroy values without any warning from the simulator.
- **sGPRs are scarce:** `ball` uses 56 of 64 by hand. Under pressure, the compiler loads constants again with `MOVI` next
  to their use, which costs 1 cycle for 8 pixels.

**The static checker rejects some correct programs.** A register holds an `f16` and is free again. Then it holds an `i32`
inside a varying `if`, with another `if` nested between its write and its use. The checker assumes that the old `f16`
may still be there (ISA-085), and reports a wrong type. Options:
1. Never reuse a vGPR for a value of another type. `u32` and `i32` count as different here. Recommended for the start:
   it keeps the checker independent, and shaders use at most 20 of the 64 vGPRs today.
2. Write a bitcast (ISA-084) on every operand. This would turn the checker off for compiled code.
3. Make the checker follow which lanes a write reaches. This is the best result and the most work, and can come later.

**Two traps for the instruction selection,** both seen on the simulator:
- An `f16` result leaves the high half unwritten, so a copy or `abs` with `OR.u32` or `AND.u32` reads poison. Copies use
  `SEL.f16` with `p0`, or `UNPACK.u16` for an sGPR. `MAX.f16 s, a, a` is no copy, because it turns subnormal numbers
  into 0. `abs` takes `SUB` and `MAX`.
- `sqrt(a)` is `a * rsq(a)`, which is NaN at 0. A `MAX` with 0 repairs it, as in `Toy.length`.

## Part D: how it fits in
- **Files:** the compiler in `lang/`, its shaders as `shader/*.pcc`, and `lang/prelude.pcc` for the functions written in
  the language.
- **`just shader FILE.pcc`** draws a file, with the simulator or on the board. A compiled shader has the same `program`
  method and `parameters` as `Shader`, so `shader/unit.py`, `shader/board.py` and the RTL do not change.
- **`just compile FILE.pcc`** prints the instructions next to their source lines, with registers used and a list of what
  runs per row and per pixel.
- **The Python DSL stays.** It is the way to write tests, stress kernels and anything that needs exact instructions.

## Part E: how we know it works
1. **Same result.** An interpreter runs the IR one thread at a time, with the arithmetic of `sim/f16.py`. It knows
   nothing of warps, `EXEC` or registers. It runs the IR before and after step 5, and both results must equal that of
   the compiled program, bit for bit. Random programs test this with nested control flow.
2. **Same picture.** All six shaders are written in the language. Their images are compared with the hand-written ones.
   The low bits of `f16` may differ, because the authors chose other products for `FMA` and another order of sums. So
   each channel may be off by a small limit that is fixed when the first images exist.
3. **As fast.** At most 10% more estimated cycles than by hand, for each shader:

| Shader | Instructions | vGPRs | sGPRs | Estimated cycles, `four_lanes` |
| :--- | ---: | ---: | ---: | ---: |
| `gradient` | 32 | 4 | 14 | 142,336 |
| `plasma` | 82 | 11 | 32 | 600,808 |
| `blobs` | 126 | 10 | 49 | 690,124 |
| `julia` | 79 | 14 | 32 | 1,018,132 |
| `ball` | 166 | 19 | 56 | 1,145,354 |
| `lattice` | 115 | 20 | 43 | 7,759,390 |

Measured on 2026-12-23 at `a5b528c`: one image of 320 × 240 pixels, image 60 at 1.0 s (SIM-014).

### Milestones
| Milestone | Content | Proven by |
| :---: | :--- | :--- |
| L1 | Parser, types, straight-line code, `FMA`, simple allocation, the interpreter | `gradient`, `plasma` |
| L2 | Work per row, common subexpressions. Done with L1, because both are simple without control flow | `plasma` and `blobs` within 10% |
| L3 | `if`, loops, `break`, `continue`, `return`, and the random programs | `julia`, `ball`, `lattice` |
| L4 | Short `if`, reloading of constants, vectors, `just compile` | All six within 10%, and on the board |
| L5 | General kernels (part F) | `matmul`, `histogram` and `sobel` within 10% |
| L6 | Added after the approval: two `f16` in one instruction (part F), regrouped sums, order of instructions | Fewer estimated cycles than without, for each program |

## Part F: later
- **General kernels** (done, `lang/README.md` has the rules): `kernel void blur(global u32 *in, ...)`, `shared` arrays in `LDS`, `atomic_add`, `barrier()`. A
  barrier below a varying condition is an error. `kernel`, `global`, `shared` and `barrier` are reserved words from the
  start.
- **Values of other lanes** (`SHFL`), for derivatives. It reads inactive lanes, so it breaks the rule for vGPRs above and
  needs one of its own.
- **Packing** two `f16` into one register, for `f16x2` arithmetic (done in L6).
- **Tables** in `CONST`.
- **Source lines in the trace report.**

Anything the compiler finds missing in the ISA becomes an issue with numbers, as in ISS-038. Two candidates are
known: an `f16` comparison that writes an sGPR, and an absolute value.

## Choices
1. **Inferred uniformity, with `uniform` as a checked promise (A.3).** Recommended. The alternative is ISPC's rule, where
   no qualifier means varying.
2. **`sin` and `cos` in turns (A.8).** Recommended, because a conversion from radians costs an instruction and
   precision. Other names, such as `sin_turns`, would be clearer to newcomers.
3. **No order of `f16` sums other than the written one.** Recommended. Only `FMA` may change a result.
4. **`*` on fixed-point rounds half up (A.8).** Recommended. `lattice` rounds down in one place, and `T.mul` or `T.fma`
   can still do that.
5. **No vGPR is reused for another type (part C).** Recommended for the start, instead of bitcasts everywhere or a better
   checker.
6. **The bar of 10% (part E).** Tests would use small images, because the estimates above took minutes.
7. **Names:** `.pcc` for files and `lang/` for the compiler. The language has no name yet.
