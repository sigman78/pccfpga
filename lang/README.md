# Kernel Language

A small language with a syntax like C, for pixel shaders on the shader unit and for general kernels (DEC-087). The
compiler picks instructions and registers, and finds out what has to run only once for 8 threads.

**Status:** both work in the simulator, in simulation of the RTL and on the board.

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
just run plasma --time 3                         draw one image with the simulator
just run plasma --board /dev/ttyUSB0             run it on the board
just run my/own.pcc                              the same for any other file
just compile plasma                              show its instructions, next to the source
just compile histogram                           the same for each kernel of a file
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
const BINS = 256;
const PIXELS = 1024;  // for each workgroup

// The threads of a workgroup share its pixels, and then the bins.
kernel(8, 8) void count(global u8 pixels[_, PIXELS], global u32 bins[BINS]) {
    shared u32 mine[BINS];
    for (n in share(0..<BINS)) mine[n] = 0;
    barrier();
    for (value in share(pixels[workgroup_x])) atomic_add(mine[value], 1);
    barrier();
    for (n, number in share(mine)) atomic_add(bins[n], number);
}
```

- **A file** holds one or more functions `kernel void name(...)`, and other functions as above. Those may be `void` too.
- **`kernel(8, 8)`** says the width and height of a workgroup, as constants. Then a launch with another size is an error, and
  `workgroup_width` and `workgroup_height` are constants too. Without it, the host may choose any size. A kernel needs it
  for `share`, and should have it if its numbers are right for one size only.
  With a width of 8, 16, 32 or 64, every warp is inside of one row. Then `row` and `thread_y` are uniform, and what depends
  only on them needs one scalar instruction or load for a warp. `matmul` takes a quarter less time with it.
- **Parameters** are the words that the host passes, in this order: arrays as `global T name[...]`, and single numbers.
  A number is the same for all threads.
- **`shared T name[N];`** is an array in `LDS` that a workgroup shares. It stands in the kernel itself, and its lengths
  are constants. It holds nothing at the start.
- **Elements** are `u32`, `i32`, `q16`, `q24`, `f16`, and `u16`, `i16`, `u8`, `i8`. The last four are read as `u32`
  or `i32`, and only their low bits are written.
- **An array is no value.** It can be passed to a function, but there is no arithmetic with pointers.
- **`atomic_add(a[i], b)`** adds to a `u32` or `i32`, and gives the old value.
- **`barrier()`** waits for all threads of the workgroup. All of them must get there, so it is an error below a varying
  condition, or after some threads may have left with `return` or `break`.
- **The compiler checks an index that is a number or a constant without a type.** The simulator can check all others:
  with `Host(check_arrays=True)`, or `just stress NAME --check-arrays`, an access outside of its own array stops the launch,
  with the line, the array and the element (SIM-017). Without it, only an access outside of all buffers does. The hardware notices it only
  for `shared` arrays, at the end of the workgroup's `LDS` (ARCH-052).

| Values that every function can read | Meaning |
| :--- | :--- |
| `column`, `row` | Position of the thread in the whole grid |
| `thread_x`, `thread_y`, `thread` | Position in its workgroup, and its number there |
| `pixel`, `thread_pixel` | `ivec2(column, row)` and `ivec2(thread_x, thread_y)` |
| `workgroup_x`, `workgroup_y` | Position of the workgroup in the grid |
| `workgroup_width`, `workgroup_height` | Size of a workgroup in threads |

All others are `i32`. Python launches a kernel like one written by hand:

```python
count = CompiledKernel.load(Path("programs/kernels/histogram.pcc"), "count")
host.launch(count, [pixels, bins], (8, 8), (4, 1), lds=count.lds_bytes)
```

### Loops
```c
for (n in 0..<count) { }             // 0 to count - 1, and nothing if count is 0 or less
for (y in top..=bottom) { }          // top to bottom, with both
for (u32 n in 0..<count) { }         // with a type
for (bits in 0..<8 step 2) { }       // 0, 2, 4, 6
for (key in keys) { }                // the elements of an array
for (n, key in keys) { }             // with their numbers
for (value in matrix[row]) { }       // the elements of a row
```

- **The dots say what happens to the end:** `..<` leaves it out, and `..=` includes it. `..` alone is an error.
- **A range only counts up,** so `5..<3` is an error, and its step is a constant above 0.
- **The type is optional.** Without it, a counter has the type of the limits, or `i32` if they are constants without one.
- **The limits and the array are found once,** before the first round. Nothing can assign to the counter, which ends with the
  loop.
- **A counter never wraps around,** not even close to the largest number. If a step above 1 meets an end that is unknown or that
  close, each round takes one more instruction for it. `..=` cannot include the largest number of its type: as a constant that is
  an error, and at run time the loop has no rounds.
- **An element that is a number is a copy,** read once at the start of a round. It cannot be changed: a write goes to
  `keys[n]`. A record or a row is a place, so `shape.x = 1` writes to memory.
- **A loop over a table** of constants is [written out](#tables), and its names are constants.
- **An array needs a known length,** and one that takes positions has no loop of its own.
- **They cost nothing:** the instructions are those of the same loop by hand.
- **`while` and `do`** work as in C, and do what a range cannot: `i32 n = 9; while (n >= 0) { ...; n--; }` counts down. There
  is no `for (...; ...; ...)`. `continue` in a `while` goes straight to the condition, so it leaves out a step at the end.

### Sharing a loop
```c
for (n in share(0..<count)) { }      // each number goes to one thread of the workgroup
for (n, x in share(mine)) { }        // the same for the elements of an array
for (x in share_x(0..<16)) { }       // to one column of threads
for (y in share_y(0..<16)) { }       // to one row of threads
```

- **Thread `t` of `T`** gets the numbers `t`, `t + T`, `t + 2 * T` and so on of the range. `share` counts all threads of the
  workgroup, `share_x` those of a row and `share_y` those of a column.
- **The kernel must say its size,** and all threads must see the same range. Nothing checks that: if the limits differ between
  threads, some numbers are left out or come twice.
- **All threads have equally many rounds** if the range is constant and divides evenly. Then `barrier()` is allowed inside.

### Lengths and rows
```c
kernel void multiply(global q24 a[rows, columns], global q16 b[_, columns], global u16 list[],
                     global q16 weights[5], i32 rows, i32 columns)
```

- **The lengths stand in the declaration.** Each is an expression of constants and of any parameters of the same function,
  with the values that they have at its start. It cannot read memory.
- **`[]` is an unknown length,** and `[_, columns]` an unknown number of rows. Only the first length can be unknown, because
  the others say where a row starts.
- **`a[y, x]` is an element,** and the compiler computes `y * columns + x`. That costs no more than by hand: rows next to each
  other share the product. `a[y]` is a row. It can be passed to a function that takes an array with one length less.
- **`a.length`** is the first length, and `a[0].length` that of a row.
- **A declared length is a promise of the host.** With `check_arrays`, the simulator refuses a launch with a smaller buffer. The
  board does not look at it. An index that is a number, or a constant without a type, must not be negative, and must fit if the length is
  constant too. Any other index may still leave its row inside of the array: `a[y, columns]` is the start of the next row.
- **A function may declare lengths too.** The lengths of rows must be those of the array that it gets, and so must the
  length of a single row. For a whole array, only two constants are compared. Then the function goes on with its own.
- **There are no pointers.** `global T *name` is an error, and `global T name[]` says the same.

### Images
```c
kernel void smooth(global u32 before[ivec2(width, height)], global u32 after[ivec2(width, _)],
                   i32 width, i32 height) {
    ivec2 right = min(pixel + ivec2(1, 0), ivec2(width, height) - 1);
    after[pixel] = before[pixel] / 2 + before[right] / 2;
}
```

- **An array with `[ivec2(width, height)]`** takes a position and nothing else: `image[p]`. So nobody has to know the order of
  its indexes, and `image[y, x]` is an error. `x` comes first, as in all vectors.
- **An unknown height** is `_`. The width must be known.
- **In memory** it is the same as `[height, width]`. In Python, the array is `image[y, x]`.
- **Lists and matrices** keep numbers, with the outer one first: `bins[bin, n]` and `matrix[row, column]`.

### Records
```c
struct Edge { i32 a; i32 b; i32 c; };

struct Triangle {
    Edge edges[3];
    u32 color;
};

i32 distance(global Edge edge, i32 x, i32 y) { return edge.a * x + edge.b * y + edge.c; }

kernel void draw(global Triangle triangles[count], global u32 image[], i32 count) {
    i32 n = column;
    if (n < count && distance(triangles[n].edges[0], n, 0) >= 0) image[n] = triangles[n].color;
}
```

- **`struct`** names the fields of a record. It stands outside of functions, also in an included file. A field has the type
  of an element or is a record itself, and it may be an array whose lengths are constants. In a record that is only a value, it
  may also be a vector or a `bool`. Each field has its own type in front: `i32 a, b;` is an error.
- **With `global` or `shared`, a record is a place in memory.** Its fields are read and written on
  their own.
- **A parameter without `[]`** takes a single record, such as `triangles[n].edges[0]`. From the host it is an address.
- **In memory,** the fields follow each other in their order, as in C. Each starts at a multiple of its own size, and the
  size of a record is a multiple of its largest element's. In Python, `np.dtype([...], align=True)` is the same.
- **A path costs no more than an offset by hand.** Fields and constant indexes become a part of the instruction.

### Kernels that launch kernels
```c
struct Pass { u32 bins; u32 count; };  // the parameters of `add`, in their order

kernel(64, 1) void add(global u32 bins[], u32 count) { ... }

kernel(8, 1) void next(global u32 found[1], global Pass pass) {
    u32 count = found[0];
    pass.count = count;
    if (count != 0) launch add[(count + 63) >> 6, 1](pass);
}
```

- **`launch kernel[width, height](record);`** hands a launch to the command processor and does not wait (ISA-077). It runs after
  this launch has ended, and before the next one of the host. So it sees all that this one writes, also after `launch`.
- **The kernel** is one of the same file, and may be the one that launches. A pixel shader cannot launch.
- **The grid** counts workgroups, as in Python. A side is `u32` or `i32`, from 0 to 4095, and a grid with a 0 does nothing. The
  compiler checks constants only: a larger width at run time runs into the height.
- **The record** is one in `global` memory, with a word for each parameter: the address of an array as `u32`, and numbers with
  their own type. A `bool` or `f16` takes a `u32`. The compiler compares the number of words and their types. A kernel must not
  write the record from which it got its own parameters, so a chain of launches takes turns with two of them.
- **`address(place)`** is the address of an array, a record or an element in `global` memory, as `u32`. A kernel can fill a record with
  it: `pass.bins = address(bins);`. A file with a function of its own named `address` uses that one.
- **Each warp launches once** if at least one of its threads gets there. `if (thread == 0) launch ...` launches once for
  a workgroup, and `if (column == 0 && row == 0) launch ...` once for the grid. The grid and the record must be the same for all
  threads of a warp, or it is an error.
- **The launches of a warp keep the order of the program**: `if` before `else`, and one round of a loop after the other. Those of
  different warps may mix in any order (ARCH-054).
- **32 launches may wait.** One more is a fault, so launch one large grid and not many small ones.
- **`launch` is an ordinary name** everywhere else.

The number of a kernel is its place in the file, so the table needs all kernels of the file in this order. `load_all` gives them so,
and `Host.work` and `Program` refuse another order:

```python
kernels = CompiledKernel.load_all(Path("programs/kernels/search.pcc"))
table = [TableKernel(k, k.size, len(k.arguments), k.lds_bytes) for k in kernels]
host.work(table, [LaunchEntry(0, (1, 1), address_of_the_arguments)])
```

`programs/kernels/search.pcc` is a complete example.

### Records as values
```c
struct Sea { vec2 at; vec2 slope; f16 height; };

Sea add_wave(Sea sea, vec2 to, f16 size) {
    f16 turns = dot(sea.at, to);
    sea.slope += cos(turns) * size * to;
    sea.height += sin(turns) * size;
    return sea;                              // the caller keeps its own, if it does not assign this
}

Sea sea = { vec2(x, y), vec2(0.0), 0.0 };    // all fields, in their order
sea = add_wave(sea, vec2(3.0, 1.0), 0.2);
sea.at.x += 0.5;
```

- **Without `global` or `shared`,** a record is a value. Variables, parameters, results and constants can be one.
- **`{ a, b, c }` makes one** where something says which record it is: a variable, a parameter, a result, or a field around it. All
  fields must be there. It can also be a side of [`if` or `match`](#choosing-a-value).
- **A record is copied as a whole** with `=`, and chosen with `if` or `match`. There are no operators for whole records.
- **They cost nothing.** Each field is a value of its own, as in a vector. What nobody reads is not computed, and some
  fields may be the same for 8 threads while others are not. `uniform` in front of a record promises it for all fields.
- **Memory and values do not mix.** `Edge edge = edges[n]` is an error: read the fields that are needed, such as
  `{ edges[n].a, edges[n].b, 0 }`. A record with an array or with a small field, such as `u8`, exists only in memory, and one
  with a vector or a `bool` only as a value. The host cannot pass a record as a value.

## Types
`u32`, `i32`, `f16`, fixed-point `q16` and `q24` with 16 and 24 bits behind the point, and `bool`. The hardware knows no fixed-point (DEC-095): the
compiler turns these two into `i32` and chooses the shifts. Nothing is converted by itself: write `a != 0` for a
condition, and `if (c) 1 else 0` for a number.

| Write | For |
| :--- | :--- |
| `i32(a)`, `i32.rnd(a)` | A conversion that rounds down or half up. From `f16`, it clamps to the limits of the type. Between the others, it wraps |
| `u32.bits(a)` | The same bits as another type |
| `uniform f16 a = ...;` | A promise that `a` is the same for 8 neighboring pixels. The compiler checks it. Without `uniform`, it finds out by itself and makes the same program, so a variable seldom needs it. In front of a [parameter](#functions-and-other-files), it stops a call that would be slow |

## Vectors
`vec2`, `vec3` and `vec4` hold 2 to 4 `f16`, and `ivec2` holds 2 `i32`:

```c
vec3 normal = normalize(from - center);
f16 shade = max(dot(normal, light), 0.0);
vec2 floor_xz = to.xz * s + from.xz;
color.r += 0.5;
```

- **Make one** with `vec3(x, y, 1.0)`, `vec3(a.xy, 1.0)`, or `vec3(0.0)` for the same number three times.
- **Elements** are `.xyzw` or `.rgba`, one or more in any order. An assignment can change some of them.
- **`+ - * /` and the functions for `f16`** work on each element. A single number goes with every element: `v * 2.0`.
- **`ivec2`** holds two `i32`, for positions. It has `.x` and `.y`, and works with the operators and functions for `i32`:
  `clamp(p + ivec2(1, 0), 0, 63)`. There is no comparison of whole vectors.
- **They cost nothing.** Each element is a value of its own, and those that nobody reads are not computed. A loop that assigns
  `a.x` leaves `a.y` uniform if it was.

## Control flow
`if`, `else`, `while`, `do`, `break`, `continue` and `return` work as in C, and `for` runs over ranges and arrays. All of
them work when neighboring pixels go different ways:

```c
u32 count = 0;
while (count < 32) {
    q24 xx = zx * zx;
    q24 yy = zy * zy;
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

### Choosing a value
```c
f16 up = if (tall) 1.7 else 3.4;

vec3 paint = match (face) { LEFT => RED, RIGHT => GREEN, else => WHITE };

i32 axis = match {                       // the first condition that is true
    side < FLOOR => 0,
    side == FLOOR || front => 1,
    else => 2,
};

Box on = match (body) { 0 => ROOM, 1 => { middle, 1.0, 0.0, size }, else => BOXES[1] };
```

- **`if (a) b else c`** is one of two values. Neither of them can be such an `if` again: for more than two, there is `match`.
  As a part of a larger value it needs `( )`, as in `x - (if (a) 1.0 else 0.0)`.
- **`match (value) { ... }`** compares with `==`, from the first case to the last. The value is computed once. Two cases with
  the same number are an error.
- **`match { ... }`** has a condition in each case.
- **`else` is required,** and comes last in a `match`. So there always is a value.
- **All values have one type.** It can also be a vector or a record, where `{ }` works as usual.
- **They choose values, not statements.** For those, there is the other `if`.
- **`a ? b : c`** is an error that names the new forms.
- **What they cost:** a `match` is the same program as an `if` in each `else` of the one before. All values are
  [computed](#where-it-differs-from-c), unless one uses memory. Look at the listing if a program must be short: a `match` between
  whole vectors can need more instructions than one for each element that differs.

## Literals
| Type | Suffix |
| :--- | :--- |
| `u32`, `i32` | `7_u32`, `255_i32` |
| `f16`, `q16`, `q24` | `1.5_f16`, `3.2_q16`, `0.25_q24` |

- **Without a suffix,** a literal takes the type that is needed: `x * 1.5`. If nothing says which, it needs a suffix.
- **Constants without a type are exact:** `1.0 / 3.0` is a third, and `7 / 2` is 3.5. They are rounded once, to the
  nearest value of the type they get. A fraction as an integer and a value out of range are errors.

## Named constants
```c
const TILE = 16;                 // exact, like the literal 16: an i32, a u32 or an f16, as needed
const THREADS = TILE * 4;        // computed from other constants
const EMPTY = 0xFFFFFFFF_u32;    // a u32, from its literal
const q24 FASTEST = 4.0;         // a q24, because it says so
const vec3 TO_LIGHT = vec3(-0.48, 0.74, -0.47);
```

- **They stand** outside of functions, inside of them, or in an included file. Those outside may come in any order.
- **The value** can use literals, other constants, operators and the built-in functions, but no variable and no function
  of the program. In a pixel shader, it can also use `width` and `height`.
- **They cost nothing:** the program is the same as with the number in its place. The size of a `shared` array can be one.
- **Give a type** if a wrong use should be an error. Without one, a constant fits wherever its literal would.
- **By convention,** names are in upper case. Name sizes, strides, fields of a record and special values. A 2 or a 1 that
  is only arithmetic reads better as it is.
- **A variable or parameter with the same name** hides a constant that stands outside of the function.

### Tables
```c
struct Wave { f16 degrees; f16 count; f16 slope; };

const Wave WAVES[] = {
    { -65.0, 1.65, 0.175 },
    { -31.0, 2.13, 0.172 },
};
const f16 SIZES[WAVES.length] = { 0.5, 1.0 };

f16 height_of(vec2 at, const Wave wave) { return sin(dot(at, direction(wave.degrees)) * wave.count) * wave.slope; }

for (n, wave in WAVES) height += height_of(at, wave) * SIZES[n];
```

- **`const T NAME[] = { ... };`** is a table. Its rows are numbers, vectors or records, and each follows the rules of a constant. The
  number of rows is counted, or checked if it stands in `[ ]`. `NAME.length` is a constant.
- **A table is in no memory.** It exists only in the compiler, and each row costs as much as if it stood in its place.
- **A loop over a table is always written out,** however long it is, so a long table makes a long program. If it does not fit
  into the instruction memory, the error names the loop. In each round, the row and its number are constants. `break`, `continue`
  and `barrier()` work as in other loops.
- **A row must be known when the program is compiled:** `WAVES[1]`, or `WAVES[n]` with the counter of a loop with constant limits,
  which is then written out as well, up to 1024 rounds. For any other number, use an array from the host.
- **A row that is not there is an error,** unless constants alone show that the code never runs, as in
  `for (n in 0..<8) if (n < SIZES.length) use(SIZES[n]);`. A condition that threads decide does not count.
- **`const` in front of a parameter** demands an argument that is known when the program is compiled, such as a row. In the function
  it is a constant. That makes nothing faster, because constants are followed through calls anyway, but it finds mistakes.

## Functions and other files
```c
#include "shapes.pcc"      // next to this file
#include <texture.pcc>     // from the library, lang/library/

q16 half_of(q16 a) { return a * 0.5; }

kernel void draw(global u32 image[], global u32 bricks[]) {
    image[column] = bilinear(bricks, 0, 32, half_of(q16(column)), 0.25);
}
```

- **A function** can call any other of the program, also one that comes later. It may take arrays and vectors, and
  `uniform` in front of a parameter demands a value that is the same for all threads.
- **There is no call at run time.** The compiler puts the body of a function in the place of each call. So a small function
  costs nothing, a large one that is called often makes the program long, and a function must not call itself.
- **An included file** has only functions, constants and records, and may include others. Each file counts once, however
  often it is included.
- **Two functions must not have the same name,** in whatever files they are. Nor must two constants or two records.
- **Only what is called** ends up in the program. The compiler reports syntax errors in all of an included file, but other
  mistakes only in the functions that are used.
- **There is no other preprocessor:** no `#if`, and `const` instead of `#define`.

| Library | Functions |
| :--- | :--- |
| [`reciprocal.pcc`](library/reciprocal.pcc) | `rcp_q24`, `rcp_q16`: 1 / a with about 20 bits, where `rcp` has 11 |
| [`texture.pcc`](library/texture.pcc) | `bilinear`, `nearest`: the color of a texture at a point. `mix_colors(a, b, weight)`: a `u32` color between two others, for a `q16` weight from 0.0 to 1.0. `lit`: a color in the light |

`tests/test_lang_include.py` must test every function of the library.

## Values that every function of a pixel shader can read
| Name | Type | Meaning |
| :--- | :--- | :--- |
| `column`, `row` | `i32` | The pixel, counted from the top left |
| `width`, `height` | exact constant | Size of the image |
| `frame`, `buttons` | `u32` | Number of the image, and the buttons of the board |
| `time` | `q16` | Seconds |

## Operators and functions
Operators are those of C: `+ - * / % & | ^ ~ << >>`, `== != < <= > >=`, and `&& || !`. Assignments with
`=`, `+=`, `++` and so on are statements.

| Function | Result |
| :--- | :--- |
| `min(a, b)`, `max(a, b)`, `clamp(a, low, high)`, `abs(a)` | For every type |
| `floor(a)`, `fract(a)` | For `f16` and fixed-point |
| `sin(a)`, `cos(a)`, `sqrt(a)`, `rcp(a)`, `rsq(a)` | `f16`. `rcp` is 1 / a and `rsq` is 1 / sqrt(a) |
| `mix(a, b, t)`, `fma(a, b, c)` | `f16`: from `a` to `b`, and `a * b + c` rounded once |
| `q24.mul(a, b)`, `i32.fma.rnd(a, b, c)` | Fixed-point with mixed formats. The name says the type of the result |
| `dot(a, b)`, `length(a)`, `normalize(a)` | For vectors. `normalize` of a vector with length 0 is NaN |
| `rgb8(r, g, b)`, `rgba8(r, g, b, a)` | A color from `i32` between 0 and 255, or from `f16` between 0 and 1. Values outside are cut off |
| `unpack_rgb8(word)`, `unpack_rgba8(word)` | The channels of a color as a `vec3` or `vec4` between 0 and 1 |
| `pack_f16(a, b)`, `unpack_f16(word)` | Two `f16` in one word of memory, and back as a `vec2` |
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
| `if (c) a else b`, `match`, `a && b` | All sides are computed, unless one uses memory. This changes no result, and `i < n && a[i] > 0` never reads out of range |

## What the compiler does for speed
| Where | What |
| :--- | :--- |
| Everywhere | Computes equal values once, drops what nobody reads, and does once for 8 threads what is the same for all of them |
| Loops | Moves what does not change in front of the loop. Writes out up to 8 short rounds. Lets a pointer follow the counter. Adds a constant in each round instead of computing something like `y + q16(4 * n)` again. Counts down to 0 if nothing else in the loop reads the counter |
| Sums | Forms `FMA`, also for a difference if only a uniform value or a constant has to be negated for it. For integers, any product or `x << n` will do that nothing else needs, wherever it was computed. Adds the fixed and uniform parts of an integer or fixed-point sum first |
| Constants | Writes them into the instruction that reads them, if they fit into 16 bits and the instruction has room (ISA-090). Every `f16` fits, and integers from -32,768 to 32,767. Others need a register, or are loaded again if there are too few |
| Masks | Leaves out bits that a mask with `&` drops afterwards. So a color that one function puts together from its channels, and the next one takes apart, costs nothing in between |
| `if` | Uses predicates for up to 4 instructions. Moves in front what both sides compute |
| `&&`, `\|\|` | Lets each comparison run only for the lanes that it can still decide, which needs no instruction to combine them |
| Order | Starts loads early, and puts something else between a value and its first use. How long each takes comes from a profile of `spec/costs.yaml` |

**To give common pixels a short way,** return early for them, or for the others. In `programs/shaders/ball.pcc`, most rays miss the
ball. If they went on together with the reflected ones, everything after that would be varying. On their own, their
colors are computed once per row. This took away 29% of its cycles. Pixels that go different ways run one after the
other, so it pays only if neighbors mostly agree.

**To repeat a pattern in fixed-point,** choose the unit so that the pattern repeats where the 32 bits wrap around. Then
nothing has to cut positions off. `programs/shaders/lattice.pcc` does this with `q24` and saves 6 of 25 instructions in each
step.

**The profile** is `ecp5_85f`, the board, unless you name another: `just compile FILE.pcc --costs reference`, or
`CompiledKernel(source, name, costs)`. Only the order of instructions depends on it, so a program gives the same result
on every target. After new measurements in `spec/costs.yaml`, the compiler uses them by itself.

## How the compiler is tested
`tests/test_lang.py` compares three things on every bit: the compiled program in the simulator, an interpreter that knows
nothing of warps and registers, and the same shader written by hand. Random programs do the first two, for operators and
nested control flow in combinations that nobody would write. `tests/test_lang_kernels.py` does the same for kernels, and
compares all of memory and all launches.

**How fast it is:** cycles on the board, compared with the version by hand, with small images.
`just measure --compiled --board PORT` repeats this, and without `--board` it does so in simulation of the RTL. The
board gave the right results for all of these programs, and at 320 × 240 pixels the same images as the simulator.

| Program | By hand, one core | Compiled | Change | Estimated change (SIM-014) | By hand, two cores | Compiled | Change |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gradient` | 15,128 | 15,000 | -0.8% | -0.7% | 14,803 | 14,617 | -1.3% |
| `plasma` | 37,650 | 31,941 | -15.2% | -15.1% | 21,308 | 18,436 | -13.5% |
| `blobs` | 45,963 | 35,836 | -22.0% | -22.0% | 25,654 | 19,975 | -22.1% |
| `julia` | 92,478 | 87,015 | -5.9% | -5.9% | 50,513 | 47,570 | -5.8% |
| `ball` | 77,265 | 48,212 | -37.6% | -37.6% | 42,437 | 26,828 | -36.8% |
| `lattice` | 693,416 | 473,186 | -31.8% | -31.8% | 372,790 | 254,191 | -31.8% |
| `matmul` | 171,926 | 171,982 | +0.0% | -0.1% | 88,100 | 87,169 | -1.1% |
| `histogram` | 22,142 | 22,101 | -0.2% | -0.2% | 14,166 | 14,415 | +1.8% |
| `sobel` | 75,436 | 74,479 | -1.3% | -2.0% | 39,948 | 38,960 | -2.5% |
| `raster` | 91,395 | 91,159 | -0.3% | +0.2% | 50,525 | 50,181 | -0.7% |

- **The estimates are good** for all of them, so `just trace cost` can judge a change without the RTL.
- **Kernels that use memory gain little.** `histogram` and `matmul` wait for memory most of the time that they wait, and no
  order of instructions changes that.
- **`f16` got fast again without pairs.** In version 1 of the ISA, one instruction could compute two `f16`, and only the
  compiler used that much. Version 2 dropped it (DEC-096), and the compiled `plasma` and `blobs` took 18% to 19% more cycles. Now
  each lane computes the `f16` of two threads at once (DEC-100), and they take 23% to 24% fewer than in version 1. The versions
  by hand gain from it, too.
- **`julia`, `ball` and `lattice` also use better math** than their versions by hand, which could do the same.
- **The order of instructions** alone saves 0% to 3% of the cycles.

`ball` rounds in other places than its version by hand, and `lattice` measures positions in other units. At 64 × 48
pixels, at most 40 of 3072 in `ball` and 10 in `lattice` differ by more than 4 of 255. The other four are equal on every
bit.
