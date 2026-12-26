# Proposal: Arrays with a shape, and loops without counting

Issue: ISS-057.
Status: closed. The user decided the direction on 2026-12-25 (section 9), and all six steps are built: arrays with a shape
(DEC-110), records (DEC-111), loops over ranges and arrays (DEC-114), `share` (DEC-115), the check of each access in the
simulator, as an option (DEC-116), and the removal of `*` and the `for` of C (DEC-117).
Section 2 counts the kernels as they were before it. Ranges have another form since DEC-126: `0..<count` and `top..=bottom`.

**Goal:** a kernel says once how large its arrays are. The compiler then computes the offsets, runs the loops and finds
the mistakes, without an instruction more than today.

## 1. Recommendations
| Step | Change | Recommendation |
| :---: | :--- | :--- |
| 1 | Arrays with a shape: `global u32 image[HEIGHT][WIDTH]` in place of `global u32 *image` | **Build it first.** Everything else needs it |
| 2 | Loops over ranges and arrays: `for (n in 0..count)`, `for (shape in shapes)` | **Build it** |
| 3 | `share(...)`: the part of a range that belongs to this thread | **Build it with step 2.** It replaces 14 of 35 loops |
| 4 | Records with named fields: `shapes[n].axis_x` | **Build it.** It removes more index arithmetic than the lengths do |
| 5 | The simulator checks every access against its own array | **Build it.** It costs nothing on the board |
| 6 | Remove `*` and the `for` of C | **Decided.** It comes last, when all kernels have moved |

## 2. What the kernels do today
Counted in all kernels of `programs/kernels/`:

| Accesses to arrays | |
| :--- | ---: |
| All | 253 |
| With an offset computed by hand, such as `a[8*i + 3]` or `a[y * width + x]` | 208 |

**So a length alone would not help much.** `corners[CORNER*i + 9]` stays inside of `corners`, but is a field of the next
corner. The compiler must know the rows and fields, not only the end.

| `for` loops | Count | Example | Becomes |
| :--- | ---: | :--- | :--- |
| Over a range | 13 | `for (i32 n = 0; n < listed; n++)` | `for (n in 0..listed)` |
| Over a box, with its last row or column | 4 | `for (i32 y = top; y <= bottom; y++)` | `for (y in top..bottom + 1)` |
| Over all elements of an array | 4 | `for (i32 n = 0; n < count; n++)` and `shapes[8*n + ...]` | `for (shape in shapes)` |
| Over what belongs to this thread | 14 | `for (i32 n = thread; n < PIECE; n += THREADS)` | `for (n in share(0..PIECE))` |

**Loops over whole arrays are rare,** because here the threads of a launch are the loop. The most common loop, and the
one with the most to get wrong, gives each thread its share. Of the 5 `while` loops, `spmv` becomes a range. The others
(`join`, `julia`, `lattice`, and the line in `spectral`) end when their data say so, and stay.

## 3. Arrays with a shape
```c
kernel void show(global u32 light[][2], global u32 image[][width], global Center centers[count],
                 i32 count, i32 width) {
    image[row][column] = ...;
}
```

- **A length** is a constant, or an expression of constants and the single numbers that the host passes. They may come
  later in the list.
- **`[]` is an unknown length.** Only the first may be unknown, because the others are needed to find an element. Such an
  array has no `.length` and no loop, so the gap is visible in the source.
- **`a.length`** is the number of elements, or of rows. It is exact if it is constant, and then a loop over it can be
  written out.
- **`a[i]` of an array with two lengths is a row,** and a row is an array: `bilinear(textures[1], u, v)`. It is only an
  address, so it costs nothing until something reads from it.
- **`shared u32 mine[TILE][TILE]`** works the same way.
- **A function** takes `global u32 image[]`, and knows the length that its caller knows, because calls are inlined. If it
  asks for `image[SIZE][SIZE]`, a caller with other constants is an error.
- **The host passes the same words as now.** Every limit that a loop needs is already constant, a parameter, or loaded
  from memory.

**The other way** is a hidden word with the length of each array, from the size of its buffer. Then `[]` would always have
a `.length`. But it changes the words of every launch, takes a load for each length, and cannot know the length of a row.

## 4. Loops
```c
for (n in 0..count) { }              // 0 to count - 1. Nothing if count <= 0
for (u32 n in 0..count) { }          // the same with a type, which is optional
for (bits in 0..PIECE_BITS step 2) { }
for (key in keys) { }                // key is keys[n], read once in each round
for (shape in shapes) { }            // shape is a row or record, which costs nothing by itself
for (n, shape in shapes) { }         // with its number
```

- **The type in front of a name is optional.** Without it, a counter has the type of the limits, or `i32` if they are
  constants without a type, and an element has the type of the array. With it, a limit or an element of another type is an
  error, as in a declaration.
- **Nothing can assign to the counter,** and it ends with the loop.
- **The limits** are computed once, before the first round. The end is never part of the range. There is no second form
  that includes it, so there is one thing to remember.
- **`break`, `continue` and `barrier()`** follow the rules of today.
- **A write to an element that is a number needs its number:** `for (n in 0..mine.length) mine[n] = 0;`. Its name is only a
  copy. The name of a record or a row is a place, so `slope.x = 1` writes to memory, as it does for a parameter (user,
  2026-12-25).
- **The compiler counts the rounds itself,** so a limit close to 2^31 does not wrap around.

### The share of a thread
```c
kernel(8, 8) void count(global u8 pixels[][PIXELS], global u32 bins[BINS]) {
    shared u32 mine[BINS];
    for (n in share(0..BINS)) mine[n] = 0;
    barrier();
    for (n in share(0..PIXELS)) atomic_add(mine[pixels[workgroup_x][n]], 1);
    barrier();
    for (n in share(0..BINS)) atomic_add(bins[n], mine[n]);
}
```

- **Every number of the range goes to exactly one thread** of the workgroup: `thread`, `thread + 64`, and so on.
  `share_x` and `share_y` divide it among the columns or the rows of threads, as `raster`, `mesh` and `sobel` need it.
- **It needs the size of the workgroup,** so `kernel(8, 8)` says it. Then `workgroup_width` is a constant, `THREADS`
  disappears from the kernels, and a launch with another size is an error. Today `64` stands in the kernel and in Python,
  and nothing compares them.
- **Its speed is about the same.** As built, `spectrum` in `fft` executes 66,304 instructions instead of 65,152, and the cost
  model estimates 1.7% fewer cycles. The reason for `share` is that nobody can get it wrong.

### Is the size always known?
**The size is optional, because many kernels should not name one.** Of the 22 kernels in `programs/kernels/`:

| Kernels | Count | Size |
| :--- | ---: | :--- |
| Use `shared`, `thread` or `workgroup_x` | 5 | Fixed. The numbers in them are right for one size only: `count`, `spectrum`, `sobel` and both `tile` |
| Use only `column` and `row` | 17 | Any size gives the right result, so the host may choose the fastest |

- **A real case of the second kind** is `loudest` in `fft`: the host computes its size from the number of pieces. Naming one
  would only take that freedom away.
- **A changing amount of work** changes the grid, not the workgroup. `mesh` launches whole workgroups, and the threads that
  are left over return at once.
- **An algorithm that works for any size and shares data,** such as a sum over the workgroup, is the one case that loses
  something. No kernel here is like that. A `shared` array needs a constant length anyway, so it would have to reserve
  room for the largest workgroup, which has 64 threads. It can still be written with `workgroup_width` and `while`.

**So without a size,** `workgroup_width` and `workgroup_height` are read at run time as now, any launch is allowed, and
`share` is an error that says to add the size.

## 5. Records
```c
struct Shape {
    q24 index_a;
    q24 index_b;
    q24 x;
    q24 y;
    q24 axis_x;
    q24 axis_y;
    q24 size;
    q24 limit;
};
```

- **`shapes[n].axis_x`** replaces `shapes[SHAPE*n + AXIS_X]`, and the constants for fields that DEC-108 made possible.
- **Fields have their own types.** The records of `raster` and `mesh` mix `i32`, `q16`, `q24` and `u32`, and are read with
  `q24.bits(records[at + 10])` today. Such a mistake in the type would become an error.
- **In memory,** fields follow each other in their order, each at a multiple of its own size. The records of today
  already lie like that, so their arrays in Python stay as they are.
- **Fields may be arrays or records:** `Plane edges[3];`.
- **A record is no value.** It cannot be a variable or a result, only a place in memory. This keeps the step small.

**Without this step,** `shapes[n][AXIS_X]` is what step 1 gives. It finds a field that is too large, but not a wrong type.

## 6. What finds which mistake
| Mistake | Today | With this proposal |
| :--- | :--- | :--- |
| A constant index behind the end of an array or a row | Nothing | Compiler |
| A loop that runs one round too far | Nothing, or the simulator if it leaves all buffers | Cannot be written for an array. For a range, the simulator at the end of the whole array. A row that runs into the next one is not noticed |
| A wrong stride or field | Nothing | Compiler |
| An index at run time that hits another buffer | Nothing | Simulator, with the line and the array |
| A buffer from the host that is too small | Nothing | The host, at the launch in the simulator |
| A workgroup of the wrong size | Nothing | The host |
| Any of these on the board | Nothing, except at the end of `LDS` (ARCH-052) | The same as today |

**No check adds an instruction.** The simulator gets a table next to the program: for each load and store, the array that
the source names. Lengths depend only on the words of the launch, so it can compute the limits when the launch starts.

## 7. Two kernels, before and after
The centers in `move` of `particles.pcc`:

```c
for (i32 n = 0; n < centers; n++) {                 for (n, center in centers) {
    uniform q16 center_x = center[2*n];                 f16 to_x = f16(center.x - x);
    uniform q16 center_y = center[2*n + 1];             f16 to_y = f16(center.y - y);
    f16 to_x = f16(center_x - x);                       ...
    f16 to_y = f16(center_y - y);                       f16 force = strength[n] * inverse * inverse;
    ...                                             }
```

The end of `tile` in `mesh.pcc`:

```c
for (i32 n = 0; n < ROUNDS; n++) {                  for (y in share_y(0..TILE)) {
    i32 out = (first_y + THREAD_ROWS*n) * width + x;    image[top + y][x] = colors[y][thread_x];
    image[out] = colors[mine + THREADS*n];              keys[top + y][x] = nearest_key[y][thread_x];
    keys[out] = nearest_key[mine + THREADS*n];      }
}
```

## 8. How to get there
1. Each step keeps the old forms, so kernels move one at a time. The last step removes them.
2. **The measure for every step:** each kernel compiles to the same instructions as before, or the difference is measured
   with `just measure`. DEC-108 was checked like this.
3. The random programs of `tests/test_lang.py` and `tests/test_lang_kernels.py` get the new loops and arrays, because they
   find mistakes that nobody thinks of.

**Risk:** offsets of rows such as `y * width + x` must reach the optimizer in the same shape as now, or pointers no longer
follow the counter. That shows at once in the comparison of instructions.

## 9. Decisions
By the user, on 2026-12-25:

1. **Lengths** stand in the declaration. There is no hidden word from the host.
2. **Records** are part of this: `struct` with named fields.
3. **The `for` of C** goes away.
4. **The type** of the name in a `for` is optional.
5. **The size of the workgroup** in the kernel is optional, as section 4 proposes.

They move to `docs/decisions.md` when they are built.
