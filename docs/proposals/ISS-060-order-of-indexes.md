# Proposal: Indexes that cannot change places

Issue: ISS-060.
Status: steps 1 and 2 are built (DEC-111, DEC-112), and step 3 is decided (section 7).
The user prefers `[y, x]` to `[y][x]`, and calls names for dimensions a band-aid.

**Goal:** nobody has to remember in which order an array wants its indexes.

## 1. Recommendations
| Step | Change | Recommendation |
| :---: | :--- | :--- |
| 1 | Records with named fields (`struct`, ISS-057) | **First.** They remove the last index from 122 of 167 accesses |
| 2 | One pair of brackets: `a[row, i]` in place of `a[row][i]` | **Yes,** before more kernels are written |
| 3 | A position is one value: `image[p]` | **Yes.** It removes the order where a mistake is easiest |
| - | Names for dimensions: `image[y: top, x: left]` | **No** (section 5) |

## 2. The problem
Arrays with rows (DEC-110) put two or three numbers next to each other. All have the same type, so the compiler accepts them
in any order. In the kernels of `stress/` and `examples/`, 167 accesses have more than one index:

| What the indexes are | Accesses | Example |
| :--- | ---: | :--- |
| An element and its field | 112 | `records[t][COLOR]` |
| A position and a field | 10 | `light[row][column][1]` |
| A position | 35 | `before[top + 1][left]` |
| A list and a place in it | 10 | `bins[bin][n]` |

**Checking the limits does not find this.** The images of `feedback`, `sobel`, `raster` and `matmul` are square, so an index
in the wrong place is still inside of the array.

## 3. One pair of brackets
```c
global u32 bins[TILES * TILES, capacity]
global q24 levels[_, HALF]                // the first length is unknown

u32 t = bins[bin, n];
along(records[t], DEPTH, x);              // fewer indexes still give a row
```

- **`_` is an unknown length,** because `[, HALF]` looks like a mistake. An array with one length keeps `[]`.
- **This replaces `[y][x]`.** Two forms for the same thing would only be more to read.
- **It is easier to read, but no safer.**

## 4. A position is one value
```c
kernel void feedback(global u32 before[ivec2(size, size)], global u32 after[ivec2(size, size)], ...) {
    ivec2 p = ivec2(left, top);
    u32 a = before[p];
    u32 b = before[p + ivec2(1, 0)];
    u32 c = before[p + ivec2(0, 1)];
    u32 d = before[p + ivec2(1, 1)];
    ...
    after[pixel] = ...;                   // `pixel` is ivec2(column, row)
}
```

- **`ivec2`** is a vector of two `i32` with `.x` and `.y`, next to the `vec2` of today. It needs `+`, `-`, and `*` with an
  `i32`.
- **The array says that it wants a position.** `before[top, left]` is then an error, and so is `bins[p]` for an array that
  is no image.
- **`x` always comes first,** as in `vec2`. The order in memory is the business of the compiler: `p.y * width + p.x`.
- **An unknown height** is `ivec2(width, _)`.
- **`thread_pixel`** or a similar name could be the position inside of a workgroup, for the tiles of `raster` and `mesh`.
- **With records,** `light[pixel].blue` replaces `light[row][column][1]`.
- **It should cost nothing.** A vector is only a name for its parts in the compiler. The programs must keep their words, as
  in DEC-110.

**What is left:** `ivec2(top, left)` is still possible. But a kernel makes a position once and uses it many times, always in
the order that vectors have everywhere. A matrix is no image, so `matmul` keeps `a[row, i]`. So do lists, such as
`bins[bin, n]`.

## 5. What was not chosen
**Names for dimensions:** `global u32 image[y: height, x: width]` and `image[x: left, y: top]`, in any order.

- It makes a mistake visible, but does not prevent it: `x: top` compiles.
- It has to be written at every access, where a position is written once.
- It could be added later for matrices and lists, if they turn out to need it.

**Own types for `x` and `y`** would find `x: top` as well. But arithmetic mixes them with plain numbers all the time, so
kernels would be full of conversions.

## 6. How to get there
1. `struct`, as section 5 of ISS-057 describes it.
2. `[a, b]` in place of `[a][b]`, in one change of the parser and all kernels.
3. `ivec2`, `pixel` and arrays that take a position.

Loops over arrays (ISS-057) remove more indexes, because `for (shape in shapes)` has none.

## 7. Decisions
By the user, on 2026-12-25:

1. **The type is `ivec2`.**
2. **An array of positions accepts only positions.** `[y, x]` is an error there.

They move to `docs/decisions.md` when they are built.
