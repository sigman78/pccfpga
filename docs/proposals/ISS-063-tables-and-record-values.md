# Proposal: Tables of constants, and records as values

Issue: ISS-063.
Status: the user decided the direction on 2026-12-25 (section 7). Step 1 is built (DEC-121), steps 2 and 3 are not.
It builds on the records and loops of ISS-057.

**Goal:** a program that does the same thing with many sets of constants says so once, and the constants stand in a
table. It compiles to the same instructions as today.

## 1. Recommendations
| Step | Change | Recommendation |
| :---: | :--- | :--- |
| 1 | Records as values: variables, parameters and results, not only places in memory | **Build it first.** It helps by itself |
| 2 | Tables of constants, `const Wave BIG[] = { ... };`, and loops over them that are always written out | **Build it** |
| 3 | `const` parameters, which must be known when the program is compiled | **Build it with step 2.** It is only a check |
| - | Macros, or a preprocessor | **No.** Section 6 |

## 2. The problem
This is how it was before step 1. Now each wave is one call, and `Sea` has names for its fields. The constants still stand in
the calls, and the calls are written out by hand.

`shader/storm.pcc` adds 16 waves, and `shader/lagoon.pcc` 9. Each wave has a few constants and does two things: it adds to
the sum, and it pulls the point along for the next wave.

```c
sea = add_wave(sea, at, y, -65.0, 1.65, PACE, 0.175, swell(0.031, 0.0));
at = pulled(at, sea, -65.0, 1.65, PULL);
sea = add_wave(sea, at, y, -31.0, 2.13, PACE, 0.172, swell(0.043, 0.37));
at = pulled(at, sea, -31.0, 2.13, PULL);
...
```

| What hurts | Why it is written like this |
| :--- | :--- |
| One idea is two calls, 46 calls for 25 waves | A function has one result, and a `vec4` has no room for the point |
| The direction and the count of a wave stand there twice, and must agree | The same |
| `sea.w` is "how strongly the last wave pulls", which only a comment says | A vector has no names for its elements |
| The loop is written out by hand | There is no place for constants that differ in each round, other than memory |

The compiler is not the problem. It already puts every call in its place, and computes `cos`, `sqrt` and products of
constants itself. Only the words for it are missing.

## 3. With this proposal
```c
struct Wave { f16 degrees; f16 count; f16 slope; f16 pull; };
struct Sea { vec2 at; vec2 slope; f16 height; };

const Wave BIG[] = {
    { -65.0, 1.65, 0.175, 0.088 },
    { -31.0, 2.13, 0.172, 0.088 },
    ...
};

Sea add_wave(Sea sea, uniform f16 y, const Wave wave, f16 size) {
    vec2 to = direction(wave.degrees);
    ...
    f16 pull = cos(turns) * up * size;
    sea.slope += pull * (to * wave.slope);
    sea.height += up * up * size * (wave.slope / wave.count);
    sea.at -= pull * (to * (wave.pull / wave.count));
    return sea;
}

pixel u32 storm(f16 x, f16 y) {
    ...
    Sea sea = { bent(x, y), vec2(0.0), 0.0 };
    for (n, wave in BIG) sea = add_wave(sea, y, wave, swell(SETS[n].speed, SETS[n].turn));
    for (wave in MIDDLE) sea = add_wave(sea, y, wave, 1.0);
    ...
}
```

A new wave is a new row, and nothing else has to change.

## 4. The rules
### Records as values
- **A record without `global` or `shared`** is a value. A variable, a parameter and a result can be one.
- **Each field is a value of its own,** like the elements of a vector. A field that nobody reads is not computed, and some
  fields may be the same for 8 threads while others are not.
- **Make one** with `{ a, b, c }`, in the order of the fields, where the type is known. All fields must be there.
- **Fields** may be vectors too. Arrays in a record stay in memory only.
- **A whole record is not read from memory or written to it** in this step. `shapes[n]` stays a place.

### Tables
- **`const T NAME[] = { ... };`** has elements of any type for numbers, vectors, or records of them. The number of rows is
  counted, or checked if it stands there. Each element follows the rules of a constant of today.
- **A table is not in memory.** It exists only in the compiler.
- **An index must be known when the program is compiled:** a constant, or the counter of a loop that is written out. Any
  other index is an error that suggests an array from the host.
- **A loop over a table is always written out,** however long it is. The limits of today, 8 rounds and 40 operations, are for
  loops that could stay loops. This one cannot. The program must still fit into the 1024 instructions of the core, and
  the message for that should name the loop.
- **`break`, `continue` and `barrier()`** need a decision for each round that is written out. The first version may
  forbid `break` and `continue` there.

### Constant parameters
- **`const T name`** demands an argument that is known when the program is compiled, as `uniform` demands one that is the
  same for all threads.
- **It makes nothing faster.** Constants are followed through calls today. It turns a mistake that would cost
  instructions into an error.

## 5. How we know that it works
1. `storm` and `lagoon`, written like in section 3, compile to the same number of instructions as now: 389 and 374 for
   8 pixels. The images are the same on every bit.
2. The last two waves pull nothing today, and that must stay free. In `lagoon`, nobody reads `sea.at` after them, so the
   compiler drops it by itself. In `storm`, the foam reads it. There, their rows have a `pull` of 0, and the function asks
   `if (wave.pull != 0.0)`, which costs nothing for a constant.
3. The other kernels compile to the same words as before.
4. The random programs of `tests/test_lang.py` get records and tables. The interpreter has to write out these loops too,
   even where it runs other loops as loops.

## 6. What was not chosen
| Way | Why not |
| :--- | :--- |
| **Macros** | They replace text. An error points to a place that nobody wrote, types are not checked, and names collide. All they would add here is the loop |
| **`inout` parameters,** so that a function can change two variables of its caller | Smaller to build, and enough for `add_wave`. But the call does not show what changes, and `sea.w` stays without a name. With records as values, nothing needs it |
| **Functions that run in the compiler,** as `constexpr` or `comptime` | Calls and constants are already followed. What is missing are the tables. They could come later, to compute a table from a rule such as `count = 1.65 * 1.22^n` |
| **Tables in memory,** in `CONST` or `LDS` | A load for each number, where an instruction has room for the constant |

## 7. Decisions
By the user, on 2026-12-25:

1. **Records are values,** and there is no `inout`. It is more work, but gives the state of a loop a name.
2. **Order:** after `feat/arrays` is merged into `main`, because it changes the same files of the compiler.

They move to `docs/decisions.md` when they are built.
