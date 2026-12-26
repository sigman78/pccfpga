# Programs

Everything that runs on the core, sorted by how it is launched:

| Folder | A program there |
| :--- | :--- |
| [`kernels/`](kernels/README.md) | One or more kernels with data, and a reference that says what is right. Some draw an image |
| `shaders/` | Computes the color of one pixel. The shader unit calls it for all of them ([`shader/README.md`](../shader/README.md)) |
| `scenes/` | One kernel that draws a whole image, in blocks of pixels |

**To look at something, `just run`.** It draws shaders, scenes and examples:

```text
just run                                list all programs
just run ball --time 3.3                draw a shader or scene as it is after 3.3 s
just run ball ball.hand                 both versions, that in the kernel language and that by hand
just run my/own.pcc                     one in any other file
just run mandelbrot --report            an example is also compared with its reference
just run mesh                           mesh, particles or spectral as on the display, in full size
just run cornell --images 20            its first 20 images, because it keeps light in memory
just run shaders                        a whole group: examples, shaders, scenes or motion
just run ball --board /dev/ttyUSB0      on the board. A shader stays on the display
just run shaders --board PORT --check   draw on the board, and compare with the simulator
```

**To test the core or a kernel, `just stress`.** It says whether the result is right, and counts what the kernel did:

```text
just stress                             all of them, without the study kernels
just stress bfs --seed 1 --mix          one of them, with random scheduling and its instruction mix
just stress sobel sobel.hand            both versions of one
just stress study                       those that are not in the baseline of the counters
just stress sobel --board PORT          on the board
```

Images are saved in `build/images/`. The exit code is 1 if a result is wrong. An option that does nothing for a program is
an error. `just measure` and the other tools for the speed of the core take the same names.

**Every program has one name,** and all tools use it (`catalogue.py`, DEC-124). It means the version in the kernel language
([`lang/README.md`](../lang/README.md)), if there is one. Ten programs are also written by hand, in Python, and that version
is `sobel.hand`. A program that only exists by hand has the plain name. So `just measure sobel sobel.hand bfs` compares two
versions, and runs a third program. `just bottlenecks` and `tools/study_limits.py` study those by hand if you give no
names, because the compiler does not change them.

| Name | Kind | By hand | Kernel language | What it is |
| :--- | :--- | :---: | :---: | :--- |
| `sad` | Kernel | yes | | Block motion search |
| `histogram` | Kernel | yes | yes | 256 saturating bins |
| `bfs` | Kernel | yes | | Breadth-first search |
| `scan` | Kernel | yes | | Prefix sum in `LDS` |
| `scan_shuffle` | Kernel | yes | | The same with `SHFL` |
| `bitonic` | Kernel | yes | | Sort of 128 keys with a payload |
| `bitonic_shuffle` | Kernel | yes | | Sort of 64 keys with `SHFL` |
| `sobel` | Kernel | yes | yes | 3 × 3 edge filter |
| `raster` | Kernel | yes | yes | Triangles in bins and tiles |
| `sphere_trace` | Kernel | yes | | A ball on a floor |
| `particles` | Kernel | | yes | Particles between 4 centers, with trails |
| `mesh` | Kernel | | yes | Textured triangles in perspective |
| `spectral` | Kernel | | yes | Light through a prism and a lens |
| `gradient_blocks` | Image | yes | | Colors from the position, the simplest kernel |
| `matmul` | Image | yes | yes | A product of matrices, drawn |
| `matmul_tuned` | Image | yes | | The same with a shorter loop |
| `mandelbrot` | Image | yes | | The Mandelbrot set |
| `plasma_blocks` | Image | yes | | Moving waves of color |
| `feedback` | Study | | yes | The last image, turned and enlarged |
| `spmv` | Study | | yes | A sparse matrix times a vector |
| `join` | Study | | yes | Keys looked up in a hash table |
| `adpcm` | Study | | yes | Blocks of compressed sound |
| `fft` | Study | | yes | The spectrum of a sound |
| `gradient` | Shader | yes | yes | Colors from the position and the time |
| `plasma` | Shader | yes | yes | Three moving waves |
| `blobs` | Shader | yes | yes | Three moving charges |
| `julia` | Shader | yes | yes | A Julia set that changes |
| `ball` | Shader | yes | yes | A mirror ball that jumps on a floor of squares |
| `lattice` | Shader | yes | yes | A flight through endless balls |
| `ball_smooth` | Shader | | yes | `ball` without jagged edges, from formulas and not from more rays |
| `lagoon` | Shader | | yes | Gentle waves over dunes of sand |
| `storm` | Shader | | yes | Waves that break into foam |
| `cistern` | Scene | | yes | A flight through a drowned hall |
| `cistern2` | Scene | | yes | The same flight with better rays |
| `cornell` | Scene | | yes | The Cornell box, whose light gets better with every image |
| `cornell_glass` | Scene | | yes | The Cornell box with a ball of glass, which bends and reflects light |
| `island` | Scene | | yes | An island with a castle, by day and by night, lit by spherical harmonics |
| `lanterns` | Scene | | yes | A dark hall with 64 moving lamps, whose light is found tile by tile (forward+) |

A *study* is a kernel that is not in the baseline of the counters. `just measure NAME` still runs it, and all others but the
scenes.

A new shader or scene is found by its file: `shaders/NAME.pcc` or `scenes/NAME.pcc`. One by hand goes into
`shaders/gallery.py`, and [`kernels/README.md`](kernels/README.md) says how to add a kernel. A test compares this table with
the catalogue.
