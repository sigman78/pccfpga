# Programs

Everything that runs on the core, sorted by how it is launched:

| Folder | A program there |
| :--- | :--- |
| [`kernels/`](kernels/README.md) | One or more kernels with data, and a reference that says what is right. Some draw an image |
| `shaders/` | Computes the color of one pixel. The shader unit calls it for all of them ([`shader/README.md`](../shader/README.md)) |
| `scenes/` | One kernel that draws a whole image, in blocks of pixels |
| `motion/` | Several kernels that draw image after image, while the host says what moves |

The path tracer is not here, because it needs a scene and has a command of its own: [`pathtracer/`](../pathtracer/README.md).

**To look at something, `just run`.** It draws shaders, scenes and examples:

```text
just run                                list all programs
just run ball --time 3.3                draw a shader or scene as it is after 3.3 s
just run ball ball.hand                 both versions, that in the kernel language and that by hand
just run my/own.pcc                     one in any other file
just run mandelbrot --report            an example is also compared with its reference
just run mesh                           mesh, particles, spectral, slug or film as on the display, in full size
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
| `search` | Study | | yes | `bfs`, whose kernels launch each other |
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
| `dive` | Scene | | yes | A dive into the Mandelbrot set that never ends. Its kernels launch each other |
| `island` | Scene | | yes | A flight around an island with a castle, by day and by night |
| `lanterns` | Scene | | yes | A dark hall with 64 moving lamps, whose light is found tile by tile (forward+) |
| `film` | Motion | | yes | A film in shades of gray, unpacked by kernels that launch each other |
| `slug` | Motion | | yes | Letters that move, sharp at any size |

A *study* is a kernel that is not in the baseline of the counters. `just measure NAME` still runs it (not `search`, see below), and all others but the
scenes.

A new shader or scene is found by its file: `shaders/NAME.pcc` or `scenes/NAME.pcc`. One by hand goes into
`shaders/gallery.py`, and [`kernels/README.md`](kernels/README.md) says how to add a kernel. A test compares this table with
the catalogue.

## `slug`: letters that move
A show of 36 seconds with nothing but letters and a few discs. All of them are drawn from the curves of their outlines, with
the Slug algorithm of Eric Lengyel, so they are sharp at 7 pixels and at 9,000.

```text
just run slug --board /dev/ttyUSB0 --seconds 72     twice through the show
just run slug --images 20                           with the simulator, one image for each half second
```

| Part | What it does |
| :--- | :--- |
| [`motion/show.py`](motion/show.py) | The show: which letters there are, and where each line of text is at a time. Change it here |
| [`motion/slug.pcc`](motion/slug.pcc), `place` | Moves each letter: one after the other, beyond its place and back, in waves, on a ring or in an orbit. Then turns its curves into curves on the screen |
| `draw` | Draws a tile of 16 x 16 pixels with all letters that touch it |
| [`motion/slug.py`](motion/slug.py) | Turns the outlines of a font into what the kernels read |
| [`tools/font_outlines.py`](../tools/font_outlines.py) | Takes outlines out of a font. [`motion/fonts/`](motion/fonts/README.md) has those that are used, with their licenses |

- **The host writes little:** about 550 bytes for each image at most. Letters, shapes and curves are written once.
- **Speed on the board,** with two cores at 80 MHz: the whole show runs at the rate of the display, 59.5 images/s. An image takes 0.68
  million cycles on average. The worst takes 1.33 million, a page full of tilted text, and 1.34 are the limit. So more text on such a page
  makes it slower.
- **As exact as Slug:** over 152 glyphs, the kernel differs from the shader of Slug in `f64` by more than 0.03 of a pixel's color in only 2
  pixels of 102,752. On average, both are equally close to what is really covered.
- **What differs from Slug** stands at the top of `slug.pcc`. Most of all, curves are cut where they turn around on the screen. So all pixels
  of a row meet a curve at the same place, and one thread finds it for all 8 of them. For curves of 32 pixels and more, it takes one step
  of Newton's method in fixed-point, because `f16` is too coarse there.
- **It does not use `LAUNCH`.** The host launches both kernels for each image (ISS-074).

## `film`: a video from packed tiles
A video in shades of gray, 320 × 240, packed so that the kernels can unpack every tile on its own. The host sends the words of
each image when its time has come. So a film can be longer than the memory. Without a file, a made-up film of 3 seconds is played.

```text
python -m tools.pack_film VIDEO.mp4                              pack a video, as build/films/VIDEO.tiles
python -m tools.play_film FILE.tiles --sound VIDEO.mp4           look at the result on the PC
just run film --film FILE.tiles --board /dev/ttyUSB0             play it on the board, for 20 s
just run film --film FILE.tiles --board /dev/ttyUSB0 --sound VIDEO.mp4 --seconds 219     all of it, with sound from the PC
just run film --film FILE.tiles --images 3                       with the simulator, one image for each half second
```

| Part | What it does |
| :--- | :--- |
| [`motion/tiles.py`](motion/tiles.py) | The format, and how to pack and unpack an image on the PC. What the kernels do must be equal to its `decode` |
| [`motion/film.pcc`](motion/film.pcc), `begin` | Reads how many tiles there are of each kind, and launches the next five |
| `fill`, `smooth`, `blocks`, `entry`, `shaded` | Unpack the tiles of one kind each, with a warp for a tile |
| `show` | Turns the shades of gray into the image for the display |
| [`tools/pack_film.py`](../tools/pack_film.py) | Learns a dictionary of 8,192 tiles from the video, and packs it |

- **Only tiles that change are packed.** The gray image stays in memory, so all others cost nothing. Every second there is an image with
  all tiles, where a film can start.
- **The sound starts with the film,** when the dictionary is on the board. If a display or a loudspeaker is slow, `--delay 80` lets the sound
  come 80 ms later, and `--delay -80` earlier.
- **No tile depends on another one of its image,** so there are no Huffman codes. Each kind has a list of places, and the tile number
  `n` is found with a few reads.
- **Speed,** in simulation of the RTL with two cores at 80 MHz: 0.28 to 0.37 million cycles for five images of a real film, one of them the largest.
  30 images/s allow 2.67 million. `show` takes 0.26 million of them, because it writes every pixel.
