# Programs

Everything that runs on the core, sorted by how it is launched:

| Folder | A program there | Run it with |
| :--- | :--- | :--- |
| [`kernels/`](kernels/README.md) | One or more kernels with data, and a reference that says what is right | `just stress NAME`, or `just example NAME` for an image |
| `shaders/` | Computes the color of one pixel. The shader unit calls it for all of them ([`shader/README.md`](../shader/README.md)) | `just shader NAME` |
| `scenes/` | One kernel that draws a whole image, in blocks of pixels | `just shader NAME` |

**Every program has one name,** and all tools use it (`catalogue.py`). `sobel` is written by hand, in Python, and `sobel.pcc` is
the same program in the kernel language ([`lang/README.md`](../lang/README.md)). If a program exists only in that language, the
plain name means that. So `just measure sobel sobel.pcc storm` compares the first two, and runs a third.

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
| `lagoon` | Shader | | yes | Gentle waves over dunes of sand |
| `storm` | Shader | | yes | Waves that break into foam |
| `cistern` | Scene | | yes | A flight through a drowned hall |
| `cistern2` | Scene | | yes | The same flight with better rays |

A *study* is a kernel that is not in the baseline of the counters. `just measure NAME` still runs it, and all others but the
scenes.

A new shader or scene is found by its file: `shaders/NAME.pcc` or `scenes/NAME.pcc`. One by hand goes into
`shaders/gallery.py`, and [`kernels/README.md`](kernels/README.md) says how to add a kernel. A test compares this table with
the catalogue.
