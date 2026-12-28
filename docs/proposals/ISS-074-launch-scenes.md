# Proposal: Scenes that need launches from kernels

Issue: ISS-074.
Status: `dive` is built (DEC-140, 2026-12-27), and section 2 says what became different. `crawl` is open. Its letters are
built as the program `slug` (`programs/README.md`), with a show of its own and without `LAUNCH`. The speeds on this page are
estimates from before.

**Goal:** a scene that shows what `LAUNCH` (ISA-077) is for. The image itself decides how much work there is, where it is
and when it is done, and the host does nothing.

## 1. Candidates
| Scene | What it shows | Uses `LAUNCH` for | Realistic? |
| :--- | :--- | :--- | :--- |
| **`dive`** | A zoom into the Mandelbrot set, up to 1,024 rounds for each pixel | Everything: grids from data, chains of unknown length, a choice between kernels | Yes. The best one for `LAUNCH` |
| **`crawl`** | Text from outlines, sharp at any size and in perspective, with the Slug algorithm | Only tiles that have text | Yes, with fixed-point in place of `f32`. The best one to look at, and useful beyond the scene |
| Balls of glass and mirrors | Rays that are sorted again after each bounce | One launch for each bounce | Doubtful: to store the rays may take 20 ms for each image |
| A field of asteroids | Thousands of rocks, of which few can be seen | Only rocks and tiles that can be seen | Yes, but more work, and less to see of the feature |

**What all of them needed first:** scenes with several kernels, which are there since DEC-140. `LAUNCH` is built in the RTL and in
the kernel language (DEC-138, DEC-139).

## 2. `dive`
**Built.** `shader/README.md` describes it. These things are not as proposed below:

- **A round takes about 1 cycle for each pixel,** and not 0.3. So filling the black was not enough, and even cells are drawn from their corners, too.
- **Cells of 4 × 4 pixels in place of rectangles** that are split. Their size is fixed, and samples at their corners decide.
- **It never turns back.** Each dive ends at a small copy of the set, where the next one starts.
- **Pixels are averaged over several images,** which was not planned. It takes away most of the shimmer and makes the scene faster.
- **Colors for the passes** with FIRE2 are not built. The program memory is full.
- **Speed:** 44.5 images/s over a whole round, and 15 in the slowest moment.

The proposal was:

| Kernel | What it does | What it launches |
| :--- | :--- | :--- |
| `begin` | Places the camera, and lists the first large rectangles | `split` for all of them |
| `split` | Computes only the border of a rectangle. All inside of the set: to the list of `fill`. Mixed: 4 smaller ones. Small: to the list of `pixels` | - |
| `next` | One warp, which reads how long the lists are | `split` again, or `fill` and `pixels` |
| `pixels` | 128 rounds for each pixel. Lists those that are still inside | - |

- **Why it needs `LAUNCH`:** the black inside costs all 1,024 rounds, and the outside only a few. Where the inside is, only the
  image shows.
- **Gain:** a round takes at least 0.3 cycles for each pixel, going by `julia`. If 30% of the image is inside, one plain
  kernel needs 7 million cycles for the black alone, or 11 images/s. With rectangles, 40 images/s or more look possible.
- **To see how it works:** while FIRE2 is held, colors show the size of the rectangles and the passes of the pixels.
- **Limits:** the numbers of 32 bits end the zoom at about 2^18, so it turns back after some 40 s. A thread of the outside that is
  thinner than a pixel can be missed in a filled rectangle.
- **Comparison:** the same image with one kernel, for the speed and for the pixels.

## 3. `crawl`: text with Slug
Slug draws glyphs directly from their quadratic Bézier curves, without a texture of the glyph. For each pixel, one ray goes to the
right and one up. Where they cross the outline says whether the pixel is inside, and how much of it is covered. Bands list the few curves that a
ray can meet.

**It may be used.** Eric Lengyel gave the patent to the public domain in March 2026. The reference shaders are under the MIT license, so
a port has to name him.

### Does it fit our numbers?
The reference uses `f32` everywhere, and we have `f16`, `i32` and fixed-point.

| Part | Here | Fits? |
| :--- | :--- | :--- |
| Which roots count (`CalcRootCode`) | Signs of three numbers, and the table `0x2E74` in one shift. With coordinates as `q16`, the signs are exact | **Very well.** This decides inside or outside, so no rounding can make a hole or a streak |
| Coordinates relative to the pixel | A subtraction in `q16`, exact | Yes |
| The roots: `sqrt`, 1 / a, two products | `rsq` and `rcp` in `f16`, with 11 bits | **For small text.** The error is about 1/2,000 of the size of the curve, so 1/64 pixel if that is 32 pixels |
| The same for large letters | A step of Newton's method in `q24` behind it, as in `lang/library/reciprocal.pcc` | Yes, for about 10 more instructions for each root |
| Nearly straight curves (`abs(a) < 1 / 65536`) | `f16` has nothing smaller than 1/16384. The font tool can mark lines, or the test is done in `q24` | Yes, but it needs its own test |
| Coverage from 0 to 1 | `f16` | Yes |

A wrong last bit only changes how gray an edge is.

### Speed
With 5 curves in a band and 1 or 2 that a ray really meets, a pixel takes about 270 instructions. Both cores together do 8 of these
in a cycle, so about 34 cycles for each pixel. That is 0.9 million cycles if a third of the image has text, which leaves room for 60 images/s, and
2.6 million, or 30 images/s, if all of it has. For text that is not tilted, the 8 pixels of a warp are in one row and
share the roots of the ray to the right, so it gets cheaper.

### The scene
Text runs away from the viewer over a sky of stars, and then the camera flies into a single letter, whose edge stays sharp.

- **`layout`** places the glyphs, drops those outside, and lists the others for each tile.
- **`tile`** is launched only for tiles with text, with the grid that `layout` found. All others get stars.
- **This needs `LAUNCH` less than `dive` does:** one kernel could skip empty tiles as well. The gain is in tiles that have much more text
  than others.

### What is missing
- **A tool for the font:** outlines of a free font to curves and bands, in Python. About 25 KB for 60 glyphs (estimate).
- **Data for a scene:** 25 KB do not fit into a program. The host would have to write them once, and scenes cannot ask for that yet.
- **A check:** images with many samples for each pixel, as for `ball_smooth`.

**Built on 2026-12-27:** the tool, the kernels and the checks, as `slug`. A page full of text takes 1.33 million cycles, half of the
estimate of 2.6, because one thread finds the crossing of a curve for all pixels of a row. Still missing for this scene are the perspective and `LAUNCH`.

**First step, done:** the kernel for one glyph in the simulator, in `f16` and with the step in `q24`, against such an image. That answers
the only open question, and needs no `LAUNCH`.

## 4. Recommendation
`dive` came first, because it tests and shows all of `LAUNCH`. `crawl` is next, if it is still wanted beside `slug`.

## Sources
- [Slug: reference shaders](https://github.com/EricLengyel/Slug), files `SlugPixelShader.hlsl` and `README.md`
- [A Decade of Slug](https://terathon.com/blog/decade-slug.html), about the patent
- [The paper of 2017](https://jcgt.org/published/0006/02/02/)
