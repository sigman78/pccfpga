# Pictures with real light

A path tracer that runs on the cores alone. The host sends the scene once, and the board then works on one picture for as
long as it may. It is a showcase, and not made for speed.

**To run it:**

```text
just bitstream --scale 1 --load             once, for 640 x 480. Any other bitstream gives 320 x 240
uv run python -m pathtracer PORT            send the scene, wait 2 minutes, and save the picture
```

**The scene** is in `scenes/coffee/`. It is "Coffee Maker" by cekuhnen (<http://www.blendswap.com/blends/view/81696>), as a
scene for Mitsuba by Benedikt Bitterli, under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The files are those
of <https://benedikt-bitterli.me/resources/mitsuba/coffee.zip>, unchanged, but without the finished pictures and the version
for Mitsuba 3.

| File | What it does |
| :--- | :--- |
| `path.pcc` | The kernels. Its first comment explains how they work together |
| `scenes/coffee/` | The scene, with its license |
| `coffee.py`, `mitsuba.py`, `tree.py` | Pack the scene, read its files, and build the tree of boxes |
| `reference.cpp` | Renders the same scene on the PC, with other code. With enough paths, this is the clean picture |
| `bench.py` | Measures how fast it is on the board, and what limits each kernel |
| `compare.py` | Splits the error of a picture into noise, blotches and drift |

**Memory** sets the size of the picture. With 640 x 480, the three images of the display, the scene and 96 bytes for each
of the 184,320 pixels take 33.2 of the 33.5 MB.

**Speed,** measured with `uv run python -m pathtracer.bench PORT` in the first 2 minutes of the coffee maker, at 640 x 480
and with two cores at 80 MHz:

| What | How much |
| :--- | :--- |
| Rays | 54,000 per second, 28% of them to lamps. 65,000 in the first half minute and 46,000 in the last one |
| Paths | 13,000 per second, with 4.1 rays each. After 2 minutes, a pixel has 0 to 24 of them, and 8.7 on average |
| Images | One in 7.3 s, with three steps of all paths in the chosen tiles |
| A ray | 1,485 cycles, 11.6 nodes and 4.4 triangles |
| Error | 17.5 levels of 255 after 1 minute, and 10.3 after 2 |
| Sending the scene | 8.85 MB in 30 s |

| Kernel | Of the time | Lanes busy | What it waits for |
| :--- | ---: | ---: | :--- |
| `trace` | 72% | 62% | Results of integer instructions, 15%. Memory, 14% |
| `shade` | 13% | 28% | Memory, 55% |
| `smooth` | 12% | 89% | Nothing |
| `mean`, `show` | 3% | 24%, 63% | Memory |

**What limits `trace`:** a thread has the rays of its own pixels, and waits when they have ended before those of the others. So
only half of the lanes do something at a node, and a third at a triangle. If the threads share their rays, `trace` runs 20%
fewer instructions, but takes only 2% less time: more lanes then ask for nodes at once, and wait for memory. To let each
warp do only nodes or only triangles does not help. All this was found with the real rays of the board, on the PC and then on
the board.

For comparison, `reference.cpp` traces 790,000 paths per second on one core of a Ryzen 9 7950X, 61 times as many.

**Judge every change against the clean picture.** The eye did not find these faults, but the comparison did: a lamp that
stood in its own light (17% too dark at one wall), a camera whose tilt was ignored (up to 2 pixels), and a filter that
took light away. Compare pictures at the size of the display, because a small picture without any noise still has a larger
error there (8 to 10 levels of 255) than one of full size after 5 minutes (7).
