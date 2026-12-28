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
| `compare.py` | Splits the error of a picture into noise, blotches and drift |

**Memory** sets the size of the picture. With 640 x 480, the three images of the display, the scene and 96 bytes for each
of the 184,320 pixels take 33.2 of the 33.5 MB.

**Judge every change against the clean picture.** The eye did not find these faults, but the comparison did: a lamp that
stood in its own light (17% too dark at one wall), a camera whose tilt was ignored (up to 2 pixels), and a filter that
took light away. Compare pictures at the size of the display, because a small picture without any noise still has a larger
error there (8 to 10 levels of 255) than one of full size after 5 minutes (7).
