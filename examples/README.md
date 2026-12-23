# Example Kernels

Each example draws an image in the simulator, compares every pixel with a reference in plain Python, and
saves it as a PNG.

```text
just example mandelbrot
just example all --target reference
just example plasma --size 256 192 --seed 1 -o plasma.png
just example matmul --report        also analyze the run and open the result
```

The image goes to `build/<name>.png` unless `-o` is given. The exit code is 1 if a pixel differs.

| Name | Level | Stage | Shows |
| :--- | :--- | :---: | :--- |
| `gradient` | Basic | 1 | Thread and workgroup IDs, arguments in `CONST`, integer arithmetic |
| `matmul` | Medium | 2 | A loop over `GLOB`, mixed `q8.24` and `q16.16`, three launches that share buffers |
| `matmul_tuned` | Medium | 2 | The same image with a shorter loop: scalar indices, and `FMA.i32` for addresses |
| `mandelbrot` | Advanced | 2 | A loop in which lanes finish at different times, saturating `PACK` |
| `plasma` | Advanced | 3 | `f16` and `f16x2`, register halves, `SFU`, NaN handling |

All of them run on every target. `matmul.pcc` has the kernels of `matmul` in the kernel language
([`lang/README.md`](../lang/README.md)).

## Framebuffer
- It starts at address `0x1000`, the first buffer of the launch. `python -m sim.core` uses the same address.
- A pixel is one 32-bit word in the byte order of `PACK.rgb8`: red, green, blue, alpha (ISA-063).
- Pixel `(x, y)` is word `y * width + x`, and row 0 is at the top.
- A pixel that no kernel writes is a fault, not black (SIM-002).
- Width and height must be multiples of 8, because a workgroup draws 8 × 8 pixels.

## Adding an example
Add a module with `STAGE`, `SIZE`, `draw(host)` and `reference(width, height)`, and list it in
`examples/__init__.py` and in `SIZES` in `tests/test_examples.py`. The reference must not use the
arithmetic in `sim/`, or the comparison would prove nothing.
