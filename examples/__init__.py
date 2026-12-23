"""Example kernels that draw into a framebuffer. See examples/README.md."""

from examples import gradient, mandelbrot, matmul, plasma

# In order of difficulty. Each module has STAGE, SIZE, draw(host) and reference(width, height).
EXAMPLES = {
    "gradient": gradient,
    "matmul": matmul,
    "mandelbrot": mandelbrot,
    "plasma": plasma,
}
