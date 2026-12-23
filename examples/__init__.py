"""Example kernels that draw into a framebuffer. See examples/README.md."""

from examples import gradient, mandelbrot, matmul, matmul_tuned, plasma

# In order of difficulty. Each module has ABOUT, STAGE, SIZE, draw(host)
# and reference(width, height).
EXAMPLES = {
    "gradient": gradient,
    "matmul": matmul,
    "matmul_tuned": matmul_tuned,
    "mandelbrot": mandelbrot,
    "plasma": plasma,
}
