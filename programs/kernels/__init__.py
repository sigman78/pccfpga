"""Kernels that a host launches, with data and a reference for each. See README.md."""

from programs.kernels import (
    adpcm,
    bfs,
    bitonic,
    bitonic_shuffle,
    feedback,
    fft,
    gradient_blocks,
    histogram,
    join,
    mandelbrot,
    matmul,
    matmul_tuned,
    mesh,
    particles,
    plasma_blocks,
    raster,
    sad,
    scan,
    scan_shuffle,
    sobel,
    spectral,
    sphere_trace,
    spmv,
)

# Small versions of real workloads. Each module has ABOUT, run(host) and reference().
KERNELS = {
    "sad": sad,
    "histogram": histogram,
    "bfs": bfs,
    "scan": scan,
    "scan_shuffle": scan_shuffle,
    "bitonic": bitonic,
    "bitonic_shuffle": bitonic_shuffle,
    "sobel": sobel,
    "raster": raster,
    "sphere_trace": sphere_trace,
    "particles": particles,
    "mesh": mesh,
    "spectral": spectral,
}
# Simple images, in order of difficulty. Each module has ABOUT, SIZE, draw(host) and
# reference(width, height).
IMAGES = {
    "gradient_blocks": gradient_blocks,
    "matmul": matmul,
    "matmul_tuned": matmul_tuned,
    "mandelbrot": mandelbrot,
    "plasma_blocks": plasma_blocks,
}
# Like KERNELS, but not in the baseline of the counters. All but `fft` are from the branch
# core-v2-study.
STUDY = {"feedback": feedback, "spmv": spmv, "join": join, "adpcm": adpcm, "fft": fft}
# Those of KERNELS that are written in the kernel language only, so there is no version by hand to
# compare with. All of STUDY is, too.
COMPILED_ONLY = {"particles", "mesh", "spectral"}
