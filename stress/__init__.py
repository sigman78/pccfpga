"""Stress kernels: small versions of real workloads that look for weak points of the ISA.

See stress/README.md.
"""

from stress import (
    bfs,
    bitonic,
    bitonic_shuffle,
    histogram,
    mesh,
    particles,
    raster,
    sad,
    scan,
    scan_shuffle,
    sobel,
    spectral,
    sphere_trace,
)

# Each module has STAGE, run(host) and reference().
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
# Written in the kernel language only, so there is no version by hand to compare with.
COMPILED_ONLY = {"particles", "mesh", "spectral"}
