"""Stress kernels: small versions of real workloads that look for weak points of the ISA.

See stress/README.md.
"""

from stress import (
    bfs,
    bitonic,
    bitonic_shuffle,
    histogram,
    raster,
    sad,
    scan,
    scan_shuffle,
    sobel,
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
}
