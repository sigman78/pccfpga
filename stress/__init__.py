"""Stress kernels: small versions of real workloads that look for weak points of the ISA.

See stress/README.md.
"""

from stress import (
    adpcm,
    bfs,
    bitonic,
    bitonic_shuffle,
    feedback,
    histogram,
    join,
    mesh,
    particles,
    raster,
    sad,
    scan,
    scan_shuffle,
    sobel,
    spectral,
    sphere_trace,
    spmv,
)

# Each module has run(host) and reference().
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
# From the study of other cores on the branch core-v2-study. They are not in the baseline of the counters.
STUDY = {"feedback": feedback, "spmv": spmv, "join": join, "adpcm": adpcm}
