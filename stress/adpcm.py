"""Decodes 192 blocks of sound in the format IMA ADPCM, one in each thread.

It is written in the kernel language only, in adpcm.pcc.

Looks at: loads and stores of 8 and 16 bits with a sign, a table that is read in every round, and a
long chain of integer operations where each needs the one before.
"""

from functools import cache
from pathlib import Path

import numpy as np

from host.launch import Arrays, Host
from lang.kernel import CompiledKernel

ABOUT = "Decodes 192 short blocks of compressed sound."
BLOCKS, LENGTH = 192, 64
CHANGES = [-1, -1, -1, -1, 2, 4, 6, 8]


def steps() -> list[int]:
    """The table of the format: each step is about 1.1 times the one before."""
    found = [*range(7, 15), 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66, 73, 80]
    found += [88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408]
    found += [449, 494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707]
    found += [1878, 2066, 2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484]
    found += [7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350]
    return [*found, 22385, 24623, 27086, 29794, 32767]


@cache
def kernel() -> CompiledKernel:
    return CompiledKernel.load(Path(__file__).with_suffix(".pcc"), "adpcm")


def decoded(code: int, value: int, index: int) -> tuple[int, int]:
    """The next sample and index."""
    step = steps()[index]
    difference = step >> 3
    for bit, part in ((4, step), (2, step >> 1), (1, step >> 2)):
        difference += part if code & bit else 0
    value += -difference if code & 8 else difference
    index += CHANGES[code & 7]
    return min(max(value, -32768), 32767), min(max(index, 0), 88)


@cache
def encoded() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Headers, codes, and the samples that a decoder must find."""
    rng = np.random.default_rng(11)
    time = np.arange(LENGTH)
    headers, codes, samples = [], [], []
    for n in range(BLOCKS):
        loud = 40000 if n % 8 == 0 else rng.uniform(200, 20000)  # some are too loud
        sound = loud * np.sin(time * rng.uniform(0.05, 0.9) + rng.uniform(0, 6))
        value, index = int(np.clip(sound[0], -32768, 32767)), int(rng.integers(20, 70))
        headers.append((value, index))
        for wanted in sound:
            # The code whose sample is closest. A real encoder computes it, with the same result.
            code = min(range(16), key=lambda c: abs(decoded(c, value, index)[0] - wanted))
            value, index = decoded(code, value, index)
            codes.append(code)
            samples.append(value)
    pairs = np.array(codes, np.uint8).reshape(-1, 2)
    packed = pairs[:, 0] | pairs[:, 1] << 4
    return np.array(headers, "<i2"), packed, np.array(samples, "<i2").reshape(BLOCKS, LENGTH)


def run(host: Host) -> Arrays:
    headers, codes, _ = encoded()
    tables = [np.array(steps(), "<i2"), np.array(CHANGES, np.int8)]
    arguments = [host.upload(a) for a in (headers, codes, *tables)]
    samples = host.alloc(BLOCKS * LENGTH, np.int16)
    host.launch(kernel(), [*arguments, samples, LENGTH], (32, 1), (BLOCKS // 32, 1))
    return {"samples": host.download(samples, BLOCKS * LENGTH, np.int16).reshape(BLOCKS, LENGTH)}


def reference() -> Arrays:
    return {"samples": encoded()[2]}
