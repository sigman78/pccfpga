"""Run a kernel or image of the catalogue on a host, whichever version its name means."""

import numpy as np

from host.launch import Arrays, Host, ImageHost
from lang.kernel import CompiledKernel
from programs.catalogue import NAMES, file_of
from sim.target import DEFAULT_TARGET


def launch(
    name: str, size: tuple[int, int] | None = None, target: str = DEFAULT_TARGET, **options
) -> tuple[Host, Arrays]:
    """All launches of one of NAMES. Returns the host, and what they have computed.

    `size` is for images. The other options are those of the host.
    """
    entry = NAMES[name]
    module, file = entry.module, file_of(name)
    assert module, f"{name} is no kernel"
    options = {"about": module.ABOUT} | options
    if entry.by_hand and file:  # else the module loads its kernels itself
        options["instead"] = CompiledKernel.load_all(file)
    if entry.kind == "image":
        width, height = size or module.SIZE
        host = ImageHost(width, height, target, **options)
        module.draw(host)
        return host, {"image": np.array(host.pixels(), np.uint32).reshape(height, width)}
    host = Host(target, **options)
    return host, module.run(host)


def reference(name: str, size: tuple[int, int] | None = None) -> Arrays:
    """What `launch` must compute."""
    entry = NAMES[name]
    module = entry.module
    assert module, f"{name} is no kernel"
    if entry.kind == "image":
        width, height = size or module.SIZE
        pixels = np.array(module.reference(width, height), np.uint32)
        return {"image": pixels.reshape(height, width)}
    return module.reference()


def differences(found: Arrays, expected: Arrays) -> list[str]:
    """What is wrong in the output, one line per array that differs."""
    problems = []
    if found.keys() != expected.keys():
        problems.append(f"arrays {sorted(found)} instead of {sorted(expected)}")
    for name in found.keys() & expected.keys():
        a, b = found[name], np.asarray(expected[name])
        if a.shape != b.shape:
            problems.append(f"{name} has shape {a.shape} instead of {b.shape}")
        elif len(wrong := np.argwhere(a != b)):
            at = tuple(map(int, wrong[0]))
            problems.append(f"{name}: {len(wrong)} of {a.size} differ, first {at}: ")
            problems[-1] += f"{a[at]} instead of {b[at]}"
    return problems
