"""Compile a kernel. The result can be launched like a `sim.asm.Kernel`."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from pathlib import Path

from lang.build import COSTS, finish, make
from lang.check import Buffer, Checker, Result, Vector
from lang.emit import Places
from lang.include import read, whole
from lang.ir import Array, Block, Graph, Machine, Value, interpret, walk
from lang.shader import prelude
from lang.source import CompileError, Position, Source, not_too_deep
from lang.syntax import TYPES, Function, Module, parse
from sim.asm import Program
from sim.memory import Limit, Memory

WARP, MOST_THREADS = 8, 64  # ARCH-010
POWERS = (1, 2, 4, 8)
SIZES = {"b32": 4, "f16": 2, "u16": 2, "i16": 2, "u8": 1, "i8": 1}


@dataclass(frozen=True)
class CompiledKernel:
    source: Source
    name: str
    costs: str = COSTS  # the profile of spec/costs.yaml to make it fast for

    @classmethod
    def load(cls, path: Path, name: str | None = None, costs: str = COSTS) -> "CompiledKernel":
        """The kernel `name` of a file, or its only one."""
        source = read(path)
        found = kernel_names(source)
        if name is None and len(found) == 1:
            name = found[0]
        if name not in found:
            wanted = f"no kernel `{name}`" if name else "not exactly one kernel"
            known = ", ".join(found) or "none"
            raise CompileError(f"the file has {wanted}, but: {known}", Position(source, 0))
        return cls(source, name, costs)

    @classmethod
    def load_all(cls, path: Path, costs: str = COSTS) -> list["CompiledKernel"]:
        """The kernels of a file, in their order."""
        source = read(path)
        return [cls(source, name, costs) for name in kernel_names(source)]

    @cached_property
    def module(self) -> Module:
        return whole(self.source)

    @cached_property
    def entry(self) -> Function:
        return next(f for f in self.module.functions if (f.role, f.name) == ("kernel", self.name))

    @cached_property
    def size(self) -> tuple[int, int] | None:
        """Width and height of a workgroup, if the kernel says it: `kernel(8, 8) void ...`."""
        if not self.entry.size:
            return None
        constants = (*prelude().constants, *self.module.constants)
        checker = Checker(Module((), (), (), constants, self.module.structs), Graph(), {})
        width, height = (int(checker.constant_length(n, n.at)) for n in self.entry.size)
        if width * height % WARP or width * height > MOST_THREADS:
            message = f"a workgroup has 8, 16, ... or {MOST_THREADS} threads, not {width * height}"
            raise CompileError(message, self.entry.size[0].at)
        return width, height

    def check_size(self, block: tuple[int, int]) -> None:
        """Every launch asks this. A kernel that divides its work is wrong for another size."""
        if self.size and tuple(block) != self.size:
            wanted, found = ("{} x {}".format(*size) for size in (self.size, block))
            raise ValueError(f"`{self.name}` needs workgroups of {wanted} threads, not {found}")

    @property
    def arguments(self) -> tuple[str, ...]:
        """The names of the words that the host passes, in their order."""
        return tuple(p.name for p in self.entry.parameters)

    def tree(self, fast: bool = True) -> tuple[Block, int]:
        """The whole kernel, and how many bytes of LDS it needs."""
        g, entry = Graph(fast), self.entry
        if entry.type != "void":
            raise CompileError("a kernel must be `kernel void name(...)`", entry.at)
        program = g.block

        def special(name: str) -> Result:
            return g.special(f"sr_{name}", "i32")

        def thread_position(axis: str) -> Result:
            warps = self.size[0] // WARP if self.size else 0  # side by side
            if fast and axis == "y" and warps and self.size[0] == warps * WARP and warps in POWERS:
                # Every warp is inside of one row, so the row is uniform.
                shift = g.constant("u32", warps.bit_length() - 1)
                return g.bits(g.binary("SHR", g.special("sr_warp_id"), shift), "i32")
            return special(f"tid_{axis}")

        def position(axis: str) -> Result:
            side = special(f"bdim_{axis}")
            if self.size:
                side = g.constant("i32", self.size["xy".index(axis)])
            start = g.binary("MUL", special(f"bid_{axis}"), side)
            return g.binary("ADD", start, thread_position(axis), products=(True, False))

        warp = g.binary("SHL", g.special("sr_warp_id"), g.constant("u32", 3))
        column, row = position("x"), position("y")
        thread_x, thread_y = thread_position("x"), thread_position("y")
        built_in: dict[str, Result] = {
            "column": column,
            "row": row,
            "pixel": Vector((column, row)),
            "thread": g.binary("ADD", g.bits(warp, "i32"), special("lane_id")),
            "thread_x": thread_x,
            "thread_y": thread_y,
            "thread_pixel": Vector((thread_x, thread_y)),
            "workgroup_x": special("bid_x"),
            "workgroup_y": special("bid_y"),
            "workgroup_width": special("bdim_x"),
            "workgroup_height": special("bdim_y"),
        }
        if self.size:
            sides = zip(("workgroup_width", "workgroup_height"), self.size, strict=True)
            built_in |= {name: Fraction(side) for name, side in sides}
        functions = (*prelude().functions, *self.module.functions)
        constants = (*prelude().constants, *self.module.constants)
        checker = Checker(Module(functions, (), (), constants, self.module.structs), g, built_in)
        checker.workgroup = self.size
        values: list[Result] = []
        for n, p in enumerate(entry.parameters):
            space, *rest = p.type.split()
            if space == "shared" or not rest and p.type not in (*TYPES, "bool"):
                raise CompileError(f"the host cannot pass a {p.type}", p.at)
            if rest:
                lengths = (None,) * len(p.lengths)  # the kernel itself says what they are
                base = g.word(n, "u32")
                whole = Array(p.name, checker.size(rest[0], p.at)[0], lengths, word=n)
                array = Buffer(space, rest[0], base, lengths=lengths, image=p.image, whole=whole)
                values.append(array)
            elif p.type == "bool":
                values.append(g.compare("ne", g.word(n, "u32"), g.constant("u32", 0)))
            else:
                values.append(g.word(n, p.type))
        checker.inline(entry, values, [p.at for p in entry.parameters])
        # What a file includes is checked only as far as it is used.
        with not_too_deep(lambda: entry.at):
            checker.unused(self.source)
            finish(program, g, checker, fast)
        return program, checker.shared_bytes

    @cached_property
    def compiled(self) -> tuple[Block, int]:
        return self.tree()

    @cached_property
    def made(self) -> tuple[Program, Places, int]:
        tree, shared_bytes = self.compiled
        with not_too_deep(lambda: self.entry.at):
            return *make(tree, self.costs), shared_bytes

    def program(self) -> Program:
        return self.made[0]

    @cached_property
    def launches(self) -> dict[str, int]:
        """The kernels that this one may launch, with their numbers in the table."""
        names = [f.name for f in self.module.functions if f.role == "kernel"]
        items = walk(self.compiled[0])
        found = {i.mods[0] for i in items if isinstance(i, Value) and i.op == "LAUNCH"}
        return {name: n for n, name in enumerate(names) if name in found}

    def check_table(self, kernels: Sequence[object]) -> None:
        """`LAUNCH` has the number of a kernel, so each must be where this one expects it. It must
        also be from the same file, because the compiler has checked the arguments with that."""
        for name, number in self.launches.items():
            kernel = kernels[number] if number < len(kernels) else None
            found = getattr(kernel, "name", None)
            message = (
                f"`{self.name}` launches `{name}` as kernel {number} of the table, but there is"
            )
            if found != name:
                raise ValueError(f"{message} {f'`{found}`' if found else 'no such one'}")
            if isinstance(kernel, CompiledKernel) and kernel.source.text != self.source.text:
                raise ValueError(f"{message} one of another file, {kernel.source.name}")

    @property
    def lds_bytes(self) -> int:
        return self.made[2]

    def limits(
        self, words: Sequence[int], block: tuple[int, int], memory: Memory
    ) -> dict[int, Limit]:
        """The array of each memory instruction in a launch, for the simulator."""
        if len(words) != len(self.arguments):
            wanted = f"{len(self.arguments)} words, not {len(words)}"
            raise ValueError(f"`{self.name}` needs {wanted}: {', '.join(self.arguments)}")
        _, places, _ = self.made
        found: dict[int, Limit] = {}
        for pc, (at, array) in enumerate(places):
            if array is None:
                continue
            start = array.start if array.word is None else words[array.word] & 0xFFFFFFFF
            count = array.count(words, block)
            if array.word is not None and (buffer := memory.buffer_end(start)) is not None:
                fits = (buffer - start) // array.element
                if count is not None and count > fits:
                    wrong = f"declares {count} elements, but its buffer has {fits}"
                    raise ValueError(f"`{array.name}` of `{self.name}` {wrong}")
                count = fits if count is None else count
            if count is None:  # its address is in no buffer, which every access reports (SIM-011)
                continue
            end = start + count * array.element
            found[pc] = Limit(array.name, start, end, array.element, str(at))
        return found


def kernel_names(source: Source) -> list[str]:
    return [f.name for f in parse(source).functions if f.role == "kernel"]


class _Thread(Machine):
    def __init__(
        self,
        words: list[int],
        specials: dict[str, int],
        glob: Memory,
        lds: Memory,
        launched: dict[tuple, tuple[int, int]],
    ):
        super().__init__(words)
        self.specials, self.spaces, self.launched = specials, {"glob": glob, "lds": lds}, launched

    def special(self, name: str) -> int:
        return self.specials[name]

    def launch(self, place: tuple, what: int, address: int) -> None:
        """The first thread of a warp launches. The others get there with it, and must agree."""
        key = (self.specials["sr_warp_id"], *place)
        if self.launched.setdefault(key, (what, address)) != (what, address):
            raise RuntimeError("the threads of a warp do not agree about a launch")

    def load(self, space: str, address: int, format: str) -> int:
        return self.spaces[space].load(address, SIZES[format], signed=format[0] == "i")

    def store(self, space: str, address: int, format: str, value: int) -> None:
        size = SIZES[format]
        self.spaces[space].store(address, size, value & (1 << 8 * size) - 1)


def interpret_kernel(
    kernel: CompiledKernel,
    words: list[int],
    memory: Memory,
    block: tuple[int, int],
    grid: tuple[int, int] = (1, 1),
    fast: bool = True,
) -> list[tuple[int, int]]:
    """Run the tree alone, one thread after the other up to each barrier.

    Returns what each `LAUNCH` would hand over: its sum and the address of the arguments, one
    workgroup after the other, in it one warp after the other, and those of a warp in their order.
    """
    kernel.check_size(block)
    tree, shared_bytes = kernel.tree(fast)
    words = [w & 0xFFFFFFFF for w in words]
    entries: list[tuple[int, int]] = []
    for group_y in range(grid[1]):
        for group_x in range(grid[0]):
            lds = Memory.lds(shared_bytes)
            threads: list[Iterator[None]] = []
            launched: dict[tuple, tuple[int, int]] = {}
            for n in range(block[0] * block[1]):
                specials = {
                    "sr_tid_x": n % block[0],
                    "sr_tid_y": n // block[0],
                    "sr_lane_id": n % WARP,
                    "sr_warp_id": n // WARP,
                    "sr_bid_x": group_x,
                    "sr_bid_y": group_y,
                    "sr_bdim_x": block[0],
                    "sr_bdim_y": block[1],
                }
                threads.append(interpret(tree, _Thread(words, specials, memory, lds, launched)))
            while threads:
                threads = [t for t in threads if next(t, "end") is None]
            entries += [launched[key] for key in sorted(launched)]
    return entries
