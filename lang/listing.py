"""What the compiler made of a file: instructions next to their source lines, and registers."""

from lang.emit import Places
from lang.kernel import CompiledKernel
from lang.shader import CompiledShader
from lang.source import Source
from sim.asm import Program
from sim.disasm import format_instr


def loop_of_pixels(program: Program) -> range:
    """The instructions that run for every 8 or 16 pixels. The others run once per row."""
    last = max(n for n, i in enumerate(program.instrs) if i.name == "BRA")
    return range(last + 1 + program.instrs[last].imm, last + 1)


def registers(program: Program) -> str:
    isa, used = program.isa, {"vGPR": set(), "sGPR": set(), "predicate": set()}
    for line in program.lines:
        for reg in line.regs.values():
            for kind, ids in (("vGPR", isa.vgpr), ("sGPR", isa.sgpr)):
                if reg.id in ids:
                    used[kind].add(reg.id)
        if line.instr.name in ("CMP", "PLOG"):
            used["predicate"].add(line.instr.rd)
    return ", ".join(f"{len(ids)} {kind}{'s' * (len(ids) != 1)}" for kind, ids in used.items())


def listing(shader: CompiledShader, width: int = 320, height: int = 240) -> str:
    program, places = shader.make(width, height)
    pixels = loop_of_pixels(program)
    count = len(program.lines)
    drawn = 8 * sum(program.instrs[n].name == "ST" for n in pixels)
    title = [
        f"{shader.source.name}, {width} x {height}",
        f"{count} instructions: {count - len(pixels)} once per row, "
        f"{len(pixels)} for {drawn} pixels",
        registers(program),
    ]
    parts = {0: "once per row", pixels.start: f"for {drawn} pixels", pixels.stop: "once per row"}
    return _lines(title, program, places, parts)


def kernel_listing(kernel: CompiledKernel) -> str:
    program, places, shared = kernel.made
    title = [
        f"{kernel.source.name}, kernel {kernel.name}",
        f"{len(program.lines)} instructions, {shared} bytes of LDS",
        registers(program),
        f"arguments: {', '.join(kernel.arguments) or 'none'}",
        "",
    ]
    return _lines(title, program, places, {})


def _lines(title: list[str], program: Program, places: Places, parts: dict[int, str]) -> str:
    text = title
    shown: tuple[Source, int] | None = None
    for n, (instr, (at, _)) in enumerate(zip(program.instrs, places, strict=True)):
        if n in parts:
            text += ["", f"-- {parts[n]} --"]
            shown = None
        if at and (at.source, at.line) != shown:
            shown = at.source, at.line
            source = at.source.text.split("\n")[at.line - 1].strip()
            text.append(f"{at.source.name}:{at.line}: {source}")
        to = program.lines[n].regs.get("rd")
        line = format_instr(program.isa, instr, to and to.type, numbers=True)
        text.append(f"{n:8}  {line}")
    return "\n".join(text) + "\n"
