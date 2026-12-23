"""What the compiler made of a file: instructions next to their source lines, and registers."""

from lang.shader import CompiledShader
from lang.source import Source
from sim.asm import Program
from sim.disasm import format_instr


def loop_of_pixels(program: Program) -> range:
    """The instructions that run for every 8 pixels. The others run once per row."""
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
    text = [
        f"{shader.source.name}, {width} x {height}",
        f"{count} instructions: {count - len(pixels)} once per row, {len(pixels)} for 8 pixels",
        registers(program),
    ]
    shown: tuple[Source, int] | None = None
    for n, (instr, at) in enumerate(zip(program.instrs, places, strict=True)):
        if n in (0, pixels.start, pixels.stop):
            part = "for 8 pixels" if n == pixels.start else "once per row"
            text += ["", f"-- {part} --"]
            shown = None
        if at and (at.source, at.line) != shown:
            shown = at.source, at.line
            source = at.source.text.split("\n")[at.line - 1].strip()
            text.append(f"{at.source.name}:{at.line}: {source}")
        text.append(f"{n:8}  {format_instr(program.isa, instr)}")
    return "\n".join(text) + "\n"
