"""Assembler tests: text round trip (SIM-001), syntax (DEC-030), DSL, .hex export and the CLI."""

import random
from dataclasses import replace

import pytest
from test_encoding import ISA, VARIANTS, random_instr

from sim import asm, f16
from sim.asm import AsmError, C, Kernel, parse
from sim.disasm import disasm, format_instr


def words(source):
    return parse(source).words()


def test_text_round_trip_for_every_variant():
    """SIM-001: word -> text -> word -> text, with branches kept inside the program."""
    rng = random.Random(1)
    instrs = [random_instr(rng, *variant) for variant in VARIANTS for _ in range(20)]
    rng.shuffle(instrs)
    for pc, i in enumerate(instrs):
        if ISA.branch_offset(i) is not None:
            instrs[pc] = replace(i, imm=rng.randrange(len(instrs)) - (pc + 1))
    encoded = [ISA.encode(i) for i in instrs]
    text = "".join(disasm(ISA, w) + "\n" for w in encoded)
    program = parse(text)
    assert program.words() == encoded
    assert program.text() == text


# Each pair is non-canonical source and the canonical text it stands for.
EQUIVALENT = [
    ("@p0 ADD.u32 v0, v1, v2", "ADD.u32 v0, v1, v2"),
    ("ADD.b32 v0,v1,v2 // comment", "ADD.u32 v0, v1, v2"),
    ("LD.b32.glob v2,[s0+v0+16]", "LD.b32.glob v2, [s0 + v0 + 16]"),
    ("FMA.i32 v0,v1,v2,v3,0x10", "FMA.i32 v0, v1, v2, v3, 16"),
    ("MOVI v0, -1", "MOVI v0, 0xffffffff"),
    ("MOVI:i32 v0, 65536", "MOVI v0, 0x00010000"),
    ("MOVI v0, 1.5_f16", "MOVI v0, 0x00003e00"),
    ("MOVI:f16 v0, -0.0_f16", "MOVI v0, 0x00008000"),
    ("MOVI v0, 1e3_f16", "MOVI v0, 0x000063d0"),
    ("MOVI v0, 1_f16", "MOVI v0, 0x00003c00"),
    ("MOVI:f16 v0, 1", "MOVI v0, 0x00000001"),  # without the suffix, a number is the bits
    ("LD.b32.glob:f16 v2, [s0 + v0 + 0]", "LD.b32.glob v2, [s0 + v0]"),
    ("LD.b32.const s0, [sr_zero + sr_zero + 0]", "LD.b32.const s0, [0]"),
    ("LD.b32.const s0, [sr_zero + sr_zero + 8]", "LD.b32.const s0, [8]"),
    ("LD.b32.glob s1, [s0 + sr_zero + -4]", "LD.b32.glob s1, [s0 + -4]"),
    ("ST.b32.lds [v1+sr_zero], v0", "ST.b32.lds [v1], v0"),
    ("ATOM_ADD.u32.lds v0, [sr_zero + v1 + 0], v2", "ATOM_ADD.u32.lds v0, [sr_zero + v1], v2"),
    ("FMA.u32 v0, v1, v2, v3, 0", "FMA.u32 v0, v1, v2, v3"),
    ("ITOF.i32 v0, v1, 0", "ITOF.i32 v0, v1"),
    ("ADD.i32 v0, v1:i32, v2", "ADD.i32 v0, v1, v2"),
    ("CMP.i32.gt p1, v0, v1", "CMP.i32.lt p1, v1, v0"),
    ("CMP.u32.ge p1, v0, v1", "CMP.u32.le p1, v1, v0"),
    (".a: BRA.none .a", "BRA.z sr_exec, -1"),
    ("BRA .b\n.b:\nEXIT", "BRA 0\nEXIT"),
    ("ADD.f16 v0,v1:f16,v2", "ADD.f16 v0, v1, v2"),
    ("CMP.f16.gt p1, v0, v1", "CMP.f16.lt p1, v1, v0"),
    ("ADD.u32 v0,v1,0x10", "ADD.u32 v0, v1, 16"),
    ("AND.u32 v0, v1, 0xFFFFFF00", "AND.u32 v0, v1, -256"),
    ("ADD.f16 v0, v1, 0", "ADD.f16 v0, v1, 0x0000"),
    ("CMP.i32.gt p1, -5, v0", "CMP.i32.lt p1, v0, -5"),
    ("FMA.f16 v0, v1, 20.25, v2", "FMA.f16 v0, v1, 0x4d10, v2"),
    ("FMA.f16 v0, v1, 20.25_f16, v2", "FMA.f16 v0, v1, 0x4d10, v2"),
    ("ADD.f16 v0, v1, 1", "ADD.f16 v0, v1, 0x3c00"),  # decimal is the value, and hex the bits
    ("ADD.f16 v0, v1, 0x1", "ADD.f16 v0, v1, 0x0001"),
    ("ADD.f16 v0, v1, 6e-08", "ADD.f16 v0, v1, 0x0001"),
    ("CMP.f16.gt p1, -1, v0", "CMP.f16.lt p1, v0, 0xbc00"),
]


def test_every_f16_has_a_decimal_text():
    """ISA-083: also subnormal numbers. Infinity and NaN stay bits."""
    for bits in range(1 << 16):
        movi = parse(f"MOVI v0, {bits}").instrs[0]
        text = format_instr(ISA, movi, "f16", numbers=True)
        assert text.endswith("_f16") == (bits & 0x7FFF < 0x7C00)
        if bits % 7 == 0 or bits & 0x3FF in (0, 1, 0x3FF):
            assert words(text) == words(f"MOVI v0, {bits}")
        elif text.endswith("_f16"):
            assert f16.from_text(text.split()[-1].removesuffix("_f16")) == bits
    assert format_instr(ISA, movi, "u32", numbers=True) == "MOVI v0, 0x0000ffff"
    assert format_instr(ISA, movi) == "MOVI v0, 0x0000ffff"


def test_a_number_in_an_instruction_can_be_shown_as_f16():
    """DEC-120: the instruction says the type, so no suffix. Infinity and NaN stay bits."""
    for bits, number in ((0x4D10, "20.25"), (0x8000, "-0.0"), (1, "6e-08"), (0x7C00, "0x7c00")):
        instr = parse(f"ADD.f16 v0, v1, {bits:#x}").instrs[0]
        text = format_instr(ISA, instr, numbers=True)
        assert text == f"ADD.f16 v0, v1, {number}"
        assert words(text) == words(format_instr(ISA, instr))
    instr = parse("ADD.i32 v0, v1, -100").instrs[0]
    assert format_instr(ISA, instr, numbers=True) == "ADD.i32 v0, v1, -100"


@pytest.mark.parametrize(("source", "canonical"), EQUIVALENT)
def test_accepted_spellings(source, canonical):
    program = parse(source)
    assert program.text() == canonical + "\n"
    assert words(canonical) == program.words()


REJECTED = {
    "FOO v0": "unknown instruction",
    "ADD v0, v1, v2": "needs a type",
    "LD.glob.b32 v0, [s0 + s0 + 0]": "needs a type",
    "LD.b32 v0, [s0 + s0 + 0]": "needs one of",
    "ADD.u32.rnd v0, v1, v2": "does not take",
    "FMA.i32.sat v0, v1, v2, v3, 0": "does not take|needs one of",
    "FMA.i32 v0, v1, v2, v3, 33": "outside 0..32",
    "ITOF.i32 v0": "must look like.*last number is optional",
    "LD.b32.glob v0, []": "must look like",
    "LD.b32.glob v0, [s0 + v0 + v1]": "not a number",
    "LD.b32.glob v0, [s0 + 4 + v0]": "not a register",
    "LD.b32.glob v0, [s0 + 4 + 4]": "not a register",
    "ITOF.i32 v0, v1, 32": "outside 0..31",
    "ADD.u32 v0, v1": "must look like",
    "ADD.u32 v0, v1, v2, v3": "must look like",
    "ADD.u32 v0, v1, v128": "no register",
    "ADD.u32 v0, v1, x2": "not a register",
    "ADD.u32 v0:i32, v1, v2": "destination",
    "BRA .nowhere": "undefined label",
    "BRA 5": "outside the program",
    ".a:\n.a: EXIT": "already defined",
    "NOP\n@~p0 ADD.u32 v0, v1, v2": "line 2.*~p0 is illegal",
    "ADD.u32 s0, v1, s2": "must be uniform",
    "ADD.f16 v0, v1.h, v2": "not a register",
    "FMA.f16 v0, v1, v2, v3, 0": "must look like",
    "FMA.f16.rnd v0, v1, v2, v3": "illegal type f16 for rnd",
    "ADD.u32 v0, 5, v1": "rs1 must be a register. Only rs2 can be a number",
    "CMP.i32.gt p1, v0, 5": "rs1 must be a register. Only rs2 can be a number",
    "ADD.i32 v0, v1, 32768": "outside -32768..32767",
    "ADD.f16 v0, v1, 0x10000": "outside 0..65535",
    "ADD.i32 v0, v1, 1.5": "not a register",
    "ADD.i32 v0, v1, 1.5_f16": "is no i32",
    "ADD.i32 v0, v1, c_imm": "write the number itself",
    "FMA.i32 v0, v1, 5, v2, 1": "5 is not a register",
    "FMA.i32 v0, v1, c_imm, v2, 1": "write the number itself",
}


@pytest.mark.parametrize(("source", "message"), REJECTED.items())
def test_rejected_source(source, message):
    with pytest.raises(AsmError, match=message):
        words(source)


def test_dsl_matches_text():
    k = Kernel()
    base, n = k.sreg("u32"), k.sreg("u32")
    x, p, q = k.vreg(), k.preg(), k.preg()
    k.MOVI(base, 0x1000)
    k.MOVI(n, 8)
    k.label("loop")
    k.LD.b32.glob(x, base, C.sr_zero, 4)
    k.CMP.i32.gt(p, x, C.c_one)
    k.PLOG.and_(q, p, ~p)
    k.ADD.i32(x, x, C.c_one, guard=~q)
    k.SUB.u32(n, n, C.c_one)
    k.BRA.nz(n, "loop")
    k.EXIT()
    program = k.program()
    program.check()
    assert program.vgpr_count == 1
    assert program.words() == words("""
        MOVI s0, 0x1000
        MOVI s1, 8
    .loop:
        LD.b32.glob v0, [s0 + sr_zero + 4]
        CMP.i32.gt p1, v0, c_one
        PLOG.and p2, p1, ~p1
        @~p2 ADD.i32 v0, v0, c_one
        SUB.u32 s1, s1, c_one
        BRA.nz s1, .loop
        EXIT
    """)


def test_dsl_numbers():
    """ISA-090"""
    k = Kernel()
    v, s = k.vreg("i32"), k.sreg("f16")
    k.ADD.i32(v, v, 100)
    k.FMA.f16(s, s, 0x4248, s)
    assert k.program().text() == "ADD.i32 v0, v0, 100\nFMA.f16 s0, s0, 0x4248, s0\n"
    with pytest.raises(AsmError, match="rs2 cannot be a number, because imm16 has another use"):
        k.FMA.i32(v, v, 100, v, 1)
    with pytest.raises(AsmError, match="rs1 must be a register"):
        k.ADD.i32(v, 100, v)


def test_dsl_conversion():
    k = Kernel()
    x, y = k.vreg("f16"), k.vreg("i32")
    k.MOVI(x, 0x3E00)
    k.FTOI.i32.rnd(y, x, 4)
    program = k.program()
    program.check()
    assert program.words() == words("MOVI v0, 0x3E00\nFTOI.i32.rnd v1, v0, 4")


def test_warp_if_else():
    """ARCH-030: the sequence from docs/architecture.md, with scratch registers returned."""
    k = Kernel()
    p, x = k.preg(), k.vreg("u32")
    with k.warp_if(p) as block:
        k.MOVI(x, 1)
        block.otherwise()
        k.MOVI(x, 2)
    k.EXIT()
    assert k.sreg().id == ISA.sgpr.start
    program = k.program()
    program.check()
    assert program.words() == words("""
        SAVEXEC s0, p1, .else
        MOVI v0, 1
    .else:
        SETEXEC.xor s0, .end
        MOVI v0, 2
    .end:
        SETEXEC s0
        EXIT
    """)


def test_exec_branch_target_is_optional():
    """ISA-044 and ISA-080: no target, a written 0 and a label on the next line are the same."""
    for text in ("SETEXEC s0", "SAVEXEC s0, ~p1", "SETEXEC.xor s0"):
        plain = words(f"{text}\nEXIT")
        assert plain == words(f"{text}, 0\nEXIT") == words(f"{text}, .a\n.a: EXIT")
        assert parse(f"{text}, 0\nEXIT").text() == f"{text}\nEXIT\n"
        assert words(text)  # as the last instruction, which has no next one
        with pytest.raises(AsmError, match="outside the program"):
            parse(f"{text}, .end\n.end:")
        with pytest.raises(AsmError, match="branch target is optional"):
            parse(f"{text}, 1, 2")
    assert words("SETEXEC.set s0, 1\nNOP\nEXIT") == words("SETEXEC s0, .a\nNOP\n.a: EXIT")
    with pytest.raises(AsmError, match="set, xor"):
        parse("SETEXEC.or s0")
    k = Kernel()
    with pytest.raises(AsmError, match="takes 3 operands"):
        k.SAVEXEC(k.sreg())


def test_warp_if_nests_and_rejects_second_else():
    k = Kernel()
    p, q = k.preg(), k.preg()
    with k.warp_if(p) as outer:
        with k.warp_if(q):
            k.NOP()
        outer.otherwise()
        with pytest.raises(AsmError, match="already has"):
            outer.otherwise()
    k.EXIT()
    text = k.program().text()
    assert "SAVEXEC s0, p1" in text and "SAVEXEC s1, p2" in text


def test_dsl_misuse():
    k = Kernel()
    v = k.vreg()
    with pytest.raises(AttributeError):
        k.FOO(v)
    with pytest.raises(AttributeError):
        _ = C.c_nothing
    with pytest.raises(AsmError, match="must be a register"):
        k.ADD.u32(v, 1, v)
    k.free(v)
    with pytest.raises(AsmError, match="already free"):
        k.free(v)


def readmemh(text):
    """Read hex text the way `$readmemh` does: drop comments, then split on whitespace."""
    return [int(w, 16) for line in text.splitlines() for w in line.split("//")[0].split()]


def test_cli_writes_readmemh_file(tmp_path):
    source, output = tmp_path / "k.s", tmp_path / "k.hex"
    source.write_text("MOVI v0, 3\nEXIT\n", encoding="utf-8")
    assert asm.main([str(source), "-o", str(output)]) == 0
    raw = output.read_bytes()
    assert b"\r" not in raw
    assert raw.splitlines()[0] == b"4000000000000003 // MOVI v0, 0x00000003"
    assert readmemh(raw.decode()) == words("MOVI v0, 3\nEXIT")


@pytest.mark.parametrize(
    ("source", "message"),
    [("ADD.u32 v0, v1", "must look like"), ("MOVI:i32 v0, 1\nADD.u32 v1, v0, v0", "bitcast")],
)
def test_cli_reports_errors(tmp_path, capsys, source, message):
    path = tmp_path / "k.s"
    path.write_text(source, encoding="utf-8")
    assert asm.main([str(path)]) == 1
    out, err = capsys.readouterr()
    assert out == "" and message in err
