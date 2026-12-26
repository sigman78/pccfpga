"""Encoding round-trip, disjointness and legality tests (SIM-001, ISA-001 to ISA-005)."""

import copy
import random
from dataclasses import replace

import pytest
import yaml

from sim.disasm import disasm
from sim.isa import SPEC_PATH, IllegalInstruction, Instr, Isa, SpecError, load

ISA = load()
V, S = ISA.vgpr.start, ISA.sgpr.start
REG = {r.name: r.id for r in ISA.named}
VARIANTS = [
    (op, type_, space)
    for op in ISA.ops
    for type_ in op.types or [None]
    for space in op.spaces or [None]
    if not (space and op.spaces[space].types) or type_ in op.spaces[space].types
]


def variant_id(variant):
    op, type_, space = variant
    return ".".join(x for x in (op.name, type_, space) if x)


def random_instr(rng, op, type_, space):
    """A random legal instruction of the given variant."""
    used = op.used_operands(space, type_)
    scalar = op.exec == "control" or (op.exec == "by_rd" and rng.random() < 0.5)
    named = [r for r in ISA.named if r.id != ISA.reg_imm]
    uniform = [*ISA.sgpr, *(r.id for r in named if r.uniform)]
    pools = {
        "dst": [*ISA.sgpr] if scalar else [*ISA.vgpr, REG["sr_zero"]],
        "vdst": [*ISA.vgpr, REG["sr_zero"]],
        "sdst": [*ISA.sgpr],
        "src": uniform if scalar else [*ISA.vgpr, *uniform, *(r.id for r in named)],
        "pdst": range(1, 8),
        "psrc": range(16),
        "s16": range(-(1 << 15), 1 << 15),
        "rel16": range(-(1 << 15), 1 << 15),
        "opt_rel16": range(-(1 << 15), 1 << 15),
        "shift": range(33),
        "fraction": range(32),
        "byte": range(4),
        "alpha": range(256),
        "lane": range(4 if type_ in ("u8", "i8", "unorm8") else 2),
        "u32": range(1 << 32),
    }
    values = {name: rng.choice(pools[kind]) for name, kind in used.items()}
    imm = values.pop("imm16", values.pop("imm32", 0))
    if ISA.takes_immediate(op.name, space, type_) and rng.random() < 0.25:  # ISA-090
        values["rs2"] = ISA.reg_imm
        imm = rng.getrandbits(16) - (0 if type_ == "f16" else 1 << 15)
    pred = 0 if scalar else rng.choice([p for p in range(16) if p != 8])
    return Instr(op.name, type_, space, pred, **values, imm=imm)


# Words worked out by hand from the field layout, independent of the encoder.
GOLDEN = [
    (0x0200_00_00_00_00_0000, "NOP"),
    (0x2124_02_00_01_00_0000, "@~p1 ADD.i32 v2, v0, v1"),
    (0x6005_83_81_C0_00_FFFC, "LD.u8.lds s3, [s1 + -4]"),
    (0x4000_07_00_DEADBEEF, "MOVI v7, 0xdeadbeef"),
    (0x0600_00_00_00_00_FFFF, "BRA -1"),
    (0x0601_00_C9_00_00_0005, "BRA.z sr_exec, 5"),
    (0x0E00_80_01_00_00_0000, "SAVEXEC s0, p1"),
    (0x0E00_80_09_00_00_0004, "SAVEXEC s0, ~p1, 4"),
    (0x1000_00_80_00_00_0000, "SETEXEC s0"),
    (0x1000_00_80_00_00_0001, "SETEXEC s0, 1"),
    (0x1001_00_80_00_00_FFFE, "SETEXEC.xor s0, -2"),
    (0x4200_01_02_03_0A_0000, "SEL.u32 v1, v2, v3, ~p2"),
    (0x2C05_03_00_01_02_0018, "FMA.i32.rnd v3, v0, v1, v2, 24"),
    (0x2C00_03_00_01_C0_0020, "FMA.u32 v3, v0, v1, sr_zero, 32"),
    (0x3A00_07_04_05_06_00FF, "PACK.u32.rgb8 v7, v4, v5, v6, 255"),
    (0x3A04_07_04_05_06_0000, "PACK.i32.rgb8 v7, v4, v5, v6, 0"),
    (0x3A08_07_04_05_06_00FF, "PACK.f16.rgb8 v7, v4, v5, v6, 255"),
    (0x3A09_07_07_05_00_0003, "PACK.f16.put8 v7, v7, v5, 3"),
    (0x3A02_82_80_81_00_0000, "PACK.u32.h16 s2, s0, s1"),
    (0x3C04_01_00_00_00_0003, "UNPACK.u8 v1, v0, 3"),
    (0x3C10_81_80_00_00_0001, "UNPACK.i16 s1, s0, 1"),
    (0x3C14_01_00_00_00_0001, "UNPACK.f16 v1, v0, 1"),
    (0x3C18_01_00_00_00_0002, "UNPACK.unorm8 v1, v0, 2"),
    (0x2008_00_01_02_00_0000, "ADD.f16 v0, v1, v2"),
    (0x2C08_00_01_02_03_0000, "FMA.f16 v0, v1, v2, v3"),
    (0x500A_01_00_01_00_0000, "CMP.f16.lt p1, v0, v1"),
    (0x2E04_00_01_00_00_0010, "ITOF.i32 v0, v1, 16"),
    (0x3E05_00_01_00_00_0018, "FTOI.i32.rnd v0, v1, 24"),
    (0x3E00_00_01_00_00_0000, "FTOI.u32 v0, v1"),
    (0x7009_00_01_00_00_0000, "SFU.f16.rsq v0, v1"),
    (0x700B_80_81_00_00_0000, "SFU.f16.cos s0, s1"),
    (0x4409_01_00_D0_00_0000, "SHFL.f16.xor v1, v0, c_one"),
    (0x6014_01_80_00_00_0002, "LD.f16.glob v1, [s0 + v0 + 2]"),
    (0x5006_03_00_80_00_0000, "CMP.i32.lt p3, v0, s0"),
    (0x2004_02_00_E0_00_0064, "ADD.i32 v2, v0, 100"),
    (0x3000_82_80_E0_00_FF00, "AND.u32 s2, s0, -256"),
    (0x2C08_00_01_E0_03_4248, "FMA.f16 v0, v1, 0x4248, v3"),
    (0x4000_07_00_E0000001, "MOVI v7, 0xe0000001"),
]


@pytest.mark.parametrize(("word", "text"), GOLDEN, ids=[text for _, text in GOLDEN])
def test_golden_words(word, text):
    assert disasm(ISA, word) == text
    assert ISA.encode(ISA.decode(word)) == word


@pytest.mark.parametrize("variant", VARIANTS, ids=variant_id)
def test_round_trip(variant):
    rng = random.Random(variant_id(variant))
    seen = {}
    for _ in range(200):
        instr = random_instr(rng, *variant)
        word = ISA.encode(instr)
        assert ISA.decode(word) == instr
        assert seen.setdefault(disasm(ISA, word), word) == word, "two words share one text"


@pytest.mark.parametrize("variant", VARIANTS, ids=variant_id)
def test_every_bit_flip_faults_or_round_trips(variant):
    rng = random.Random(variant_id(variant))
    for _ in range(20):
        word = ISA.encode(random_instr(rng, *variant))
        for bit in range(64):
            flipped = word ^ 1 << bit
            try:
                decoded = ISA.decode(flipped)
            except IllegalInstruction:
                continue
            assert ISA.encode(decoded) == flipped


@pytest.mark.parametrize("variant", VARIANTS, ids=variant_id)
def test_unused_bits_fault(variant):
    """DEC-006: every bit outside the used fields must be 0."""
    op, type_, space = variant
    used = set(op.used_operands(space, type_)) | {"op", "pred"}
    used |= {"type"} if op.types else set()
    used |= {"space"} if op.spaces else set()
    used |= {"rs2", "rs3", "imm16"} if "imm32" in used else set()
    instr = random_instr(random.Random(0), *variant)
    word = ISA.encode(instr)
    used |= {"imm16"} if instr.rs2 == ISA.reg_imm else set()
    for name in set(ISA.fields) - used:
        msb, lsb = ISA.fields[name]
        for bit in range(lsb, msb + 1):
            with pytest.raises(IllegalInstruction):
                ISA.decode(word | 1 << bit)


def test_every_immediate_field():
    """DEC-095: all 65536 values of imm16."""
    limits = [
        (Instr("FMA", "i32", "plain"), 33),
        (Instr("FMA", "f16", "plain"), 1),
        (Instr("ITOF", "u32"), 32),
        (Instr("FTOI", "i32", "rnd"), 32),
        (Instr("PACK", "f16", "put8"), 4),
        (Instr("PACK", "u32", "rgb8"), 256),
    ]
    for instr, limit in limits:
        word = ISA.encode(instr)
        for imm in range(limit):
            assert ISA.decode(word | imm).imm == imm
        for imm in range(limit, 1 << 16):
            with pytest.raises(IllegalInstruction):
                ISA.decode(word | imm)


def test_numbers_in_the_place_of_rs2():
    """ISA-090: every value of imm16, in every instruction that has no other use for it."""
    for name, type_, first in (
        ("ADD", "u32", -1 << 15),
        ("CMP", "i32", -1 << 15),
        ("SUB", "f16", 0),
    ):
        space, rd = ("lt", 1) if name == "CMP" else (None, V)
        numbers = range(first, first + (1 << 16))
        instrs = [Instr(name, type_, space, rd=rd, rs2=ISA.reg_imm, imm=n) for n in numbers]
        assert [ISA.decode(ISA.encode(i)) for i in instrs] == instrs
        for imm in (first - 1, first + (1 << 16)):
            with pytest.raises(IllegalInstruction):
                ISA.encode(replace(instrs[0], imm=imm))
    found = {(op.name, t, s) for op, t, s in VARIANTS if ISA.takes_immediate(op.name, s, t)}
    numeric = ("ADD", "SUB", "MIN", "MAX", "SEL")
    wanted = {(name, t, None) for name in numeric for t in ("u32", "i32", "f16")}
    wanted |= {(name, "u32", None) for name in ("MUL", "AND", "OR", "XOR", "SHL", "SHR")}
    wanted |= {("MUL", "i32", None), ("SHR", "i32", None), ("FMA", "f16", "plain")}
    wanted |= {("PACK", "u32", "h16"), ("PACK", "f16", "h16")}
    for t in ("u32", "i32", "f16"):
        wanted |= {("SHFL", t, s) for s in ("idx", "xor")}
        wanted |= {("CMP", t, s) for s in ("eq", "ne", "lt", "le")}
    assert found == wanted


def test_pack_and_unpack_reserved_codes():
    """DEC-097: only the listed `type`, `space` and `imm16` codes decode."""

    def legal(op, type_, space, imm):
        try:
            ISA.decode(op << 57 | type_ << 50 | space << 48 | imm)
        except IllegalInstruction:
            return False
        return True

    codes = [(t, s) for t in range(8) for s in range(4)]
    pack = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)]
    assert [c for c in codes if legal(0x1D, *c, 0)] == pack
    assert [c for c in codes if legal(0x1E, *c, 0)] == [(t, 0) for t in range(1, 7)]
    for type_, lanes in [(1, 4), (2, 4), (3, 2), (4, 2), (5, 2), (6, 4)]:
        assert sum(legal(0x1E, type_, 0, imm) for imm in range(1 << 16)) == lanes


def test_exec_branch_reserved_codes():
    """DEC-068: `space`, `type` and the unused fields of SAVEXEC and SETEXEC."""

    def legal(op, **fields):
        word = op << 57 | sum(value << ISA.fields[name][1] for name, value in fields.items())
        try:
            return ISA.encode(ISA.decode(word)) == word
        except IllegalInstruction:
            return False

    codes = [(t, s) for t in range(8) for s in range(4)]
    save, set_ = {"rd": S, "rs1": 1}, {"rs1": S}
    assert [(t, s) for t, s in codes if legal(0x07, **save, type=t, space=s)] == [(0, 0)]
    assert [(t, s) for t, s in codes if legal(0x08, **set_, type=t, space=s)] == [(0, 0), (0, 1)]
    for space in (0, 1):
        assert all(legal(0x08, **set_, space=space, imm16=n) for n in range(1 << 16))
        for unused in ("pred", "rd", "rs2", "rs3"):
            assert not legal(0x08, **set_, space=space, **{unused: 1})
        assert not legal(0x08, rs1=V, space=space)
        assert not legal(0x08, rs1=REG["sr_lane_id"], space=space)
    assert all(legal(0x07, **save, imm16=n) for n in range(1 << 16))
    for unused in ("pred", "rs2", "rs3"):
        assert not legal(0x07, **save, **{unused: 1})


def test_illegal_opcodes_fault():
    for code in set(range(128)) - set(ISA.by_code):
        with pytest.raises(IllegalInstruction):
            ISA.decode(code << 57)


ILLEGAL = {
    "DEC-001 p0 destination": Instr("CMP", "i32", "eq", rd=0),
    "DEC-002 signed store": Instr("ST", "i8", "glob"),
    "DEC-004 vector source in scalar op": Instr("ADD", "u32", rd=S, rs1=V, rs2=S),
    "DEC-004 predicated scalar op": Instr("ADD", "u32", pred=1, rd=S, rs1=S, rs2=S),
    "DEC-004 predicated control op": Instr("EXIT", pred=1),
    "DEC-005 reserved special register": Instr("ADD", "u32", rs1=203),
    "DEC-005 reserved constant": Instr("ADD", "u32", rs1=225),
    "DEC-005 write to read-only register": Instr("MOVI", rd=REG["sr_exec"]),
    "DEC-095 fixed-point type": Instr("MUL", "q16_16"),
    "DEC-096 pairs of f16": Instr("ADD", "f16x2"),
    "f16 MUL": Instr("MUL", "f16"),
    "DEC-009 inverted p0 guard": Instr("ADD", "u32", pred=8),
    "DEC-012 varying source in scalar op": Instr("ADD", "u32", rd=S, rs1=REG["sr_tid_x"], rs2=S),
    "DEC-034 scalar SEL": Instr("SEL", "u32", rd=S, rs1=S, rs2=S),
    "DEC-031 signed SHL": Instr("SHL", "i32"),
    "DEC-031 signed ATOM_ADD": Instr("ATOM_ADD", "i32", "glob"),
    "DEC-095 shift above 32": Instr("FMA", "i32", "plain", imm=33),
    "DEC-095 saturating FMA": Instr("FMA", "i32", "sat"),
    "DEC-095 32 fraction bits": Instr("ITOF", "i32", imm=32),
    "DEC-095 ITOF from f16": Instr("ITOF", "f16"),
    "DEC-097 signed h16": Instr("PACK", "i32", "h16"),
    "DEC-097 alpha above 255": Instr("PACK", "u32", "rgb8", imm=256),
    "DEC-097 byte 4": Instr("PACK", "u32", "put8", imm=4),
    "DEC-097 third source on put8": Instr("PACK", "u32", "put8", rs3=1),
    "DEC-097 immediate on h16": Instr("PACK", "u32", "h16", imm=1),
    "DEC-097 third source on h16": Instr("PACK", "u32", "h16", rs3=1),
    "DEC-050 varying source in scalar PACK": Instr("PACK", "u32", "h16", rd=S, rs1=V, rs2=S),
    "DEC-050 predicated scalar UNPACK": Instr("UNPACK", "u8", pred=1, rd=S, rs1=S),
    "DEC-097 load of unorm8": Instr("LD", "unorm8", "glob"),
    "DEC-050 UNPACK of a word": Instr("UNPACK", "b32"),
    "DEC-050 byte lane 4": Instr("UNPACK", "u8", imm=4),
    "DEC-050 half lane 2": Instr("UNPACK", "i16", imm=2),
    "DEC-097 f16 lane 2": Instr("UNPACK", "f16", imm=2),
    "DEC-050 rs2 on UNPACK": Instr("UNPACK", "u8", rs2=1),
    "DEC-050 rs3 on UNPACK": Instr("UNPACK", "u8", rs3=1),
    "DEC-058 rounding modifier on f16": Instr("FMA", "f16", "rnd"),
    "DEC-058 shift on f16": Instr("FMA", "f16", "plain", imm=16),
    "DEC-059 integer SFU": Instr("SFU", "i32", "rcp"),
    "DEC-059 rs2 on SFU": Instr("SFU", "f16", "rcp", rs2=1),
    "DEC-060 scalar SHFL": Instr("SHFL", "u32", "idx", rd=S, rs1=S, rs2=S),
    "DEC-060 rs3 on SHFL": Instr("SHFL", "u32", "idx", rs3=1),
    "ISA-090 number as rs1": Instr("ADD", "u32", rs1=ISA.reg_imm),
    "ISA-090 number as rs3": Instr("FMA", "f16", "plain", rs3=ISA.reg_imm),
    "ISA-090 number and a shift": Instr("FMA", "i32", "plain", rs2=ISA.reg_imm),
    "ISA-090 number and an offset": Instr("LD", "b32", "glob", rs2=ISA.reg_imm),
    "ISA-090 number and a byte": Instr("PACK", "u32", "put8", rs2=ISA.reg_imm),
    "ISA-090 number and alpha": Instr("PACK", "u32", "rgb8", rs2=ISA.reg_imm),
    "ISA-090 number without c_imm": Instr("ADD", "u32", imm=1),
    "ISA-090 write to c_imm": Instr("ADD", "u32", rd=ISA.reg_imm),
    "constant memory store": Instr("ST", "b32", "const"),
    "immediate out of range": Instr("BRA", space="always", imm=1 << 15),
}


@pytest.mark.parametrize("instr", ILLEGAL.values(), ids=ILLEGAL.keys())
def test_illegal_instructions_are_rejected(instr):
    with pytest.raises(IllegalInstruction):
        ISA.encode(instr)


def _overlap_fields(spec):
    spec["fields"]["rs1"] = [40, 33]


def _duplicate_opcode(spec):
    spec["instructions"][1]["op"] = spec["instructions"][0]["op"]


def _opcode_zero(spec):
    spec["instructions"][0]["op"] = 0


def _reserved_collision(spec):
    spec["reserved_opcodes"]["TEX"] = spec["instructions"][0]["op"]


def _sub_op_type(spec):
    pack = next(i for i in spec["instructions"] if i["name"] == "PACK")
    pack["spaces"]["h16"]["types"] = ["b32"]


@pytest.mark.parametrize(
    "corrupt",
    [_overlap_fields, _duplicate_opcode, _opcode_zero, _reserved_collision, _sub_op_type],
)
def test_contradictory_spec_is_rejected(corrupt):
    spec = copy.deepcopy(yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8")))
    corrupt(spec)
    with pytest.raises(SpecError):
        Isa(spec)
