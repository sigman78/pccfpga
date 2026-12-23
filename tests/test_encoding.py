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
    uniform = [*ISA.sgpr, *(r.id for r in ISA.named if r.uniform)]
    pools = {
        "dst": [*ISA.sgpr] if scalar else [*ISA.vgpr, REG["sr_zero"]],
        "vdst": [*ISA.vgpr, REG["sr_zero"]],
        "sdst": [*ISA.sgpr],
        "src": uniform if scalar else [*ISA.vgpr, *uniform, *(r.id for r in ISA.named)],
        "pdst": range(1, 8),
        "psrc": range(16),
        "s16": range(-(1 << 15), 1 << 15),
        "rel16": range(-(1 << 15), 1 << 15),
        "opt_rel16": range(-(1 << 15), 1 << 15),
        "shift": ISA.shifts,
        "format": [t.code for t in op.types.values() if t.name != type_],
        "alpha": range(256),
        "lane": range(4 if type_ in ("u8", "i8") else 2),
        "u32": range(1 << 32),
    }
    values = {name: rng.choice(pools[kind]) for name, kind in used.items()}
    imm = values.pop("imm16", values.pop("imm32", 0))
    pred = 0 if scalar else rng.choice([p for p in range(16) if p != 8])
    instr = Instr(op.name, type_, space, pred, **values, imm=imm)
    high = [name for name in ISA.half_operands(instr) if rng.random() < 0.5]
    return replace(instr, high=frozenset(high))


# Words worked out by hand from the field layout, independent of the encoder.
GOLDEN = [
    (0x0200_00_00_00_00_0000, "NOP"),
    (0x2124_02_00_01_00_0000, "@~p1 ADD.i32 v2, v0, v1"),
    (0x6005_83_81_C0_00_FFFC, "LD.u8.lds s3, [s1 + sr_zero + -4]"),
    (0x4000_07_00_DEADBEEF, "MOVI v7, 0xdeadbeef"),
    (0x0600_00_00_00_00_FFFF, "BRA -1"),
    (0x0601_00_C9_00_00_0005, "BRA.z sr_exec, 5"),
    (0x0E00_80_01_00_00_0000, "SAVEXEC s0, p1"),
    (0x0E00_80_09_00_00_0004, "SAVEXEC s0, ~p1, 4"),
    (0x1000_00_80_00_00_0000, "SETEXEC s0"),
    (0x1000_00_80_00_00_0001, "SETEXEC s0, 1"),
    (0x1001_00_80_00_00_FFFE, "SETEXEC.xor s0, -2"),
    (0x4200_01_02_03_0A_0000, "SEL.u32 v1, v2, v3, ~p2"),
    (0x2C0B_03_00_01_02_0018, "FMA.q16_16.rnd.sat v3, v0, v1, v2, 24"),
    (0x2E07_01_00_00_00_0002, "CVT.i32.q16_16.rnd.sat v1, v0"),
    (0x3A00_07_04_05_06_00FF, "PACK.u32.rgb8 v7, v4, v5, v6, 255"),
    (0x3A05_07_04_05_06_0000, "PACK.i32.rgb8.sat v7, v4, v5, v6, 0"),
    (0x3A02_82_80_81_00_0000, "PACK.u32.h16 s2, s0, s1"),
    (0x3C04_01_00_00_00_0003, "UNPACK.u8 v1, v0, 3"),
    (0x3C10_81_80_00_00_0001, "UNPACK.i16 s1, s0, 1"),
    (0x2010_00_01_02_00_0005, "ADD.f16 v0.h, v1, v2.h"),
    (0x2C10_00_01_02_03_000A, "FMA.f16 v0, v1.h, v2, v3.h"),
    (0x2C14_00_01_02_03_0000, "FMA.f16x2 v0, v1, v2, v3"),
    (0x5012_01_00_01_00_0004, "CMP.f16.lt p1, v0, v1.h"),
    (0x2E10_00_01_00_00_0012, "CVT.f16.q16_16 v0.h, v1"),
    (0x2E07_00_01_00_00_000C, "CVT.i32.f16.rnd.sat v0, v1.h"),
    (0x7011_00_01_00_00_0003, "SFU.f16.rsq v0.h, v1.h"),
    (0x7013_80_81_00_00_0000, "SFU.f16.cos s0, s1"),
    (0x4411_01_00_D0_00_0000, "SHFL.f16.xor v1, v0, c_one"),
    (0x2600_01_02_03_00_0000, "MULHI.u32 v1, v2, v3"),
    (0x5006_03_00_80_00_0000, "CMP.i32.lt p3, v0, s0"),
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
    selectors = [op.halves[name] for name in ISA.half_operands(instr)]
    for name in set(ISA.fields) - used:
        msb, lsb = ISA.fields[name]
        for bit in range(lsb, msb + 1):
            if name == "imm16" and bit in selectors:
                continue
            with pytest.raises(IllegalInstruction):
                ISA.decode(word | 1 << bit)


def test_every_fma_shift_field():
    """DEC-024: all 65536 values of imm16."""
    word = ISA.encode(Instr("FMA", "i32", "plain"))
    for imm in range(1 << 16):
        if imm in (0, 8, 16, 24, 32):
            assert ISA.decode(word | imm).imm == imm
        else:
            with pytest.raises(IllegalInstruction):
                ISA.decode(word | imm)


def test_pack_and_unpack_reserved_codes():
    """DEC-050: only the listed `type`, `space` and `imm16` codes decode."""

    def legal(op, type_, space, imm):
        try:
            ISA.decode(op << 57 | type_ << 50 | space << 48 | imm)
        except IllegalInstruction:
            return False
        return True

    codes = [(t, s) for t in range(8) for s in range(4)]
    assert [c for c in codes if legal(0x1D, *c, 0)] == [(0, 0), (0, 1), (0, 2), (1, 1)]
    assert [c for c in codes if legal(0x1E, *c, 0)] == [(1, 0), (2, 0), (3, 0), (4, 0)]
    for type_, lanes in [(1, 4), (2, 4), (3, 2), (4, 2)]:
        assert sum(legal(0x1E, type_, 0, imm) for imm in range(1 << 16)) == lanes
    assert sum(legal(0x1D, 0, 0, imm) for imm in range(1 << 16)) == 256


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


def test_stage_3_selector_bits():
    """ISA-070 and DEC-055: the legal values of imm16 for each use of half selectors."""

    def legal(op, type_, space=0):
        found = []
        # Every combination of the low bits, alone and with each higher bit.
        high_bits = [0, *(1 << bit for bit in range(6, 16))]
        for imm in [high | low for high in high_bits for low in range(64)]:
            try:
                ISA.decode(op << 57 | type_ << 50 | space << 48 | imm)
                found.append(imm)
            except IllegalInstruction:
                pass
        return found

    f16, f16x2 = 4, 5
    assert legal(0x10, f16) == list(range(8))
    assert legal(0x10, f16x2) == [0]
    assert legal(0x16, f16) == list(range(16))
    assert legal(0x16, f16x2) == [0]
    assert legal(0x38, f16) == list(range(4))
    assert legal(0x17, f16) == [0, 1, 2, 3, 16, 17, 18, 19]  # rd half in bit 4
    assert legal(0x17, 1) == [0, 2, 3, 4, 12]  # rs1 half in bit 3, only for an f16 source
    for space in (2, 3):
        assert legal(0x22, 0, space) == []


def test_illegal_opcodes_fault():
    for code in set(range(128)) - set(ISA.by_code):
        with pytest.raises(IllegalInstruction):
            ISA.decode(code << 57)


HIGH_RD, HIGH_RS1 = frozenset({"rd"}), frozenset({"rs1"})
ILLEGAL = {
    "DEC-001 p0 destination": Instr("CMP", "i32", "eq", rd=0),
    "DEC-002 signed store": Instr("ST", "i8", "glob"),
    "DEC-004 vector source in scalar op": Instr("ADD", "u32", rd=S, rs1=V, rs2=S),
    "DEC-004 predicated scalar op": Instr("ADD", "u32", pred=1, rd=S, rs1=S, rs2=S),
    "DEC-004 predicated control op": Instr("EXIT", pred=1),
    "DEC-005 reserved special register": Instr("ADD", "u32", rs1=203),
    "DEC-005 reserved constant": Instr("ADD", "u32", rs1=224),
    "DEC-005 write to read-only register": Instr("MOVI", rd=REG["sr_exec"]),
    "DEC-008 fixed-point MUL": Instr("MUL", "q16_16"),
    "DEC-009 inverted p0 guard": Instr("ADD", "u32", pred=8),
    "DEC-012 varying source in scalar op": Instr("ADD", "u32", rd=S, rs1=REG["sr_tid_x"], rs2=S),
    "DEC-034 scalar SEL": Instr("SEL", "u32", rd=S, rs1=S, rs2=S),
    "DEC-031 signed SHL": Instr("SHL", "i32"),
    "DEC-031 signed ATOM_ADD": Instr("ATOM_ADD", "i32", "glob"),
    "DEC-024 shift of 4": Instr("FMA", "i32", "plain", imm=4),
    "DEC-024 shift above 32": Instr("FMA", "i32", "plain", imm=64),
    "DEC-024 unsigned FMA": Instr("FMA", "u32", "plain"),
    "DEC-046 same formats": Instr("CVT", "i32", "plain", imm=1),
    "DEC-046 packed source": Instr("CVT", "i32", "plain", imm=5),
    "DEC-046 reserved format": Instr("CVT", "i32", "plain", imm=7),
    "DEC-055 half of a q16_16 source": Instr("CVT", "i32", "plain", imm=2, high=HIGH_RS1),
    "DEC-055 half of an i32 result": Instr("CVT", "i32", "plain", imm=4, high=HIGH_RD),
    "DEC-050 signed rgb8": Instr("PACK", "i32", "rgb8"),
    "DEC-050 signed h16": Instr("PACK", "i32", "h16"),
    "DEC-050 fixed-point rgb8.sat": Instr("PACK", "q16_16", "rgb8.sat"),
    "DEC-050 half rgb8.sat": Instr("PACK", "f16", "rgb8.sat"),
    "DEC-050 alpha above 255": Instr("PACK", "u32", "rgb8", imm=256),
    "DEC-050 alpha on h16": Instr("PACK", "u32", "h16", imm=1),
    "DEC-050 third source on h16": Instr("PACK", "u32", "h16", rs3=1),
    "DEC-050 varying source in scalar PACK": Instr("PACK", "u32", "h16", rd=S, rs1=V, rs2=S),
    "DEC-050 predicated scalar UNPACK": Instr("UNPACK", "u8", pred=1, rd=S, rs1=S),
    "DEC-050 UNPACK of a word": Instr("UNPACK", "b32"),
    "DEC-050 byte lane 4": Instr("UNPACK", "u8", imm=4),
    "DEC-050 half lane 2": Instr("UNPACK", "i16", imm=2),
    "DEC-050 rs2 on UNPACK": Instr("UNPACK", "u8", rs2=1),
    "DEC-050 rs3 on UNPACK": Instr("UNPACK", "u8", rs3=1),
    "DEC-058 rounding modifier on f16": Instr("FMA", "f16", "rnd"),
    "DEC-058 saturating f16x2": Instr("FMA", "f16x2", "sat"),
    "DEC-058 shift on f16": Instr("FMA", "f16", "plain", imm=16),
    "DEC-058 half of f16x2": Instr("ADD", "f16x2", high=HIGH_RD),
    "DEC-058 half of i32": Instr("ADD", "i32", high=HIGH_RS1),
    "DEC-058 rounding modifier to f16": Instr("CVT", "f16", "rnd", imm=1),
    "DEC-058 CVT to f16x2": Instr("CVT", "f16x2", "plain", imm=1),
    "DEC-056 packed CMP": Instr("CMP", "f16x2", "eq", rd=1),
    "DEC-059 packed SFU": Instr("SFU", "f16x2", "rcp"),
    "DEC-059 fixed-point SFU": Instr("SFU", "q16_16", "rcp"),
    "DEC-059 rs2 on SFU": Instr("SFU", "f16", "rcp", rs2=1),
    "DEC-060 scalar SHFL": Instr("SHFL", "u32", "idx", rd=S, rs1=S, rs2=S),
    "DEC-060 rs3 on SHFL": Instr("SHFL", "u32", "idx", rs3=1),
    "fixed-point MULHI": Instr("MULHI", "q16_16"),
    "constant memory store": Instr("ST", "b32", "const"),
    "immediate out of range": Instr("BRA", space="always", imm=1 << 15),
}


@pytest.mark.parametrize("instr", ILLEGAL.values(), ids=ILLEGAL.keys())
def test_illegal_instructions_are_rejected(instr):
    with pytest.raises(IllegalInstruction):
        ISA.encode(instr)


STAGES = [
    (0, Instr("LD", "b32", "glob")),
    (1, Instr("LD", "b32", "lds")),
    (1, Instr("CMP", "i32", "eq", rd=1)),
    (1, Instr("SETEXEC", space="xor", rs1=S, imm=3)),
    (2, Instr("ADD", "q16_16")),
    (2, Instr("ADD", "u32", rs1=REG["c_q16_one"])),
    (2, Instr("MULHI", "u32")),
    (2, Instr("FMA", "i32", "plain")),
    (2, Instr("CVT", "i32", "plain", imm=0)),
    (2, Instr("PACK", "u32", "rgb8")),
    (2, Instr("UNPACK", "u8")),
    (3, Instr("CVT", "i32", "plain", imm=4)),
    (3, Instr("CVT", "f16", "plain", imm=1)),
    (3, Instr("SEL", "f16x2")),
    (3, Instr("ADD", "f16")),
    (3, Instr("SHFL", "u32", "idx")),
    (3, Instr("SFU", "f16", "rcp")),
]


@pytest.mark.parametrize(("stage", "instr"), STAGES)
def test_effective_stage_is_the_highest_part(stage, instr):
    """DEC-007."""
    word = ISA.encode(instr, stage)
    ISA.decode(word, stage)
    if stage:
        with pytest.raises(IllegalInstruction, match="stage"):
            ISA.encode(instr, stage - 1)
        with pytest.raises(IllegalInstruction, match="stage"):
            ISA.decode(word, stage - 1)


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
    pack["spaces"]["h16"]["types"] = ["f16"]


@pytest.mark.parametrize(
    "corrupt",
    [_overlap_fields, _duplicate_opcode, _opcode_zero, _reserved_collision, _sub_op_type],
)
def test_contradictory_spec_is_rejected(corrupt):
    spec = copy.deepcopy(yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8")))
    corrupt(spec)
    with pytest.raises(SpecError):
        Isa(spec)
