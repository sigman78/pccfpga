"""Encoding round-trip, disjointness and legality tests (SIM-001, ISA-001 to ISA-005)."""

import copy
import random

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
]


def variant_id(variant):
    op, type_, space = variant
    return ".".join(x for x in (op.name, type_, space) if x)


def random_instr(rng, op, type_, space):
    """A random legal instruction of the given variant."""
    used = op.used_operands(space)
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
        "shift": ISA.shifts,
        "format": [t.code for t in op.types.values() if t.name != type_],
        "u32": range(1 << 32),
    }
    values = {name: rng.choice(pools[kind]) for name, kind in used.items()}
    imm = values.pop("imm16", values.pop("imm32", 0))
    pred = 0 if scalar else rng.choice([p for p in range(16) if p != 8])
    return Instr(op.name, type_, space, pred, **values, imm=imm)


# Words worked out by hand from the field layout, independent of the encoder.
GOLDEN = [
    (0x0200_00_00_00_00_0000, "NOP"),
    (0x2124_02_00_01_00_0000, "@~p1 ADD.i32 v2, v0, v1"),
    (0x6005_83_81_C0_00_FFFC, "LD.u8.lds s3, [s1 + sr_zero + -4]"),
    (0x4000_07_00_DEADBEEF, "MOVI v7, 0xdeadbeef"),
    (0x0600_00_00_00_00_FFFF, "BRA -1"),
    (0x0601_00_C9_00_00_0005, "BRA.z sr_exec, 5"),
    (0x4200_01_02_03_0A_0000, "SEL.u32 v1, v2, v3, ~p2"),
    (0x2C0B_03_00_01_02_0018, "FMA.q16_16.rnd.sat v3, v0, v1, v2, 24"),
    (0x2E07_01_00_00_00_0002, "CVT.i32.q16_16.rnd.sat v1, v0"),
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
    used = set(op.used_operands(space)) | {"op", "pred"}
    used |= {"type"} if op.types else set()
    used |= {"space"} if op.spaces else set()
    used |= {"rs2", "rs3", "imm16"} if "imm32" in used else set()
    word = ISA.encode(random_instr(random.Random(0), *variant))
    for name in set(ISA.fields) - used:
        msb, lsb = ISA.fields[name]
        for bit in range(lsb, msb + 1):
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
    "DEC-046 half selector": Instr("CVT", "i32", "plain", imm=0b01000),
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
    (2, Instr("ADD", "q16_16")),
    (2, Instr("ADD", "u32", rs1=REG["c_q16_one"])),
    (2, Instr("MULHI", "u32")),
    (2, Instr("FMA", "i32", "plain")),
    (2, Instr("CVT", "i32", "plain", imm=0)),
    (3, Instr("CVT", "i32", "plain", imm=4)),
    (3, Instr("CVT", "f16", "plain", imm=1)),
    (3, Instr("SEL", "f16x2")),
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
    spec["reserved_opcodes"]["PACK"] = spec["instructions"][0]["op"]


@pytest.mark.parametrize(
    "corrupt", [_overlap_fields, _duplicate_opcode, _opcode_zero, _reserved_collision]
)
def test_contradictory_spec_is_rejected(corrupt):
    spec = copy.deepcopy(yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8")))
    corrupt(spec)
    with pytest.raises(SpecError):
        Isa(spec)
