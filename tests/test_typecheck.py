"""Static type checker tests (DEC-029, ISA-060, ISA-082 to ISA-087)."""

import pytest

from sim.asm import AsmError, Kernel, bitcast, parse

GOOD = {
    "ISA-083 MOVI is untyped": "MOVI v0, 1\nADD.i32 v1, v0, v0",
    "ISA-083 LD.b32 is untyped": "LD.b32.glob v0, [s0 + s0 + 0]\nADD.f16 v1, v0, v0",
    "ISA-083 matching annotation": "MOVI:i32 v0, 1\nADD.i32 v1, v0, v0",
    "ISA-082 LD.u16 is u32": "LD.u16.glob v0, [s0 + s0 + 0]\nADD.u32 v1, v0, v0",
    "ISA-082 LD.i8 is i32": "LD.i8.glob v0, [s0 + s0 + 0]\nADD.i32 v1, v0, v0",
    "ISA-084 bitcast": "ADD.i32 v0, v1, v1\nAND.u32 v2, v0:u32, v0:u32",
    "ISA-085 unguarded write replaces": """
        ADD.i32 v0, v1, v1
        ADD.u32 v0, v2, v2
        AND.u32 v3, v0, v0
    """,
    "ISA-085 reuse inside a narrowed block": """
        ADD.i32 v0, v1, v1
        SAVEXEC s0, p1
        ADD.u32 v0, v2, v2
        AND.u32 v3, v0, v0
        SETEXEC s0
    """,
    "ISA-085 reuse after a restored block": """
        ADD.i32 v0, v1, v1
        SAVEXEC s0, p1
        NOP
        SETEXEC s0
        ADD.u32 v0, v2, v2
        SAVEXEC s0, p1
        SETEXEC s0
        AND.u32 v3, v0, v0
    """,
    "ISA-086 untyped addend": "MOVI v0, 1\nFMA.i32 v1, c_two, c_two, v0, 0",
    "ISA-060 any shift": "MOVI:i32 v0, 1\nFMA.i32.rnd v1, v0, v0, v0, 13",
    "ISA-073 conversions": "ITOF.u32 v0, c_two, 0\nFTOI.i32 v1, v0, 16\nADD.i32 v2, v1, v1",
    "ISA-063 packed halves": "MOVI:f16 v0, 1\nPACK.f16.h16 v1, v0, v0\nADD.u32 v2, v1, v1",
    "ISA-063 signed channels": "MOVI:i32 v0, 1\nPACK.i32.rgb8 v1, v0, v0, v0, 9",
    "ISA-063 f16 channels": "MOVI:f16 v0, 1\nPACK.f16.rgb8 v1, v0, v0, c_f16_one, 9",
    "ISA-063 one channel": "MOVI:f16 v0, 1\nMOVI:u32 v1, 2\nPACK.f16.put8 v1, v1, v0, 3",
    "ISA-064 loaded types": """
        MOVI:i32 v0, 1
        UNPACK.u8 v1, v0, 3
        UNPACK.i16 v2, v0, 1
        UNPACK.unorm8 v3, v0, 1
        ADD.u32 v1, v1, v1
        ADD.i32 v2, v2, v2
        ADD.f16 v3, v3, c_f16_half
    """,
    "ISA-089 another result retypes the register": """
        MUL.i32 v0, c_two, c_two
        ITOF.i32 v0, v0, 0
        ADD.f16 v0, v0, v0
    """,
    "ISA-075 same type in every lane": """
        MUL.i32 v0, c_two, c_two
        ITOF.i32 v0, c_two, 0
        CMP.u32.lt p1, sr_lane_id, c_four
        SAVEXEC s0, p1
        ITOF.i32 v0, c_one, 0
        SHFL.f16.xor v1, v0, c_one
        ADD.i32 v2, sr_lane_id, sr_lane_id
        SETEXEC s0
    """,
    "ISA-022 f16 in memory": """
        LD.f16.glob v0, [s0 + s0 + 0]
        ADD.f16 v1, v0, v0
        ST.f16.glob [s0 + s0 + 0], v1
    """,
    "ISA-075 shuffle keeps the type": """
        MOVI:f16 v0, 1
        SHFL.f16.xor v1, v0, c_one
        SFU.f16.rcp v2, v1
    """,
    "ISA-087 either integer as address": """
        ADD.i32 v0, sr_tid_x, sr_lane_id
        LD.b32.glob v1, [s0 + v0 + 0]
        ST.b32.glob [s0 + v0 + 0], v1
        ADD.i32 v2, v1, sr_zero
    """,
}

BAD = {
    "ISA-083 first use pins": "MOVI v0, 1\nADD.i32 v1, v0, v0\nADD.u32 v2, v0, v0",
    "ISA-083 first use pins a load": """
        LD.b32.glob v0, [s0 + s0 + 0]
        ADD.i32 v1, v0, v0
        ADD.f16 v2, v0, v0
    """,
    "ISA-083 wrong annotation": "MOVI:u32 v0, 1\nADD.i32 v1, v0, v0",
    "ISA-083 annotated typed result": "ADD.i32:u32 v0, v1, v1",
    "ISA-083 annotated sub-word load": "LD.u8.glob:u32 v0, [s0 + s0 + 0]",
    "ISA-082 typed result": "ADD.i32 v0, v1, v1\nADD.u32 v2, v0, v0",
    "ISA-082 LD.u16 is not i32": "LD.u16.glob v0, [s0 + s0 + 0]\nADD.i32 v1, v0, v0",
    "ISA-082 LD.i8 is not u32": "LD.i8.glob v0, [s0 + s0 + 0]\nADD.u32 v1, v0, v0",
    "DEC-031 bit operations on i32": "ADD.i32 v0, v1, v1\nAND.u32 v2, v0, v0",
    "ISA-084 bitcast to the wrong type": "ADD.u32 v0, v1:i32, v1",
    "ISA-084 bitcast is for one use": """
        ADD.i32 v0, v1, v1
        AND.u32 v2, v0:u32, v0:u32
        AND.u32 v3, v0, v0
    """,
    "ISA-085 guarded write merges": """
        ADD.i32 v0, v1, v1
        @p1 ADD.u32 v0, v2, v2
        AND.u32 v3, v0, v0
    """,
    "ISA-085 branches merge": """
        BRA.z s0, .other
        ADD.i32 v0, v1, v1
        BRA .join
    .other:
        ADD.u32 v0, v2, v2
    .join:
        AND.u32 v3, v0, v0
    """,
    "ISA-085 loop carries a type back": """
        MOVI:u32 v0, 1
    .loop:
        AND.u32 v3, v0, v0
        ADD.i32 v0, v1, v1
        BRA.nz s0, .loop
    """,
    "ISA-085 inactive lanes keep the old value": """
        ADD.i32 v0, v1, v1
        SAVEXEC s0, p1
        ADD.u32 v0, v2, v2
        SETEXEC s0
        AND.u32 v3, v0, v0
    """,
    "ISA-085 else part sees the value from before": """
        ADD.i32 v0, v1, v1
        SAVEXEC s0, p1
        ADD.u32 v0, v2, v2
        XOR.u32 s1, s0, sr_exec
        SETEXEC s1
        AND.u32 v3, v0, v0
    """,
    "ISA-085 xor form of the else part": """
        ADD.i32 v0, v1, v1
        SAVEXEC s0, p1, .else
        ADD.u32 v0, v2, v2
    .else:
        SETEXEC.xor s0, .end
        AND.u32 v3, v0, v0
    .end:
        SETEXEC s0
    """,
    "ISA-085 xor does not restore EXEC": """
        ADD.i32 v0, v1, v1
        SAVEXEC s0, p1
        SETEXEC.xor s0
        ADD.u32 v0, v2, v2
        SETEXEC s0
        AND.u32 v3, v0, v0
    """,
    "ISA-044 type that only the branch carries": """
        ADD.i32 v0, v1, v1
        SAVEXEC s0, p1, .skip
        SETEXEC s0
        ADD.u32 v0, v2, v2
    .skip:
        AND.u32 v3, v0, v0
    """,
    "ISA-085 call returns the callee's type": """
        CALL s0, .f
        AND.u32 v3, v0, v0
        EXIT
    .f:
        ADD.i32 v0, v1, v1
        RET s0
    """,
    "ISA-073 integer to integer": "MOVI:i32 v0, 1\nFTOI.i32 v1, v0, 0",
    "ISA-073 result type": "ITOF.i32 v0, c_two, 0\nADD.i32 v1, v0, v0",
    "ISA-073 unsigned source": "MOVI:i32 v0, 1\nITOF.u32 v1, v0, 0",
    "ISA-063 integer as f16 channel": "MOVI:i32 v0, 1\nPACK.f16.rgb8 v1, v0, v0, v0, 9",
    "ISA-063 word of put8": "MOVI:i32 v0, 1\nPACK.i32.put8 v1, v0, v0, 3",
    "ISA-022 integer as f16 in memory": "MOVI:i32 v0, 1\nST.f16.glob [s0 + s0 + 0], v0",
    "ISA-063 channel type": "MOVI:i32 v0, 1\nPACK.u32.rgb8 v1, v0, v0, v0, 9",
    "ISA-063 result type": "PACK.u32.rgb8 v0, c_one, c_one, c_one, 9\nADD.i32 v1, v0, v0",
    "ISA-064 result type": "MOVI v0, 1\nUNPACK.i8 v1, v0, 0\nADD.u32 v2, v1, v1",
    "ISA-075 other type in inactive lanes": """
        MUL.i32 v0, c_two, c_two
        CMP.u32.lt p1, sr_lane_id, c_four
        SAVEXEC s0, p1
        ITOF.i32 v0, c_one, 0
        SHFL.f16.xor v1, v0, c_one
        SETEXEC s0
    """,
    "ISA-089 integer as f16": "MOVI:i32 v0, 1\nADD.f16 v1, v0, v0",
    "ISA-089 f16 as integer": "ITOF.i32 v0, c_two, 0\nADD.i32 v1, v0, v0",
    "ISA-072 integer factor": "MOVI:i32 v0, 1\nFMA.f16 v1, v0, v0, v0",
    "ISA-074 integer input": "MOVI:i32 v0, 1\nSFU.f16.rcp v1, v0",
    "ISA-075 lane number": "MOVI:f16 v0, 1\nSHFL.u32.idx v1, c_one, v0",
    "ISA-086 unsigned factor": "ADD.u32 v0, v1, v1\nFMA.i32 v2, v0, v0, sr_zero, 0",
    "ISA-060 addend of another type": "MOVI:u32 v0, 1\nFMA.i32 v1, c_two, c_two, v0, 16",
    "constant of another type": "ADD.i32 v0, v1, c_f16_one",
    "f16 address": "ADD.f16 v0, v1, v1\nLD.b32.glob v2, [s0 + v0 + 0]",
}


@pytest.mark.parametrize("source", GOOD.values(), ids=GOOD.keys())
def test_well_typed(source):
    parse(source).check()


@pytest.mark.parametrize("source", BAD.values(), ids=BAD.keys())
def test_badly_typed(source):
    program = parse(source)
    program.words()  # legal to encode, so only the type check can reject it
    with pytest.raises(AsmError):
        program.check()


def test_error_names_both_places():
    with pytest.raises(AsmError, match=r"line 3: rs1 of ADD needs u32, but v0 is i32 from line 1"):
        parse("MOVI v0, 1\nADD.i32 v1, v0, v0\nADD.u32 v2, v0, v0").check()


def test_dsl_declarations_and_bitcast():
    k = Kernel()
    x, y = k.vreg("i32"), k.vreg("u32")
    k.MOVI(x, 0x18000)
    k.AND.u32(y, bitcast(x, "u32"), bitcast(x, "u32"))
    k.program().check()
    k.AND.u32(y, x, x)
    with pytest.raises(AsmError, match="v0 is i32"):
        k.program().check()


def test_nested_warp_if_is_well_typed():
    k = Kernel()
    p, q, x, y = k.preg(), k.preg(), k.vreg("i32"), k.vreg("i32")
    k.MOVI(x, 0)
    with k.warp_if(p) as outer:
        with k.warp_if(q) as inner:
            k.MOVI(x, 1)
            inner.otherwise()
            k.MOVI(x, 2)
        k.ADD.i32(y, x, x)
        outer.otherwise()
        k.ADD.i32(y, x, x)
    k.ADD.i32(y, x, y)
    # EXEC is known to be full again, so an unguarded write may change the type.
    k.free(y)
    z = k.vreg("u32")
    assert z.id == y.id
    k.MOVI(z, 3)
    k.AND.u32(z, z, z)
    k.EXIT()
    k.program().check()


def test_dsl_declaration_must_match_result():
    k = Kernel()
    x = k.vreg("i32")
    k.ADD.u32(x, x, x)
    with pytest.raises(AsmError, match="declared i32"):
        k.program().check()
