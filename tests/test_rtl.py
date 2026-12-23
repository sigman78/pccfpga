"""The generated SystemVerilog packages say the same as the specs (DEC-072)."""

import copy
import random
import shutil
from dataclasses import fields

import pytest
import yaml

from sim.isa import SPEC_PATH, Isa, SpecError, load
from sim.target import DEFAULT_TARGET, load_targets
from tests.test_encoding import VARIANTS, random_instr
from tools import gen_sv_pkg, toolchain

ISA = load()
PACKAGES = list(gen_sv_pkg.packages())
needs_tools = pytest.mark.skipif(
    not toolchain.installed(), reason="hardware tools missing: run `just toolchain`"
)


def tool(name, *args, **options):
    result = toolchain.run(name, *args, **options)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def simulate(tmp_path, body):
    """Run statements in an `initial` block and return the lines they print."""
    source = tmp_path / "tb.sv"
    source.write_text(
        f"module tb;\n  import isa_pkg::*;\n  import target_pkg::*;\n{body}\nendmodule\n",
        encoding="utf-8",
    )
    tool("iverilog", "-g2012", "-o", tmp_path / "tb.vvp", *PACKAGES, source)
    return tool("vvp", tmp_path / "tb.vvp").splitlines()


def test_packages_are_current(capsys):
    assert gen_sv_pkg.main(["--check"]) == 0, capsys.readouterr().out


def test_stale_packages_are_found(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gen_sv_pkg, "RTL", tmp_path / "rtl")
    assert gen_sv_pkg.main(["--check"]) == 1
    assert gen_sv_pkg.main([]) == 0 and gen_sv_pkg.main(["--check"]) == 0
    path = tmp_path / "rtl" / "isa_pkg.sv"
    assert b"\r" not in path.read_bytes()
    path.write_text(path.read_text(encoding="utf-8").replace("7'd48", "7'd49"), encoding="utf-8")
    capsys.readouterr()
    assert gen_sv_pkg.main(["--check"]) == 1
    assert capsys.readouterr().out == "rtl/isa_pkg.sv is out of date; run `just rtl`\n"


def test_a_name_that_is_used_twice_is_refused():
    """Every enum of a package shares one scope."""
    spec = copy.deepcopy(yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8")))
    ld = next(op for op in spec["instructions"] if op["name"] == "LD")
    ld["name"], ld["spaces"] = "OP", {"add": {"code": 0}}  # OP_ADD is the opcode of ADD
    with pytest.raises(SpecError, match="OP_ADD"):
        gen_sv_pkg.isa_package(Isa(spec))


@needs_tools
def test_packages_pass_lint():
    tool("verilator", "--lint-only", "-Wall", *PACKAGES)


@needs_tools
def test_yosys_accepts_a_target_as_a_parameter(tmp_path):
    """Synthesis reads the packages with `read_slang`; `read_verilog` rejects struct constants."""
    source = tmp_path / "top.sv"
    source.write_text(
        "module top import isa_pkg::*;\n"
        "  #(parameter target_pkg::target_t T = target_pkg::REFERENCE)\n"
        "  (input instr_t i, output logic [T.phys_lanes-1:0] lanes, output logic scalar,\n"
        "   output logic [31:0] bits);\n"
        "  assign lanes = '1;\n  assign scalar = is_scalar(i);\n"
        "  assign bits = constant_bits(i.rs1) ^ imm32(i);\nendmodule\n",
        encoding="utf-8",
    )
    for path in PACKAGES:  # relative names, because `read_slang` cannot read quoted ones
        shutil.copy(path, tmp_path)
    files = " ".join(path.name for path in [*PACKAGES, source])
    script = f"read_slang --top top {files}; proc; check -assert; portlist top"
    lanes = load_targets()["reference"].phys_lanes
    assert f"output [{lanes - 1}:0] lanes" in tool("yosys", "-p", script, cwd=tmp_path)


@needs_tools
def test_fields_match_the_encoder(tmp_path):
    """ISA-001: a word from the assembler, cast to `instr_t`, has the fields that were encoded."""
    rng = random.Random(1)
    instrs = [random_instr(rng, *variant) for variant in VARIANTS for _ in range(4)]
    words = tmp_path / "words.hex"
    words.write_text("\n".join(f"{ISA.encode(i):016x}" for i in instrs), encoding="utf-8")
    names = "i.op, i.pred, i.type_code, i.space, i.rd, i.rs1, i.rs2, i.rs3, i.imm16"
    lines = simulate(
        tmp_path,
        f"  logic [63:0] words [{len(instrs)}];\n  instr_t i;\n"
        f'  initial begin\n    $readmemh("{words.as_posix()}", words);\n'
        f"    for (int n = 0; n < {len(instrs)}; n++) begin\n      i = words[n];\n"
        f'      $display("{"%0d " * 9}%0d %0d", {names}, imm32(i), is_scalar(i));\n'
        "    end\n  end",
    )
    assert len(lines) == len(instrs) > 300
    for line, i in zip(lines, instrs, strict=True):
        op, found = ISA.by_name[i.name], [int(n) for n in line.split()]
        type_ = op.types[i.type].code if i.type else 0
        space = op.spaces[i.space].code if i.space else 0
        imm = i.imm | sum(1 << op.halves[name] for name in i.high)
        assert found[:6] == [op.op, i.pred, type_, space, i.rd, i.rs1], i
        assert found[10] == ISA.is_scalar(i), i
        if "imm32" in op.operands:
            assert found[9] == imm, i
        else:
            assert found[6:9] == [i.rs2, i.rs3, imm & 0xFFFF], i


@needs_tools
def test_names_and_constants_match_the_spec(tmp_path):
    expected = {f"OP_{op.name}": op.op for op in ISA.ops}
    expected |= {f"TYPE_{t.name.upper()}": t.code for t in ISA.type_tables["types"].values()}
    expected |= {f"MEM_{t.name.upper()}": t.code for t in ISA.type_tables["mem_types"].values()}
    expected |= {
        f"{op.name}_{s.name.upper().replace('.', '_')}": s.code
        for op in ISA.ops
        for s in op.spaces.values()
    }
    expected |= {r.name.upper(): r.id for r in ISA.named}
    show = "\n".join(f'    $display("{name} %0d", {name});' for name in expected)
    lines = simulate(
        tmp_path,
        f'  initial begin\n    $display("%s", ISA_REV);\n{show}\n'
        "    for (int n = 0; n < 256; n++)\n"
        "      $display(\"%0d %0d %0d\", constant_bits(8'(n)), is_vgpr(8'(n)), is_sgpr(8'(n)));\n"
        "  end",
    )
    assert lines[0] == ISA.rev
    assert lines[1 : len(expected) + 1] == [f"{name} {n}" for name, n in expected.items()]
    bits = {r.id: r.bits or 0 for r in ISA.named}
    assert lines[len(expected) + 1 :] == [
        f"{bits.get(n, 0)} {int(n in ISA.vgpr)} {int(n in ISA.sgpr)}" for n in range(256)
    ]


@needs_tools
def test_targets_match_the_spec(tmp_path):
    """TGT-001: hardware and simulator take the same parameters."""
    names = [f.name for f in fields(load_targets()[DEFAULT_TARGET]) if f.name != "name"]
    targets = load_targets() | {"default_target": load_targets()[DEFAULT_TARGET]}
    show, expected = [], []
    for target_name, target in targets.items():
        for name in names:
            value, place = getattr(target, name), f"{target_name.upper()}.{name}"
            if isinstance(value, str):  # compare with the name, not with its code
                show.append(f'$display("{place} %0d", {place} == {name.upper()}_{value});')
                value = 1
            else:
                show.append(f'$display("{place} %0d", {place});')
            expected.append(f"{place} {value}")
    assert simulate(tmp_path, "  initial begin\n" + "\n".join(show) + "\n  end") == expected
