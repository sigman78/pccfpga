# Development

How the project is built and where its parts are. `README.md` has the overview and the first steps.

## Design rules
These hold everywhere. Changing one needs a decision in `docs/decisions.md`.

- **The ISA is fixed and the hardware scales.** Lanes, resident warps, memory sizes and units come from a
  target profile. The 8-thread warp does not change (TGT-001, DEC-048). Code and specs name the parameter,
  not a number. The default target is `ecp5_85f` (DEC-049).
- **Registers are untyped 32-bit words.** Types live in the instruction and are checked by the assembler
  (ISA-020, ISA-082).
- **vGPRs are windowed:** `warp_base + v_idx`, with `v_idx < vgpr_count` enforced (ARCH-023).
- **Divergence uses explicit `EXEC` masks** saved in sGPRs. There is no hardware stack (ARCH-030).
- **The hardware knows no fixed-point formats.** An integer `FMA` has one shift `S` from 0 to 32 (ISA-060, DEC-095).
- **A register holds one `f16`,** in its low half (ISA-070, DEC-096).
- **The simulator has no timing** (SIM-009). Only the `LDS` bank conflict counter knows about beats
  (DEC-051).

## Working rules
- **Hardware tools:** `just toolchain` installs Verilator, Icarus Verilog, Yosys and nextpnr into `.tools/`, about
  2 GB, at a fixed version (DEC-072). Call them through `tools/toolchain.py`, not from the `PATH`. Tests that need
  them are skipped if they are missing.
- **Encodings and parameters:** edit `spec/isa.yaml` or `spec/targets.yaml` and run `just docs` and `just rtl`.
  Never hard-code them in Python or SystemVerilog, and never edit the tables between `gen` markers or
  `rtl/isa_pkg.sv` and `rtl/target_pkg.sv`.
- **Timing:** never add cycles to the simulator or its trace records (SIM-009). Tools may estimate them from
  a finished trace, only with the costs in `spec/costs.yaml` (SIM-014).
- **Machine-readable output:** every page or chart for people also gets a counterpart for scripts and
  language models, from the same data: a compact Markdown summary and the full data as JSON. `write_page` in
  `tools/page.py` writes all three.
- **Gaps in the specs:** log an `ISS` in `docs/issues.md` instead of choosing silently in code.
- **Terms:** use `docs/glossary.md` in specs, code and tool output. Specs and technical docs use the main
  term; its listed synonyms are fine elsewhere. Do not invent others.
- **IDs:** follow `docs/conventions.md`, and cite requirement, decision or issue IDs in code and tests
  that depend on them.
- **Python:** only through uv (`uv run ...`, `uv add`), in the project's `.venv`. Never the system Python
  or `pip`.
- **Before a commit:** `just check` and `uv run python -m tools.check_ids` must pass.
- **Where to write things down:** the overview and the first steps go into `README.md`, and all
  commands and what developers need go here.

## Where things are
| Path | Content |
| :--- | :--- |
| `spec/isa.yaml` | Only source for opcodes, bitfields, legal modifiers and static types |
| `spec/targets.yaml` | Only source for target parameters and profiles |
| `spec/costs.yaml` | Costs per profile, for estimates by the trace tools and for the order of instructions in `lang/`. Measured for `ecp5_85f` |
| `docs/architecture.md`, `docs/isa.md`, `docs/verification.md` | Specs (`ARCH`, `ISA`, `SIM` requirements) |
| `docs/microarchitecture.md`, `docs/diagrams/` | Block structure of the RTL, with pictures. `tools/diagrams.py` draws them |
| `docs/fpga_target_profiles.md` | Target profiles and launch limits (`TGT` requirements) |
| `docs/decisions.md`, `docs/issues.md` | Decision register (`DEC`) and open questions (`ISS`) |
| `docs/glossary.md` | The terms of the project, and words to avoid |
| `docs/conventions.md` | Rules for IDs and names |
| `docs/targets/` | Reference for each FPGA family: resources, block RAM, multipliers, sources |
| `docs/studies/` | Reports of larger studies, as they were on their day. Nothing keeps them up to date |
| `docs/proposals/` | Drafts for a decision, named after their `ISS`; each states its status. Those of closed issues are removed (DEC-103) |
| `sim/isa.py`, `sim/disasm.py` | Encode, decode, disassemble |
| `sim/asm.py`, `sim/typecheck.py` | Python DSL, text assembler, `.hex` export, static types |
| `sim/core.py`, `sim/memory.py`, `sim/sanitizers.py` | Interpreter, memory, checks, counters, trace |
| `sim/command.py` | The command processor: runs what the host and kernels launch, in order |
| `sim/f16.py` | Bit-exact `f16` arithmetic and the `SFU` tables |
| `sim/target.py` | Loads and validates target profiles |
| `rtl/` | SystemVerilog. `tools/gen_sv_pkg.py` generates `isa_pkg.sv` and `target_pkg.sv` |
| `rtl/core_pkg.sv` | Kernel descriptor, commit port and events of the core, written by hand |
| `rtl/gpu_core.sv` | The core: pipeline, fetch, register files and commit port. Its first comment lists the stages |
| `rtl/dispatcher.sv`, `rtl/scoreboard.sv`, `rtl/round_robin.sv` | Which warp runs where and when: launches, dependencies and choice |
| `rtl/execute_lane.sv`, `rtl/multiply_add.sv`, `rtl/f16_fma.sv`, `rtl/f16_to_byte.sv`, `rtl/sfu.sv`, `rtl/shuffle.sv` | Arithmetic: everything in one lane, its two multiply-add units, `f16` channels of a color, and the parts that all lanes share. `tools/gen_sv_pkg.py` generates `sfu_pkg.sv` |
| `rtl/lsu.sv` | All memory accesses, with the cache and `LDS` |
| `rtl/decode_unit.sv`, `rtl/ram_1r1w.sv` | Decoder and block RAM |
| `rtl/event_unit.sv` | Says what the core does in each cycle, for the performance counters |
| `rtl/shader/` | The shader unit around the core: images, memory, display, host and performance counters |
| `rtl/pvrfpga/` | Copies from the project pvrfpga (MIT): SDRAM, display, serial port, clock crossings. The first line of each names its source and what was changed. Fix errors there first |
| `synth/`, `tools/synth.py` | Places and routes the core alone for the ULX3S and reports its size and clock |
| `synth/ulx3s_shader.sv`, `tools/bitstream.py` | The shader unit on the board, and its bitstream |
| `synth/f16_product.sv` | The product of an `f16` with a multiplier cell of the ECP5. The bitstream uses it in place of the module in `rtl/`, and no simulation runs it (DEC-142) |
| `synth/floorplan.py` | Where its block RAMs go. A renamed RAM stops the build until its name is changed here too |
| `shader/` | What runs a shader: the DSL for those by hand, scenes, the registers of the shader unit, and the host of the board. `shader/README.md` |
| `tb/shader_tb.sv`, `tb/shader_sim.py`, `tb/shader_bench.py`, `tb/sdram_model.sv` | The whole shader unit in simulation, driven by a list of host steps |
| `tb/cosim.py`, `tb/bench.py`, `tb/tb_top.sv` | Co-simulation: build and start it, the cocotb test, and its top module |
| `tb/core_probe.sv` | Notes when each instruction passes the stages of the core. It reaches into `rtl/gpu_core.sv` and `rtl/lsu.sv` by name, so renaming a signal there breaks the build |
| `tb/memory_probe.sv`, `tb/sdram_probe.sv` | The same for what holds back the memory unit, and for what the SDRAM of the shader unit does |
| `tb/lockstep.py`, `tb/dram_model.py` | Compares commits with the simulator, and the memory model. Neither needs an HDL simulator |
| `tb/stub_core.sv`, `tb/stub.py` | A stand-in for the core that replays a recorded run, to test the test bench |
| `lang/` | The kernel language and its compiler (DEC-087). `lang/README.md` describes the language. Steps: `syntax.py` (parser), `include.py` (other files), `check.py` (types, inlining), `ir.py` (the tree of values and its interpreter), `passes.py` (uniform values, addresses, `FMA`, work out of loops), `machine.py` (`EXEC` and virtual registers), `schedule.py` (order of instructions), `registers.py` (their numbers), `emit.py` (instructions). `shader.py` and `kernel.py` are the ways in, and `build.py` has what they share. `listing.py` prints them next to the source. `prelude.pcc` has the built-in functions written in the language, and `library/` those that a file can include |
| `host/` | The host side of a kernel in the simulator: launches, the table of kernels that are loaded together (`table.py`), NumPy models of the arithmetic, PNG files |
| `programs/` | All programs for the core. `catalogue.py` gives each its name, which all tools use. `programs/README.md` lists them |
| `programs/kernels/` | Stress kernels and examples with their references, and what they revealed about the ISA |
| `programs/shaders/`, `programs/scenes/` | Pixel shaders in the kernel language (`*.pcc`) and by hand (`gallery.py`), and whole scenes |
| `programs/__main__.py`, `programs/stress.py` | `just run` and `just stress`. `run_kernels.py`, `run_shaders.py` and `display.py` (kernels in motion on the display) do the work, and `launch.py` runs a kernel by its name for all tools |
| `pathtracer/` | A path tracer with a scene and a command of its own, so it is not in the catalogue. `pathtracer/README.md` |
| `tools/trace/` | Trace analysis: profile, costs, memory, warps, show, state, diff, HTML report |
| `tools/usage.py` | What all kernels together use of the ISA |
| `tools/bench.py`, `tools/bench.html` | One page about all kernels: time, occupancy, memory and ISA use |
| `tools/page.py`, `tools/page.css`, `tools/page.js` | Shared parts of the HTML pages, and their counterparts |
| `tools/pictures.py`, `docs/images/` | The pictures of `README.md`, and what draws them |
| `tools/toolchain.py` | Installs and runs the hardware tools |
| `tools/` | Doc table generator, ID checker, exact `f16` reference (`study_f16.py`), and measurements on the RTL: instructions (`study_instructions.py`), memory accesses (`study_memory.py`), loops (`study_timing.py`) and whole kernels (`rtl_trace.py`, `measure.py`, `bottlenecks.py`, `study_limits.py`) |
| `tests/` | Tests, including the proof kernels (`test_kernels_*.py`) |

`build/` holds generated files and `.tools/` the hardware tools. Neither is in git.

## Commands
`just` alone lists all recipes. Each command prints its options with `-h`.

### Run and analyze kernels
| Command | What it does |
| :--- | :--- |
| `just run` | List all programs. A plain name is the version in the kernel language, and `NAME.hand` the one by hand (DEC-124). See `programs/README.md` |
| `just run NAME ...` | Look at shaders, scenes and examples, and at `mesh`, `particles`, `spectral`, `slug` and `film` in motion: images from the simulator, or on the display with `--board PORT`. A group runs all of it: `examples`, `shaders`, `scenes` or `motion` |
| `just stress [NAME ...]` | Run the stress kernels and compare them with their references. `--mix`, `--trace` and `--report` say more, and `--board PORT` runs them on the board |
| `just run FILE.pcc` | Draw a shader or scene that is in another file |
| `just compile NAME` or `FILE.pcc` | Show the instructions of such a shader, or of kernels in this language, next to their source lines |
| `just sim FILE` | Run a `.s` or `.hex` kernel. `--trace` records it in `build/trace` |
| `just trace [COMMAND NAME]` | List or analyze traces. See `tools/trace/README.md` |
| `just bench --open` | Compare all these kernels on one page, with `--measure` or `--board PORT` also what limits them on the hardware: estimated time lines, occupancy, memory and use of the ISA. Also writes `build/bench.md` and `build/bench.json` for scripts and language models |
| `just usage` | Show which parts of the ISA all these kernels use, and what they are missing |
| `uv run python -m sim.asm kernel.s -o kernel.hex` | Assemble to `.hex` |

`just measure`, `just rtl-trace` and `just bottlenecks` say what kernels wait for on the hardware. They are in the next
table.

A larger launch, with a workgroup of 8 threads, local memory, an input file and another target:

```text
just sim kernel.hex --target reference --block 8 1 --lds 256 --buffer in.bin --dump out.bin
```

### Work on the project
| Command | What it does |
| :--- | :--- |
| `just check` | Lint and all tests |
| `just test [pytest args]` | Tests only |
| `just fmt` | Format, and apply safe lint fixes |
| `just docs` | Regenerate the tables in the docs from `spec/` |
| `just diagrams` | Draw `docs/diagrams/*.mmd` as SVG. Needs Firefox, and downloads Mermaid once |
| `just pictures [NAME ...]` | Draw the pictures of `README.md` again with the simulator, into `docs/images/`. All of them take 5 to 8 minutes. `--out FOLDER` puts them elsewhere |
| `just rtl` | Regenerate the packages in `rtl/` from `spec/` |
| `just toolchain` | Install the hardware tools into `.tools/`, or show their versions |
| `just synth` | Place and route the core for the ULX3S. Writes `report.md` and `report.json` to `build/synth/`. Not part of `just check` |
| `just bitstream --load` | Build the shader unit and load it into the board. Writes `report.md` and `report.json` to `build/shader/<name>/` |
| `gh release download -p '*.bit'`, `openFPGALoader -b ulx3s FILE.bit` | Load a finished bitstream from the releases on GitHub, without the build. Its release names the commit it was built from. The tools must fit to it, so after a later change to the RTL, build a new one |
| `just bitstream --mhz 75 --cores 1 --seeds 24 --need 1`, `just measure --cores 1` | With one core and not two. Few of its placements reach 75 MHz. The studies of single instructions, memory, limits and bottlenecks always use one |
| `just bitstream --check --seeds 8 --need 6` | After a change to the RTL: place and route it with 8 seeds, and fail if fewer than 6 reach every clock. These are the defaults. Takes about 15 minutes, and 30 if a placement does not end. `--no-counters` leaves out the performance counters, and `--refetched` adds that of refetched lines, for about 930 LUTs with two cores |
| `just bitstream --name NAME --memory 125` | With the SDRAM at 125 MHz and not 100. `--cas 3` waits one clock longer for its data, and was not tried on the board. The phases for both clocks are measured, with a latency of 2 |
| `just memory-phase NAME PORT` | Try phases of the SDRAM's clock on the board, from one placed design, and say which of them read and write memory without an error. Needed for each new clock of the memory |
| `just run shaders --board PORT --check` | Compare the board with the simulator |
| `just measure [NAME ...]` | Run kernels and shaders on the shader unit, and read from its performance counters what limited them. `--compiled` compares those in the kernel language with the ones by hand (`NAME.hand`). `--board PORT` does it on the board, `--against FILE` compares with an earlier run, and `--against baseline` with the one in `docs/targets/ecp5/baseline/`. That one is from 75 MHz, as are all simulations, so compare a board only with a bitstream from `just bitstream --mhz 75`: the SDRAM takes more cycles of a faster core. Use this one first, before and after a change |
| `just measure --page` | Make the last full runs the baseline, and write `docs/targets/ecp5/counters.md`. It needs four: `just measure --all` with `--cores 1` and with `--cores 2`, and `just measure --all --board PORT` with a bitstream of each kind. A test fails if the baseline is old |
| `just check-sfu PORT` | Read all words of the `SFU` tables of each core on the board, and compare them with the simulator (ISS-055). Nothing runs it by itself. Use it if a result on the board is wrong and the simulation is right, before the next load of the bitstream |
| `just rtl-trace [NAME ...]` | Run kernels, shaders (`ball`) or their versions by hand (`ball.hand`) on the shader unit with one core and its SDRAM, save traces with real times, and compare the cycles with the estimates. `just trace report` then draws a time line. `--display` adds the reads of the display, and `--latency N` runs the core alone with a simple memory |
| `just bottlenecks [NAME ...]` | Say what kernels and shaders wait for on the RTL. Without a name, all of them, and write `docs/targets/ecp5/bottlenecks.md`. Run it after a change to the core or the memory path: a test fails if the page is old |
| `uv run python -m tools.study_limits [NAME ...]` | Measure what kernels gain if one limit of the core is relaxed, and without a name write `docs/targets/ecp5/limits.md`. The relaxed core is a copy with `tb/limits.patch`. If a change to the RTL no longer fits the patch, a test fails: change the patch as well, or remove it with its test when ISS-046 is closed |
| `uv run python -m tools.study_instructions` | Measure every instruction on the RTL, write `docs/targets/ecp5/instructions.md` and compare it with `spec/costs.yaml`. Run it after a change to the pipeline: a test fails if the page is old |
| `uv run python -m tools.study_memory` | Measure memory accesses on the RTL, with and without the SDRAM, and write `docs/targets/ecp5/memory.md`. Run it after a change to the memory path: a test fails if the page is old |
| `uv run python -m tools.study_timing` | Measure loops on variants of the core, and estimate what changed costs would gain |
| `uv run python -m tools.check_ids` | Check the IDs in docs and code |

## Co-simulation
`cosim` in `tb/cosim.py` runs one launch on a core in Verilator and in the simulator, and raises the first
difference (SIM-015). `tests/test_gpu_core.py` shows how to use it.

- **Block RAM:** in simulation, a read of the address that is being written returns a wrong value on purpose
  (`rtl/ram_1r1w.sv`), because hardware returns an undefined one.
- **Parameters** of the core other than the target: `parameters=(("ENTRIES", 8),)`. `PHYS_LANES` works too, and changes
  the target.
- **Times:** with `times=True`, `rtl.jsonl` also says when each instruction passed the pipeline (SIM-013), and
  `limits` of the outcome what held back the memory unit. `shader_sim.run` has the same option.
- **A core** is a module in `rtl/` with the ports of `tb/stub_core.sv` (ARCH-051). `core=` names it.
- **Results** are in the given folder: `bench.log`, and `rtl.jsonl` with the trace of the RTL. `just trace` reads it, so
  `just trace diff sim.jsonl rtl.jsonl` shows the instructions before a difference.
- **Builds** are in `build/cosim/`, one folder per core and target. Only one process at a time builds in a
  folder, and others wait for it (`building` in `tools/toolchain.py`). So tests may run in parallel. Some of them
  start processes of their own, and one part of the suite can then need more than 1.5 GB.
- **The clock** comes from the bench, which reads outputs just before the rising edge. So nothing depends on when an
  HDL simulator updates a register.
- **cocotb only starts the finished simulation.** Its own build step would take Verilator from the `PATH`, and the
  `python3` in `.tools/` must not come before that of `.venv`.

## Setup on a new computer
Install uv, just and git, then run `uv sync`, `just toolchain` and `just check`. The installer has archives for
Windows and Linux.

Checking and synthesis need nothing else. To build a simulation, Verilator also needs `g++` and `make`, which must
be installed globally. The compiler must support C++20 coroutines, so g++ 11 or later. With g++ 16 on Windows, pass
`-CFLAGS -std=gnu++17`, or linking fails. Icarus Verilog runs small test benches without a compiler.
