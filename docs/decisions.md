# Decision Register

The source of DEC-001 to DEC-026 is the review of the Rev 0.1 drafts, answered on 2026-12-22 in
`docs/open-questions-answr.md`. The Source column gives the item number used there. Later decisions
name the issue they close.

DEC-077 to DEC-082 were made while working towards a goal that the user set on 2026-12-23, without asking about
each one. The user can still change them.

| ID | Source | Decision | Applied in |
| :--- | :---: | :--- | :--- |
| **DEC-001** | A1 | Predicate operands use `rd[2:0]`, `rs1[3:0]` and `rs2[3:0]`, where bit 3 inverts a source. `p0` and `~p0` are legal sources. The `CMP`, `PLOG` and `VOTE` sub-ops are fixed. | ISA-013, ISA-014 |
| **DEC-002** | A2 | `type` selects a memory format on `LD`/`ST`. All memory instructions use `[rs1 + rs2 + imm16]`. | ISA-022, ISA-030 |
| **DEC-003** | A3 | `space` selects the `BRA` condition on scalar `rs1`. `BRA.NONE` is an alias. | ISA-041, ISA-050 |
| **DEC-004** | A4 | The bank of `rd` decides scalar or vector. `ST` is always vector. `SETEXEC` ignores `EXEC`. | ARCH-021, ARCH-031, ISA-031 |
| **DEC-005** | A5 | Special registers are numbered 192–202. Each constant ID has one fixed bit pattern. | ISA-011, ISA-012 |
| **DEC-006** | A6 | Unused bits must be 0. Opcode `0x00` is illegal and `0x01` is `NOP`. | ISA-003, ISA-004 |
| **DEC-007** | A7 | The effective stage is the highest stage of the opcode, type, sub-op and registers used. | ISA-005 |
| **DEC-008** | A8 | `ADD`, `SUB`, `CMP`, `MIN` and `MAX` treat fixed-point as `i32`. No saturating `ADD`. `MUL` is integer-only. | ISA-021 |
| **DEC-009** | A9 | An instruction guard of `~p0` is illegal. | ISA-015 |
| **DEC-010** | B1 | The vGPR pool is 1024 words per logical lane. `MAX_WARPS` defaults to 8 and may be up to 16. | ARCH-002, ARCH-003 |
| **DEC-011** | B2 | `FMA` uses a 65-bit accumulator and tests bits `[64 : 31 + S]` for saturation. | ISA-061 |
| **DEC-012** | B3 | `sr_lane_id`, `sr_tid_x` and `sr_tid_y` are varying. All other named registers are uniform. | ARCH-022 |
| **DEC-013** | B4 | The `SEL` selector is in `rs3[3:0]`, so `SEL` follows the normal write mask. | ARCH-020, ISA-016 |
| **DEC-014** | B5 | `CONST` addresses are offsets from `const_base`, checked against `const_size`. | ARCH-041, ARCH-050 |
| **DEC-015** | C1 | PC, branch offsets and links count instruction words. | ISA-040 |
| **DEC-016** | C2 | `imm16` is signed in addresses. | ISA-030 |
| **DEC-017** | C3 | Shifts use the low 5 bits of `rs2`. | ISA-023 |
| **DEC-018** | C4 | Memory is little-endian. Misaligned access faults. | ARCH-042 |
| **DEC-019** | C5 | `EXIT` ends the whole warp. The sanitizer requires `EXEC == launch_mask`. | ARCH-032, SIM-003 |
| **DEC-020** | C6 | Inactive predicate bits keep their value. `VOTE` masks by `EXEC`. | ARCH-020, ISA-042 |
| **DEC-021** | C7 | `ATOM_ADD` works in `GLOB` and `LDS`, applies in ascending lane order, and is race-free. | ARCH-044 |
| **DEC-022** | C8 | Threads map to warps and lanes in row-major order, permanently. | ARCH-012 |
| **DEC-023** | C9 | `BAR` orders `LDS` and `GLOB` within the workgroup. The race detector covers both. | ARCH-043, SIM-005 |
| **DEC-024** | D1 | `FMA`: `space[0]` rounds half up, `space[1]` saturates, `imm16[5:0]` holds `S`. | ISA-060, ISA-061 |
| **DEC-025** | D2 | Scalar `f16` half selectors are in `imm16[3:0]`. | ISA-070 |
| **DEC-026** | D3 | `sr_clock` is volatile. Co-simulation injects the value from the RTL trace. | SIM-008 |
| **DEC-027** | User, 2026-12-22 | Python runs only through uv, in the project's `.venv`. | `docs/development.md` |
| **DEC-028** | User, 2026-12-22 | Specs, decisions and issues carry unique IDs. | `docs/conventions.md` |
| **DEC-029** | ISS-012 | `MOVI` and `LD.b32` results are untyped until annotated or first used, which pins the type. Sub-word loads are typed at once. Reinterpreting needs a bitcast. Untyped `FMA` `rs1`/`rs2` are rejected. | ISA-082 to ISA-086 |
| **DEC-030** | ISS-013 | Assembly text is `[@[~]pN] OP[.type][.space][.mod]`, with `~` for inversion and no `@p0`. | ISA-080, ISA-081 |
| **DEC-031** | ISS-014 | `AND`, `OR`, `XOR`, `SHL` and `ATOM_ADD` are `u32`-only. This narrows item C7, the source of DEC-021, which also allowed `i32` on `ATOM_ADD`. Sub-word `LD`/`ST` are Stage 0. `type` is 0 on untyped instructions. | ISA-021, `spec/isa.yaml` |
| **DEC-032** | ISS-006 | `sr_warp_id` is the warp's index in its workgroup. A hardware slot number, if ever needed, gets its own ID from 203–207. | ARCH-012 |
| **DEC-033** | User, 2026-12-22 | `handoff.md` is retired. Its context moved to `CLAUDE.md` (now `docs/development.md`, DEC-067), its verification requirements to `docs/verification.md`, and its plan to `docs/roadmap.md`. | Those files |
| **DEC-034** | ISS-003 | `SEL` cannot write an `sGPR`. | ISA-016 |
| **DEC-035** | ISS-004 | An `ATOM_ADD` with an `sGPR` destination adds once per warp, even when `EXEC == 0`. | ARCH-044 |
| **DEC-036** | ISS-005 | `block_dim` holds a multiple of 8 threads, so every warp launches full. | ARCH-032, ARCH-050 |
| **DEC-037** | ISS-007 | `LDS` addresses are relative to the workgroup and checked against `lds_bytes`. | ARCH-045 |
| **DEC-038** | ISS-008 | Enabling lanes that never launched is a program error. As every warp launches full (DEC-036), those are bits 31:8 of the `SETEXEC` source. | ARCH-031, SIM-003 |
| **DEC-039** | ISS-016 | The assembler details stay as built: integer operand types, register and constant types, bitcast and comment syntax. | ISA-081, ISA-082, ISA-084, ISA-087 |
| **DEC-040** | ISS-017 | The type checker's flow rules stay as built. | ISA-085 |
| **DEC-041** | ISS-018 | Addresses wrap at 32 bits. The simulator faults outside host-allocated buffers and leaves address 0 unmapped. | ISA-030, SIM-011 |
| **DEC-042** | ISS-019 | Two warps writing one byte race even if the values match. Conflicts between workgroups are reported too, with three guardrails: cross-workgroup checks cover `GLOB` only, because `LDS` is private per workgroup; `BAR` does not clear cross-workgroup `GLOB` conflicts; `ATOM_ADD` against `ATOM_ADD` stays race-free. | ARCH-043, ARCH-044, SIM-005 |
| **DEC-043** | ISS-020 | Trace records include `workgroup`, and `issue_seq_id` counts per warp. | SIM-007 |
| **DEC-044** | ISS-021 | Workgroups launch in row-major order, each as soon as it fits. `sr_clock` counts issued instructions when nothing is injected. | SIM-008, SIM-010 |
| **DEC-045** | ISS-022 | An `ATOM_ADD` that overlaps a plain `LD` or `ST` without a `BAR` (same workgroup) or a kernel boundary (other workgroups) is a race. Atomic against atomic stays race-free everywhere. | SIM-005 |
| **DEC-046** | ISS-025 | `CVT`: `type` is the destination, `imm16[2:0]` the source, `imm16[4:3]` is reserved for Stage 3 `f16` halves, and `space` rounds and saturates as on `FMA`. The shift follows from the formats, which must differ. The stage is the highest of 2 and both formats. | ISA-062 |
| **DEC-047** | ISS-002 | Keep the current 16 inline constants. | ISA-012 |
| **DEC-048** | User, 2026-12-22 | The ISA is fixed and the hardware is scaled by target profiles. `spec/targets.yaml` is the only source for parameters and profiles. Two vGPR read ports with a staggered `rs3` are enough, which also closes ISS-009. | TGT-001 to TGT-005, SIM-012, ARCH-001 to ARCH-008 |
| **DEC-049** | User, 2026-12-22 | `ecp5_85f` is the default target. `HAS_FP32` stays as a parameter for later targets and is 0 in every current profile. | TGT-005, `spec/targets.yaml` |
| **DEC-050** | ISS-026 | `PACK` and `UNPACK` as drafted, with constant alpha, no `.sat` on `h16` and `space = 11` reserved. Legal types, must-be-zero fields, lane bit slices, scalar use and Stage 2 are explicit. | ISA-063, ISA-064 |
| **DEC-051** | ISS-024 | `LDS` bank conflicts are counted per beat of `PHYS_LANES`. This is an exception to SIM-009 for this counter only. | SIM-006, SIM-009 |
| **DEC-052** | ISS-029 | `ecp5_25f` has `MAX_WARPS = 8`, with its 256-word vGPR pool unchanged. Superseded by DEC-070. | `spec/targets.yaml` |
| **DEC-053** | ISS-028 | Where the target proposal gave two values, the first applies. | `spec/targets.yaml` |
| **DEC-054** | ISS-030 | `FMA_UNITS` divides `PHYS_LANES` in both modes. `LDS_BANKS` is a power of 2 and at least `PHYS_LANES`. Stage 3 requires `HAS_FP16` and `HAS_SFU`, and they require Stage 3. A future `HAS_TMU` would require Stage 3 but stay optional there. | TGT-003 |
| **DEC-055** | ISS-010 | A scalar `f16` write keeps the other half of `rd`. In `CVT`, `imm16[3]` selects the source half and `imm16[4]` the destination half. | ISA-062, ISA-070 |
| **DEC-056** | ISS-011 | `MIN` and `MAX` accept `f16x2`. `CMP` accepts only `f16`. | ISA-070 |
| **DEC-057** | ISS-027 | The `FMA` checker details stay as built. | ISA-086 |
| **DEC-058** | ISS-032, part A | `f16` rounds to nearest even, `FMA` rounds once, denormals become 0, and there is no clamping modifier. Halves are written `.h`, tracked separately for poison, and named in the trace. Added while building: `SEL.f16` and `SHFL.f16` accept a half-written register, because a copy after scalar `f16` work would otherwise fault. | ISA-070 to ISA-073, ISA-088, ISA-089, SIM-002, SIM-007 |
| **DEC-059** | ISS-032, part B | `SFU` has `rcp`, `rsq`, `sin` and `cos` on `f16` only, with angles in turns, 1024 `sin` entries and bit-exact tables. | ISA-074 |
| **DEC-060** | ISS-032, part C | `SHFL` picks a lane by index or by `xor`. It reads inactive lanes and cannot write an `sGPR`. | ISA-075 |
| **DEC-061** | ISS-032, part D | `TEX` leaves Stage 3 and stays reserved. | ISA-076 |
| **DEC-062** | ISS-033 | A trace file starts with a line that describes the launch and program, and ends with a line that says how the run ended. The records of SIM-007 are unchanged. | SIM-013 |
| **DEC-063** | ISS-034 | Outcome of the design review: `CONST` must not change during a launch. Position registers are a future proposal (ISS-035) and `EXEC` branches a working proposal (ISS-036). The beats of scalar and control instructions stay open (ISS-037), and so do the opcode numbers (ISS-001). | `docs/issues.md` |
| **DEC-064** | ISS-023 | A launch must not write its own `CONST` region. The simulator reports it, and hardware empties the `CONST` cache at every launch. | ARCH-046 |
| **DEC-065** | User, 2026-12-22 | `docs/glossary.md` fixes the terms of the project. It also lists accepted synonyms, such as wavefront for warp, shader for kernel and jump for branch. Specs and technical documents generally use the main term. | `docs/conventions.md`, `docs/development.md` |
| **DEC-066** | User, 2026-12-22 | `CLAUDE.md` holds only direct instructions. Everything else about the repository is in `README.md`. This supersedes part of DEC-033. Superseded by DEC-067. | `README.md`, `CLAUDE.md` |
| **DEC-067** | User, 2026-12-23 | `CLAUDE.md` is dropped. `docs/development.md` has the design rules, working rules, file map and developer commands, and `README.md` is for users of the project. This supersedes DEC-066. | `docs/development.md`, `README.md` |
| **DEC-068** | ISS-036, user, 2026-12-23 | `SAVEXEC` and `SETEXEC` may name a branch target, taken if the new `EXEC` is 0. The offset is the signed word offset in `imm16`, as in `BRA`. `SETEXEC` gets `space` codes `00` `set` and `01` `xor`; `10` and `11` fault. `SAVEXEC` keeps `space = 00`. `type`, `pred` and unused registers stay 0, `rs1` of `SETEXEC` stays uniform, and both execute even when `EXEC == 0`. | ARCH-030, ARCH-031, ISA-044, ISA-080, ISA-081, ISA-085 |
| **DEC-069** | User, 2026-12-23 | Trace tools may estimate cycles from assumed costs. The costs have profiles for `ecp5_85f` and `reference`, and made-up ones for comparison, in `spec/costs.yaml` and not in `spec/isa.yaml`. The simulator itself still has no timing. | SIM-009, SIM-014, `docs/development.md` |
| **DEC-070** | User, 2026-12-23 | The smaller ECP5 targets `ecp5_45f` and `ecp5_25f` are dropped, because nobody plans to build for them. `ecp5_85f` and `reference` remain. The parameters keep their smaller values. This supersedes DEC-052. | `spec/targets.yaml`, TGT-002, TGT-005 |
| **DEC-071** | ISS-001, ISS-038, user, 2026-12-23 | The ISA is final for the first RTL. The opcode numbers stay as they are, and none of the changes weighed in ISS-038 is made. A later change needs a new decision. | ISA-051, `spec/isa.yaml` |
| **DEC-072** | User, 2026-12-23 | The hardware tools are installed inside the repository, in `.tools/`, at a fixed version. The SystemVerilog packages in `rtl/` are generated from `spec/`. | `tools/toolchain.py`, `tools/gen_sv_pkg.py`, `docs/development.md` |
| **DEC-073** | Milestone M1, 2026-12-23 | The commit port carries whole instructions, named by workgroup, `sr_warp_id` and a sequence number, so that results may overtake each other (except `BAR` and `EXIT`, which come last) and the dispatcher may choose any warp slot. Compared with the first plan, it adds the lanes and halves written, predicate and `EXEC` writes, the lanes of a memory access and the instruction word. The bench loads programs through the host's port of the instruction memory, not with `$readmemh`, so that the port is tested too. | SIM-015, `rtl/core_pkg.sv`, `tb/` |
| **DEC-074** | User, 2026-12-23 | The board is a ULX3S with an LFE5U-85F-6BG381C: package CABGA381, speed grade 6, a 25 MHz oscillator and 32 MB of SDRAM with a 16-bit bus. DEC-073 is confirmed. | `docs/targets/ecp5/README.md` |
| **DEC-075** | ISS-042, user, 2026-12-23 | The host's side of the core is as the test bench has it: a write port for the instruction memory, a launch handshake whose `launch_ready` also says that the last launch is over, 32-bit descriptor fields and a synchronous reset. The user had no strong view, so a host interface for the board may still change it. | ARCH-051, `rtl/core_pkg.sv` |
| **DEC-076** | Milestone M3, 2026-12-23 | The first pipeline is as simple as its clock allows. All instructions pass the same stages with the same latency, so each register file needs one write port. A warp has at most one instruction between fetch and decode, so nothing is flushed. The scoreboard compares registers once, in decode, and stores for which older instructions of its warp an instruction waits. With two read ports, three different vGPRs take `WARP_SIZE / PHYS_LANES / 2` extra cycles, not 1. The register behind the block RAM (`REG_RAM_OUTREG`) is made of normal flip-flops, because the one inside the block is not needed for this clock. Compared with the plan in `docs/rtl_bring_up_handoff.md`, the stages also have no `valid`/`ready` handshakes: an instruction that has started never stops, and only instructions with another latency, such as memory accesses, finish outside the pipeline. ISS-037 stays open. | `rtl/`, `docs/rtl_bring_up_handoff.md`, `docs/targets/ecp5/README.md` |
| **DEC-077** | ISS-037, goal of 2026-12-23 | Timing as recommended in the proposal. A scalar instruction takes 1 cycle of the pipeline. A branch with a condition pauses its warp until it is resolved. `BRA` and `CALL` are resolved in decode and pause nothing. `SAVEXEC` and `SETEXEC` always pause, with or without a target, and so does `BAR`. `spec/costs.yaml` has the values measured on the RTL. | `rtl/gpu_core.sv`, `spec/costs.yaml`, `docs/proposals/ISS-037-timing.md` |
| **DEC-078** | ISS-039, ISS-040, ISS-041, goal of 2026-12-23 | One memory unit serves `GLOB`, `CONST` and `LDS`, strictly in the order of issue and one lane per cycle. `GLOB` and `CONST` have a direct-mapped cache each, of the size in `L1_MODE` (`CONST` at least 2 KB). It writes through and does not fetch a line for a store, and every launch starts with it empty. Stores are posted. The bus stays simple: valid/ready, one bus word per request, one answer per request, in order. The core itself adds for `ATOM_ADD`, in the order of the memory unit, so its commits have the order of memory and the test bench needs nothing else. A kernel that depends on this order is still wrong (ARCH-044). | `rtl/lsu.sv`, `rtl/shader/memory_port.sv`, `tools/trace/memory.py` |
| **DEC-079** | ISS-043, goal of 2026-12-23 | A core reports the first fault with its cause, pc and warp, and keeps it until reset. The instruction writes no register and its warp stops, so the launch does not end. The host resets the core. Hardware finds illegal words, misaligned addresses, and `CONST` and `LDS` accesses outside their limits. It does not find register numbers above `vgpr_count`, unmapped memory or a launch above the limits of the target: the simulator reports those (SIM-002, SIM-011), and the host must check the last one (TGT-002). | ARCH-052, `rtl/core_pkg.sv` |
| **DEC-080** | Milestones M4 and M5, goal of 2026-12-23 | The pipeline of DEC-076 grows from 2 to 6 execute stages, and every instruction passes all of them. So `FMA`, `f16` and `SFU` need no write port of their own. The two halves of `f16x2` have a unit each, and a lane has 6 multipliers. The execute units are replicated for each lane, and so are their control registers, because one register for all lanes is too far away. | `rtl/`, `docs/targets/ecp5/README.md` |
| **DEC-081** | goal of 2026-12-23 | The first complete system on the board is a shader unit in the way of Shadertoy: one kernel draws every pixel of an image, again and again, without geometry. It launches ordinary kernels through the port of ARCH-051, and a plain launch runs any other kernel, so nothing is special to graphics in the core. Three framebuffers are used in turn, so no image is shown half done. The unit has 4 physical lanes, because the FPGA has room, while the profile `ecp5_85f` keeps 2. Core, memory and display have a clock each, so the core can be as fast as it gets. Memory controller, display output and serial port are copies from the user's project pvrfpga (MIT), with their source in the first line. | `rtl/shader/`, `rtl/pvrfpga/`, `synth/`, `shader/` |
| **DEC-082** | goal of 2026-12-23 | A shader kernel draws a whole row with each warp, in a loop over 8 pixels at a time. What is the same for the row is computed once, in scalar registers. This made `plasma` twice as fast as one thread per pixel without the loop, and needs no hardware. | `shader/toy.py` |
| **DEC-083** | User, 2026-12-23 | Some block RAMs of the shader unit have fixed places: the line buffer and the answers of the memory at the SDRAM pins, and the vGPRs in one block for each lane. The placer is free with everything else, because fixing more made it slower. A build is judged by several placements and not by the best one: `just bitstream --check` needs 6 of 8 that reach every clock. | `synth/floorplan.py`, `tools/bitstream.py`, `docs/targets/ecp5/README.md` |
