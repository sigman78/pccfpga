# Glossary

The words this project uses, each with one meaning. Use them in specs, code, comments, tool output and
commit messages. If a needed term is missing, add it here first, and prefer a common industry term over a
new one. The specs define the details; this page only fixes the names.

Two columns list other words for a term:

- **Also** has synonyms. They mean the same, and are fine in conversation, comments and commit messages.
  Specs and technical documents generally use the term itself.
- **Avoid** has words that mean something else here or would mislead. Do not use them for the term.

## Work and threads
| Term | Meaning | Also | Avoid |
| :--- | :--- | :--- | :--- |
| **Kernel** | A program that runs on the core, started at `entry_pc` | Shader, compute shader | |
| **Program** | The instruction words of a kernel, or a host program if stated | | Binary, except for the encoded file |
| **Kernel descriptor** | The parameters of a launch: sizes, registers, memory (ARCH-050) | Dispatch packet | |
| **Kernel language** | The language with a syntax like C that the compiler reads (ISS-050) | | DSL, which is the Python way to emit instructions |
| **Compiler** | The program that turns the kernel language into a program | | Assembler, which turns one line into one instruction |
| **Launch** | One run of a kernel over a whole grid. As a verb also for a workgroup or warp that becomes resident | Dispatch of a kernel | Draw call |
| **Dispatcher** | The hardware that launches workgroups as space becomes free (SIM-010) | | Scheduler, which picks the next warp to issue |
| **Command processor** | The part that takes launches from the host and from kernels, and decides which is next (ARCH-053). The simulator has one, and the RTL does not yet | CP | Scheduler, dispatcher |
| **Grid** | All workgroups of a launch, `grid_dim` | NDRange | |
| **Workgroup** | Up to 8 warps that share `LDS` and synchronize with `BAR` (ARCH-010). `block_dim` is its size in threads | Thread group, thread block | Block or group alone |
| **Warp** | 8 threads that execute together under one PC (ARCH-011) | Wavefront, wave, subgroup | |
| **Thread** | One instance of the kernel. It has its own vGPR values and lives in one lane of a warp | Work item, invocation | Fiber |
| **Lane** | The position of a thread in its warp, 0 to 7. Also that position in a vGPR, a predicate or `EXEC` | | Channel, slot |
| **Quad** | 2 × 2 neighboring pixels, for derivatives. Software arranges them (ARCH-012) | Pixel quad | |

## Execution
| Term | Meaning | Also | Avoid |
| :--- | :--- | :--- | :--- |
| **SIMT** | Many threads run one instruction stream, and each may be switched off | | SIMD, except for the physical lanes |
| **`EXEC`** | The mask of lanes that are switched on (ARCH-030) | Execution mask | Active mask, because the guard also decides which lanes are active |
| **Active lane** | A lane where `EXEC` and the guard are both 1. Only active lanes write (ARCH-020). The lane counters look at `EXEC` alone (SIM-006) | | Live, which is about register values |
| **Launch mask** | The lanes that hold a thread. It is always `0xFF` (ARCH-032) | | |
| **Predicate** | A register with one bit per lane, `p0` to `p7` | Predicate register | Flag, condition code |
| **Guard** | The predicate in the `pred` field, written `@p1`. It limits one instruction | Guard predicate | |
| **Divergence** | The threads of a warp take different paths, so `EXEC` is narrowed | Divergent control flow | |
| **Reconvergence** | The lanes run together again, after `SETEXEC` restores `EXEC` | Join | |
| **Vector instruction** | Runs in every active lane (ARCH-020) | | |
| **Scalar instruction** | Runs once per warp and writes an sGPR (ARCH-021) | | Uniform instruction |
| **Control instruction** | Runs once per warp and steers it: branches, `EXEC`, `BAR`, `VOTE` and others (ISA-043) | | |
| **Uniform** | A value that is the same in all lanes by construction, such as an sGPR (ARCH-022) | Warp-uniform | Constant, scalar |
| **Varying** | A value that may differ between lanes | Divergent value | |
| **Branch** | `BRA`, or `SAVEXEC` or `SETEXEC` with a target (ISA-044). The whole warp takes it or not. `CALL` and `RET` are named separately | Jump | |
| **Barrier** | `BAR`: all warps of a workgroup wait for each other (ARCH-043) | Workgroup barrier | Fence, which orders memory without waiting for other warps |

## Instructions and data
| Term | Meaning | Also | Avoid |
| :--- | :--- | :--- | :--- |
| **Stage** | A step of the pipeline. The ISA had stages 0 to 3 until version 2 (DEC-098) | Pipeline stage | |
| **Opcode** | The 7-bit `op` number of an instruction | Primary opcode | |
| **Sub-op** | The variant chosen by the `space` field, such as `.lt` or `.glob` | | Modifier, which also covers other suffixes |
| **Type** | How an instruction reads its operands, such as `i32` or `f16` (ISA-020) | Data type | Format, except for memory elements |
| **Fixed-point** | An `i32` some of whose bits are a fraction. Only the kernel language has types for it: `q16` with 16 such bits, and `q24` with 24 (DEC-095) | | |
| **Fraction bits** | How many bits of an integer are behind its point: `F` of `ITOF` and `FTOI` | | |
| **vGPR** | Vector register: one 32-bit word per lane, `v0` to `v127` | Vector register | |
| **sGPR** | Scalar register: one 32-bit word per warp, `s0` to `s63` | Scalar register | Uniform register |
| **Special register** | Read-only hardware state, `sr_*` | System value, built-in | Named register, which also covers the inline constants |
| **Inline constant** | A register ID that stands for a fixed value, `c_*` (ISA-012) | | Immediate |
| **Immediate** | A value in the instruction word itself, such as `imm16`. In the place of `rs2`, it is called a number, and its register ID is `c_imm` (ISA-090) | Literal | Inline constant |
| **Half** | The low or high 16 bits of a word, as `PACK.h16` and `UNPACK.f16` use them. An `f16` in a register is always in the low half (ISA-070) | | |
| **Channel** | One value of a color, which `PACK` turns into a byte (ISA-063) | | Component |
| **Short vector** | 2 to 4 `f16` values with one name in the kernel language, such as a `vec3` (ISS-050) | | Vector alone, which is about lanes |
| **Element** | One value in memory or in a packed register, such as the byte that `UNPACK` extracts | | Lane, component |
| **Static type** | The type that the assembler tracks for a register to find mistakes (ISA-082) | | |

## Memory
| Term | Meaning | Also | Avoid |
| :--- | :--- | :--- | :--- |
| **Address space** | `GLOB`, `LDS`, `CONST` or `LOCAL` (ARCH-040) | Memory space | |
| **`GLOB`** | Global memory in DRAM, shared by all warps and the host | Global memory, external memory | VRAM |
| **`LDS`** | On-chip memory of one workgroup | Shared memory, scratchpad | Local memory, because `LOCAL` is another address space |
| **`CONST`** | Read-only view of part of global memory, for arguments and tables. It does not change during a launch (ARCH-046) | Constant memory | Uniform buffer, push constants |
| **Argument** | A word that the host passes to a kernel through `CONST` | Kernel argument | Parameter, which means a target parameter |
| **Line** | A block of `COALESCE_LINE_BYTES`, the unit of `GLOB` transfers | Coalescing line | Burst, except on the memory bus |
| **Refetched line** | A line that its place in the cache had lost just before, to a line that takes turns with it (DEC-101). With many of them, the cache **thrashes** | | |
| **Coalescing** | Merging the lanes' accesses to the same line into one | Merging | |
| **Bank** | One of the `LDS_BANKS` memories that are used in parallel (DEC-093) | | |
| **Bank conflict** | Two lanes need one bank in the same beat (SIM-006) | Bank collision | |
| **Race** | Two accesses to the same bytes whose order is not fixed, at least one a write (SIM-005) | Data race | Hazard, which is about registers in a pipeline |
| **Framebuffer** | The buffer in `GLOB` that holds an image | Render target | |
| **Shader parameter** | A word in `CONST` that is the same for the whole image. The shader unit writes some itself, such as the time | Shader uniform; `Uniform` in `shader/` | Uniform alone, which is about lanes |
| **Tile** | A square of pixels handled together by the rasterizer | Screen tile | Block, workgroup |

## Hardware
| Term | Meaning | Also | Avoid |
| :--- | :--- | :--- | :--- |
| **Shader unit** | The system around a core that draws one image after another and shows them (DEC-081) | | Shader core |
| **Core** | One complete processor with its warps, registers and `LDS` | Compute unit, shader core | |
| **Target** | A hardware configuration, described by a **profile** in `spec/targets.yaml`. Write "branch target" for the other meaning | Hardware profile | Device, which is the FPGA chip |
| **Target parameter** | A named value of a profile, such as `PHYS_LANES` | Hardware parameter | |
| **Physical lane** | One hardware execution lane. "Lane" alone always means the thread's position | SIMD lane | Pipe |
| **Beat** | The time in which the physical lanes start one group of lanes. A vector instruction needs `WARP_SIZE / PHYS_LANES` beats | | Cycle, pass |
| **Occupancy** | The number of beats an instruction keeps the lanes busy, so that no other instruction can start there | | Latency, cost |
| **Latency** | The cycles until the result of an instruction can be used | | Occupancy |
| **Fetch interval** | The cycles from one instruction of a warp to its next, if that waits for no result | | Latency |
| **Cycle** | One period of the core clock. The simulator has none (SIM-009), and trace tools only estimate them (SIM-014) | Clock, clock cycle | Beat, step |
| **Resident** | A warp or workgroup that holds registers in the core. It may be waiting | | In flight, which is about instructions. Active, which is about lanes |
| **Ready** | A resident warp that may issue: it has not ended and does not wait at a barrier | Runnable, eligible | |
| **Warp slot** | A place for one resident warp. There are `MAX_WARPS` | Warp context | Slot alone |
| **Issue** | Sending the next instruction of a warp to execution | | Dispatch |
| **Scoreboard** | The part of the core that holds back an instruction until older ones of its warp have written the registers it uses | | |
| **LSU** | Load/store unit, `rtl/lsu.sv`: does all memory accesses, in order (DEC-078) | Memory unit | |
| **Coalescer** | A part that would merge the lanes' accesses to one line. The RTL has none (ISS-044) | | |
| **SFU** | Special function unit: `rcp`, `rsq`, `sin` and `cos` by table (ISA-074) | | |
| **EBR** | Embedded block RAM of the ECP5, 18 Kbit. Say **block RAM** (BRAM) for any FPGA | | |
| **DSP** | A hardware multiplier block. On ECP5, count `18x18` multipliers, not slices | DSP block, hardware multiplier | DSP slice as a count on ECP5 |

## Simulator and verification
| Term | Meaning | Also | Avoid |
| :--- | :--- | :--- | :--- |
| **Simulator** | `sim/core.py`. It defines the correct result of a program | Interpreter, functional simulator | Emulator |
| **Step** | One instruction of one warp in the simulator | Executed instruction | Cycle, tick |
| **Reference** | The plain Python version of an example that its output must equal. The target of this name is always written `reference` | Golden reference, golden image | |
| **Fault** | The spec forbids executing the instruction, and the run stops. Examples are illegal encodings and misaligned addresses. Hardware reports it to the host (ARCH-052) | Trap, exception | |
| **Program error** | The program broke a rule that hardware need not notice, such as a race. The simulator reports it and stops, and a trace then ends with `fault` | | Undefined behavior, simulator error |
| **Poison** | The state of a value that was never written. Reading it is a program error (SIM-002) | Uninitialized value | Garbage |
| **Commit** | The report of the core that one instruction is finished, with all that it changed (SIM-015) | Retirement | Writeback, which is a pipeline stage |
| **Co-simulation** | Running the RTL and the simulator in step and comparing each commit | Tandem, lockstep | |
| **Test bench** | What surrounds the RTL in an HDL simulator: clock, memory, host and checks (`tb/`) | Bench, harness | |
| **HDL simulator** | Verilator or Icarus Verilog, which runs the RTL. "Simulator" alone is always `sim/core.py` | | Simulator |
| **Probe** | A module of the test bench that is bound into the core and notes when things happen (`tb/core_probe.sv`). Synthesis never sees it | | Monitor |
| **Stub core** | A module with the ports of the core that only replays a recorded run (`tb/stub_core.sv`) | | Dummy |
| **Trace** | The file with a record for each step (SIM-013) | Execution trace | Log |
| **Cost profile** | Hardware with assumed occupancies and latencies, for estimates (SIM-014). It is a target or a made-up variant of one | Cost model | Target, unless it is one |
| **Estimated cycles** | The result of replaying a trace with a cost profile. Never "cycles" alone | | Cycles, run time |
| **Queued** | A resident warp could issue its next instruction, but another warp has the pipeline | | Stalled |
| **Blocked** | A resident warp waits for a result, a branch or a barrier | Stalled | Queued, idle |
| **Access pattern** | How the addresses of one memory instruction relate to its lanes, such as `consecutive` or `scattered` | | |
| **Chain** | Instructions in which each result is read only by the next one, so that they could be one instruction | Idiom | N-gram |
| **Performance counter** | A register of the hardware that counts cycles of one kind, or events, during a launch (DEC-086) | Hardware counter | Profile, which comes from a trace |
| **Idle cycle** | A cycle of a launch in which no instruction has a beat | Stall cycle | |
| **Lane utilization** | The share of lanes that `EXEC` leaves on, over all vector instructions (SIM-006) | Lane use, SIMD efficiency | Occupancy |
| **Lost lanes** | The lanes that `EXEC` switched off in vector instructions | Idle lanes | Lost slots |
| **Proof kernel** | A test kernel that proves a part of the ISA. An **example** is a kernel in `programs/kernels/` that draws an image | | Demo |
| **Stress kernel** | A small version of a real workload in `programs/kernels/`, used to find weak points of the ISA | | Benchmark, because it does not measure speed |

## Project
| Term | Meaning |
| :--- | :--- |
| **Requirement**, **decision**, **issue** | Tracked items with an ID (`docs/conventions.md`) |
| **Proposal** | A draft in `docs/proposals/` that answers an issue. Its first lines say its status |
| **Spec** | One of the four requirement documents, or a file in `spec/` |
