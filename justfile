set windows-shell := ["pwsh", "-NoLogo", "-NoProfile", "-Command"]

# List recipes
default:
    @just --list

# Install the locked environment
sync:
    uv sync

# Run tests; extra arguments go to pytest
test *args:
    uv run pytest {{args}}

# Check lint and formatting without changing files
lint:
    uv run ruff check .
    uv run ruff format --check .

# Apply formatting and safe lint fixes
fmt:
    uv run ruff check --fix .
    uv run ruff format .

# Regenerate the doc tables from spec/isa.yaml and spec/targets.yaml
docs:
    uv run python -m tools.gen_docs

# Draw the diagrams in docs/diagrams/ as SVG. Needs Firefox
[no-exit-message]
diagrams:
    @uv run python -m tools.diagrams

# Draw the pictures of README.md with the simulator, 5 to 8 minutes for all: just pictures spectral
[no-exit-message]
pictures *args:
    @uv run python -m tools.pictures {{args}}

# Regenerate the SystemVerilog packages from spec/isa.yaml and spec/targets.yaml
rtl:
    uv run python -m tools.gen_sv_pkg

# Install the hardware tools into .tools/, or show their versions
[no-exit-message]
toolchain *args:
    @uv run python -m tools.toolchain {{args}}

# Place and route the core for the ULX3S: just synth --seeds 4. Writes build/synth/
[no-exit-message]
synth *args:
    @uv run python -m tools.synth {{args}}

# Build the shader unit for the ULX3S: just bitstream --load, or see if it is fast enough: --check
[no-exit-message]
bitstream *args:
    @uv run python -m tools.bitstream {{args}}

# Draw a pixel shader: just shader ball, or on the board: just shader ball --board /dev/ttyUSB0
[no-exit-message]
shader *args:
    @uv run python -m shader {{args}}

# Show the instructions of a file in the kernel language: just compile programs/shaders/ball.pcc
[no-exit-message]
compile *args:
    @uv run python -m lang {{args}}

# Draw an example kernel: just example mandelbrot --report
[no-exit-message]
example *args:
    @uv run python -m programs.images {{args}}

# Run the stress kernels: just stress bfs --mix. Without arguments: all
[no-exit-message]
stress *args:
    @uv run python -m programs.stress {{args}}

# Run a .s or .hex kernel: just sim kernel.s --block 8 2 --trace
[no-exit-message]
sim *args:
    @uv run python -m sim.core {{args}}

# Count what limits kernels, with the counters of the hardware: just measure sobel, or --board PORT
[no-exit-message]
measure *args:
    @uv run python -m tools.measure {{args}}

# See whether a load of the bitstream has damaged the SFU tables: just check-sfu /dev/ttyUSB0
[no-exit-message]
check-sfu *args:
    @uv run python -m tools.check_sfu {{args}}

# Run kernels or shaders on the RTL and save traces with real times: just rtl-trace ball. Alone: all kernels
[no-exit-message]
rtl-trace *args:
    @uv run python -m tools.rtl_trace {{args}}

# Say what kernels wait for on the RTL: just bottlenecks sobel. Without arguments: all, into docs/
[no-exit-message]
bottlenecks *args:
    @uv run python -m tools.bottlenecks {{args}}

# Analyze a trace: just trace warps mandelbrot. Without arguments: list them
[no-exit-message]
trace *args:
    @uv run python -m tools.trace {{args}}

# Study how all kernels use the ISA: just usage chains. Without arguments: every section
[no-exit-message]
usage *args:
    @uv run python -m tools.usage {{args}}

# Build the HTML page about all kernels: just bench --open. Also writes build/bench.md and .json
[no-exit-message]
bench *args:
    @uv run python -m tools.bench {{args}}

# Everything that must pass before a commit
check: lint test
