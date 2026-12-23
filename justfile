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

# Regenerate the docs/isa.md tables from spec/isa.yaml
docs:
    uv run python -m tools.gen_docs

# Everything that must pass before a commit
check: lint test
