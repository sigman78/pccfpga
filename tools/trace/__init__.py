"""Analysis of execution traces (SIM-007). See tools/trace/README.md.

Each analysis is an object with an `add(record)` method, so it can follow a running simulation
through `Core(trace=...)` as well as read a file.
"""
