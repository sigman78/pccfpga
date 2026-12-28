"""Source text, positions in it, and the errors that point there."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    name: str
    text: str


@dataclass(frozen=True)
class Position:
    source: Source
    offset: int

    @property
    def line(self) -> int:
        return self.source.text.count("\n", 0, self.offset) + 1

    @property
    def column(self) -> int:
        return self.offset - self.source.text.rfind("\n", 0, self.offset)

    def __str__(self) -> str:
        return f"{self.source.name}:{self.line}:{self.column}"


class CompileError(Exception):
    """A mistake in a source file. The text shows the line and the calls that led there."""

    def __init__(self, message: str, at: Position, calls: tuple[Position, ...] = ()):
        self.message, self.at, self.calls = message, at, calls
        line = at.source.text.split("\n")[at.line - 1]
        margin = "".join("\t" if c == "\t" else " " for c in line[: at.column - 1])
        rows = [f"{at}: {message}", f"    {line}", f"    {margin}^"]
        rows += [f"called from {call}" for call in reversed(calls)]
        super().__init__("\n".join(rows))


@contextmanager
def not_too_deep(at: Callable[[], Position]) -> Iterator[None]:
    """The compiler calls itself for each part of a part, and Python ends that at some depth."""
    try:
        yield
    except RecursionError:
        message = "this is nested too deeply, or has too many parts; divide it into variables"
        raise CompileError(message, at()) from None
