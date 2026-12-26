"""Put a source file together with those that it includes."""

from pathlib import Path

from lang.source import CompileError, Source
from lang.syntax import Constant, Function, Include, Module, Struct, parse

LIBRARY = Path(__file__).with_name("library")


def read(path: Path) -> Source:
    if path.is_relative_to(Path.cwd()):
        path = path.relative_to(Path.cwd())
    return Source(str(path), path.read_text(encoding="utf-8"))


def whole(source: Source) -> Module:
    """The tree of a file, with what all files that it includes have in front.

    Each file counts once, however often it is included. So files may also include each other.
    """
    main = parse(source)
    seen = {Path(source.name).resolve()}
    functions: list[Function] = []
    constants: list[Constant] = []
    structs: list[Struct] = []

    def add(includes: tuple[Include, ...], user: Source) -> None:
        for include in includes:
            path = _find(include, user)
            if path.resolve() in seen:
                continue
            seen.add(path.resolve())
            file = read(path)
            part = parse(file)
            add(part.includes, file)
            for item in (*part.parameters, *(f for f in part.functions if f.role)):
                what = item.role if isinstance(item, Function) else "param"
                message = f"an included file has only functions, constants and records, no `{what}`"
                raise CompileError(message, item.at)
            functions.extend(part.functions)
            constants.extend(part.constants)
            structs.extend(part.structs)

    add(main.includes, source)
    functions += main.functions
    constants += main.constants
    structs += main.structs
    return Module(
        tuple(functions), main.parameters, main.includes, tuple(constants), tuple(structs)
    )


def _find(include: Include, user: Source) -> Path:
    if include.library:
        path = LIBRARY / include.file
        known = ", ".join(sorted(p.name for p in LIBRARY.glob("*.pcc")))
        missing = f"the library has no `{include.file}`, but: {known}"
    else:
        path = Path(user.name).parent / include.file
        missing = f"there is no file {path}"
    if not path.is_file():
        raise CompileError(missing, include.at)
    return path
