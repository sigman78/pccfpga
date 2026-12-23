"""Self-contained HTML pages, each with a counterpart for scripts and language models.

A page is a template with the shared style, the shared helpers and its data. Next to `x.html`,
`x.md` has the main results as compact tables, and `x.json` has all the data of the page.
"""

import json
import webbrowser
from pathlib import Path

HERE = Path(__file__).parent


def markdown_table(header: list[str], rows: list[list]) -> str:
    """A table without padding. None prints as nothing."""
    lines = [header, ["---"] * len(header), *rows]
    texts = [
        ["" if cell is None else str(cell).replace("|", "\\|") for cell in row] for row in lines
    ]
    return "\n".join("| " + " | ".join(row) + " |" for row in texts) + "\n"


def write_page(template: Path, data: dict, summary: str, path: Path) -> list[Path]:
    """Fill in a template and write its counterparts. The page works offline, without them."""
    text = template.read_text(encoding="utf-8")
    compact = json.dumps(data, separators=(",", ":"))
    parts = {
        "/*PAGE_STYLE*/": (HERE / "page.css").read_text(encoding="utf-8").rstrip(),
        "/*PAGE_SCRIPT*/": (HERE / "page.js").read_text(encoding="utf-8").rstrip(),
        "__DATA__": compact.replace("<", "\\u003c"),
    }
    for name, part in parts.items():
        text = text.replace(name, part)
    path.parent.mkdir(parents=True, exist_ok=True)
    contents = {path: text, path.with_suffix(".md"): summary, path.with_suffix(".json"): compact}
    for file, content in contents.items():
        file.write_text(content, encoding="utf-8", newline="\n")
    return list(contents)


def open_page(path: Path) -> None:
    webbrowser.open(path.resolve().as_uri())
