"""Draw the Mermaid diagrams `docs/diagrams/*.mmd` as SVG files beside them.

Usage: python -m tools.diagrams

Mermaid needs a browser, so this starts Firefox without a window and with an empty profile. Mermaid
itself is downloaded once into `.tools/`. The version is fixed, so that everyone gets the same
pictures. Each SVG ends with the hash of its source, and a test compares the two.
"""

import argparse
import base64
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "docs" / "diagrams"
VERSION = "13.0.0"
URL = f"https://registry.npmjs.org/mermaid/-/mermaid-{VERSION}.tgz"
# SHA-512 of the archive, as published by npm
DIGEST = "0Uk8PJOpT+swi1Pl+tuja0rpeBFNpC8KXNQwFqyBvggxR3ywmM6fA4JJDSJCTjFvPHSjlly7dsuedjHZR4GGIQ=="
SCRIPT = ROOT / ".tools" / f"mermaid-{VERSION}.min.js"
TIMEOUT = 60  # seconds

# Text in SVG and not in HTML, because many viewers do not show HTML inside of an SVG.
SETTINGS = {
    "startOnLoad": False,
    "securityLevel": "strict",
    "theme": "neutral",
    "htmlLabels": False,
    "flowchart": {
        "htmlLabels": False,
        "curve": "rounded",
        "wrappingWidth": 400,
        # Small boxes near each other, because GitHub scales wide pictures and their text down.
        "minNodeWidth": 40,
        "padding": 9,
        "nodeSpacing": 28,
        "rankSpacing": 38,
        "groupTitlePosition": "auto",  # where no arrow crosses the title
    },
    "fontFamily": "Helvetica, Arial, sans-serif",
    "deterministicIds": True,
}
# Mermaid writes colors as CSS variables, which only browsers understand: other viewers show black
# boxes. So `plain` replaces each one by its value, and the background is a rectangle.
PAGE = """<!DOCTYPE html><meta charset="utf-8"><body><script src="/mermaid.js"></script><script>
const canvas = new OffscreenCanvas(1, 1).getContext("2d", { willReadFrequently: true });
function hex(color) {
  canvas.clearRect(0, 0, 1, 1);
  canvas.fillStyle = color;
  canvas.fillRect(0, 0, 1, 1);
  const parts = [...canvas.getImageData(0, 0, 1, 1).data].slice(0, 3);
  return "#" + parts.map(part => part.toString(16).padStart(2, "0")).join("");
}
function plain(svg) {
  const found = [];
  for (const element of [svg, ...svg.querySelectorAll("*")])
    for (const { name, value } of element.attributes)
      if (name !== "style" && value.includes("var(")) {
        const computed = getComputedStyle(element).getPropertyValue(name);
        const isColor = name === "fill" || name === "stroke";
        found.push([element, name, isColor && computed !== "none" ? hex(computed) : computed]);
      }
  for (const [element, name, value] of found) element.setAttribute(name, value);
  svg.removeAttribute("style");
}
(async () => {
  const answer = {};
  try {
    mermaid.initialize(SETTINGS);
    for (const [name, source] of Object.entries(SOURCES)) {
      const { svg } = await mermaid.render("diagram-" + name, source);
      const element = new DOMParser().parseFromString(svg, "text/html").querySelector("svg");
      document.body.append(element);
      plain(element);
      const [x, y, width, height] = element.getAttribute("viewBox").split(" ");
      const paper = document.createElementNS(element.namespaceURI, "rect");
      for (const [name, value] of Object.entries({ x, y, width, height, fill: "#ffffff" }))
        paper.setAttribute(name, value);
      element.prepend(paper);
      element.setAttribute("width", Math.ceil(width));
      element.setAttribute("height", Math.ceil(height));
      answer[name] = new XMLSerializer().serializeToString(element);
    }
  } catch (e) { answer.error = String(e); }
  await fetch("/done", { method: "POST", body: JSON.stringify(answer) });
})();
</script>"""


class DiagramError(RuntimeError):
    """The diagrams cannot be drawn."""


def digest(source: str) -> str:
    return hashlib.sha256(source.encode()).hexdigest()


def stamp(source: str) -> str:
    """What the SVG of a source ends with."""
    return f"<!-- source: {digest(source)} -->\n"


def library() -> bytes:
    if not SCRIPT.exists():
        print(f"downloading {URL}")
        with urllib.request.urlopen(URL) as answer:
            archive = answer.read()
        if base64.b64encode(hashlib.sha512(archive).digest()).decode() != DIGEST:
            raise DiagramError(f"{URL} has the wrong SHA-512")
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            file = tar.extractfile("package/dist/mermaid.min.js")
            assert file
            SCRIPT.parent.mkdir(exist_ok=True)
            SCRIPT.write_bytes(file.read())
    return SCRIPT.read_bytes()


def draw(sources: dict[str, str]) -> dict[str, str]:
    """The SVG of each diagram, by name."""
    firefox = shutil.which("firefox")
    if firefox is None:
        raise DiagramError("this needs Firefox")
    page = PAGE.replace("SETTINGS", json.dumps(SETTINGS))
    page = page.replace("SOURCES", json.dumps(sources).replace("<", "\\u003c"))
    files = {"/": ("text/html", page.encode()), "/mermaid.js": ("text/javascript", library())}
    answers: list[dict[str, str]] = []
    done = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            kind, body = files.get(self.path, ("text/plain", b""))
            self.send_response(200 if self.path in files else 404)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            answers.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()
            done.set()

        def log_message(self, *_) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        address = f"http://127.0.0.1:{server.server_port}/"
        browser = subprocess.Popen(
            [firefox, "--headless", "--no-remote", "--profile", profile, address],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            finished = done.wait(TIMEOUT)
        finally:
            browser.terminate()
            browser.wait()
            server.shutdown()
    if not finished:
        raise DiagramError(f"Firefox did not answer within {TIMEOUT} s")
    if error := answers[0].get("error"):
        raise DiagramError(error)
    return answers[0]


def read_sources() -> dict[str, str]:
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(FOLDER.glob("*.mmd"))}


def main() -> int:
    argparse.ArgumentParser(prog="tools.diagrams", description=__doc__.split("\n")[0]).parse_args()
    sources = read_sources()
    try:
        pictures = draw(sources)
    except (DiagramError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for name, source in sources.items():
        path = FOLDER / f"{name}.svg"
        path.write_text(f"{pictures[name]}\n{stamp(source)}", encoding="utf-8", newline="\n")
        print(path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
