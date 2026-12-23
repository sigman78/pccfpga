const D = JSON.parse(document.getElementById("data").textContent);
const $ = id => document.getElementById(id);
const count = n => n.toLocaleString("en-US");
const percent = (x, digits = 1) => (100 * x).toFixed(digits) + "%";
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function make(tag, text, className) {
  const e = document.createElement(tag);
  if (text !== undefined && text !== null) e.textContent = text;
  if (className) e.className = className;
  return e;
}
function table(id, header, rows, textColumns = []) {
  const kind = n => textColumns.includes(n) ? "text" : "";
  const head = make("tr"), t = $(id);
  t.replaceChildren();
  header.forEach((h, n) => head.append(make("th", h, kind(n))));
  t.append(head);
  for (const row of rows) {
    const tr = make("tr");
    row.forEach((cell, n) => {
      const td = make("td", cell instanceof Node ? null : cell, kind(n));
      if (cell instanceof Node) td.append(cell);
      tr.append(td);
    });
    t.append(tr);
  }
  return [...t.rows].slice(1);
}
function meter(share, text) {
  const e = make("span"), track = make("span", null, "meter"), fill = make("i");
  fill.style.width = percent(share);
  track.append(fill);
  e.append(track, make("span", text));
  return e;
}
function tip(event, lines) {
  const t = $("tip");
  if (!lines) { t.style.display = "none"; return; }
  t.replaceChildren(make("strong", lines[0]), ...lines.slice(1).map(l => make("span", l)));
  t.style.left = 0;  // so that the edge of the window does not squeeze it while it is measured
  t.style.display = "block";
  const box = t.getBoundingClientRect();
  t.style.left = Math.min(event.clientX + 14, innerWidth - box.width - 8) + "px";
  t.style.top = Math.min(event.clientY + 14, innerHeight - box.height - 8) + "px";
}
function fit(canvas, height) {
  const ratio = devicePixelRatio || 1, width = canvas.clientWidth;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  canvas.style.height = height + "px";
  const c = canvas.getContext("2d");
  c.scale(ratio, ratio);
  c.clearRect(0, 0, width, height);
  return [c, width];
}
// Mouse and arrow keys both move over a canvas. `at` returns tooltip lines for a position in it.
function explore(canvas, step, at, choose) {
  let x = 0, y = 0;
  const show = event => tip(event, at(x, y));
  canvas.addEventListener("pointermove", e => { x = e.offsetX; y = e.offsetY; show(e); });
  canvas.addEventListener("pointerleave", () => tip());
  canvas.addEventListener("blur", () => tip());
  canvas.addEventListener("click", () => choose && choose(x, y));
  canvas.addEventListener("keydown", e => {
    const move = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (e.key === "Enter" && choose) choose(x, y);
    if (!move) return;
    e.preventDefault();
    const [dx, dy] = step(), box = canvas.getBoundingClientRect();
    x = Math.max(0, Math.min(canvas.clientWidth - 1, x + move[0] * dx));
    y = Math.max(0, Math.min(canvas.clientHeight - 1, y + move[1] * dy));
    show({ clientX: box.left + x, clientY: box.top + y });
  });
}
