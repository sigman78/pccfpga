# Outlines of Fonts

`outlines.json` has the outlines of 77 characters from each of two fonts, as they are in the font. `sans` comes from Archivo
Black and `serif` from Abril Fatface. Both are under the SIL Open Font License 1.1, and so are these outlines:
[`OFL-ArchivoBlack.txt`](OFL-ArchivoBlack.txt) and [`OFL-AbrilFatface.txt`](OFL-AbrilFatface.txt).

To make the file again, or with other fonts (`.ttf` with quadratic curves):

```text
uv run python -m tools.font_outlines programs/motion/fonts/outlines.json "sans=ArchivoBlack-Regular.ttf:ABC..." "serif=..."
```
