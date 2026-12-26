"""Save images, without a library.

A pixel is one 32-bit word in the byte order of PACK.rgb8 (ISA-063): red, green, blue, alpha.
"""

import struct
import zlib
from pathlib import Path


def write_png(path: Path, width: int, height: int, pixels: list[int], scale: int = 1) -> None:
    """Write pixels as an RGBA PNG, with each one enlarged to `scale` x `scale`."""
    rows = []
    for y in range(height):
        row = pixels[y * width : (y + 1) * width]
        data = b"".join(pixel.to_bytes(4, "little") * scale for pixel in row)
        rows += [b"\0" + data] * scale  # 0 is the PNG filter type "none"

    def chunk(kind: bytes, data: bytes) -> bytes:
        checksum = zlib.crc32(kind + data)
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", checksum)

    header = struct.pack(">IIBBBBB", width * scale, height * scale, 8, 6, 0, 0, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(b"".join(rows)))
        + chunk(b"IEND", b"")
    )
