"""PNG bytes with chunks of the caller's making, each with a correct checksum."""

import io
import struct
import zlib

from PIL import Image

# A PNG's last chunk: a length of zero, its name and a checksum.
END_LENGTH = 12


def chunk(name, body):
    """Build one PNG chunk."""
    checksum = zlib.crc32(name + body)
    return (
        struct.pack(">I", len(body))
        + name
        + body
        + struct.pack(">I", checksum)
    )


def png(size=(4, 2)):
    """Encode a black image with no metadata."""
    buf = io.BytesIO()
    Image.new("RGB", size).save(buf, format="PNG")
    return buf.getvalue()


def png_with(name, body):
    """Encode a small image with one more chunk after its pixels."""
    data = png()
    return data[:-END_LENGTH] + chunk(name, body) + data[-END_LENGTH:]


def png_with_orientation(kind, count, value):
    """Encode a small image with an EXIF orientation of that field type, count and four bytes."""
    entry = struct.pack(">HHHI", 1, 0x0112, kind, count) + value
    exif = b"MM\0*\0\0\0\x08" + entry + bytes(4)
    return png_with(b"eXIf", exif)
