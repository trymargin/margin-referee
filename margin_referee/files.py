"""Read a file somebody gave us. PowerShell's ``>`` writes UTF-16 or a byte-order mark, and Python on
Windows reads neither, nor plain UTF-8, unless told to."""
import codecs
import pathlib


def text(path) -> str:
    raw = pathlib.Path(path).read_bytes()  # read once: the path may be a pipe
    # the zero byte of a first plain letter or bracket: other files that start like this are not text
    wide = (raw.startswith(codecs.BOM_UTF16_LE) and raw[3:4] == b"\0"
            or raw.startswith(codecs.BOM_UTF16_BE) and raw[2:3] == b"\0")
    return raw.decode("utf-16" if wide else "utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")


def lines(path):
    """The lines of a file too big to hold whole (an agent's log runs to gigabytes), as bytes."""
    with open(path, "rb") as fh:
        yield from fh
