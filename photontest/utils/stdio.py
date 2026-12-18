"""Text output that works for every user folder name on Windows."""

import os
import sys


def utf8_pipes() -> None:
    """On Windows, output sent to a pipe or a file (an AI agent, CI, `> log.txt`) uses the ANSI code page, which
    cannot write every letter of a folder name such as ``C:\\Users\\Jiří``; printing one stops the program. Write UTF-8
    there instead. A console window already takes any letter, so it is left alone."""
    if os.name != "nt":
        return
    for stream in (sys.stdout, sys.stderr):
        try:
            if not stream.isatty():
                stream.reconfigure(encoding="utf-8")
        except (AttributeError, OSError, ValueError):
            pass
