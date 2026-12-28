"""Atkinson Hyperlegible, the typeface of loomflow.app, served by the app
itself: a page never asks another server for anything.

The files in ``fonts/`` are the unchanged Fontsource 6.0.0 builds
(``@fontsource-variable/atkinson-hyperlegible-next`` and ``-mono``),
under the SIL Open Font License that lies beside them.
"""

from __future__ import annotations

from pathlib import Path

_HERE = Path(__file__).parent / "fonts"
_LATIN = (
    "U+20-7E, U+A0-AC, U+AE-B4, U+B6-FF, U+131, U+152-153, U+2C6, U+2DA, U+2DC, U+300-301, U+303-304, U+308, U+2009, "
    "U+2013-2014, U+2018-201A, U+201C-201E, U+2022, U+2026, U+2039-203A, U+2044, U+20AC, U+2122, U+2212, U+2215")
_LATIN_EXT = (  # other Latin letters, such as those of Polish, Czech or Turkish
    "U+100-107, U+10A-113, U+116-11B, U+11E-123, U+126-127, U+12A-12B, U+12E-130, U+132-133, U+136-137, U+139-13E, "
    "U+141-148, U+150-151, U+154-155, U+158-15B, U+15E-165, U+16A-16B, U+16E-17E, U+192, U+218-21B, U+237, U+2C7, "
    "U+2C9, U+2DD, U+1E80-1E85, U+1E9E, U+1EF2-1EF3")
_FACES = [
    (f"Atkinson Hyperlegible {family}", f"atkinson-hyperlegible-{family.lower()}-{part}-wght-normal.woff2", letters)
    for family in ("Next", "Mono") for part, letters in (("latin", _LATIN), ("latin-ext", _LATIN_EXT))
]
NAMES = frozenset(name for _, name, _ in _FACES)
PATHS = frozenset(f"/static/fonts/{name}" for name in NAMES)
FIRST = _FACES[0][1]  # every page needs it, so pages ask for it early
# The addresses are relative to the stylesheet's, so they hold below a prefix.
CSS = "".join(
    f'@font-face {{ font-family: "{family}"; font-weight: 200 800; font-display: swap; '
    f'src: url("fonts/{name}") format("woff2"); unicode-range: {letters}; }}\n'
    for family, name, letters in _FACES
)


def read(name: str) -> bytes | None:
    """A font file; None for any other name, or when a repackaged
    LoomFlow left the files out (pages then use the system's font)."""
    if name not in NAMES:
        return None
    try:
        return (_HERE / name).read_bytes()
    except OSError:
        return None
