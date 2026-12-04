"""Wheel packaging shim for a distribution that embeds a native engine.

`crates/gtvpy-local` is a pyo3 cdylib built with `abi3-py310`; `build_native.py`
copies the artefact into `gtvdb/_local/`. Two things setuptools cannot infer:

* the distribution is **not** pure Python — the extension has no `ext_modules`
  entry (cargo built it), so `has_ext_modules()` returns False and the wheel is
  laid out as pure: the package lands under `*.data/purelib/` and the tag
  becomes `py3-none-any`, which on a non-Windows machine means pip would install
  a Windows binary it cannot load;
* the tag must be `cp310-abi3`, or pip refuses the wheel below the interpreter
  it was stamped for and silently resolves an older pure-Python release instead
  of this one.

Build through `python/build_native.py --wheel`, which puts the artefact in place
before setuptools ever looks at it.
"""

from setuptools import Distribution, setup

try:  # setuptools >= 70.1 ships the command; the `wheel` package is deprecated
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:  # pragma: no cover - older setuptools only
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel

import platform
import struct
import sys
from pathlib import Path

LOCAL = Path(__file__).resolve().parent / "gtvdb" / "_local"

# Mach-O: a fat header means the file really does carry several slices.
_FAT_MAGICS = (0xCAFEBABE, 0xCAFEBABF)
_MACHO64_LE = 0xFEEDFACF
_CPU_TYPES = {0x0100000C: "arm64", 0x01000007: "x86_64"}


def _macos_slices() -> list[str]:
    """Architectures present in the extension that was just copied into place."""
    for artefact in LOCAL.glob("_gtv_native*.so"):
        head = artefact.read_bytes()[:8]
        if len(head) < 8:
            continue
        if struct.unpack(">I", head[:4])[0] in _FAT_MAGICS:
            return ["universal2"]
        if struct.unpack("<I", head[:4])[0] == _MACHO64_LE:
            arch = _CPU_TYPES.get(struct.unpack("<i", head[4:8])[0])
            if arch:
                return [arch]
    return []


def _tag_matches_binary(plat: str) -> str:
    """Narrow a macOS tag to the architecture the binary actually contains.

    A python.org CPython is itself universal2, so setuptools stamps every macOS
    wheel `macosx_<min>_universal2` no matter what the extension is. The Rust
    extension is compiled for the host alone — aarch64 on `macos-latest` — so
    0.2.1 shipped a universal2 wheel holding a thin arm64 slice. pip installs
    that on an Intel Mac (universal2 is a compatible tag) and the import then
    dies with an architecture mismatch, which is worse than not matching at all:
    "no matching distribution" is a failure a user can act on.
    """
    if not plat.endswith("universal2"):
        return plat
    slices = _macos_slices() or [platform.machine()]
    if len(slices) != 1 or slices[0] not in ("arm64", "x86_64"):
        return plat  # genuinely universal, or unknown: leave the tag alone
    return plat[: -len("universal2")] + slices[0]


class BinaryDistribution(Distribution):
    """Declare that this distribution ships compiled code."""

    def has_ext_modules(self) -> bool:  # noqa: D102 - see module docstring
        return True


class platform_bdist_wheel(_bdist_wheel):
    def finalize_options(self):
        super().finalize_options()
        # Belt and braces: BinaryDistribution already implies this.
        self.root_is_pure = False

    def get_tag(self):
        """Stamp the abi3 tag the extension was actually built for."""
        _, _, plat = super().get_tag()
        if sys.platform == "darwin":
            plat = _tag_matches_binary(plat)
        return "cp310", "abi3", plat


setup(cmdclass={"bdist_wheel": platform_bdist_wheel}, distclass=BinaryDistribution)
