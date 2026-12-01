"""Shader source loader with deterministic // #include resolution for dustwhisper GLSL 430 shaders."""

from __future__ import annotations

import pathlib
import re

SHADER_DIR = pathlib.Path(__file__).resolve().parent / "shaders"
_INCLUDE_RE = re.compile(r'^\s*//\s*#include\s+"([^"]+)"\s*$')


def load_shader_source(filename: str) -> str:
    """Loads a shader from dustwhisper/shaders/ and expands // #include directives."""
    path = SHADER_DIR / filename
    lines = path.read_text(encoding="utf-8").splitlines()
    out: list[str] = []
    for line in lines:
        m = _INCLUDE_RE.match(line)
        if m:
            inc_path = SHADER_DIR / m.group(1)
            out.append(f"// --- begin include {m.group(1)} ---")
            out.append(inc_path.read_text(encoding="utf-8"))
            out.append(f"// --- end include {m.group(1)} ---")
        else:
            out.append(line)
    return "\n".join(out) + "\n"


def list_v2_shaders() -> list[str]:
    """Lists all entry-point shaders (excluding _common.comp)."""
    return sorted(
        p.name
        for p in SHADER_DIR.iterdir()
        if p.is_file() and not p.name.startswith("_") and p.suffix in {".comp", ".vert", ".frag"}
    )
