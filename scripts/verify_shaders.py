"""Validate all Dustwhisper GLSL 430 shaders after // #include expansion via glslangValidator."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dustwhisper.shader_loader import list_v2_shaders, load_shader_source


def main() -> int:
    validator = shutil.which("glslangValidator")
    if not validator:
        print("ERROR: glslangValidator not found on PATH.", file=sys.stderr)
        return 2

    shaders = list_v2_shaders()
    failures = 0
    tmp_root = ROOT / "tmp"
    tmp_root.mkdir(exist_ok=True)

    with tempfile.TemporaryDirectory(dir=tmp_root) as td:
        for name in shaders:
            src = load_shader_source(name)
            out_path = pathlib.Path(td) / name
            out_path.write_text(src, encoding="utf-8")
            proc = subprocess.run([validator, str(out_path)], capture_output=True, text=True)
            if proc.returncode != 0:
                failures += 1
                print(f"FAIL {name}:\n{proc.stdout}{proc.stderr}")
            else:
                print(f"OK   {name}")

    print(f"\nchecked {len(shaders)} shaders, {failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
