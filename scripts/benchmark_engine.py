#!/usr/bin/env python3
"""Headless steady-state benchmark for DustwhisperEngine (hardware GPU or Mesa llvmpipe)."""

from __future__ import annotations

import argparse
import os
import pathlib
import statistics
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import moderngl

from dustwhisper.compiler import build_default_compiler
from dustwhisper.demo import build_preset_grid
from dustwhisper.engine import DustwhisperEngine


def create_context(software: bool = False) -> moderngl.Context:
    if software:
        os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
        os.environ.setdefault("MESA_GL_VERSION_OVERRIDE", "4.5")
    for kwargs in ({"backend": "egl", "require": 430}, {"require": 430}):
        try:
            return moderngl.create_standalone_context(**kwargs)
        except Exception:
            continue
    raise RuntimeError("Unable to create an OpenGL 4.3+ ModernGL standalone context.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark DustwhisperEngine GPU step latency")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--preset", type=int, default=1, choices=(1, 2, 3))
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--software", action="store_true", help="Force Mesa llvmpipe software GL")
    args = parser.parse_args()

    ctx = create_context(software=args.software)
    compiler = build_default_compiler()
    engine = DustwhisperEngine(ctx, args.width, args.height, compiler)
    grid = build_preset_grid(args.width, args.height, compiler, preset=args.preset)
    engine.load_cells(grid)

    for _ in range(args.warmup):
        engine.step()
    ctx.finish()

    frame_ms: list[float] = []
    for _ in range(args.frames):
        t0 = time.perf_counter()
        engine.step()
        ctx.finish()
        frame_ms.append((time.perf_counter() - t0) * 1000.0)

    median_ms = statistics.median(frame_ms)
    mean_ms = statistics.fmean(frame_ms)
    print(
        f"DustwhisperEngine {args.width}x{args.height} (preset {args.preset}, {args.frames} frames) | "
        f"renderer={ctx.info.get('GL_RENDERER', 'unknown')} | "
        f"median={median_ms:.2f} ms ({1000.0 / median_ms:.1f} FPS) | "
        f"mean={mean_ms:.2f} ms"
    )
    engine.release()
    ctx.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
