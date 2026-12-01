#!/usr/bin/env python3
"""Headless steady-state and per-stage benchmark for DustwhisperEngine (hardware GPU or Mesa llvmpipe)."""

from __future__ import annotations

import argparse
import os
import pathlib
import statistics
import struct
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import moderngl

from dustwhisper.compiler import build_default_compiler
from dustwhisper.constants import MAX_PARTICLES
from dustwhisper.demo import build_preset_grid
from dustwhisper.engine import DustwhisperEngine, _div_ceil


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


def profile_stages(ctx: moderngl.Context, eng: DustwhisperEngine, frames: int) -> dict[str, float]:
    W, H = eng.width, eng.height
    rx, ry = eng.ring_origin
    stages: dict[str, list[float]] = {k: [] for k in ("gas_env", "optics", "reactions", "liq_coarse", "motion_lds", "particles")}
    for _ in range(frames):
        eng.frame_id += 1
        eng.material_ssbo.bind_to_storage_buffer(0)

        t0 = time.perf_counter()
        eng.cells_a.bind_to_image(0, read=True, write=False)
        eng.gas_flow.bind_to_image(7, read=True, write=True)
        eng.force_ssbo.bind_to_storage_buffer(1)
        eng.prog_gas_env["u_grid_size"].value = (W, H)
        eng.prog_gas_env["u_ring_origin"].value = (rx, ry)
        for _ in range(2):
            eng.gas_c0_a.bind_to_image(1, read=True, write=False)
            eng.gas_c0_b.bind_to_image(2, read=False, write=True)
            eng.gas_c1_a.bind_to_image(3, read=True, write=False)
            eng.gas_c1_b.bind_to_image(4, read=False, write=True)
            eng.env_th_a.bind_to_image(5, read=True, write=False)
            eng.env_th_b.bind_to_image(6, read=False, write=True)
            eng.prog_gas_env.run(_div_ceil(eng.env_w, 16), _div_ceil(eng.env_h, 16), 1)
            eng.gas_c0_a, eng.gas_c0_b = eng.gas_c0_b, eng.gas_c0_a
            eng.gas_c1_a, eng.gas_c1_b = eng.gas_c1_b, eng.gas_c1_a
            eng.env_th_a, eng.env_th_b = eng.env_th_b, eng.env_th_a
            ctx.memory_barrier()
        ctx.finish()
        stages["gas_env"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        eng.cells_a.bind_to_image(0, read=True, write=False)
        eng.optics_opq.bind_to_image(3, read=True, write=True)
        eng.optics_emit.bind_to_image(4, read=True, write=True)
        eng.prog_optics["u_grid_size"].value = (W, H)
        eng.prog_optics["u_ring_origin"].value = (rx, ry)
        for stride in (0, 1, 2, 4, 8):
            eng.light_a.bind_to_image(1, read=True, write=False)
            eng.light_b.bind_to_image(2, read=False, write=True)
            eng.prog_optics["u_step"].value = stride
            eng.prog_optics.run(_div_ceil(eng.opt_w, 16), _div_ceil(eng.opt_h, 16), 1)
            if stride > 0:
                eng.light_a, eng.light_b = eng.light_b, eng.light_a
            ctx.memory_barrier()
        ctx.finish()
        stages["optics"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        eng.cells_a.bind_to_image(0, read=True, write=False)
        eng.cells_b.bind_to_image(1, read=False, write=True)
        eng.env_th_a.bind_to_image(2, read=True, write=False)
        eng.light_a.bind_to_image(3, read=True, write=False)
        eng.sup_a.bind_to_image(4, read=True, write=False)
        eng.gas_c0_a.bind_to_image(5, read=True, write=False)
        eng.gas_c1_a.bind_to_image(6, read=True, write=False)
        eng.rule_ssbo.bind_to_storage_buffer(1)
        eng.force_ssbo.bind_to_storage_buffer(2)
        eng.prog_reactions["u_grid_size"].value = (W, H)
        eng.prog_reactions["u_ring_origin"].value = (rx, ry)
        eng.prog_reactions["u_frame_id"].value = eng.frame_id
        eng.prog_reactions["u_fire_mat_id"].value = eng.compiler.material_id("fire_powder")
        eng.prog_reactions.run(_div_ceil(W, 32), _div_ceil(H, 32), 1)
        eng.cells_a, eng.cells_b = eng.cells_b, eng.cells_a
        ctx.memory_barrier()
        ctx.finish()
        stages["reactions"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        eng.cells_a.bind_to_image(0, read=True, write=False)
        eng.liq_coarse.bind_to_image(1, read=True, write=True)
        eng.prog_liq_down["u_grid_size"].value = (W, H)
        eng.prog_liq_down["u_ring_origin"].value = (rx, ry)
        eng.prog_liq_down.run(_div_ceil(eng.lc_w, 16), _div_ceil(eng.lc_h, 16), 1)
        ctx.memory_barrier()
        eng.liq_coarse.bind_to_image(0, read=True, write=True)
        eng.prog_liq_sor["u_ring_origin"].value = (rx, ry)
        eng.prog_liq_sor["u_omega"].value = 1.65
        eng.prog_liq_sor["u_stage"].value = 0
        for _ in range(8):
            for color in (0, 1):
                eng.prog_liq_sor["u_color"].value = color
                eng.prog_liq_sor.run(_div_ceil(eng.lc_w, 16), _div_ceil(eng.lc_h, 16), 1)
                ctx.memory_barrier()
        eng.prog_liq_sor["u_stage"].value = 1
        eng.prog_liq_sor.run(_div_ceil(eng.lc_w, 16), _div_ceil(eng.lc_h, 16), 1)
        ctx.memory_barrier()
        ctx.finish()
        stages["liq_coarse"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        eng.force_ssbo.bind_to_storage_buffer(1)
        eng.particles_a.bind_to_storage_buffer(2)
        eng.liq_coarse.bind_to_image(2, read=True, write=False)
        eng.gas_flow.bind_to_image(3, read=True, write=False)
        eng.prog_motion["u_grid_size"].value = (W, H)
        eng.prog_motion["u_ring_origin"].value = (rx, ry)
        eng.prog_motion["u_frame_id"].value = eng.frame_id
        for pass_id, shift in ((0, (0, 0)), (1, (16, 16))):
            eng.cells_a.bind_to_image(0, read=True, write=False)
            eng.cells_b.bind_to_image(1, read=False, write=True)
            eng.prog_motion["u_pass_id"].value = pass_id
            eng.prog_motion["u_tile_shift"].value = shift
            eng.prog_motion.run(_div_ceil(W + shift[0], 32), _div_ceil(H + shift[1], 32), 1)
            eng.cells_a, eng.cells_b = eng.cells_b, eng.cells_a
            ctx.memory_barrier()
        ctx.finish()
        stages["motion_lds"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        eng.particles_b.write(struct.pack("<4I", 0, MAX_PARTICLES, 0, 0), offset=0)
        eng.cells_a.bind_to_image(0, read=True, write=True)
        eng.gas_flow.bind_to_image(1, read=True, write=False)
        eng.particles_a.bind_to_storage_buffer(1)
        eng.particles_b.bind_to_storage_buffer(2)
        eng.deposit_lock.bind_to_storage_buffer(3)
        eng.prog_particles["u_grid_size"].value = (W, H)
        eng.prog_particles["u_ring_origin"].value = (rx, ry)
        eng.prog_particles["u_shift_delta"].value = (0.0, 0.0)
        eng.prog_particles["u_frame_id"].value = eng.frame_id
        eng.prog_particles["u_dt"].value = 1.0
        eng.prog_particles.run(_div_ceil(MAX_PARTICLES, 128), 1, 1)
        eng.particles_a, eng.particles_b = eng.particles_b, eng.particles_a
        ctx.memory_barrier()
        ctx.finish()
        stages["particles"].append((time.perf_counter() - t0) * 1000.0)

    return {k: statistics.median(v) for k, v in stages.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark DustwhisperEngine GPU step latency")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--preset", type=int, default=1, choices=(1, 2, 3))
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--profile", action="store_true", help="Print per-stage GPU timing breakdown")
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
    if args.profile:
        st = profile_stages(ctx, engine, max(5, min(20, args.frames)))
        tot = sum(st.values())
        for name, ms in st.items():
            print(f"  {name:12s}: {ms:6.2f} ms ({100.0 * ms / max(1e-6, tot):4.1f}%)")
    engine.release()
    ctx.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
