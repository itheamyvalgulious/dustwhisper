"""End-to-end GPU tests for Dustwhisper open-world toroidal ring-buffer & chunk streaming."""

from __future__ import annotations

import os

import numpy as np
import pytest

from dustwhisper.compiler import build_default_compiler
from dustwhisper.constants import (
    LIQUID_MASS_FULL,
    SUPPORT_ANCHOR,
    Phase,
    pack_cell_x,
    pack_cell_y,
)
from dustwhisper.engine import DustwhisperEngine
from dustwhisper.world_stream import (
    CHUNK_SIZE,
    OpenWorldStreamer,
    compute_sim_dimensions,
)


def _create_gl430_context():
    moderngl = pytest.importorskip("moderngl")
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    os.environ.setdefault("MESA_GL_VERSION_OVERRIDE", "4.5")
    for kwargs in ({"backend": "egl", "require": 430}, {"require": 430}):
        try:
            return moderngl.create_standalone_context(**kwargs)
        except Exception:
            continue
    pytest.skip("No OpenGL 4.3+ hardware or Mesa llvmpipe EGL context available")


@pytest.fixture()
def gl_ctx():
    ctx = _create_gl430_context()
    yield ctx
    ctx.release()


def test_compute_sim_dimensions_alignment() -> None:
    sw, sh = compute_sim_dimensions(1920, 1080, apron_chunks=1)
    assert sw % CHUNK_SIZE == 0 and sh % CHUNK_SIZE == 0
    assert sw >= 1920 + 2 * CHUNK_SIZE
    assert sh >= 1080 + 2 * CHUNK_SIZE


@pytest.mark.gpu
def test_toroidal_nonzero_ring_origin_exact_mass_conservation(gl_ctx) -> None:
    """Physics with a non-zero ring_origin (crossing both X & Y seams) must conserve mass identically."""
    c = build_default_compiler()
    eng = DustwhisperEngine(gl_ctx, 64, 64, c)
    eng.ring_origin = (32, 32)  # Forces logical coordinates to wrap across both X=32 and Y=32 seams!

    grid = np.zeros((64, 64, 2), dtype=np.uint32)
    water_id = c.material_id("water_liquid")
    stone_id = c.material_id("raw_stone_solid")
    # Build a U-tube straddling the physical ring seam at x=32, y=32
    for y in range(16, 48):
        for x in range(12, 52):
            in_left = (16 <= x <= 21) and (16 <= y <= 43)
            in_right = (42 <= x <= 47) and (16 <= y <= 43)
            in_bot = (16 <= x <= 47) and (38 <= y <= 43)
            if not (in_left or in_right or in_bot):
                grid[y, x, 0] = pack_cell_x(stone_id, Phase.STATIC_SOLID, 200)
                grid[y, x, 1] = pack_cell_y(SUPPORT_ANCHOR, 0, 1, 0)
    for y in range(20, 44):
        for x in range(16, 22):
            grid[y, x, 0] = pack_cell_x(water_id, Phase.LIQUID, 255)
            grid[y, x, 1] = pack_cell_y(LIQUID_MASS_FULL, 0, 1, 0)
    for y in range(38, 44):
        for x in range(22, 48):
            grid[y, x, 0] = pack_cell_x(water_id, Phase.LIQUID, 255)
            grid[y, x, 1] = pack_cell_y(LIQUID_MASS_FULL, 0, 1, 0)

    init_mass = int(np.sum(grid[:, :, 1][(grid[:, :, 0] & 0x3FF) == water_id] & 0xFFF))
    eng.load_cells(grid)

    for _ in range(35):
        eng.step()

    out = eng.read_cells()
    final_mass = int(np.sum(out[:, :, 1][(out[:, :, 0] & 0x3FF) == water_id] & 0xFFF))
    right_upper = int(np.sum(out[20:38, 42:48, 1][(out[20:38, 42:48, 0] & 0x3FF) == water_id] & 0xFFF))

    assert gl_ctx.error == "GL_NO_ERROR"
    assert final_mass == init_mass, f"Toroidal seam mass drift: {init_mass} -> {final_mass}"
    assert right_upper >= LIQUID_MASS_FULL * 6
    eng.release()


@pytest.mark.gpu
def test_open_world_panning_diagonal_shift_persistence_and_render(gl_ctx) -> None:
    """Panning diagonally evicts chunks to ChunkStore, shifts ring_origin, and restores edits on return."""
    c = build_default_compiler()
    # 3x3 chunk resident window (768x768) for a 256x256 viewport (full 1-chunk apron on every side)
    eng = DustwhisperEngine(gl_ctx, CHUNK_SIZE * 3, CHUNK_SIZE * 3, c)
    streamer = OpenWorldStreamer(eng, CHUNK_SIZE, CHUNK_SIZE)
    streamer.initialize_around(0.0, 0.0)

    # Stamp a unique obsidian marker in chunk (0, 0) at world (40, 40)
    obs_id = c.material_id("obsidian_solid")
    marker = np.zeros((4, 4, 2), dtype=np.uint32)
    marker[:, :, 0] = pack_cell_x(obs_id, Phase.STATIC_SOLID, 255)
    marker[:, :, 1] = pack_cell_y(SUPPORT_ANCHOR, 77, 13, 0)
    ox, oy = streamer.sim_origin_cells
    eng.write_logical_rect(40 - ox, 40 - oy, marker)
    eng.step()

    # Pan diagonally far enough to evict chunk (0, 0) completely (3 chunks right & 2 chunks down)
    for step_i in range(1, 13):
        streamer.update_camera(step_i * 70.0, step_i * 50.0)
        eng.step()

    assert streamer.total_shifts >= 2
    assert streamer.store.has(0, 0), "Evicted chunk (0, 0) must be persisted in ChunkStore"
    assert eng.ring_origin != (0, 0)

    # Verify rendering across the shifted toroidal seam succeeds cleanly
    fbo = gl_ctx.simple_framebuffer((CHUNK_SIZE, CHUNK_SIZE))
    fbo.use()
    eng.render()
    px = np.frombuffer(fbo.read(components=3), dtype=np.uint8)
    assert px.max() > 20
    fbo.release()

    # Pan all the way back to (0, 0) and confirm the exact obsidian marker persisted!
    streamer.update_camera(0.0, 0.0)
    eng.step()
    cells = eng.read_cells()
    ox2, oy2 = streamer.sim_origin_cells
    restored = cells[40 - oy2 : 44 - oy2, 40 - ox2 : 44 - ox2, 0] & 0x3FF
    assert np.all(restored == obs_id), f"Persisted marker lost after round-trip chunk eviction: {restored}"
    assert gl_ctx.error == "GL_NO_ERROR"
    eng.release()
