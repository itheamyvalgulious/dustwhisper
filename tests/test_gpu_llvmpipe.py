"""End-to-end real OpenGL 4.3+ GPU tests for V2GpuEngine (runs on hardware GPU or Mesa llvmpipe software GPU)."""

from __future__ import annotations

import os

import numpy as np
import pytest

from dustwhisper.compiler import build_default_compiler
from dustwhisper.constants import (
    LIQUID_MASS_FULL,
    SUPPORT_ANCHOR,
    CellFlag,
    ForceMode,
    Phase,
    Trait,
    pack_cell_x,
    pack_cell_y,
)
from dustwhisper.engine import V2GpuEngine
from dustwhisper.schema import ForceSource


def _create_gl430_context():
    moderngl = pytest.importorskip("moderngl")
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    os.environ.setdefault("MESA_GL_VERSION_OVERRIDE", "4.5")
    for kwargs in (
        {"backend": "egl", "require": 430},
        {"require": 430},
    ):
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


def _set_grid_cell(
    grid: np.ndarray,
    c,
    x: int,
    y: int,
    slug: str,
    *,
    mass: int = LIQUID_MASS_FULL,
    support: int = SUPPORT_ANCHOR,
    aux_life: int = 120,
    integrity: int | None = None,
) -> None:
    spec = c.materials_by_slug[slug]
    flags = CellFlag.HAS_CUSTOM_RULE if (spec.traits & Trait.HAS_CUSTOM_RULE) else CellFlag.NONE
    if spec.traits & Trait.BURNING:
        flags |= CellFlag.BURNING
    integ = int(min(255, round(spec.base_integrity))) if integrity is None else integrity
    core = mass if spec.default_phase == Phase.LIQUID else (support if spec.default_phase in (Phase.STATIC_SOLID, Phase.BIO_SOLID) else 0)
    grid[y, x, 0] = pack_cell_x(spec.material_id, spec.default_phase, integ, flags=flags)
    grid[y, x, 1] = pack_cell_y(core, aux_life, (x * 37 + y * 17) & 0xFF, 0)


@pytest.mark.gpu
def test_gpu_utube_equalization_and_exact_mass_conservation(gl_ctx) -> None:
    c = build_default_compiler()
    eng = V2GpuEngine(gl_ctx, 64, 64, c)

    grid = np.zeros((64, 64, 2), dtype=np.uint32)
    water_id = c.material_id("water_liquid")
    for y in range(16, 48):
        for x in range(12, 52):
            in_left = (16 <= x <= 21) and (16 <= y <= 43)
            in_right = (42 <= x <= 47) and (16 <= y <= 43)
            in_bot = (16 <= x <= 47) and (38 <= y <= 43)
            if not (in_left or in_right or in_bot):
                _set_grid_cell(grid, c, x, y, "raw_stone_solid")
    for y in range(20, 44):
        for x in range(16, 22):
            _set_grid_cell(grid, c, x, y, "water_liquid", mass=LIQUID_MASS_FULL)
    for y in range(38, 44):
        for x in range(22, 48):
            _set_grid_cell(grid, c, x, y, "water_liquid", mass=LIQUID_MASS_FULL)

    init_mass = int(np.sum(grid[:, :, 1][(grid[:, :, 0] & 0x3FF) == water_id] & 0xFFF))
    eng.cells_a.write(grid.tobytes())
    eng.terrain_dirty = True

    for _ in range(40):
        eng.step()

    out = np.frombuffer(eng.cells_a.read(), dtype=np.uint32).reshape((64, 64, 2))
    final_mass = int(np.sum(out[:, :, 1][(out[:, :, 0] & 0x3FF) == water_id] & 0xFFF))
    right_upper = int(np.sum(out[20:38, 42:48, 1][(out[20:38, 42:48, 0] & 0x3FF) == water_id] & 0xFFF))

    assert gl_ctx.error == "GL_NO_ERROR"
    assert final_mass == init_mass, f"GPU liquid mass drift: {init_mass} -> {final_mass}"
    assert right_upper >= LIQUID_MASS_FULL * 6, f"GPU U-tube failed to climb right leg: {right_upper}"


@pytest.mark.gpu
def test_gpu_oil_water_density_stratification(gl_ctx) -> None:
    c = build_default_compiler()
    eng = V2GpuEngine(gl_ctx, 32, 32, c)

    grid = np.zeros((32, 32, 2), dtype=np.uint32)
    for y in range(6, 28):
        _set_grid_cell(grid, c, 6, y, "raw_stone_solid")
        _set_grid_cell(grid, c, 25, y, "raw_stone_solid")
    for x in range(6, 26):
        _set_grid_cell(grid, c, x, 27, "raw_stone_solid")

    # Heavier water ABOVE lighter oil
    for y in range(11, 19):
        for x in range(7, 25):
            _set_grid_cell(grid, c, x, y, "water_liquid", mass=LIQUID_MASS_FULL)
    for y in range(19, 27):
        for x in range(7, 25):
            _set_grid_cell(grid, c, x, y, "oil_liquid", mass=LIQUID_MASS_FULL)

    water_id = c.material_id("water_liquid")
    oil_id = c.material_id("oil_liquid")
    w0 = int(np.sum(grid[:, :, 1][(grid[:, :, 0] & 0x3FF) == water_id] & 0xFFF))
    o0 = int(np.sum(grid[:, :, 1][(grid[:, :, 0] & 0x3FF) == oil_id] & 0xFFF))

    eng.cells_a.write(grid.tobytes())
    for _ in range(30):
        eng.step()

    out = np.frombuffer(eng.cells_a.read(), dtype=np.uint32).reshape((32, 32, 2))
    assert int(np.sum(out[:, :, 1][(out[:, :, 0] & 0x3FF) == water_id] & 0xFFF)) == w0
    assert int(np.sum(out[:, :, 1][(out[:, :, 0] & 0x3FF) == oil_id] & 0xFFF)) == o0

    wy = np.where((out[:, :, 0] & 0x3FF) == water_id)[0]
    oy = np.where((out[:, :, 0] & 0x3FF) == oil_id)[0]
    assert float(np.mean(oy)) < float(np.mean(wy))


@pytest.mark.gpu
def test_gpu_conserved_acid_corrosion_and_acid_proof_obsidian(gl_ctx) -> None:
    c = build_default_compiler()
    eng = V2GpuEngine(gl_ctx, 32, 32, c)

    grid = np.zeros((32, 32, 2), dtype=np.uint32)
    # Stone floor so liquids don't fall away
    for x in range(32):
        _set_grid_cell(grid, c, x, 20, "obsidian_solid")
    _set_grid_cell(grid, c, 8, 19, "acid_liquid", mass=LIQUID_MASS_FULL)
    _set_grid_cell(grid, c, 9, 19, "raw_stone_solid", integrity=120)
    _set_grid_cell(grid, c, 20, 19, "acid_liquid", mass=LIQUID_MASS_FULL)
    _set_grid_cell(grid, c, 21, 19, "obsidian_solid", integrity=255)

    acid_id = c.material_id("acid_liquid")
    obs_id = c.material_id("obsidian_solid")
    a0 = int(np.sum(grid[:, :, 1][(grid[:, :, 0] & 0x3FF) == acid_id] & 0xFFF))

    eng.cells_a.write(grid.tobytes())
    for _ in range(6):
        eng.step()

    out = np.frombuffer(eng.cells_a.read(), dtype=np.uint32).reshape((32, 32, 2))
    a1 = int(np.sum(out[:, :, 1][(out[:, :, 0] & 0x3FF) == acid_id] & 0xFFF))
    assert a1 < a0, "GPU acid must lose mass during conserved corrosion"
    assert (int(out[19, 21, 0]) & 0x3FF) == obs_id
    assert ((int(out[19, 21, 0]) >> 12) & 0xFF) == 255


@pytest.mark.gpu
def test_gpu_bio_solid_plant_growth_and_cut_collapse(gl_ctx) -> None:
    c = build_default_compiler()
    eng = V2GpuEngine(gl_ctx, 32, 32, c)

    grid = np.zeros((32, 32, 2), dtype=np.uint32)
    # Soil bed + water pool nearby for moisture + visible phosphor sunlight above
    for x in range(32):
        _set_grid_cell(grid, c, x, 30, "soil_powder")
        _set_grid_cell(grid, c, x, 31, "soil_powder")
    for x in range(6, 12):
        _set_grid_cell(grid, c, x, 29, "water_liquid")
    for x in range(10, 22):
        _set_grid_cell(grid, c, x, 14, "phosphor_visible_powder")
    for y in range(24, 30):
        _set_grid_cell(grid, c, 16, y, "log_solid", aux_life=160)

    eng.cells_a.write(grid.tobytes())
    eng.terrain_dirty = True
    for _ in range(30):
        eng.step()

    out = np.frombuffer(eng.cells_a.read(), dtype=np.uint32).reshape((32, 32, 2)).copy()
    leaf_id = c.material_id("leaf_solid")
    assert int(np.sum((out[:, :, 0] & 0x3FF) == leaf_id)) > 0, "GPU log_solid should grow BIO_SOLID leaves"
    assert Phase((int(out[28, 16, 0]) >> 10) & 0x3) == Phase.BIO_SOLID

    # Cut trunk at y=28..29 and verify disconnected upper canopy detaches
    out[28:30, 16, :] = 0
    eng.cells_a.write(out.tobytes())
    eng.terrain_dirty = True
    for _ in range(25):
        eng.step()

    out2 = np.frombuffer(eng.cells_a.read(), dtype=np.uint32).reshape((32, 32, 2))
    upper_bio = int(
        np.sum(
            ((out2[18:27, 12:21, 0] & 0x3FF) != 0)
            & (((out2[18:27, 12:21, 0] >> 10) & 0x3) == int(Phase.BIO_SOLID))
        )
    )
    assert upper_bio == 0, "GPU disconnected plant canopy failed to detach after trunk cut"


@pytest.mark.gpu
def test_gpu_particles_and_fbo_render(gl_ctx) -> None:
    c = build_default_compiler()
    eng = V2GpuEngine(gl_ctx, 64, 64, c)

    grid = np.zeros((64, 64, 2), dtype=np.uint32)
    for x in range(64):
        _set_grid_cell(grid, c, x, 60, "raw_stone_solid")
    for x in range(28, 36):
        _set_grid_cell(grid, c, x, 20, "sand_powder")

    eng.cells_a.write(grid.tobytes())
    eng.upload_force_sources([ForceSource(32.0, 24.0, radius=14.0, strength=16.0, mode=ForceMode.RADIAL, ttl=2)])

    for _ in range(15):
        eng.step()

    fbo_tex = gl_ctx.texture((64, 64), 4)
    fbo = gl_ctx.framebuffer(color_attachments=[fbo_tex])
    fbo.use()
    eng.render()
    rgba = np.frombuffer(fbo.read(components=4), dtype=np.uint8).reshape((64, 64, 4))

    assert gl_ctx.error == "GL_NO_ERROR"
    assert rgba[:, :, :3].max() > 20
