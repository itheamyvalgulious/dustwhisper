"""Comprehensive verification suite for Dustwhisper v2 shaders, physics invariants, and LLM compiler."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from dustwhisper.compiler import (
    CUSTOM_RULE_ENTRY_BYTES,
    MATERIAL_ENTRY_BYTES,
    BlueprintValidationError,
    build_default_compiler,
)
from dustwhisper.constants import (
    LIQUID_MASS_FULL,
    MAX_CUSTOM_RULES,
    MAX_MATERIALS,
    CellFlag,
    ForceMode,
    GasSpecies,
    LightChannel,
    Phase,
    Trait,
    decode_temp,
    encode_temp,
    pack_cell_x,
    pack_cell_y,
    pack_powder_scalar,
    unpack_cell_x,
    unpack_cell_y,
    unpack_powder_scalar,
)
from dustwhisper.ref_sim import V2ReferenceSim
from dustwhisper.schema import CreationBlueprint, ForceSource
from dustwhisper.shader_loader import list_v2_shaders, load_shader_source


# ---------------------------------------------------------------------------
# 1. Real Khronos GLSL 430 Shader Compilation Validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("shader_name", list_v2_shaders())
def test_glsl430_shaders_compile_cleanly(shader_name: str) -> None:
    validator = shutil.which("glslangValidator")
    if validator is None:
        pytest.skip("glslangValidator not installed")

    src = load_shader_source(shader_name)
    assert "// #include" not in src
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / shader_name
        out_path.write_text(src, encoding="utf-8")
        res = subprocess.run(
            [validator, str(out_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"{shader_name} failed GLSL validation:\n{res.stdout}\n{res.stderr}"


# ---------------------------------------------------------------------------
# 2. Exact 64-bit rg32ui Bit-Packing Invariants
# ---------------------------------------------------------------------------
def test_cell_bit_packing_roundtrip() -> None:
    for phase in Phase:
        cx = pack_cell_x(
            material_id=777,
            phase=phase,
            integrity=189,
            temp_q=encode_temp(240.0),
            flags=CellFlag.REACTION_LATCHED | CellFlag.HAS_CUSTOM_RULE,
        )
        mid, ph, integ, tq, fl = unpack_cell_x(cx)
        assert mid == 777
        assert ph == phase
        assert integ == 189
        assert abs(decode_temp(tq) - 240.0) <= 3.0
        assert fl == (CellFlag.REACTION_LATCHED | CellFlag.HAS_CUSTOM_RULE)

    cy = pack_cell_y(core_scalar=3072, aux_life=145, color_seed=211, dir_meta=11)
    core, aux, seed, dm = unpack_cell_y(cy)
    assert (core, aux, seed, dm) == (3072, 145, 211, 11)

    p_core = pack_powder_scalar(sleep_ticks=5, vx=-4, vy=6)
    assert unpack_powder_scalar(p_core) == (5, -4, 6)


# ---------------------------------------------------------------------------
# 3. Liquid Physics: U-Tube Pressure Equalization & Exact Mass Conservation
# ---------------------------------------------------------------------------
def test_utube_equalization_and_exact_mass_conservation() -> None:
    c = build_default_compiler()
    sim = V2ReferenceSim(32, 32, c)

    # Build stone U-tube:
    # Left shaft: x in [4..7], Right shaft: x in [20..23], Bottom tunnel: y in [22..25], x in [4..23]
    for y in range(6, 28):
        for x in range(2, 26):
            in_left = (4 <= x <= 7) and (6 <= y <= 25)
            in_right = (20 <= x <= 23) and (6 <= y <= 25)
            in_bottom = (4 <= x <= 23) and (22 <= y <= 25)
            if not (in_left or in_right or in_bottom):
                sim.set_cell(x, y, "raw_stone_solid")

    # Fill left shaft (y=10..25) and bottom tunnel (y=22..25) with water; right shaft above y=21 is Air
    for y in range(10, 26):
        for x in range(4, 8):
            sim.set_cell(x, y, "water_liquid", mass=LIQUID_MASS_FULL)
    for y in range(22, 26):
        for x in range(8, 24):
            sim.set_cell(x, y, "water_liquid", mass=LIQUID_MASS_FULL)

    initial_mass = sim.total_liquid_mass("water_liquid")
    assert initial_mass > 0

    for _ in range(40):
        sim.step(substeps=16, enable_particles=False)

    final_mass = sim.total_liquid_mass("water_liquid")
    assert final_mass == initial_mass, f"Liquid mass not conserved: {initial_mass} -> {final_mass}"

    # Verify water actually climbed UP into the right shaft (y <= 20, above the bottom tunnel!)
    water_id = c.material_id("water_liquid")
    right_upper_mass = sum(
        int(sim.cells[y, x, 1]) & 0xFFF
        for y in range(10, 21)
        for x in range(20, 24)
        if (int(sim.cells[y, x, 0]) & 0x3FF) == water_id
    )
    assert right_upper_mass >= LIQUID_MASS_FULL * 6, (
        f"U-tube failed to push water upward into right leg; upper right mass={right_upper_mass}"
    )


def test_oil_water_density_stratification_conserves_both() -> None:
    c = build_default_compiler()
    sim = V2ReferenceSim(16, 16, c)
    # Stone cup
    for y in range(2, 15):
        sim.set_cell(2, y, "raw_stone_solid")
        sim.set_cell(13, y, "raw_stone_solid")
    for x in range(2, 14):
        sim.set_cell(x, 14, "raw_stone_solid")

    # Put heavier water ABOVE lighter oil
    for y in range(6, 10):
        for x in range(3, 13):
            sim.set_cell(x, y, "water_liquid", mass=LIQUID_MASS_FULL)
    for y in range(10, 14):
        for x in range(3, 13):
            sim.set_cell(x, y, "oil_liquid", mass=LIQUID_MASS_FULL)

    w0 = sim.total_liquid_mass("water_liquid")
    o0 = sim.total_liquid_mass("oil_liquid")

    for _ in range(20):
        sim.step(substeps=8, enable_particles=False)

    assert sim.total_liquid_mass("water_liquid") == w0
    assert sim.total_liquid_mass("oil_liquid") == o0

    # Mean y of oil must now be smaller (higher up) than mean y of water
    water_id = c.material_id("water_liquid")
    oil_id = c.material_id("oil_liquid")
    w_ys = [y for y in range(16) for x in range(16) if (int(sim.cells[y, x, 0]) & 0x3FF) == water_id]
    o_ys = [y for y in range(16) for x in range(16) if (int(sim.cells[y, x, 0]) & 0x3FF) == oil_id]
    assert sum(o_ys) / len(o_ys) < sum(w_ys) / len(w_ys)


# ---------------------------------------------------------------------------
# 4. Ballistic Particle Promotion & Atomic Re-Deposit Conservation
# ---------------------------------------------------------------------------
def test_ballistic_particle_promotion_and_redeposit_conservation() -> None:
    c = build_default_compiler()
    sim = V2ReferenceSim(24, 24, c)
    for x in range(24):
        sim.set_cell(x, 23, "raw_stone_solid")

    # Place sand high up and trigger a radial blast force
    for x in range(10, 14):
        sim.set_cell(x, 6, "sand_powder")
    sim.force_sources.append(ForceSource(11.5, 8.0, radius=10.0, strength=14.0, mode=ForceMode.RADIAL, ttl=2))

    initial_sand = sim.total_material_cells("sand_powder")
    saw_particles = False
    for _ in range(25):
        sim.step(substeps=4, enable_particles=True)
        if sim.particles:
            saw_particles = True

    assert saw_particles, "Expected sand cells to promote into ActiveParticles under blast/gravity"
    assert sim.total_material_cells("sand_powder") == initial_sand


# ---------------------------------------------------------------------------
# 5. Plant Ecology (BIO_SOLID) & Soil-Anchor Collapse Behavior
# ---------------------------------------------------------------------------
def test_bio_solid_plant_stays_anchored_on_soil_grows_and_falls_when_cut() -> None:
    c = build_default_compiler()
    sim = V2ReferenceSim(24, 24, c)

    # Soil bed on bottom (SOIL_ANCHOR, NOT stone!)
    for x in range(24):
        sim.set_cell(x, 23, "soil_powder")
        sim.set_cell(x, 22, "soil_powder")

    # Plant a 5-cell log trunk rooted in soil + add moisture & visible light
    for y in range(17, 22):
        sim.set_cell(12, y, "log_solid", aux_life=120)
    sim.env_moisture.fill(0.8)
    for x in range(8, 16):
        sim.set_cell(x, 12, "phosphor_visible_powder")
    sim.light_dose[:, :, LightChannel.VISIBLE] = 0.9

    for _ in range(24):
        sim.step(substeps=2, enable_particles=False)

    # Trunk must remain BIO_SOLID (not collapsed into powder!) and spawn BIO_SOLID leaves
    trunk_cx = int(sim.cells[20, 12, 0])
    assert Phase((trunk_cx >> 10) & 0x3) == Phase.BIO_SOLID
    assert sim.total_material_cells("leaf_solid") > 0, "Expected log_solid to grow BIO_SOLID leaf_solid"

    # Now cut the trunk at y=20 and y=21!
    sim.clear_cell(12, 20)
    sim.clear_cell(12, 21)
    for _ in range(25):
        sim.step(substeps=2, enable_particles=False)

    # Disconnected upper log/leaves should have detached into POWDER and fallen down
    upper_bio_remaining = sum(
        1
        for y in range(14, 19)
        for x in range(10, 15)
        if (int(sim.cells[y, x, 0]) & 0x3FF) != 0
        and Phase((int(sim.cells[y, x, 0]) >> 10) & 0x3) == Phase.BIO_SOLID
    )
    assert upper_bio_remaining == 0, "Disconnected canopy failed to detach after cutting trunk"


# ---------------------------------------------------------------------------
# 6. Conserved Acid Corrosion & Water Quenching
# ---------------------------------------------------------------------------
def test_conserved_acid_corrosion_and_acid_proof_obsidian() -> None:
    c = build_default_compiler()
    sim = V2ReferenceSim(16, 16, c)

    # Acid next to raw_stone (corrodible) and obsidian (ACID_PROOF)
    sim.set_cell(4, 10, "acid_liquid", mass=LIQUID_MASS_FULL)
    sim.set_cell(5, 10, "raw_stone_solid", integrity=120)

    sim.set_cell(10, 10, "acid_liquid", mass=LIQUID_MASS_FULL)
    sim.set_cell(11, 10, "obsidian_solid", integrity=255)

    for _ in range(4):
        sim._step_reactions_and_support()

    # Raw stone damaged AND acid mass consumed (conservation!)
    acid_mass_left = int(sim.cells[10, 4, 1]) & 0xFFF if (int(sim.cells[10, 4, 0]) & 0x3FF) != 0 else 0
    assert acid_mass_left < LIQUID_MASS_FULL, "Acid must lose mass when corroding stone"

    # Obsidian untouched by acid
    obs_mid, _, obs_int, _, _ = unpack_cell_x(int(sim.cells[10, 11, 0]))
    assert obs_mid == c.material_id("obsidian_solid")
    assert obs_int == 255


def test_water_quenches_fire_and_emits_steam() -> None:
    c = build_default_compiler()
    sim = V2ReferenceSim(16, 16, c)
    sim.set_cell(6, 6, "fire_powder", temp_c=400.0)
    sim.set_cell(7, 6, "water_liquid", mass=LIQUID_MASS_FULL)

    sim._step_reactions_and_support()
    assert (int(sim.cells[6, 6, 0]) & 0x3FF) == 0, "Fire should be quenched by adjacent water"
    assert float(sim.gas_conc[6 // 4, 6 // 4, GasSpecies.WATER_GAS]) > 0.0


# ---------------------------------------------------------------------------
# 7. SpellMaterialCompiler & LLM Blueprint Contract
# ---------------------------------------------------------------------------
def test_llm_blueprint_compilation_guards_and_ssbo_packing() -> None:
    c = build_default_compiler()
    bp = CreationBlueprint.from_dict(
        {
            "schema_version": "2.0",
            "materials": [
                {
                    "id_slug": "acid_napalm",
                    "display_name": "蚀骨火油",
                    "archetype": "viscous_liquid",
                    "phase": "LIQUID",
                    "color_hex": "#A8FF2A",
                    "traits": ["FLAMMABLE", "CORROSIVE", "EMITS_GAS"],
                    "physics_overrides": {
                        "density": 0.85,
                        "viscosity": 96,
                        "emit_gas_species": "oil_gas",
                        "emit_gas_rate": 0.08,
                    },
                    "custom_rules": [
                        {
                            "trigger": {"kind": "LIGHT_CHANNEL", "match": "magic", "threshold": 0.2},
                            "action": {"kind": "THERMAL_PULSE", "delta_temp": 180.0, "radius_cells": 4},
                        }
                    ],
                }
            ],
            "spell": {
                "id_slug": "spell_acid_napalm_lob",
                "display_name": "蚀骨火油弹",
                "school": "Material",
                "delivery": {
                    "mode": "BALLISTIC_CLUSTER",
                    "carrier_mat": "acid_napalm",
                    "particle_count": 180,
                    "speed": 16.0,
                },
                "realtime_meta": {
                    "keywords": ["火油", "酸液"],
                    "intent_summary": "抛射浮于水面的粘稠酸油",
                },
            },
        }
    )

    res = c.compile_blueprint(bp)
    assert len(res.new_materials) == 1
    mat = res.new_materials[0]
    assert mat.traits & Trait.HAS_CUSTOM_RULE
    assert mat.traits & Trait.FLAMMABLE
    assert mat.traits & Trait.CORROSIVE
    assert res.spell is not None
    assert res.spell.mp_cost > 15.0
    assert len(res.tables.material_buffer) == MAX_MATERIALS * MATERIAL_ENTRY_BYTES
    assert len(res.tables.custom_rule_buffer) == MAX_CUSTOM_RULES * CUSTOM_RULE_ENTRY_BYTES


def test_compiler_rejects_self_tick_transform_cycles() -> None:
    c = build_default_compiler()
    cyclic_bp = CreationBlueprint.from_dict(
        {
            "schema_version": "2.0",
            "materials": [
                {
                    "id_slug": "osc_a",
                    "archetype": "magic_dust",
                    "custom_rules": [
                        {
                            "trigger": {"kind": "SELF_TICK"},
                            "action": {"kind": "TRANSFORM", "target_mat": "osc_b"},
                        }
                    ],
                },
                {
                    "id_slug": "osc_b",
                    "archetype": "magic_dust",
                    "custom_rules": [
                        {
                            "trigger": {"kind": "SELF_TICK"},
                            "action": {"kind": "TRANSFORM", "target_mat": "osc_a"},
                        }
                    ],
                },
            ],
        }
    )
    with pytest.raises(BlueprintValidationError, match="cycle"):
        c.compile_blueprint(cyclic_bp)


def test_world_semantic_snapshot() -> None:
    c = build_default_compiler()
    sim = V2ReferenceSim(16, 16, c)
    for y in range(8, 14):
        for x in range(4, 12):
            sim.set_cell(x, y, "water_liquid")
    snap = sim.query_semantic_snapshot(8, 10, radius=6)
    assert "water_liquid" in snap.dominant_materials
    assert any(a["type"] == "pool" for a in snap.detected_anchors)
