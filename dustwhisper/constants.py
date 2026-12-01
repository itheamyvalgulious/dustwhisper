"""Exact bit-layout constants, enums, and packing helpers shared between Python and GLSL 430."""

from __future__ import annotations

from enum import IntEnum, IntFlag

# Grid & multiscale constants
MAX_MATERIALS = 1024
MAX_CUSTOM_RULES = 2048
MAX_CUSTOM_RULES_PER_MATERIAL = 4
MAX_PARTICLES = 131072
MAX_FORCE_SOURCES = 64

TILE_SIZE = 32
LDS_HALO = 2
LDS_SUBSTEPS_PER_PASS = 8
MOTION_PASSES_PER_FRAME = 2  # 2 * 8 = 16 local substeps/frame

COARSE_LIQ_DIV = 8
COARSE_SUPPORT_DIV = 8
COARSE_GAS_DIV = 4
COARSE_ENV_DIV = 4
OPTICS_DIV = 2

# Compressible-mass liquid fixed-point constants (12-bit: 0..4095)
LIQUID_MASS_FULL = 2048
LIQUID_MASS_MAX = 4095
LIQUID_K_COMP = 16  # 8x stronger fine hydrostatic pressure; coarse SOR handles screen-wide head
LIQUID_MIN_SPREAD = 16
LIQUID_REACT_MIN_MASS = 512

# Structural support constants (12-bit: 0..4095)
SUPPORT_ANCHOR = 4095

# Temperature quantization: 8-bit [0..255] -> [-60.0°C .. +1470.0°C] at 6°C/step
TEMP_MIN_C = -60.0
TEMP_STEP_C = 6.0
TEMP_MAX_C = TEMP_MIN_C + 255.0 * TEMP_STEP_C
AMBIENT_TEMP_C = 24.0

# Bit masks for cell_state.x (uint32)
MAT_ID_MASK = 0x3FF  # bits 0..9
PHASE_SHIFT = 10
PHASE_MASK = 0x3  # bits 10..11
INTEGRITY_SHIFT = 12
INTEGRITY_MASK = 0xFF  # bits 12..19
TEMP_SHIFT = 20
TEMP_MASK = 0xFF  # bits 20..27
FLAGS_SHIFT = 28
FLAGS_MASK = 0xF  # bits 28..31

# Bit masks for cell_state.y (uint32)
CORE_SCALAR_MASK = 0xFFF  # bits 0..11 (mass / support / packed powder vel)
AUX_LIFE_SHIFT = 12
AUX_LIFE_MASK = 0xFF  # bits 12..19
COLOR_SEED_SHIFT = 20
COLOR_SEED_MASK = 0xFF  # bits 20..27
DIR_META_SHIFT = 28
DIR_META_MASK = 0xF  # bits 28..31


class Phase(IntEnum):
    STATIC_SOLID = 0
    POWDER = 1
    LIQUID = 2
    BIO_SOLID = 3


class CellFlag(IntFlag):
    NONE = 0
    REACTION_LATCHED = 1 << 0
    BURNING = 1 << 1
    HAS_CUSTOM_RULE = 1 << 2
    JUST_DEPOSITED = 1 << 3


class Trait(IntFlag):
    NONE = 0
    FLAMMABLE = 1 << 0
    BURNING = 1 << 1
    WET = 1 << 2
    CORROSIVE = 1 << 3
    ACID_PROOF = 1 << 4
    TOXIC = 1 << 5
    ORGANIC = 1 << 6
    EXPLOSIVE = 1 << 7
    CORRUPTED = 1 << 8
    HOLY = 1 << 9
    SOIL_ANCHOR = 1 << 10
    HARD_ANCHOR = 1 << 11
    NO_GRAVITY = 1 << 12
    EMITS_LIGHT = 1 << 13
    EMITS_GAS = 1 << 14
    HAS_CUSTOM_RULE = 1 << 15
    ENTITY_PROXY = 1 << 16


class GasSpecies(IntEnum):
    AIR = 0
    WATER_GAS = 1
    POISON_GAS = 2
    OIL_GAS = 3
    FIRE_SMOKE = 4
    POLLUTION_GAS = 5
    MAGIC_MIST = 6
    RESERVED = 7


class LightChannel(IntEnum):
    VISIBLE = 0
    HOLY = 1
    CHAOS = 2
    MAGIC = 3


class TriggerKind(IntEnum):
    NONE = 0
    NEIGHBOR_TRAIT = 1
    NEIGHBOR_MAT = 2
    GAS_SPECIES = 3
    LIGHT_CHANNEL = 4
    ENV_MOISTURE = 5
    SELF_TICK = 6


class ActionKind(IntEnum):
    NONE = 0
    TRANSFORM = 1
    GROW_OR_EMIT = 2
    INJECT_GAS = 3
    EMIT_LIGHT = 4
    THERMAL_PULSE = 5
    SPAWN_FORCE = 6


class GrowPattern(IntEnum):
    UP = 0
    DOWN = 1
    BRANCH_UP = 2
    DOWN_BRANCH = 3
    TOWARD_LIGHT = 4
    HANG_DOWN = 5
    CREEP_SURFACE = 6
    RADIAL = 7


class ForceMode(IntEnum):
    RADIAL = 0
    VORTEX = 1
    DIRECTIONAL = 2


def encode_temp(temp_c: float) -> int:
    q = int(round((temp_c - TEMP_MIN_C) / TEMP_STEP_C))
    return max(0, min(255, q))


def decode_temp(temp_q: int) -> float:
    return TEMP_MIN_C + (int(temp_q) & 0xFF) * TEMP_STEP_C


def pack_powder_scalar(sleep_ticks: int, vx: int, vy: int) -> int:
    s = max(0, min(15, int(sleep_ticks)))
    vx_e = max(0, min(14, int(vx) + 7))
    vy_e = max(0, min(14, int(vy) + 7))
    return (s & 0xF) | ((vx_e & 0xF) << 4) | ((vy_e & 0xF) << 8)


def unpack_powder_scalar(core_scalar: int) -> tuple[int, int, int]:
    sleep_ticks = core_scalar & 0xF
    vx = ((core_scalar >> 4) & 0xF) - 7
    vy = ((core_scalar >> 8) & 0xF) - 7
    return sleep_ticks, vx, vy


def pack_cell_x(
    material_id: int,
    phase: Phase | int,
    integrity: int = 255,
    temp_q: int | None = None,
    flags: CellFlag | int = CellFlag.NONE,
) -> int:
    tq = encode_temp(AMBIENT_TEMP_C) if temp_q is None else max(0, min(255, int(temp_q)))
    return (
        (int(material_id) & MAT_ID_MASK)
        | ((int(phase) & PHASE_MASK) << PHASE_SHIFT)
        | ((int(integrity) & INTEGRITY_MASK) << INTEGRITY_SHIFT)
        | ((tq & TEMP_MASK) << TEMP_SHIFT)
        | ((int(flags) & FLAGS_MASK) << FLAGS_SHIFT)
    )


def pack_cell_y(
    core_scalar: int = 0,
    aux_life: int = 0,
    color_seed: int = 0,
    dir_meta: int = 0,
) -> int:
    return (
        (int(core_scalar) & CORE_SCALAR_MASK)
        | ((int(aux_life) & AUX_LIFE_MASK) << AUX_LIFE_SHIFT)
        | ((int(color_seed) & COLOR_SEED_MASK) << COLOR_SEED_SHIFT)
        | ((int(dir_meta) & DIR_META_MASK) << DIR_META_SHIFT)
    )


def unpack_cell_x(word: int) -> tuple[int, Phase, int, int, CellFlag]:
    mat_id = word & MAT_ID_MASK
    phase = Phase((word >> PHASE_SHIFT) & PHASE_MASK)
    integrity = (word >> INTEGRITY_SHIFT) & INTEGRITY_MASK
    temp_q = (word >> TEMP_SHIFT) & TEMP_MASK
    flags = CellFlag((word >> FLAGS_SHIFT) & FLAGS_MASK)
    return mat_id, phase, integrity, temp_q, flags


def unpack_cell_y(word: int) -> tuple[int, int, int, int]:
    core_scalar = word & CORE_SCALAR_MASK
    aux_life = (word >> AUX_LIFE_SHIFT) & AUX_LIFE_MASK
    color_seed = (word >> COLOR_SEED_SHIFT) & COLOR_SEED_MASK
    dir_meta = (word >> DIR_META_SHIFT) & DIR_META_MASK
    return core_scalar, aux_life, color_seed, dir_meta
