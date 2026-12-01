"""Data schemas for Dustwhisper v2 materials, custom rules, and LLM <-> engine interface."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from dustwhisper.constants import (
    ActionKind,
    ForceMode,
    GasSpecies,
    GrowPattern,
    LightChannel,
    Phase,
    Trait,
    TriggerKind,
)


@dataclass(frozen=True)
class CustomRuleSpec:
    trigger_kind: TriggerKind
    match_mask_or_id: int
    threshold: float = 0.0
    temp_min: float = -60.0
    temp_max: float = 1470.0
    probability: float = 0.5
    cooldown_ticks: int = 4
    action_kind: ActionKind = ActionKind.NONE
    target_id: int = 0
    pattern_or_mode: int = GrowPattern.UP
    energy_cost: int = 4
    param_a: float = 0.0
    param_b: float = 0.0
    consume_ratio: float = 0.0
    speed: float = 0.0
    flags: int = 0


@dataclass(frozen=True)
class MaterialSpec:
    material_id: int
    id_slug: str
    display_name: str
    default_phase: Phase
    color_rgb: tuple[float, float, float]
    traits: Trait = Trait.NONE
    density: float = 1.0
    viscosity: int = 256  # 16..256 (higher = faster horizontal flow)
    friction: float = 0.35
    elasticity: float = 0.25
    base_integrity: float = 100.0
    support_decay: int = 24  # support lost per cell from anchor (4095 / decay = max span)
    ignite_temp: float = 9999.0
    melt_temp: float = 9999.0
    boil_temp: float = 9999.0
    freeze_temp: float = -9999.0
    melt_mat_id: int = 0
    freeze_mat_id: int = 0
    boil_gas_id: int = 0
    emit_gas_id: int = 0
    emit_gas_rate: float = 0.0
    emit_light_ch: int = LightChannel.VISIBLE
    emit_light_intensity: float = 0.0
    custom_rules: tuple[CustomRuleSpec, ...] = ()


@dataclass(frozen=True)
class SpellDeliverySpec:
    mode: str  # BALLISTIC_CLUSTER | PROJECTILE_BURST | SPRAY_CONE | AREA_CHANGE | GAS_CLOUD | LIGHT_BEAM | FORCE_PULSE
    carrier_mat_slug: str | None = None
    carrier_gas: GasSpecies | None = None
    carrier_light: LightChannel | None = None
    particle_count: int = 64
    base_radius_cells: int = 6
    speed: float = 14.0
    force_strength: float = 0.0


@dataclass(frozen=True)
class SpellSpec:
    id_slug: str
    display_name: str
    school: str  # Material | Gas | Light | Force | Change
    delivery: SpellDeliverySpec
    keywords: tuple[str, ...] = ()
    intent_summary: str = ""
    preferred_tone: str = "neutral"
    mp_cost: float = 10.0
    cooldown_sec: float = 1.0
    instability_risk: float = 0.1


@dataclass(frozen=True)
class CreationBlueprint:
    """Minimal high-level JSON contract produced by the out-of-combat LLM."""

    schema_version: str
    materials: list[dict[str, Any]] = field(default_factory=list)
    spell: dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CreationBlueprint:
        return cls(
            schema_version=str(raw.get("schema_version", "2.0")),
            materials=list(raw.get("materials", [])),
            spell=raw.get("spell"),
        )


@dataclass(frozen=True)
class CastIntentCommand:
    """Realtime bullet-time casting command from SLM + audio potency/stability."""

    spell_slot: int
    anchor_filters: tuple[str, ...]
    direction: str
    distance_m: float
    potency: float = 1.0
    stability: float = 1.0


@dataclass(frozen=True)
class ForceSource:
    pos_x: float
    pos_y: float
    radius: float
    strength: float
    mode: ForceMode = ForceMode.RADIAL
    ttl: int = 2


@dataclass(frozen=True)
class WorldSemanticSnapshot:
    """Compact semantic summary queried on-demand for Resolver/LLM (never per-frame)."""

    center_x: int
    center_y: int
    dominant_materials: dict[str, float]
    dominant_gases: dict[str, float]
    mean_light_dose: dict[str, float]
    detected_anchors: list[dict[str, Any]]
