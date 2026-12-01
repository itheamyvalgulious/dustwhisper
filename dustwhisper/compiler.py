"""SpellMaterialCompiler: Archetype expansion, conservation guards, pricing, and std430 SSBO packing."""

from __future__ import annotations

import struct
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from dustwhisper.constants import (
    MAX_CUSTOM_RULES,
    MAX_CUSTOM_RULES_PER_MATERIAL,
    MAX_MATERIALS,
    ActionKind,
    ForceMode,
    GasSpecies,
    GrowPattern,
    LightChannel,
    Phase,
    Trait,
    TriggerKind,
)
from dustwhisper.schema import (
    CreationBlueprint,
    CustomRuleSpec,
    MaterialSpec,
    SpellDeliverySpec,
    SpellSpec,
)

# Exact std430 sizes matching shaders/_common.comp
MATERIAL_ENTRY_BYTES = 96  # 6 x 16B
CUSTOM_RULE_ENTRY_BYTES = 64  # 4 x 16B

_MAT_STRUCT = struct.Struct("<4I 4f 4f 4f 4I I f 2I")
_RULE_STRUCT = struct.Struct("<4I 4f 4I 4f")
assert _MAT_STRUCT.size == MATERIAL_ENTRY_BYTES
assert _RULE_STRUCT.size == CUSTOM_RULE_ENTRY_BYTES


class BlueprintValidationError(ValueError):
    """Raised when an LLM CreationBlueprint violates engine safety or schema invariants."""


ARCHETYPE_DEFAULTS: dict[str, dict[str, Any]] = {
    "stone": {
        "phase": Phase.STATIC_SOLID,
        "traits": Trait.HARD_ANCHOR,
        "density": 2.6,
        "viscosity": 16,
        "friction": 0.9,
        "elasticity": 0.15,
        "base_integrity": 180.0,
        "support_decay": 12,
    },
    "soil": {
        "phase": Phase.POWDER,
        "traits": Trait.SOIL_ANCHOR,
        "density": 1.45,
        "viscosity": 16,
        "friction": 0.65,
        "elasticity": 0.1,
        "base_integrity": 70.0,
        "support_decay": 64,
    },
    "sand": {
        "phase": Phase.POWDER,
        "traits": Trait.NONE,
        "density": 1.6,
        "viscosity": 16,
        "friction": 0.35,
        "elasticity": 0.12,
        "base_integrity": 60.0,
        "support_decay": 128,
    },
    "water_like": {
        "phase": Phase.LIQUID,
        "traits": Trait.WET,
        "density": 1.0,
        "viscosity": 256,
        "friction": 0.05,
        "elasticity": 0.1,
        "base_integrity": 100.0,
        "support_decay": 255,
    },
    "viscous_liquid": {
        "phase": Phase.LIQUID,
        "traits": Trait.NONE,
        "density": 0.85,
        "viscosity": 96,
        "friction": 0.15,
        "elasticity": 0.08,
        "base_integrity": 100.0,
        "support_decay": 255,
    },
    "molten_metal": {
        "phase": Phase.LIQUID,
        "traits": Trait.BURNING | Trait.ACID_PROOF | Trait.EMITS_LIGHT,
        "density": 4.2,
        "viscosity": 24,
        "friction": 0.25,
        "elasticity": 0.05,
        "base_integrity": 220.0,
        "support_decay": 255,
        "emit_light_ch": LightChannel.VISIBLE,
        "emit_light_intensity": 0.8,
    },
    "plant_root": {
        "phase": Phase.BIO_SOLID,
        "traits": Trait.ORGANIC | Trait.FLAMMABLE,
        "density": 0.95,
        "viscosity": 16,
        "friction": 0.8,
        "elasticity": 0.1,
        "base_integrity": 90.0,
        "support_decay": 28,
        "ignite_temp": 180.0,
    },
    "plant_trunk": {
        "phase": Phase.BIO_SOLID,
        "traits": Trait.ORGANIC | Trait.FLAMMABLE,
        "density": 0.85,
        "viscosity": 16,
        "friction": 0.8,
        "elasticity": 0.1,
        "base_integrity": 110.0,
        "support_decay": 24,
        "ignite_temp": 160.0,
    },
    "plant_leaf": {
        "phase": Phase.BIO_SOLID,
        "traits": Trait.ORGANIC | Trait.FLAMMABLE,
        "density": 0.35,
        "viscosity": 16,
        "friction": 0.5,
        "elasticity": 0.05,
        "base_integrity": 35.0,
        "support_decay": 64,
        "ignite_temp": 110.0,
    },
    "plant_vine": {
        "phase": Phase.BIO_SOLID,
        "traits": Trait.ORGANIC | Trait.FLAMMABLE,
        "density": 0.6,
        "viscosity": 16,
        "friction": 0.6,
        "elasticity": 0.08,
        "base_integrity": 55.0,
        "support_decay": 36,
        "ignite_temp": 125.0,
    },
    "explosive_crystal": {
        "phase": Phase.STATIC_SOLID,
        "traits": Trait.EXPLOSIVE | Trait.FLAMMABLE,
        "density": 1.8,
        "viscosity": 16,
        "friction": 0.7,
        "elasticity": 0.2,
        "base_integrity": 45.0,
        "support_decay": 32,
        "ignite_temp": 120.0,
    },
    "magic_dust": {
        "phase": Phase.POWDER,
        "traits": Trait.NO_GRAVITY | Trait.EMITS_LIGHT,
        "density": 0.4,
        "viscosity": 16,
        "friction": 0.2,
        "elasticity": 0.4,
        "base_integrity": 60.0,
        "support_decay": 255,
        "emit_light_ch": LightChannel.MAGIC,
        "emit_light_intensity": 0.7,
    },
}


def _parse_hex_color(color_hex: str) -> tuple[float, float, float]:
    s = color_hex.strip().lstrip("#")
    if len(s) != 6:
        raise BlueprintValidationError(f"Invalid hex color: {color_hex!r}")
    r = int(s[0:2], 16) / 255.0
    g = int(s[2:4], 16) / 255.0
    b = int(s[4:6], 16) / 255.0
    return (r, g, b)


def _parse_trait_list(names: list[str]) -> Trait:
    mask = Trait.NONE
    for name in names:
        key = name.strip().upper()
        if not hasattr(Trait, key):
            raise BlueprintValidationError(f"Unknown trait: {name!r}")
        mask |= getattr(Trait, key)
    return mask


def _parse_enum(enum_cls: type, value: str | int, field_name: str) -> int:
    if isinstance(value, int):
        return int(enum_cls(value))
    key = str(value).strip().upper()
    if not hasattr(enum_cls, key):
        raise BlueprintValidationError(f"Unknown {field_name}: {value!r}")
    return int(getattr(enum_cls, key))


@dataclass(frozen=True)
class CompiledWorldTables:
    """Contiguous std430 binary buffers ready for GPU SSBO upload or hot-reload."""

    material_buffer: bytes
    custom_rule_buffer: bytes
    material_count: int
    custom_rule_count: int


@dataclass(frozen=True)
class CompileResult:
    new_materials: tuple[MaterialSpec, ...]
    spell: SpellSpec | None
    tables: CompiledWorldTables


class SpellMaterialCompiler:
    """Validates LLM CreationBlueprints, enforces conservation guards, prices spells, and packs GPU tables."""

    def __init__(self) -> None:
        self.materials_by_id: dict[int, MaterialSpec] = {}
        self.materials_by_slug: dict[str, MaterialSpec] = {}
        self.spells_by_slug: dict[str, SpellSpec] = {}
        self._next_material_id: int = 1

    def register_material(self, spec: MaterialSpec) -> MaterialSpec:
        if spec.material_id <= 0 or spec.material_id >= MAX_MATERIALS:
            raise BlueprintValidationError(f"Material ID out of bounds: {spec.material_id}")
        if len(spec.custom_rules) > MAX_CUSTOM_RULES_PER_MATERIAL:
            raise BlueprintValidationError(
                f"Material {spec.id_slug!r} exceeds max {MAX_CUSTOM_RULES_PER_MATERIAL} custom rules"
            )
        traits = spec.traits
        if spec.custom_rules:
            traits |= Trait.HAS_CUSTOM_RULE
        else:
            traits &= ~Trait.HAS_CUSTOM_RULE
        final_spec = replace(spec, traits=traits)
        self.materials_by_id[final_spec.material_id] = final_spec
        self.materials_by_slug[final_spec.id_slug] = final_spec
        self._next_material_id = max(self._next_material_id, final_spec.material_id + 1)
        return final_spec

    def material_id(self, slug: str) -> int:
        if slug not in self.materials_by_slug:
            raise BlueprintValidationError(f"Unknown material slug: {slug!r}")
        return self.materials_by_slug[slug].material_id

    def compile_blueprint(self, blueprint: CreationBlueprint) -> CompileResult:
        if blueprint.schema_version != "2.0":
            raise BlueprintValidationError(
                f"Unsupported schema_version {blueprint.schema_version!r}; expected '2.0'"
            )

        # Pre-allocate IDs so custom rules inside the same blueprint can reference newly declared slugs
        pending_ids: dict[str, int] = {}
        next_id = self._next_material_id
        for raw_mat in blueprint.materials:
            slug = str(raw_mat.get("id_slug", "")).strip()
            if not slug:
                raise BlueprintValidationError("Material missing non-empty id_slug")
            if slug in self.materials_by_slug or slug in pending_ids:
                raise BlueprintValidationError(f"Duplicate material slug: {slug!r}")
            if next_id >= MAX_MATERIALS:
                raise BlueprintValidationError("Material table capacity exceeded")
            pending_ids[slug] = next_id
            next_id += 1

        def resolve_mat_id(slug_or_id: str | int) -> int:
            if isinstance(slug_or_id, int):
                return slug_or_id
            s = str(slug_or_id).strip()
            if s in pending_ids:
                return pending_ids[s]
            if s in self.materials_by_slug:
                return self.materials_by_slug[s].material_id
            raise BlueprintValidationError(f"Referenced unknown material: {s!r}")

        compiled_mats: list[MaterialSpec] = []
        for raw_mat in blueprint.materials:
            slug = str(raw_mat["id_slug"]).strip()
            archetype_name = str(raw_mat.get("archetype", "stone")).strip()
            if archetype_name not in ARCHETYPE_DEFAULTS:
                raise BlueprintValidationError(f"Unknown archetype: {archetype_name!r}")
            defaults = ARCHETYPE_DEFAULTS[archetype_name]

            phase = (
                Phase(_parse_enum(Phase, raw_mat["phase"], "phase"))
                if "phase" in raw_mat
                else defaults["phase"]
            )
            color_rgb = _parse_hex_color(str(raw_mat.get("color_hex", "#CCCCCC")))
            traits = defaults["traits"]
            if "traits" in raw_mat:
                traits |= _parse_trait_list(list(raw_mat["traits"]))

            ov = dict(raw_mat.get("physics_overrides", {}))
            density = float(ov.get("density", defaults["density"]))
            viscosity = max(16, min(256, int(ov.get("viscosity", defaults["viscosity"]))))
            friction = max(0.0, min(1.0, float(ov.get("friction", defaults["friction"]))))
            elasticity = max(0.0, min(0.95, float(ov.get("elasticity", defaults["elasticity"]))))
            base_integrity = max(
                10.0, min(255.0, float(ov.get("base_integrity", defaults["base_integrity"])))
            )
            support_decay = max(
                1, min(255, int(ov.get("support_decay", defaults["support_decay"])))
            )

            emit_gas_id = 0
            emit_gas_rate = 0.0
            if "emit_gas_species" in ov:
                emit_gas_id = _parse_enum(GasSpecies, ov["emit_gas_species"], "gas_species")
                emit_gas_rate = max(-1.0, min(1.0, float(ov.get("emit_gas_rate", 0.08))))
                traits |= Trait.EMITS_GAS

            emit_light_ch = int(defaults.get("emit_light_ch", LightChannel.VISIBLE))
            emit_light_intensity = float(defaults.get("emit_light_intensity", 0.0))
            if "emit_light_channel" in ov:
                emit_light_ch = _parse_enum(LightChannel, ov["emit_light_channel"], "light_channel")
                emit_light_intensity = max(
                    0.0, min(2.0, float(ov.get("emit_light_intensity", 0.6)))
                )
                traits |= Trait.EMITS_LIGHT

            raw_rules = list(raw_mat.get("custom_rules", []))
            if len(raw_rules) > MAX_CUSTOM_RULES_PER_MATERIAL:
                raise BlueprintValidationError(
                    f"Material {slug!r} has {len(raw_rules)} custom rules (max {MAX_CUSTOM_RULES_PER_MATERIAL})"
                )

            rules: list[CustomRuleSpec] = []
            for rr in raw_rules:
                trig = dict(rr.get("trigger", {}))
                act = dict(rr.get("action", {}))
                t_kind = TriggerKind(_parse_enum(TriggerKind, trig.get("kind", "NONE"), "trigger.kind"))
                a_kind = ActionKind(_parse_enum(ActionKind, act.get("kind", "NONE"), "action.kind"))

                match_val = trig.get("match", 0)
                if t_kind == TriggerKind.NEIGHBOR_TRAIT:
                    match_id = int(_parse_trait_list([str(match_val)]))
                elif t_kind == TriggerKind.NEIGHBOR_MAT:
                    match_id = resolve_mat_id(match_val)
                elif t_kind == TriggerKind.GAS_SPECIES:
                    match_id = _parse_enum(GasSpecies, match_val, "gas_species")
                elif t_kind == TriggerKind.LIGHT_CHANNEL:
                    match_id = _parse_enum(LightChannel, match_val, "light_channel")
                else:
                    match_id = int(match_val) if isinstance(match_val, int) else 0

                prob = max(0.01, min(1.0, float(trig.get("probability", 0.35))))
                cooldown = max(1, min(255, int(trig.get("cooldown_ticks", 4))))

                target_id = 0
                pattern_or_mode = 0
                energy_cost = max(0, min(255, int(act.get("energy_cost", 0))))
                param_a = 0.0
                param_b = 0.0
                consume_ratio = max(0.0, min(2.0, float(act.get("consume_neighbor_ratio", 0.0))))
                speed = max(0.0, min(32.0, float(act.get("speed", 0.0))))

                if a_kind == ActionKind.TRANSFORM:
                    target_id = resolve_mat_id(act["target_mat"])
                    param_a = max(1.0, min(255.0, float(act.get("harm_step", 24.0))))
                    # Conservation guard: prevent zero-cost duplication/corrosion exploits
                    consume_ratio = max(0.25, consume_ratio)
                elif a_kind == ActionKind.GROW_OR_EMIT:
                    target_id = resolve_mat_id(act["spawn_mat"])
                    pattern_or_mode = _parse_enum(
                        GrowPattern, act.get("pattern", "UP"), "grow_pattern"
                    )
                    # Anti-cancer guard: growth must spend finite aux_life energy & cooldown >= 2
                    energy_cost = max(4, energy_cost)
                    cooldown = max(2, cooldown)
                elif a_kind == ActionKind.INJECT_GAS:
                    target_id = _parse_enum(GasSpecies, act["gas_species"], "gas_species")
                    param_a = max(-1.0, min(1.0, float(act.get("rate", 0.15))))
                    param_b = max(-200.0, min(400.0, float(act.get("temp_delta", 0.0))))
                elif a_kind == ActionKind.EMIT_LIGHT:
                    target_id = _parse_enum(LightChannel, act["light_channel"], "light_channel")
                    param_a = max(0.0, min(2.0, float(act.get("intensity", 0.8))))
                elif a_kind == ActionKind.THERMAL_PULSE:
                    param_a = max(-300.0, min(600.0, float(act.get("delta_temp", 100.0))))
                    param_b = max(1.0, min(16.0, float(act.get("radius_cells", 4.0))))
                elif a_kind == ActionKind.SPAWN_FORCE:
                    pattern_or_mode = _parse_enum(
                        ForceMode, act.get("mode", "RADIAL"), "force_mode"
                    )
                    param_a = max(-40.0, min(40.0, float(act.get("strength", 16.0))))
                    param_b = max(2.0, min(64.0, float(act.get("radius", 16.0))))

                rules.append(
                    CustomRuleSpec(
                        trigger_kind=t_kind,
                        match_mask_or_id=match_id,
                        threshold=float(trig.get("threshold", 0.0)),
                        temp_min=float(trig.get("temp_min", -60.0)),
                        temp_max=float(trig.get("temp_max", 1470.0)),
                        probability=prob,
                        cooldown_ticks=cooldown,
                        action_kind=a_kind,
                        target_id=target_id,
                        pattern_or_mode=pattern_or_mode,
                        energy_cost=energy_cost,
                        param_a=param_a,
                        param_b=param_b,
                        consume_ratio=consume_ratio,
                        speed=speed,
                    )
                )

            spec = MaterialSpec(
                material_id=pending_ids[slug],
                id_slug=slug,
                display_name=str(raw_mat.get("display_name", slug)),
                default_phase=phase,
                color_rgb=color_rgb,
                traits=traits,
                density=density,
                viscosity=viscosity,
                friction=friction,
                elasticity=elasticity,
                base_integrity=base_integrity,
                support_decay=support_decay,
                ignite_temp=float(ov.get("ignite_temp", defaults.get("ignite_temp", 9999.0))),
                melt_temp=float(ov.get("melt_temp", 9999.0)),
                boil_temp=float(ov.get("boil_temp", 9999.0)),
                freeze_temp=float(ov.get("freeze_temp", -9999.0)),
                emit_gas_id=emit_gas_id,
                emit_gas_rate=emit_gas_rate,
                emit_light_ch=emit_light_ch,
                emit_light_intensity=emit_light_intensity,
                custom_rules=tuple(rules),
            )
            compiled_mats.append(spec)

        # Reject zero-cost A -> B -> A transform cycles
        self._check_transform_cycles(compiled_mats)

        # Commit compiled materials
        committed_mats = tuple(self.register_material(m) for m in compiled_mats)

        # Compile optional spell
        compiled_spell: SpellSpec | None = None
        if blueprint.spell is not None:
            compiled_spell = self._compile_spell(blueprint.spell)
            self.spells_by_slug[compiled_spell.id_slug] = compiled_spell

        return CompileResult(
            new_materials=committed_mats,
            spell=compiled_spell,
            tables=self.pack_gpu_tables(),
        )

    def _check_transform_cycles(self, new_mats: list[MaterialSpec]) -> None:
        all_mats = {**self.materials_by_id, **{m.material_id: m for m in new_mats}}
        graph: dict[int, list[int]] = {}
        for mid, mat in all_mats.items():
            for rule in mat.custom_rules:
                if (
                    rule.action_kind == ActionKind.TRANSFORM
                    and rule.trigger_kind == TriggerKind.SELF_TICK
                    and rule.target_id != 0
                ):
                    graph.setdefault(mid, []).append(rule.target_id)

        visiting: set[int] = set()
        visited: set[int] = set()

        def dfs(node: int) -> None:
            if node in visiting:
                raise BlueprintValidationError(
                    f"Self-tick TRANSFORM cycle detected involving material_id={node}"
                )
            if node in visited:
                return
            visiting.add(node)
            for nxt in graph.get(node, ()):
                dfs(nxt)
            visiting.remove(node)
            visited.add(node)

        for node in graph:
            dfs(node)

    def _compile_spell(self, raw_spell: dict[str, Any]) -> SpellSpec:
        slug = str(raw_spell.get("id_slug", "")).strip()
        if not slug:
            raise BlueprintValidationError("Spell missing non-empty id_slug")
        school = str(raw_spell.get("school", "Material")).strip()
        if school not in {"Material", "Gas", "Light", "Force", "Change"}:
            raise BlueprintValidationError(f"Unsupported spell school: {school!r}")

        raw_del = dict(raw_spell.get("delivery", {}))
        carrier_mat = raw_del.get("carrier_mat")
        carrier_spec: MaterialSpec | None = None
        if carrier_mat is not None:
            if carrier_mat not in self.materials_by_slug:
                raise BlueprintValidationError(f"Spell carrier_mat not found: {carrier_mat!r}")
            carrier_spec = self.materials_by_slug[carrier_mat]

        carrier_gas = (
            GasSpecies(_parse_enum(GasSpecies, raw_del["carrier_gas"], "carrier_gas"))
            if "carrier_gas" in raw_del
            else None
        )
        carrier_light = (
            LightChannel(_parse_enum(LightChannel, raw_del["carrier_light"], "carrier_light"))
            if "carrier_light" in raw_del
            else None
        )

        delivery = SpellDeliverySpec(
            mode=str(raw_del.get("mode", "BALLISTIC_CLUSTER")),
            carrier_mat_slug=carrier_mat,
            carrier_gas=carrier_gas,
            carrier_light=carrier_light,
            particle_count=max(8, min(512, int(raw_del.get("particle_count", 96)))),
            base_radius_cells=max(2, min(24, int(raw_del.get("base_radius_cells", 6)))),
            speed=max(0.0, min(32.0, float(raw_del.get("speed", 14.0)))),
            force_strength=max(-40.0, min(40.0, float(raw_del.get("force_strength", 0.0)))),
        )

        # Deterministic cost & risk pricing
        mp_cost = 6.0 + delivery.particle_count * 0.05 + delivery.base_radius_cells * 0.6
        risk = 0.05
        if carrier_spec is not None:
            if carrier_spec.traits & Trait.EXPLOSIVE:
                mp_cost += 14.0
                risk += 0.25
            if carrier_spec.traits & Trait.CORROSIVE:
                mp_cost += 8.0
                risk += 0.12
            if carrier_spec.traits & Trait.CORRUPTED:
                mp_cost += 10.0
                risk += 0.20
            mp_cost += len(carrier_spec.custom_rules) * 3.5
            risk += len(carrier_spec.custom_rules) * 0.04
        if abs(delivery.force_strength) > 0.0:
            mp_cost += abs(delivery.force_strength) * 0.4
            risk += 0.1

        cooldown_sec = round(max(0.4, min(12.0, mp_cost * 0.08)), 2)
        rt = dict(raw_spell.get("realtime_meta", {}))
        return SpellSpec(
            id_slug=slug,
            display_name=str(raw_spell.get("display_name", slug)),
            school=school,
            delivery=delivery,
            keywords=tuple(str(k) for k in rt.get("keywords", [])),
            intent_summary=str(rt.get("intent_summary", "")),
            preferred_tone=str(rt.get("preferred_tone", "neutral")),
            mp_cost=round(mp_cost, 1),
            cooldown_sec=cooldown_sec,
            instability_risk=round(min(0.95, risk), 3),
        )

    def pack_gpu_tables(self) -> CompiledWorldTables:
        mat_buf = bytearray(MAX_MATERIALS * MATERIAL_ENTRY_BYTES)
        rule_buf = bytearray(MAX_CUSTOM_RULES * CUSTOM_RULE_ENTRY_BYTES)

        rule_cursor = 0
        for mid in sorted(self.materials_by_id):
            mat = self.materials_by_id[mid]
            rule_offset = rule_cursor
            rule_count = len(mat.custom_rules)
            if rule_cursor + rule_count > MAX_CUSTOM_RULES:
                raise BlueprintValidationError("CustomRuleTable capacity exceeded")

            for rule in mat.custom_rules:
                _RULE_STRUCT.pack_into(
                    rule_buf,
                    rule_cursor * CUSTOM_RULE_ENTRY_BYTES,
                    int(rule.trigger_kind),
                    int(rule.match_mask_or_id) & 0xFFFFFFFF,
                    int(rule.cooldown_ticks),
                    int(rule.flags),
                    float(rule.threshold),
                    float(rule.temp_min),
                    float(rule.temp_max),
                    float(rule.probability),
                    int(rule.action_kind),
                    int(rule.target_id),
                    int(rule.pattern_or_mode),
                    int(rule.energy_cost),
                    float(rule.param_a),
                    float(rule.param_b),
                    float(rule.consume_ratio),
                    float(rule.speed),
                )
                rule_cursor += 1

            _MAT_STRUCT.pack_into(
                mat_buf,
                mid * MATERIAL_ENTRY_BYTES,
                int(mat.traits) & 0xFFFFFFFF,
                int(mat.default_phase),
                int(mat.viscosity),
                int(mat.support_decay),
                float(mat.density),
                float(mat.friction),
                float(mat.elasticity),
                float(mat.base_integrity),
                float(mat.color_rgb[0]),
                float(mat.color_rgb[1]),
                float(mat.color_rgb[2]),
                float(mat.ignite_temp),
                float(mat.melt_temp),
                float(mat.boil_temp),
                float(mat.freeze_temp),
                float(mat.emit_gas_rate),
                int(mat.melt_mat_id),
                int(mat.freeze_mat_id),
                int(mat.boil_gas_id),
                int(mat.emit_gas_id),
                int(mat.emit_light_ch),
                float(mat.emit_light_intensity),
                int(rule_offset),
                int(rule_count),
            )

        return CompiledWorldTables(
            material_buffer=bytes(mat_buf),
            custom_rule_buffer=bytes(rule_buf),
            material_count=len(self.materials_by_id),
            custom_rule_count=rule_cursor,
        )


def build_default_compiler() -> SpellMaterialCompiler:
    """Builds the default Dustwhisper v2 world registry with built-in materials and plant ecology."""
    c = SpellMaterialCompiler()

    # Reserve stable IDs for core materials so cross-references (melt/freeze/grow) are exact
    ID_SAND = 1
    ID_GRAVEL = 2
    ID_SOIL = 3
    ID_SANDSTONE = 4
    ID_RAW_STONE = 5
    ID_OBSIDIAN = 6
    ID_IRON_SOLID = 7
    ID_IRON_LIQUID = 8
    ID_GOLD_SOLID = 9
    ID_GOLD_LIQUID = 10
    ID_WATER_SOLID = 11
    ID_WATER_LIQUID = 12
    ID_POISON_LIQUID = 13
    ID_ACID_LIQUID = 14
    ID_OIL_LIQUID = 15
    ID_FIRE = 16
    ID_EXPLOSIVE = 17
    ID_POLLUTION = 18
    ID_VORTEX_HEART = 19
    ID_PHOSPHOR_VISIBLE = 20
    ID_PHOSPHOR_HOLY = 21
    ID_PHOSPHOR_CHAOS = 22
    ID_PHOSPHOR_MAGIC = 23
    ID_ROOT = 24
    ID_LOG = 25
    ID_LEAF = 26
    ID_VINE = 27
    ID_MOSS = 28
    ID_PLACEHOLDER = 29

    mats = [
        # Terrain & Stone
        MaterialSpec(ID_SAND, "sand_powder", "沙子", Phase.POWDER, (0.86, 0.78, 0.52), density=1.6, friction=0.35),
        MaterialSpec(ID_GRAVEL, "gravel_powder", "沙砾", Phase.POWDER, (0.58, 0.56, 0.53), density=1.85, friction=0.55),
        MaterialSpec(ID_SOIL, "soil_powder", "土壤", Phase.POWDER, (0.42, 0.28, 0.16), traits=Trait.SOIL_ANCHOR, density=1.45, friction=0.65),
        MaterialSpec(ID_SANDSTONE, "sandstone_solid", "砂岩", Phase.STATIC_SOLID, (0.76, 0.64, 0.44), traits=Trait.HARD_ANCHOR, density=2.2, support_decay=16, base_integrity=140.0),
        MaterialSpec(ID_RAW_STONE, "raw_stone_solid", "原石", Phase.STATIC_SOLID, (0.48, 0.50, 0.54), traits=Trait.HARD_ANCHOR, density=2.6, support_decay=10, base_integrity=200.0),
        MaterialSpec(ID_OBSIDIAN, "obsidian_solid", "黑曜石", Phase.STATIC_SOLID, (0.16, 0.12, 0.22), traits=Trait.HARD_ANCHOR | Trait.ACID_PROOF, density=3.0, support_decay=6, base_integrity=255.0),
        # Metals (with real melt/freeze cycles)
        MaterialSpec(ID_IRON_SOLID, "iron_solid", "铁", Phase.STATIC_SOLID, (0.64, 0.67, 0.72), traits=Trait.HARD_ANCHOR, density=3.9, support_decay=8, base_integrity=230.0, melt_temp=1100.0, melt_mat_id=ID_IRON_LIQUID),
        MaterialSpec(ID_IRON_LIQUID, "iron_liquid", "熔铁", Phase.LIQUID, (0.98, 0.42, 0.12), traits=Trait.BURNING | Trait.EMITS_LIGHT, density=3.9, viscosity=24, freeze_temp=980.0, freeze_mat_id=ID_IRON_SOLID, emit_light_ch=LightChannel.VISIBLE, emit_light_intensity=0.9),
        MaterialSpec(ID_GOLD_SOLID, "gold_solid", "金", Phase.STATIC_SOLID, (0.94, 0.78, 0.24), traits=Trait.HARD_ANCHOR | Trait.ACID_PROOF, density=5.0, support_decay=8, base_integrity=210.0, melt_temp=1020.0, melt_mat_id=ID_GOLD_LIQUID),
        MaterialSpec(ID_GOLD_LIQUID, "gold_liquid", "熔金", Phase.LIQUID, (1.0, 0.86, 0.32), traits=Trait.BURNING | Trait.ACID_PROOF | Trait.EMITS_LIGHT, density=5.0, viscosity=28, freeze_temp=900.0, freeze_mat_id=ID_GOLD_SOLID, emit_light_ch=LightChannel.VISIBLE, emit_light_intensity=0.85),
        # Water & Dangerous Liquids (differentiated density + viscosity)
        MaterialSpec(ID_WATER_SOLID, "water_solid", "冰", Phase.STATIC_SOLID, (0.70, 0.88, 0.98), traits=Trait.WET, density=0.92, support_decay=20, base_integrity=80.0, melt_temp=4.0, melt_mat_id=ID_WATER_LIQUID),
        MaterialSpec(ID_WATER_LIQUID, "water_liquid", "水", Phase.LIQUID, (0.20, 0.56, 0.92), traits=Trait.WET, density=1.0, viscosity=256, freeze_temp=-6.0, freeze_mat_id=ID_WATER_SOLID, boil_temp=100.0, boil_gas_id=GasSpecies.WATER_GAS),
        MaterialSpec(ID_POISON_LIQUID, "poison_liquid", "毒液", Phase.LIQUID, (0.42, 0.86, 0.18), traits=Trait.TOXIC | Trait.EMITS_GAS, density=1.08, viscosity=192, boil_temp=90.0, boil_gas_id=GasSpecies.POISON_GAS, emit_gas_id=GasSpecies.POISON_GAS, emit_gas_rate=0.05),
        MaterialSpec(ID_ACID_LIQUID, "acid_liquid", "酸液", Phase.LIQUID, (0.72, 0.98, 0.12), traits=Trait.CORROSIVE, density=1.14, viscosity=208, boil_temp=112.0, boil_gas_id=GasSpecies.POISON_GAS),
        MaterialSpec(ID_OIL_LIQUID, "oil_liquid", "油", Phase.LIQUID, (0.24, 0.18, 0.12), traits=Trait.FLAMMABLE | Trait.EMITS_GAS, density=0.78, viscosity=128, ignite_temp=140.0, boil_temp=180.0, boil_gas_id=GasSpecies.OIL_GAS, emit_gas_id=GasSpecies.OIL_GAS, emit_gas_rate=0.04),
        # Special Materials
        MaterialSpec(ID_FIRE, "fire_powder", "火焰", Phase.POWDER, (1.0, 0.45, 0.08), traits=Trait.BURNING | Trait.NO_GRAVITY | Trait.EMITS_LIGHT | Trait.EMITS_GAS, density=0.1, base_integrity=24.0, emit_gas_id=GasSpecies.FIRE_SMOKE, emit_gas_rate=0.18, emit_light_ch=LightChannel.VISIBLE, emit_light_intensity=1.2),
        MaterialSpec(ID_EXPLOSIVE, "explosive_solid", "炸药", Phase.STATIC_SOLID, (0.78, 0.18, 0.14), traits=Trait.EXPLOSIVE | Trait.FLAMMABLE, density=1.7, support_decay=28, base_integrity=40.0, ignite_temp=110.0),
        MaterialSpec(ID_POLLUTION, "pollution_powder", "污染物", Phase.POWDER, (0.64, 0.14, 0.78), traits=Trait.CORRUPTED | Trait.NO_GRAVITY | Trait.ACID_PROOF, density=0.6, base_integrity=90.0),
        MaterialSpec(
            ID_VORTEX_HEART,
            "vortex_heart_solid",
            "漩涡之心",
            Phase.STATIC_SOLID,
            (0.25, 0.85, 0.95),
            traits=Trait.HARD_ANCHOR | Trait.EMITS_GAS,
            density=2.8,
            support_decay=4,
            base_integrity=240.0,
            emit_gas_id=GasSpecies.AIR,
            emit_gas_rate=-0.35,
            custom_rules=(
                CustomRuleSpec(
                    trigger_kind=TriggerKind.SELF_TICK,
                    match_mask_or_id=0,
                    probability=1.0,
                    cooldown_ticks=2,
                    action_kind=ActionKind.SPAWN_FORCE,
                    pattern_or_mode=ForceMode.VORTEX,
                    param_a=-14.0,
                    param_b=24.0,
                ),
            ),
        ),
        MaterialSpec(ID_PHOSPHOR_VISIBLE, "phosphor_visible_powder", "可见荧光粉", Phase.POWDER, (1.0, 0.96, 0.76), traits=Trait.EMITS_LIGHT, density=1.1, emit_light_ch=LightChannel.VISIBLE, emit_light_intensity=1.0),
        MaterialSpec(ID_PHOSPHOR_HOLY, "phosphor_holy_powder", "圣荧光粉", Phase.POWDER, (0.95, 0.92, 0.55), traits=Trait.HOLY | Trait.EMITS_LIGHT, density=1.1, emit_light_ch=LightChannel.HOLY, emit_light_intensity=1.0),
        MaterialSpec(ID_PHOSPHOR_CHAOS, "phosphor_chaos_powder", "混沌荧光粉", Phase.POWDER, (0.90, 0.25, 0.85), traits=Trait.EMITS_LIGHT, density=1.1, emit_light_ch=LightChannel.CHAOS, emit_light_intensity=1.0),
        MaterialSpec(ID_PHOSPHOR_MAGIC, "phosphor_magic_powder", "魔法荧光粉", Phase.POWDER, (0.30, 0.82, 1.0), traits=Trait.EMITS_LIGHT, density=1.1, emit_light_ch=LightChannel.MAGIC, emit_light_intensity=1.0),
        # BIO_SOLID Plants (moisture/light-driven, soil-anchored, non-falling leaves)
        MaterialSpec(
            ID_ROOT,
            "root_solid",
            "树根",
            Phase.BIO_SOLID,
            (0.46, 0.30, 0.16),
            traits=Trait.ORGANIC | Trait.FLAMMABLE,
            density=0.95,
            support_decay=96,
            base_integrity=90.0,
            ignite_temp=175.0,
            custom_rules=(
                CustomRuleSpec(
                    trigger_kind=TriggerKind.ENV_MOISTURE,
                    match_mask_or_id=0,
                    threshold=0.10,
                    temp_min=2.0,
                    temp_max=50.0,
                    probability=0.35,
                    cooldown_ticks=6,
                    action_kind=ActionKind.GROW_OR_EMIT,
                    target_id=ID_ROOT,
                    pattern_or_mode=GrowPattern.DOWN_BRANCH,
                    energy_cost=8,
                ),
            ),
        ),
        MaterialSpec(
            ID_LOG,
            "log_solid",
            "原木",
            Phase.BIO_SOLID,
            (0.55, 0.36, 0.18),
            traits=Trait.ORGANIC | Trait.FLAMMABLE,
            density=0.85,
            support_decay=96,
            base_integrity=115.0,
            ignite_temp=160.0,
            custom_rules=(
                CustomRuleSpec(
                    trigger_kind=TriggerKind.ENV_MOISTURE,
                    match_mask_or_id=0,
                    threshold=0.12,
                    temp_min=4.0,
                    temp_max=55.0,
                    probability=0.30,
                    cooldown_ticks=8,
                    action_kind=ActionKind.GROW_OR_EMIT,
                    target_id=ID_LOG,
                    pattern_or_mode=GrowPattern.BRANCH_UP,
                    energy_cost=10,
                ),
                CustomRuleSpec(
                    trigger_kind=TriggerKind.LIGHT_CHANNEL,
                    match_mask_or_id=LightChannel.VISIBLE,
                    threshold=0.08,
                    temp_min=4.0,
                    temp_max=55.0,
                    probability=0.40,
                    cooldown_ticks=6,
                    action_kind=ActionKind.GROW_OR_EMIT,
                    target_id=ID_LEAF,
                    pattern_or_mode=GrowPattern.RADIAL,
                    energy_cost=6,
                ),
            ),
        ),
        MaterialSpec(
            ID_LEAF,
            "leaf_solid",
            "树叶",
            Phase.BIO_SOLID,
            (0.24, 0.72, 0.28),
            traits=Trait.ORGANIC | Trait.FLAMMABLE,
            density=0.35,
            support_decay=220,
            base_integrity=35.0,
            ignite_temp=110.0,
            custom_rules=(
                CustomRuleSpec(
                    trigger_kind=TriggerKind.LIGHT_CHANNEL,
                    match_mask_or_id=LightChannel.VISIBLE,
                    threshold=0.05,
                    temp_min=2.0,
                    temp_max=55.0,
                    probability=0.45,
                    cooldown_ticks=4,
                    action_kind=ActionKind.GROW_OR_EMIT,
                    target_id=ID_LEAF,
                    pattern_or_mode=GrowPattern.RADIAL,
                    energy_cost=42,
                ),
            ),
        ),
        MaterialSpec(
            ID_VINE,
            "vine_solid",
            "藤蔓",
            Phase.BIO_SOLID,
            (0.18, 0.62, 0.24),
            traits=Trait.ORGANIC | Trait.FLAMMABLE,
            density=0.6,
            support_decay=96,
            base_integrity=55.0,
            ignite_temp=125.0,
            custom_rules=(
                CustomRuleSpec(
                    trigger_kind=TriggerKind.LIGHT_CHANNEL,
                    match_mask_or_id=LightChannel.VISIBLE,
                    threshold=0.03,
                    temp_min=2.0,
                    temp_max=50.0,
                    probability=0.35,
                    cooldown_ticks=5,
                    action_kind=ActionKind.GROW_OR_EMIT,
                    target_id=ID_VINE,
                    pattern_or_mode=GrowPattern.HANG_DOWN,
                    energy_cost=10,
                ),
            ),
        ),
        MaterialSpec(
            ID_MOSS,
            "moss_solid",
            "苔藓",
            Phase.BIO_SOLID,
            (0.32, 0.66, 0.22),
            traits=Trait.ORGANIC | Trait.FLAMMABLE,
            density=0.5,
            support_decay=240,
            base_integrity=30.0,
            ignite_temp=120.0,
            custom_rules=(
                CustomRuleSpec(
                    trigger_kind=TriggerKind.ENV_MOISTURE,
                    match_mask_or_id=0,
                    threshold=0.15,
                    temp_min=2.0,
                    temp_max=45.0,
                    probability=0.25,
                    cooldown_ticks=10,
                    action_kind=ActionKind.GROW_OR_EMIT,
                    target_id=ID_MOSS,
                    pattern_or_mode=GrowPattern.CREEP_SURFACE,
                    energy_cost=6,
                ),
            ),
        ),
        MaterialSpec(ID_PLACEHOLDER, "placeholder", "实体占位", Phase.STATIC_SOLID, (0.95, 0.35, 0.55), traits=Trait.ENTITY_PROXY | Trait.ORGANIC, density=1.2, support_decay=1, base_integrity=150.0),
    ]

    for m in mats:
        c.register_material(m)
    return c
