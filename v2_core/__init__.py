"""Dustwhisper v2: GPU-native falling-sand physics, two-tier reactions, and LLM interface."""

from v2_core.compiler import CompiledWorldTables, SpellMaterialCompiler, build_default_compiler
from v2_core.constants import (
    ActionKind,
    CellFlag,
    GasSpecies,
    GrowPattern,
    LightChannel,
    Phase,
    Trait,
    TriggerKind,
)
from v2_core.schema import (
    CastIntentCommand,
    CreationBlueprint,
    CustomRuleSpec,
    ForceSource,
    MaterialSpec,
    SpellSpec,
    WorldSemanticSnapshot,
)

__all__ = [
    "ActionKind",
    "CastIntentCommand",
    "CellFlag",
    "CompiledWorldTables",
    "CreationBlueprint",
    "CustomRuleSpec",
    "ForceSource",
    "GasSpecies",
    "GrowPattern",
    "LightChannel",
    "MaterialSpec",
    "Phase",
    "SpellMaterialCompiler",
    "SpellSpec",
    "Trait",
    "TriggerKind",
    "WorldSemanticSnapshot",
    "build_default_compiler",
]
