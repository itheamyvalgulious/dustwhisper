"""Dustwhisper: GPU-native falling-sand physics engine, two-tier reactions, and LLM spell interface."""

from dustwhisper.compiler import CompiledWorldTables, SpellMaterialCompiler, build_default_compiler
from dustwhisper.constants import (
    ActionKind,
    CellFlag,
    ForceMode,
    GasSpecies,
    GrowPattern,
    LightChannel,
    Phase,
    Trait,
    TriggerKind,
)
from dustwhisper.engine import DustwhisperEngine, V2GpuEngine
from dustwhisper.schema import (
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
    "DustwhisperEngine",
    "ForceMode",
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
    "V2GpuEngine",
    "WorldSemanticSnapshot",
    "build_default_compiler",
]
