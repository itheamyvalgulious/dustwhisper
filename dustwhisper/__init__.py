"""Dustwhisper: GPU-native falling-sand physics engine, two-tier reactions, open-world streaming, and LLM spell interface."""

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
from dustwhisper.world_stream import (
    CHUNK_SIZE,
    ChunkData,
    ChunkStore,
    OpenWorldStreamer,
    ProceduralWorldGenerator,
    compute_sim_dimensions,
)

__all__ = [
    "ActionKind",
    "CHUNK_SIZE",
    "CastIntentCommand",
    "CellFlag",
    "ChunkData",
    "ChunkStore",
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
    "OpenWorldStreamer",
    "Phase",
    "ProceduralWorldGenerator",
    "SpellMaterialCompiler",
    "SpellSpec",
    "Trait",
    "TriggerKind",
    "V2GpuEngine",
    "WorldSemanticSnapshot",
    "build_default_compiler",
    "compute_sim_dimensions",
]
