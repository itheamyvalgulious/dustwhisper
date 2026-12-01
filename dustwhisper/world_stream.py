"""Open-world toroidal ring-buffer streaming manager, canonical 2D ChunkStore, and procedural terrain generator."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from dustwhisper.compiler import SpellMaterialCompiler
from dustwhisper.constants import (
    LIQUID_MASS_FULL,
    SUPPORT_ANCHOR,
    CellFlag,
    Phase,
    Trait,
    encode_temp,
    pack_cell_x,
    pack_cell_y,
)
from dustwhisper.engine import DustwhisperEngine

CHUNK_SIZE = 256  # Divisible by 32 (LDS), 16 (half-tile), 8 (coarse liq/sup), 4 (gas), 2 (optics)


@dataclass(slots=True)
class ChunkData:
    """Canonical persisted state for a 256x256 world chunk."""

    cells: np.ndarray  # (CHUNK_SIZE, CHUNK_SIZE, 2) uint32


class ChunkStore:
    """Canonical 2D (cx, cy)-addressed chunk store (eliminates v1's 1D stripe mismatch bugs)."""

    def __init__(self) -> None:
        self._chunks: dict[tuple[int, int], ChunkData] = {}

    def get(self, cx: int, cy: int) -> ChunkData | None:
        return self._chunks.get((int(cx), int(cy)))

    def put(self, cx: int, cy: int, chunk: ChunkData) -> None:
        self._chunks[(int(cx), int(cy))] = chunk

    def has(self, cx: int, cy: int) -> bool:
        return (int(cx), int(cy)) in self._chunks

    def count(self) -> int:
        return len(self._chunks)

    def clear(self) -> None:
        self._chunks.clear()


class ProceduralWorldGenerator:
    """Fast vectorized procedural terrain generator for infinite 2D falling-sand open worlds."""

    def __init__(self, compiler: SpellMaterialCompiler, seed: int = 1337) -> None:
        self.compiler = compiler
        self.seed = int(seed)
        self._packed: dict[str, tuple[int, int]] = {}
        for slug in (
            "raw_stone_solid",
            "soil_powder",
            "sand_powder",
            "obsidian_solid",
            "water_liquid",
            "oil_liquid",
            "log_solid",
            "leaf_solid",
            "phosphor_visible_powder",
            "phosphor_magic_powder",
        ):
            self._packed[slug] = self._pack_template(slug)

    def _pack_template(self, slug: str, *, aux: int = 200, temp: float = 24.0) -> tuple[int, int]:
        spec = self.compiler.materials_by_slug[slug]
        flags = CellFlag.HAS_CUSTOM_RULE if (spec.traits & Trait.HAS_CUSTOM_RULE) else CellFlag.NONE
        if spec.traits & Trait.BURNING:
            flags |= CellFlag.BURNING
        core = (
            LIQUID_MASS_FULL
            if spec.default_phase == Phase.LIQUID
            else (SUPPORT_ANCHOR if spec.default_phase in (Phase.STATIC_SOLID, Phase.BIO_SOLID) else 0)
        )
        cx = pack_cell_x(spec.material_id, spec.default_phase, int(min(255, round(spec.base_integrity))), encode_temp(temp), flags)
        cy = pack_cell_y(core, aux, 0, 0)
        return cx, cy

    def generate_chunk(self, cx: int, cy: int) -> ChunkData:
        """Generates a deterministic 256x256 chunk with rolling hills, soil, caves, lakes, and glowing veins."""
        grid = np.zeros((CHUNK_SIZE, CHUNK_SIZE, 2), dtype=np.uint32)
        wx0 = cx * CHUNK_SIZE
        wy0 = cy * CHUNK_SIZE

        wx = (np.arange(CHUNK_SIZE, dtype=np.float32) + wx0)[None, :]  # (1, W)
        wy = (np.arange(CHUNK_SIZE, dtype=np.float32) + wy0)[:, None]  # (H, 1)
        seed_f = float(self.seed % 997) * 0.13

        # Smooth rolling surface height + water table
        surface_y = (
            220.0
            + 58.0 * np.sin(wx * 0.0042 + seed_f)
            + 26.0 * np.sin(wx * 0.0135 - seed_f * 0.7)
            + 9.0 * np.cos(wx * 0.031)
        )
        water_level = 258.0

        # Deterministic 2D cave field
        cave = (
            np.sin(wx * 0.023 + seed_f) * np.cos(wy * 0.029 - seed_f)
            + 0.55 * np.sin((wx + wy) * 0.017)
            + 0.35 * np.cos((wx - wy) * 0.037)
        )

        depth = wy - surface_y
        grain = ((np.arange(CHUNK_SIZE, dtype=np.uint32)[None, :] * 37 + np.arange(CHUNK_SIZE, dtype=np.uint32)[:, None] * 17) & 0xFF) << 20

        def fill_mask(mask: np.ndarray, slug: str) -> None:
            px, py = self._packed[slug]
            grid[mask, 0] = px
            grid[mask, 1] = py | grain[mask]

        # 1. Surface lakes in valleys above terrain
        lake_mask = (depth < 0.0) & (wy >= water_level)
        if np.any(lake_mask):
            fill_mask(lake_mask, "water_liquid")

        # 2. Topsoil & sand beaches
        soil_mask = (depth >= 0.0) & (depth < 22.0)
        if np.any(soil_mask):
            beach = soil_mask & (surface_y >= water_level - 8.0)
            fill_mask(soil_mask & ~beach, "soil_powder")
            if np.any(beach):
                fill_mask(beach, "sand_powder")

        # 3. Underground stone with carved caves
        stone_mask = (depth >= 22.0) & (wy < 920.0) & (cave < 0.58)
        if np.any(stone_mask):
            fill_mask(stone_mask, "raw_stone_solid")

        # 4. Underground water/oil pockets inside deep caves
        cavern_mask = (depth >= 48.0) & (wy < 920.0) & (cave >= 0.58)
        if np.any(cavern_mask):
            pool_mask = cavern_mask & (wy > 420.0) & (np.sin(wx * 0.011 + wy * 0.005) > 0.35)
            oil_mask = cavern_mask & (wy > 620.0) & (np.cos(wx * 0.015) > 0.55)
            if np.any(pool_mask & ~oil_mask):
                fill_mask(pool_mask & ~oil_mask, "water_liquid")
            if np.any(oil_mask):
                fill_mask(oil_mask, "oil_liquid")

        # 5. Glowing magic crystal veins on cave ceilings
        vein_mask = (depth >= 40.0) & (wy < 920.0) & (cave >= 0.52) & (cave < 0.58) & (((np.arange(CHUNK_SIZE)[None, :] + wx0) % 19) == 0)
        if np.any(vein_mask):
            fill_mask(vein_mask, "phosphor_magic_powder")

        # 6. Deep bedrock
        bedrock_mask = np.broadcast_to(wy >= 920.0, (CHUNK_SIZE, CHUNK_SIZE))
        if np.any(bedrock_mask):
            fill_mask(bedrock_mask, "obsidian_solid")

        # 7. Sparse surface trees planted cleanly into soil
        log_x, log_y = self._packed["log_solid"]
        leaf_x, leaf_y = self._packed["leaf_solid"]
        for lx in range(16, CHUNK_SIZE - 16, 48):
            gwx = wx0 + lx
            # Deterministic hash to decide tree placement
            h = (gwx * 73856093 ^ self.seed * 19349663) & 0xFFFF
            if (h % 3) != 0:
                continue
            sy = int(round(float(surface_y[0, lx])))
            if sy >= int(water_level) - 4:
                continue
            ly = sy - wy0
            trunk_h = 24 + (h % 18)
            for ty in range(max(0, ly - trunk_h), min(CHUNK_SIZE, ly + 2)):
                grid[ty, lx, 0] = log_x
                grid[ty, lx, 1] = log_y | (np.uint32((lx * 37 + ty * 17) & 0xFF) << 20)
                if lx + 1 < CHUNK_SIZE:
                    grid[ty, lx + 1, 0] = log_x
                    grid[ty, lx + 1, 1] = log_y | (np.uint32(((lx + 1) * 37 + ty * 17) & 0xFF) << 20)
            # Canopy cluster
            cy_top = ly - trunk_h
            for dy in range(-10, 4):
                for dx in range(-10, 12):
                    if dx * dx + dy * dy <= 105:
                        py = cy_top + dy
                        px = lx + dx
                        if 0 <= py < CHUNK_SIZE and 0 <= px < CHUNK_SIZE and grid[py, px, 0] == 0:
                            grid[py, px, 0] = leaf_x
                            grid[py, px, 1] = leaf_y | (np.uint32((px * 37 + py * 17) & 0xFF) << 20)

        return ChunkData(cells=grid)


def compute_sim_dimensions(view_w: int, view_h: int, apron_chunks: int = 1) -> tuple[int, int]:
    """Computes chunk-aligned simulation window size with at least `apron_chunks` margin on each side."""
    cx = math.ceil(view_w / CHUNK_SIZE) + 2 * apron_chunks
    cy = math.ceil(view_h / CHUNK_SIZE) + 2 * apron_chunks
    return cx * CHUNK_SIZE, cy * CHUNK_SIZE


class OpenWorldStreamer:
    """Three-layer decoupled open-world manager: smooth camera != toroidal GPU sim window != 2D ChunkStore."""

    def __init__(
        self,
        engine: DustwhisperEngine,
        view_w: int,
        view_h: int,
        *,
        store: ChunkStore | None = None,
        generator: ProceduralWorldGenerator | None = None,
    ) -> None:
        if engine.width % CHUNK_SIZE != 0 or engine.height % CHUNK_SIZE != 0:
            raise ValueError(f"OpenWorldStreamer requires engine dimensions divisible by {CHUNK_SIZE}")
        self.engine = engine
        self.engine.open_world = True
        self.view_w = int(view_w)
        self.view_h = int(view_h)
        self.chunks_x = engine.width // CHUNK_SIZE
        self.chunks_y = engine.height // CHUNK_SIZE
        self.store = store if store is not None else ChunkStore()
        self.generator = generator if generator is not None else ProceduralWorldGenerator(engine.compiler)

        self.sim_origin_cx = 0
        self.sim_origin_cy = 0
        self.cam_world_x = 0.0
        self.cam_world_y = 0.0
        self.total_shifts = 0
        self.total_chunks_loaded = 0
        self.total_chunks_saved = 0

    @property
    def sim_origin_cells(self) -> tuple[int, int]:
        return self.sim_origin_cx * CHUNK_SIZE, self.sim_origin_cy * CHUNK_SIZE

    def _chunk_slot(self, cx: int, cy: int) -> tuple[int, int]:
        """Returns the physical ring-buffer pixel origin (rx, ry) for a resident chunk (cx, cy)."""
        lx = cx - self.sim_origin_cx
        ly = cy - self.sim_origin_cy
        rx = (self.engine.ring_origin[0] + lx * CHUNK_SIZE) % self.engine.width
        ry = (self.engine.ring_origin[1] + ly * CHUNK_SIZE) % self.engine.height
        return rx, ry

    def _load_or_generate(self, cx: int, cy: int) -> ChunkData:
        stored = self.store.get(cx, cy)
        if stored is not None:
            return stored
        return self.generator.generate_chunk(cx, cy)

    def initialize_around(self, cam_world_x: float, cam_world_y: float) -> None:
        """Populates the entire resident toroidal simulation window centered on the initial camera."""
        center_wx = cam_world_x + self.view_w * 0.5
        center_wy = cam_world_y + self.view_h * 0.5
        self.sim_origin_cx = math.floor((center_wx - self.engine.width * 0.5) / CHUNK_SIZE)
        self.sim_origin_cy = math.floor((center_wy - self.engine.height * 0.5) / CHUNK_SIZE)
        self.engine.ring_origin = (0, 0)

        for ly in range(self.chunks_y):
            for lx in range(self.chunks_x):
                cx = self.sim_origin_cx + lx
                cy = self.sim_origin_cy + ly
                chunk = self._load_or_generate(cx, cy)
                self.engine.write_ring_slot(lx * CHUNK_SIZE, ly * CHUNK_SIZE, CHUNK_SIZE, chunk.cells)
                self.total_chunks_loaded += 1

        self.engine.terrain_dirty = True
        self.cam_world_x = float(cam_world_x)
        self.cam_world_y = float(cam_world_y)
        self._sync_camera_uniform()

    def _sync_camera_uniform(self) -> None:
        ox, oy = self.sim_origin_cells
        self.engine.set_camera(self.cam_world_x - ox, self.cam_world_y - oy, self.view_w, self.view_h)

    def update_camera(self, cam_world_x: float, cam_world_y: float) -> tuple[int, int]:
        """Moves the floating-point camera and performs hysteresis-gated toroidal chunk shifts when needed.

        Returns `(dcx, dcy)` chunk shift applied on this frame (often `(0, 0)`).
        """
        self.cam_world_x = float(cam_world_x)
        self.cam_world_y = float(cam_world_y)

        ox, oy = self.sim_origin_cells
        sim_center_x = ox + self.engine.width * 0.5
        sim_center_y = oy + self.engine.height * 0.5
        cam_center_x = self.cam_world_x + self.view_w * 0.5
        cam_center_y = self.cam_world_y + self.view_h * 0.5

        # Hysteresis threshold: 0.55 chunk prevents boundary thrashing while keeping >= 0.45 chunk apron
        thresh = CHUNK_SIZE * 0.55
        dx = cam_center_x - sim_center_x
        dy = cam_center_y - sim_center_y

        dcx = 0
        dcy = 0
        if abs(dx) > thresh:
            dcx = int(math.trunc((dx + math.copysign(CHUNK_SIZE * 0.45, dx)) / CHUNK_SIZE))
        if abs(dy) > thresh:
            dcy = int(math.trunc((dy + math.copysign(CHUNK_SIZE * 0.45, dy)) / CHUNK_SIZE))

        if dcx != 0 or dcy != 0:
            self._shift_window(dcx, dcy)

        self._sync_camera_uniform()
        return dcx, dcy

    def _shift_window(self, dcx: int, dcy: int) -> None:
        old_chunks = {
            (self.sim_origin_cx + lx, self.sim_origin_cy + ly)
            for ly in range(self.chunks_y)
            for lx in range(self.chunks_x)
        }
        new_origin_cx = self.sim_origin_cx + dcx
        new_origin_cy = self.sim_origin_cy + dcy
        new_chunks = {
            (new_origin_cx + lx, new_origin_cy + ly)
            for ly in range(self.chunks_y)
            for lx in range(self.chunks_x)
        }

        evicted = old_chunks - new_chunks
        incoming = new_chunks - old_chunks

        # 1) Save all evicted chunks from their physical ring slots BEFORE advancing ring_origin
        for cx, cy in evicted:
            rx, ry = self._chunk_slot(cx, cy)
            cells = self.engine.read_ring_slot_cells(rx, ry, CHUNK_SIZE)
            self.store.put(cx, cy, ChunkData(cells=cells))
            self.total_chunks_saved += 1

        # 2) Advance logical origin & toroidal ring_origin (zero GPU copy for retained chunks!)
        self.sim_origin_cx = new_origin_cx
        self.sim_origin_cy = new_origin_cy
        self.engine.ring_origin = (
            (self.engine.ring_origin[0] + dcx * CHUNK_SIZE) % self.engine.width,
            (self.engine.ring_origin[1] + dcy * CHUNK_SIZE) % self.engine.height,
        )

        # 3) Upload incoming chunks into the freed ring slots
        for cx, cy in incoming:
            rx, ry = self._chunk_slot(cx, cy)
            chunk = self._load_or_generate(cx, cy)
            self.engine.write_ring_slot(rx, ry, CHUNK_SIZE, chunk.cells)
            self.total_chunks_loaded += 1

        # 4) Rebase active particles & mark coarse structural support dirty
        px, py = self.engine.pending_shift_delta
        self.engine.pending_shift_delta = (px + dcx * CHUNK_SIZE, py + dcy * CHUNK_SIZE)
        self.engine.terrain_dirty = True
        self.total_shifts += 1

    def screen_to_sim(self, sx: int, sy: int, win_w: int, win_h: int) -> tuple[int, int]:
        """Maps a window pixel coordinate to logical simulation coordinates."""
        ux = sx / max(1, win_w)
        uy = sy / max(1, win_h)
        lx = int(self.engine.cam_origin[0] + ux * self.engine.cam_size[0])
        ly = int(self.engine.cam_origin[1] + uy * self.engine.cam_size[1])
        lx = max(0, min(self.engine.width - 1, lx))
        ly = max(0, min(self.engine.height - 1, ly))
        return lx, ly
