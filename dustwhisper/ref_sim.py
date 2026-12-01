"""Exact bit-accurate CPU reference executor for Dustwhisper v2 physics and reaction verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from dustwhisper.compiler import SpellMaterialCompiler
from dustwhisper.constants import (
    AMBIENT_TEMP_C,
    COARSE_ENV_DIV,
    COARSE_LIQ_DIV,
    COARSE_SUPPORT_DIV,
    LIQUID_K_COMP,
    LIQUID_MASS_FULL,
    LIQUID_MASS_MAX,
    LIQUID_MIN_SPREAD,
    LIQUID_REACT_MIN_MASS,
    OPTICS_DIV,
    SUPPORT_ANCHOR,
    ActionKind,
    CellFlag,
    ForceMode,
    GasSpecies,
    GrowPattern,
    LightChannel,
    Phase,
    Trait,
    TriggerKind,
    decode_temp,
    encode_temp,
    pack_cell_x,
    pack_cell_y,
    pack_powder_scalar,
    unpack_cell_x,
    unpack_cell_y,
    unpack_powder_scalar,
)
from dustwhisper.schema import ForceSource, WorldSemanticSnapshot


def _u32_hash(x: int, y: int, frame: int, step: int) -> int:
    h = (x * 73856093) ^ (y * 19349663) ^ (frame * 83492791) ^ (step * 2654435761)
    h &= 0xFFFFFFFF
    h ^= h >> 16
    h = (h * 0x7FEB352D) & 0xFFFFFFFF
    h ^= h >> 15
    return h


@dataclass
class RefParticle:
    pos_x: float
    pos_y: float
    vel_x: float
    vel_y: float
    cell_x: int
    cell_y: int
    flags: int = 0
    ttl: int = 120


class V2ReferenceSim:
    """Bit-accurate reference implementation of the v2 GPU algorithms for CPU unit testing."""

    def __init__(self, width: int, height: int, compiler: SpellMaterialCompiler) -> None:
        self.width = width
        self.height = height
        self.compiler = compiler
        self.frame_id = 0

        # Primary 64-bit rg32ui grid: shape (H, W, 2) uint32
        self.cells = np.zeros((height, width, 2), dtype=np.uint32)
        self.particles: list[RefParticle] = []
        self.force_sources: list[ForceSource] = []

        # Coarse grids
        self.lc_w = max(1, (width + COARSE_LIQ_DIV - 1) // COARSE_LIQ_DIV)
        self.lc_h = max(1, (height + COARSE_LIQ_DIV - 1) // COARSE_LIQ_DIV)
        self.liq_fill = np.zeros((self.lc_h, self.lc_w), dtype=np.float32)
        self.liq_solid = np.zeros((self.lc_h, self.lc_w), dtype=np.bool_)
        self.liq_p = np.zeros((self.lc_h, self.lc_w), dtype=np.float32)
        self.liq_vel = np.zeros((self.lc_h, self.lc_w, 2), dtype=np.float32)

        self.sup_w = max(1, (width + COARSE_SUPPORT_DIV - 1) // COARSE_SUPPORT_DIV)
        self.sup_h = max(1, (height + COARSE_SUPPORT_DIV - 1) // COARSE_SUPPORT_DIV)
        self.support_coarse = np.zeros((self.sup_h, self.sup_w), dtype=np.uint16)
        self.terrain_dirty = True

        self.env_w = max(1, (width + COARSE_ENV_DIV - 1) // COARSE_ENV_DIV)
        self.env_h = max(1, (height + COARSE_ENV_DIV - 1) // COARSE_ENV_DIV)
        self.env_temp = np.full((self.env_h, self.env_w), AMBIENT_TEMP_C, dtype=np.float32)
        self.env_moisture = np.zeros((self.env_h, self.env_w), dtype=np.float32)
        self.gas_conc = np.zeros((self.env_h, self.env_w, 8), dtype=np.float32)
        self.gas_conc[:, :, GasSpecies.AIR] = 1.0

        self.opt_w = max(1, (width + OPTICS_DIV - 1) // OPTICS_DIV)
        self.opt_h = max(1, (height + OPTICS_DIV - 1) // OPTICS_DIV)
        self.light_dose = np.zeros((self.opt_h, self.opt_w, 4), dtype=np.float32)

    def set_cell(
        self,
        x: int,
        y: int,
        slug: str,
        *,
        mass: int = LIQUID_MASS_FULL,
        support: int = SUPPORT_ANCHOR,
        aux_life: int = 80,
        temp_c: float | None = None,
        integrity: int | None = None,
        dir_meta: int = 0,
    ) -> None:
        spec = self.compiler.materials_by_slug[slug]
        flags = CellFlag.HAS_CUSTOM_RULE if (spec.traits & Trait.HAS_CUSTOM_RULE) else CellFlag.NONE
        if spec.traits & Trait.BURNING:
            flags |= CellFlag.BURNING
        integ = int(min(255, round(spec.base_integrity))) if integrity is None else integrity
        tq = encode_temp(AMBIENT_TEMP_C if temp_c is None else temp_c)

        if spec.default_phase == Phase.LIQUID:
            core = mass
        elif spec.default_phase in (Phase.STATIC_SOLID, Phase.BIO_SOLID):
            core = support
        else:
            core = pack_powder_scalar(0, 0, 0)

        cx = pack_cell_x(spec.material_id, spec.default_phase, integ, tq, flags)
        cy = pack_cell_y(core, aux_life, (x * 37 + y * 17) & 0xFF, dir_meta)
        self.cells[y, x, 0] = cx
        self.cells[y, x, 1] = cy
        self.terrain_dirty = True

    def clear_cell(self, x: int, y: int) -> None:
        self.cells[y, x, 0] = 0
        self.cells[y, x, 1] = 0
        self.terrain_dirty = True

    def total_liquid_mass(self, slug: str | None = None) -> int:
        target_id = self.compiler.material_id(slug) if slug is not None else None
        total = 0
        for y in range(self.height):
            for x in range(self.width):
                cx = int(self.cells[y, x, 0])
                mid = cx & 0x3FF
                if mid == 0:
                    continue
                phase = Phase((cx >> 10) & 0x3)
                if phase == Phase.LIQUID and (target_id is None or mid == target_id):
                    total += int(self.cells[y, x, 1]) & 0xFFF
        for p in self.particles:
            mid = p.cell_x & 0x3FF
            phase = Phase((p.cell_x >> 10) & 0x3)
            if phase == Phase.LIQUID and (target_id is None or mid == target_id):
                total += p.cell_y & 0xFFF
        return total

    def total_material_cells(self, slug: str) -> int:
        target_id = self.compiler.material_id(slug)
        grid_count = int(np.sum((self.cells[:, :, 0] & 0x3FF) == target_id))
        part_count = sum(1 for p in self.particles if (p.cell_x & 0x3FF) == target_id)
        return grid_count + part_count

    def step(self, *, substeps: int = 8, enable_particles: bool = True) -> None:
        self.frame_id += 1
        self._step_env_and_optics()
        if self.terrain_dirty:
            self._step_coarse_support()
            self.terrain_dirty = False
        self._step_reactions_and_support()
        self._step_coarse_liquid_pressure()
        self._step_motion_margolus(substeps=substeps, enable_particles=enable_particles)
        if enable_particles:
            self._step_particles()
        # Tick down sparse force sources
        self.force_sources = [
            ForceSource(f.pos_x, f.pos_y, f.radius, f.strength, f.mode, f.ttl - 1)
            for f in self.force_sources
            if f.ttl > 1
        ]

    def _step_env_and_optics(self) -> None:
        # Inject moisture from WET cells and light from EMITS_LIGHT cells
        self.light_dose *= 0.65
        for y in range(self.height):
            for x in range(self.width):
                cx = int(self.cells[y, x, 0])
                mid = cx & 0x3FF
                if mid == 0:
                    continue
                spec = self.compiler.materials_by_id[mid]
                if spec.traits & Trait.WET:
                    ey, ex = y // COARSE_ENV_DIV, x // COARSE_ENV_DIV
                    self.env_moisture[ey, ex] = min(1.0, self.env_moisture[ey, ex] + 0.15)
                if spec.traits & Trait.EMITS_LIGHT and spec.emit_light_intensity > 0.0:
                    oy, ox = y // OPTICS_DIV, x // OPTICS_DIV
                    self.light_dose[oy, ox, spec.emit_light_ch] = max(
                        self.light_dose[oy, ox, spec.emit_light_ch],
                        spec.emit_light_intensity,
                    )
        # Simple 4-neighbor diffusion on coarse moisture & half-res light
        for arr, decay in ((self.env_moisture, 0.96),):
            if arr.shape[0] > 1 or arr.shape[1] > 1:
                p = np.pad(arr, 1, mode="edge")
                arr[:] = decay * (0.4 * arr + 0.15 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]))
        if self.opt_h > 1 or self.opt_w > 1:
            for ch in range(4):
                sl = self.light_dose[:, :, ch]
                p = np.pad(sl, 1, mode="edge")
                self.light_dose[:, :, ch] = 0.85 * np.maximum(
                    sl,
                    0.8 * np.maximum.reduce([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]]),
                )

    def _step_coarse_support(self) -> None:
        # Seed coarse support from HARD_ANCHOR and SOIL_ANCHOR blocks
        self.support_coarse.fill(0)
        solid_block = np.zeros((self.sup_h, self.sup_w), dtype=np.bool_)
        for y in range(self.height):
            for x in range(self.width):
                cx = int(self.cells[y, x, 0])
                mid = cx & 0x3FF
                if mid == 0:
                    continue
                spec = self.compiler.materials_by_id[mid]
                phase = Phase((cx >> 10) & 0x3)
                sy, sx = y // COARSE_SUPPORT_DIV, x // COARSE_SUPPORT_DIV
                if phase in (Phase.STATIC_SOLID, Phase.BIO_SOLID):
                    solid_block[sy, sx] = True
                if (spec.traits & (Trait.HARD_ANCHOR | Trait.SOIL_ANCHOR)) or y == self.height - 1:
                    self.support_coarse[sy, sx] = SUPPORT_ANCHOR
        # Propagate coarse reachability across connected solid blocks
        for _ in range(max(self.sup_w, self.sup_h)):
            p = np.pad(self.support_coarse, 1, mode="constant", constant_values=0)
            nb_max = np.maximum.reduce([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]])
            decayed = np.where(nb_max > 64, nb_max - 64, 0).astype(np.uint16)
            self.support_coarse = np.where(solid_block, np.maximum(self.support_coarse, decayed), self.support_coarse)

    def _step_reactions_and_support(self) -> None:
        # Clear REACTION_LATCHED bit at start of pass
        self.cells[:, :, 0] &= np.uint32((~(int(CellFlag.REACTION_LATCHED) << 28)) & 0xFFFFFFFF)

        # 1) 4-iteration Fine support update (mirrors 4x LDS loop in reactions_lds.comp)
        for siter in range(4):
            new_support = np.zeros((self.height, self.width), dtype=np.int32)
            for y in range(self.height):
                for x in range(self.width):
                    cx = int(self.cells[y, x, 0])
                    mid = cx & 0x3FF
                    if mid == 0:
                        continue
                    spec = self.compiler.materials_by_id[mid]
                    phase = Phase((cx >> 10) & 0x3)
                    if spec.traits & (Trait.HARD_ANCHOR | Trait.SOIL_ANCHOR):
                        new_support[y, x] = SUPPORT_ANCHOR
                    elif phase in (Phase.STATIC_SOLID, Phase.BIO_SOLID):
                        if y == self.height - 1:
                            new_support[y, x] = SUPPORT_ANCHOR
                        else:
                            best = 0
                            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                                nx, ny = x + dx, y + dy
                                if 0 <= nx < self.width and 0 <= ny < self.height:
                                    ncx = int(self.cells[ny, nx, 0])
                                    nmid = ncx & 0x3FF
                                    if nmid == 0:
                                        continue
                                    nspec = self.compiler.materials_by_id[nmid]
                                    nphase = Phase((ncx >> 10) & 0x3)
                                    if nspec.traits & Trait.HARD_ANCHOR:
                                        best = max(best, SUPPORT_ANCHOR)
                                    elif phase == Phase.BIO_SOLID and (nspec.traits & Trait.SOIL_ANCHOR):
                                        best = max(best, SUPPORT_ANCHOR)
                                    elif nphase in (Phase.STATIC_SOLID, Phase.BIO_SOLID):
                                        best = max(best, int(self.cells[ny, nx, 1]) & 0xFFF)
                            sy, sx = y // COARSE_SUPPORT_DIV, x // COARSE_SUPPORT_DIV
                            if self.support_coarse[sy, sx] == 0:
                                best = min(best, max(0, (int(self.cells[y, x, 1]) & 0xFFF) - 256))
                            new_support[y, x] = max(0, best - spec.support_decay)

            for y in range(self.height):
                for x in range(self.width):
                    cx = int(self.cells[y, x, 0])
                    mid = cx & 0x3FF
                    if mid == 0:
                        continue
                    phase = Phase((cx >> 10) & 0x3)
                    if phase in (Phase.STATIC_SOLID, Phase.BIO_SOLID):
                        sup = int(new_support[y, x])
                        if sup == 0 and siter == 3:
                            _, _, integ, tq, flags = unpack_cell_x(cx)
                            _, aux, seed, dmeta = unpack_cell_y(int(self.cells[y, x, 1]))
                            self.cells[y, x, 0] = pack_cell_x(mid, Phase.POWDER, integ, tq, flags)
                            self.cells[y, x, 1] = pack_cell_y(pack_powder_scalar(0, 0, 1), aux, seed, dmeta)
                            self.terrain_dirty = True
                        else:
                            cy = int(self.cells[y, x, 1])
                            self.cells[y, x, 1] = (cy & ~0xFFF) | (sup & 0xFFF)

        # 2) Two-substep 2x2 Margolus reactions (zero race conditions, covers all 8 neighbors)
        for sub, (ox, oy) in enumerate(((0, 0), (1, 1))):
            for by in range(oy, self.height - 1, 2):
                for bx in range(ox, self.width - 1, 2):
                    self._react_block_2x2(bx, by, sub)

    def _react_block_2x2(self, bx: int, by: int, sub: int) -> None:
        coords = [(bx, by), (bx + 1, by), (bx, by + 1), (bx + 1, by + 1)]
        # Pairwise Layer 1 Trait Laws inside the 2x2 block
        pairs = [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)]
        for ia, ib in pairs:
            ax, ay = coords[ia]
            bx2, by2 = coords[ib]
            cxa, cya = int(self.cells[ay, ax, 0]), int(self.cells[ay, ax, 1])
            cxb, cyb = int(self.cells[by2, bx2, 0]), int(self.cells[by2, bx2, 1])
            ma, pa, ia_val, tqa, fa = unpack_cell_x(cxa)
            mb, pb, ib_val, tqb, fb = unpack_cell_x(cxb)
            if ma == 0 or mb == 0:
                continue
            if (fa & CellFlag.REACTION_LATCHED) or (fb & CellFlag.REACTION_LATCHED):
                continue

            sa = self.compiler.materials_by_id[ma]
            sb = self.compiler.materials_by_id[mb]

            # Law 1: Conserved Corrosion (CORROSIVE vs non-ACID_PROOF)
            for (sx, sy, s_cx, s_cy, s_spec, tx, ty, t_cx, t_cy, t_spec) in (
                (ax, ay, cxa, cya, sa, bx2, by2, cxb, cyb, sb),
                (bx2, by2, cxb, cyb, sb, ax, ay, cxa, cya, sa),
            ):
                if (s_spec.traits & Trait.CORROSIVE) and not (t_spec.traits & (Trait.CORROSIVE | Trait.ACID_PROOF)):
                    s_mid, s_ph, s_int, s_tq, s_fl = unpack_cell_x(s_cx)
                    s_core, s_aux, s_seed, s_dm = unpack_cell_y(s_cy)
                    if s_ph == Phase.LIQUID and s_core < LIQUID_REACT_MIN_MASS:
                        continue
                    t_mid, t_ph, t_int, t_tq, t_fl = unpack_cell_x(t_cx)
                    t_core, t_aux, t_seed, t_dm = unpack_cell_y(t_cy)

                    dmg = 40
                    t_int = max(0, t_int - dmg)
                    if s_ph == Phase.LIQUID:
                        s_core = max(0, s_core - 512)  # Conserved acid mass deduction!
                    else:
                        s_int = max(0, s_int - dmg)

                    if t_int == 0:
                        self.cells[ty, tx, 0] = 0
                        self.cells[ty, tx, 1] = 0
                        self.terrain_dirty = True
                    else:
                        self.cells[ty, tx, 0] = pack_cell_x(t_mid, t_ph, t_int, min(255, t_tq + 2), t_fl | CellFlag.REACTION_LATCHED)

                    if (s_ph == Phase.LIQUID and s_core == 0) or (s_ph != Phase.LIQUID and s_int == 0):
                        self.cells[sy, sx, 0] = 0
                        self.cells[sy, sx, 1] = 0
                    else:
                        self.cells[sy, sx, 0] = pack_cell_x(s_mid, s_ph, s_int, min(255, s_tq + 2), s_fl | CellFlag.REACTION_LATCHED)
                        self.cells[sy, sx, 1] = pack_cell_y(s_core, s_aux, s_seed, s_dm)
                    return

            # Law 2: Combustion & Water Quench
            if (sa.traits & Trait.BURNING) and (sb.traits & Trait.WET):
                self.cells[ay, ax, 0] = 0
                self.cells[ay, ax, 1] = 0
                self.gas_conc[ay // COARSE_ENV_DIV, ax // COARSE_ENV_DIV, GasSpecies.WATER_GAS] += 0.25
                return
            if (sb.traits & Trait.BURNING) and (sa.traits & Trait.WET):
                self.cells[by2, bx2, 0] = 0
                self.cells[by2, bx2, 1] = 0
                self.gas_conc[by2 // COARSE_ENV_DIV, bx2 // COARSE_ENV_DIV, GasSpecies.WATER_GAS] += 0.25
                return

            for (fx, fy, f_spec, vx, vy, v_cx, v_cy, v_spec) in (
                (ax, ay, sa, bx2, by2, cxb, cyb, sb),
                (bx2, by2, sb, ax, ay, cxa, cya, sa),
            ):
                if (f_spec.traits & Trait.BURNING) and (v_spec.traits & Trait.FLAMMABLE):
                    v_mid, v_ph, v_int, v_tq, v_fl = unpack_cell_x(v_cx)
                    v_temp = decode_temp(v_tq) + 36.0
                    v_int = max(0, v_int - 28)
                    if (v_spec.traits & Trait.EXPLOSIVE) and v_temp >= v_spec.ignite_temp:
                        self._detonate(vx, vy)
                        return
                    if v_int == 0 or v_temp >= v_spec.ignite_temp + 40.0:
                        fire_id = self.compiler.material_id("fire_powder")
                        self.cells[vy, vx, 0] = pack_cell_x(fire_id, Phase.POWDER, 24, encode_temp(420.0), CellFlag.BURNING | CellFlag.REACTION_LATCHED)
                        self.cells[vy, vx, 1] = pack_cell_y(pack_powder_scalar(0, 0, -1), 24, 0, 0)
                        self.terrain_dirty = True
                    else:
                        self.cells[vy, vx, 0] = pack_cell_x(v_mid, v_ph, v_int, encode_temp(v_temp), v_fl | CellFlag.REACTION_LATCHED)
                    return

        # Layer 2: O(1) Custom Rules gated by HAS_CUSTOM_RULE (e.g., plant growth)
        for idx, (cx_p, cy_p) in enumerate(coords):
            cx = int(self.cells[cy_p, cx_p, 0])
            mid, ph, integ, tq, fl = unpack_cell_x(cx)
            if mid == 0 or not (fl & CellFlag.HAS_CUSTOM_RULE) or (fl & CellFlag.REACTION_LATCHED):
                continue
            core, aux, seed, dmeta = unpack_cell_y(int(self.cells[cy_p, cx_p, 1]))
            spec = self.compiler.materials_by_id[mid]
            temp_c = decode_temp(tq)
            moisture = float(self.env_moisture[cy_p // COARSE_ENV_DIV, cx_p // COARSE_ENV_DIV])

            for rule in spec.custom_rules:
                if temp_c < rule.temp_min or temp_c > rule.temp_max:
                    continue
                triggered = False
                if rule.trigger_kind == TriggerKind.ENV_MOISTURE:
                    triggered = moisture >= rule.threshold
                elif rule.trigger_kind == TriggerKind.LIGHT_CHANNEL:
                    dose = float(self.light_dose[cy_p // OPTICS_DIV, cx_p // OPTICS_DIV, rule.match_mask_or_id])
                    triggered = dose >= rule.threshold
                elif rule.trigger_kind == TriggerKind.SELF_TICK:
                    triggered = True

                if not triggered:
                    continue
                # True cooldown via frame_id modulo (deterministic in ref sim, randomized by hash)
                if (self.frame_id % max(1, rule.cooldown_ticks)) != 0:
                    continue
                h = _u32_hash(cx_p, cy_p, self.frame_id, sub)
                if (h & 0xFFFF) / 65535.0 > rule.probability:
                    continue

                if rule.action_kind == ActionKind.GROW_OR_EMIT and aux >= rule.energy_cost:
                    target_slot = self._pick_growth_slot(cx_p, cy_p, coords, GrowPattern(rule.pattern_or_mode), h)
                    if target_slot is not None:
                        tx, ty = target_slot
                        child_spec = self.compiler.materials_by_id[rule.target_id]
                        child_flags = CellFlag.REACTION_LATCHED | (
                            CellFlag.HAS_CUSTOM_RULE if (child_spec.traits & Trait.HAS_CUSTOM_RULE) else CellFlag.NONE
                        )
                        child_core = max(1, core - child_spec.support_decay) if child_spec.default_phase == Phase.BIO_SOLID else pack_powder_scalar(0, 0, 0)
                        child_aux = max(0, aux - rule.energy_cost)
                        self.cells[ty, tx, 0] = pack_cell_x(child_spec.material_id, child_spec.default_phase, int(child_spec.base_integrity), tq, child_flags)
                        self.cells[ty, tx, 1] = pack_cell_y(child_core, child_aux, h & 0xFF, dmeta)
                        # Deduct energy ONLY on actual write success
                        self.cells[cy_p, cx_p, 0] = pack_cell_x(mid, ph, integ, tq, fl | CellFlag.REACTION_LATCHED)
                        self.cells[cy_p, cx_p, 1] = pack_cell_y(core, child_aux, seed, dmeta)
                        self.terrain_dirty = True
                        break

    def _pick_growth_slot(
        self,
        sx: int,
        sy: int,
        coords: list[tuple[int, int]],
        pattern: GrowPattern,
        h: int,
    ) -> tuple[int, int] | None:
        candidates: list[tuple[int, int]] = []
        for tx, ty in coords:
            if tx == sx and ty == sy:
                continue
            if (int(self.cells[ty, tx, 0]) & 0x3FF) != 0:
                continue
            dy = ty - sy
            if pattern in (GrowPattern.UP, GrowPattern.BRANCH_UP) and dy <= 0:
                candidates.append((tx, ty))
            elif pattern in (GrowPattern.DOWN, GrowPattern.DOWN_BRANCH, GrowPattern.HANG_DOWN) and dy >= 0:
                candidates.append((tx, ty))
            elif pattern in (GrowPattern.RADIAL, GrowPattern.CREEP_SURFACE, GrowPattern.TOWARD_LIGHT):
                candidates.append((tx, ty))
        if not candidates:
            return None
        return candidates[h % len(candidates)]

    def _detonate(self, x: int, y: int) -> None:
        fire_id = self.compiler.material_id("fire_powder")
        self.cells[y, x, 0] = pack_cell_x(fire_id, Phase.POWDER, 24, encode_temp(800.0), CellFlag.BURNING | CellFlag.REACTION_LATCHED)
        self.cells[y, x, 1] = pack_cell_y(pack_powder_scalar(0, 0, -2), 20, 0, 0)
        self.gas_conc[y // COARSE_ENV_DIV, x // COARSE_ENV_DIV, GasSpecies.FIRE_SMOKE] += 2.0
        self.force_sources.append(ForceSource(float(x), float(y), radius=12.0, strength=18.0, mode=ForceMode.RADIAL, ttl=2))
        self.terrain_dirty = True

    def _step_coarse_liquid_pressure(self) -> None:
        # 1) Downsample liquid mass & solid occupancy into 1/8x coarse grid
        self.liq_fill.fill(0.0)
        self.liq_solid.fill(False)
        for cy in range(self.lc_h):
            y0, y1 = cy * COARSE_LIQ_DIV, min(self.height, (cy + 1) * COARSE_LIQ_DIV)
            for cx in range(self.lc_w):
                x0, x1 = cx * COARSE_LIQ_DIV, min(self.width, (cx + 1) * COARSE_LIQ_DIV)
                sub_x = self.cells[y0:y1, x0:x1, 0]
                sub_y = self.cells[y0:y1, x0:x1, 1]
                mids = sub_x & 0x3FF
                phases = (sub_x >> 10) & 0x3
                is_liq = (mids != 0) & (phases == int(Phase.LIQUID))
                is_solid = (mids != 0) & ((phases == int(Phase.STATIC_SOLID)) | (phases == int(Phase.BIO_SOLID)))
                n_cells = max(1, (y1 - y0) * (x1 - x0))
                n_open = max(1, n_cells - int(np.sum(is_solid)))
                if int(np.sum(is_solid)) == n_cells:
                    self.liq_solid[cy, cx] = True
                elif np.any(is_liq):
                    mass_sum = float(np.sum(sub_y[is_liq] & 0xFFF))
                    self.liq_fill[cy, cx] = mass_sum / (n_open * LIQUID_MASS_FULL)

        # 2) Red-Black SOR pressure solve on 1/8x grid (4 iterations, omega=1.65)
        omega = 1.65
        for _ in range(4):
            for color in (0, 1):
                for cy in range(self.lc_h):
                    for cx in range(self.lc_w):
                        if (cx + cy) & 1 != color:
                            continue
                        if self.liq_solid[cy, cx] or self.liq_fill[cy, cx] <= 0.01:
                            self.liq_p[cy, cx] = 0.0
                            continue
                        # Free surface anchor ONLY when air exists above and no liquid pressure below
                        top_is_air = (cy == 0) or (not self.liq_solid[cy - 1, cx] and self.liq_fill[cy - 1, cx] < 0.05)
                        if top_is_air and self.liq_fill[cy, cx] < 0.85:
                            self.liq_p[cy, cx] = self.liq_fill[cy, cx]
                            continue
                        acc = 0.0
                        cnt = 0
                        for dx, dy, head in ((-1, 0, 0.0), (1, 0, 0.0), (0, -1, 1.0), (0, 1, -1.0)):
                            nx, ny = cx + dx, cy + dy
                            if 0 <= nx < self.lc_w and 0 <= ny < self.lc_h and self.liq_fill[ny, nx] > 0.01:
                                acc += float(self.liq_p[ny, nx]) + head
                                cnt += 1
                        if cnt > 0:
                            target = max(0.0, acc / cnt)
                            self.liq_p[cy, cx] = max(0.0, (1.0 - omega) * float(self.liq_p[cy, cx]) + omega * target)

        # 3) Derive coarse pressure-gradient velocity liq_vel = -grad(p)
        self.liq_vel.fill(0.0)
        for cy in range(self.lc_h):
            for cx in range(self.lc_w):
                if self.liq_solid[cy, cx]:
                    continue
                pc = float(self.liq_p[cy, cx])
                pl = float(self.liq_p[cy, cx - 1]) if (cx > 0 and not self.liq_solid[cy, cx - 1]) else pc
                pr = float(self.liq_p[cy, cx + 1]) if (cx + 1 < self.lc_w and not self.liq_solid[cy, cx + 1]) else pc
                self.liq_vel[cy, cx, 0] = -0.5 * (pr - pl)
                # Excess vertical pressure gradient relative to hydrostatic equilibrium (+1 per block downward)
                gy = 0.0
                gcnt = 0.0
                if cy > 0 and not self.liq_solid[cy - 1, cx]:
                    gy += (pc - float(self.liq_p[cy - 1, cx]) - 1.0)
                    gcnt += 1.0
                if cy + 1 < self.lc_h and not self.liq_solid[cy + 1, cx] and self.liq_fill[cy + 1, cx] > 0.01:
                    gy += (float(self.liq_p[cy + 1, cx]) - pc - 1.0)
                    gcnt += 1.0
                self.liq_vel[cy, cx, 1] = -(gy / gcnt) if gcnt > 0.0 else 0.0

    def _step_motion_margolus(self, *, substeps: int, enable_particles: bool) -> None:
        offsets = ((0, 0), (1, 1), (1, 0), (0, 1))
        for step in range(substeps):
            ox, oy = offsets[(self.frame_id * substeps + step) & 3]
            for by in range(oy, self.height - 1, 2):
                for bx in range(ox, self.width - 1, 2):
                    self._motion_block_2x2(bx, by, step, enable_particles=enable_particles)

    def _motion_block_2x2(self, bx: int, by: int, step: int, *, enable_particles: bool) -> None:
        h = _u32_hash(bx, by, self.frame_id, step)
        # Load 4 cells: TL(0), TR(1), BL(2), BR(3)
        c = [
            [int(self.cells[by, bx, 0]), int(self.cells[by, bx, 1])],
            [int(self.cells[by, bx + 1, 0]), int(self.cells[by, bx + 1, 1])],
            [int(self.cells[by + 1, bx, 0]), int(self.cells[by + 1, bx, 1])],
            [int(self.cells[by + 1, bx + 1, 0]), int(self.cells[by + 1, bx + 1, 1])],
        ]
        lv = self.liq_vel[by // COARSE_LIQ_DIV, bx // COARSE_LIQ_DIV]
        lvx, lvy = float(lv[0]), float(lv[1])

        # Helper to inspect cell
        def info(idx: int) -> tuple[int, Phase]:
            mid = c[idx][0] & 0x3FF
            return mid, Phase((c[idx][0] >> 10) & 0x3)

        # 1) Vertical pairs: (0, 2) and (1, 3)
        for top, bot in ((0, 2), (1, 3)):
            mt, pt = info(top)
            mb, pb = info(bot)
            # Same liquid or liquid + air -> compressible-mass vertical transfer
            if (mt != 0 and pt == Phase.LIQUID and (mb == 0 or mb == mt)) or (
                mb != 0 and pb == Phase.LIQUID and mt == 0
            ):
                liq_id = mt if mt != 0 else mb
                m_top = (c[top][1] & 0xFFF) if mt != 0 else 0
                m_bot = (c[bot][1] & 0xFFF) if mb != 0 else 0
                tmpl_x = c[top][0] if mt != 0 else c[bot][0]
                tmpl_y = c[top][1] if mt != 0 else c[bot][1]

                bias = max(-16, min(16, int(round(-lvy * 32.0))))
                k_eff = max(0, LIQUID_K_COMP - max(0, bias))
                S = m_top + m_bot
                if S <= LIQUID_MASS_FULL:
                    if bias > 0 and m_bot > LIQUID_MASS_FULL // 2:
                        push = min(m_bot - LIQUID_MASS_FULL // 2, bias * 32)
                        nb, nt = S - push, push
                    else:
                        nb, nt = S, 0
                elif S <= 2 * LIQUID_MASS_FULL + k_eff:
                    nb = LIQUID_MASS_FULL + ((S - LIQUID_MASS_FULL) * k_eff) // max(1, LIQUID_MASS_FULL + k_eff)
                    if bias > 0:
                        extra = min(nb - LIQUID_MASS_FULL // 2, bias * 32)
                        nb -= extra
                    nt = S - nb
                else:
                    nb = min(LIQUID_MASS_MAX, (S + k_eff + 1) // 2)
                    nt = S - nb

                if nt > 0:
                    c[top][0] = tmpl_x
                    c[top][1] = (tmpl_y & ~0xFFF) | (nt & 0xFFF)
                else:
                    c[top][0] = 0
                    c[top][1] = 0
                if nb > 0:
                    c[bot][0] = tmpl_x
                    c[bot][1] = (tmpl_y & ~0xFFF) | (nb & 0xFFF)
                else:
                    c[bot][0] = 0
                    c[bot][1] = 0
                continue

            # Different liquids: density stratification whole-cell swap
            if mt != 0 and mb != 0 and pt == Phase.LIQUID and pb == Phase.LIQUID and mt != mb:
                if self.compiler.materials_by_id[mt].density > self.compiler.materials_by_id[mb].density:
                    c[top], c[bot] = c[bot], c[top]
                continue

            # Powder falling into Air
            if mt != 0 and pt == Phase.POWDER and mb == 0:
                spec = self.compiler.materials_by_id[mt]
                if not (spec.traits & Trait.NO_GRAVITY):
                    sleep, vx, vy = unpack_powder_scalar(c[top][1] & 0xFFF)
                    vy = min(7, vy + 1)
                    c[top][1] = (c[top][1] & ~0xFFF) | pack_powder_scalar(0, vx, vy)
                    c[top], c[bot] = c[bot], c[top]
                continue

            # Powder + Liquid buoyancy / 3-cell sideways displacement
            if mt != 0 and mb != 0 and pt == Phase.POWDER and pb == Phase.LIQUID:
                if self.compiler.materials_by_id[mt].density > self.compiler.materials_by_id[mb].density:
                    side_top = 1 if top == 0 else 0
                    if (c[side_top][0] & 0x3FF) == 0:
                        # 3-cell rotation: liquid displaced sideways into side_top, powder drops into bot
                        c[side_top] = c[bot]
                        c[bot] = c[top]
                        c[top] = [0, 0]
                    else:
                        c[top], c[bot] = c[bot], c[top]
                continue

            if mt != 0 and mb != 0 and pt == Phase.LIQUID and pb == Phase.POWDER:
                if self.compiler.materials_by_id[mb].density < self.compiler.materials_by_id[mt].density:
                    c[top], c[bot] = c[bot], c[top]

        # 2) Horizontal liquid flow on (0, 1) and (2, 3)
        for left, right in ((0, 1), (2, 3)):
            ml, pl = info(left)
            mr, pr = info(right)
            if (ml != 0 and pl == Phase.LIQUID and (mr == 0 or mr == ml)) or (
                mr != 0 and pr == Phase.LIQUID and ml == 0
            ):
                liq_id = ml if ml != 0 else mr
                spec = self.compiler.materials_by_id[liq_id]
                m_l = (c[left][1] & 0xFFF) if ml != 0 else 0
                m_r = (c[right][1] & 0xFFF) if mr != 0 else 0
                tmpl_x = c[left][0] if ml != 0 else c[right][0]
                tmpl_y = c[left][1] if ml != 0 else c[right][1]

                adv = max(-512, min(512, int(round(lvx * 128.0))))
                diff = (m_l - m_r) + adv
                if (m_r == 0 and m_l < LIQUID_MIN_SPREAD) or (m_l == 0 and m_r < LIQUID_MIN_SPREAD):
                    if (h & 1) == 0 and m_r == 0:
                        m_l, m_r = 0, m_l
                    elif (h & 1) == 1 and m_l == 0:
                        m_l, m_r = m_r, 0
                elif abs(diff) >= 2:
                    flow = int((diff * spec.viscosity) / 512)
                    if flow == 0:
                        flow = 1 if diff > 0 else -1
                    flow = max(-m_r, min(m_l, flow))
                    m_l -= flow
                    m_r += flow

                if m_l > 0:
                    c[left][0] = tmpl_x
                    c[left][1] = (tmpl_y & ~0xFFF) | (m_l & 0xFFF)
                else:
                    c[left][0] = 0
                    c[left][1] = 0
                if m_r > 0:
                    c[right][0] = tmpl_x
                    c[right][1] = (tmpl_y & ~0xFFF) | (m_r & 0xFFF)
                else:
                    c[right][0] = 0
                    c[right][1] = 0

        # 3) Diagonal powder avalanche (symmetric order via hash)
        diag_order = ((0, 3, 1), (1, 2, 0)) if (h & 1) == 0 else ((1, 2, 0), (0, 3, 1))
        for src, dst, side in diag_order:
            ms, ps = info(src)
            md, _ = info(dst)
            mside, _ = info(side)
            if ms != 0 and ps == Phase.POWDER and md == 0 and mside == 0:
                spec = self.compiler.materials_by_id[ms]
                if not (spec.traits & Trait.NO_GRAVITY):
                    if ((h >> 8) & 0xFF) / 255.0 <= (1.0 - spec.friction):
                        c[src], c[dst] = c[dst], c[src]

        # 4) Optional ballistic particle promotion for fast falling powder or force-blasted cells
        if enable_particles:
            coords = ((bx, by), (bx + 1, by), (bx, by + 1), (bx + 1, by + 1))
            for idx, (px, py) in enumerate(coords):
                mid, ph = info(idx)
                if mid == 0 or ph not in (Phase.POWDER, Phase.LIQUID):
                    continue
                # Check force sources
                for f in self.force_sources:
                    dx, dy = px - f.pos_x, py - f.pos_y
                    dist2 = dx * dx + dy * dy
                    if 0.01 < dist2 <= f.radius * f.radius:
                        dist = dist2 ** 0.5
                        scale = f.strength * (1.0 - dist / f.radius)
                        vx = (dx / dist) * scale
                        vy = (dy / dist) * scale
                        if vx * vx + vy * vy >= 9.0:
                            self.particles.append(RefParticle(float(px), float(py), vx, vy, c[idx][0], c[idx][1]))
                            c[idx] = [0, 0]
                            break
                if c[idx][0] == 0:
                    continue
                if ph == Phase.POWDER:
                    _, vx_i, vy_i = unpack_powder_scalar(c[idx][1] & 0xFFF)
                    if vy_i >= 3 and py + 1 < self.height and (int(self.cells[py + 1, px, 0]) & 0x3FF) == 0:
                        self.particles.append(RefParticle(float(px), float(py), float(vx_i), float(vy_i), c[idx][0], c[idx][1]))
                        c[idx] = [0, 0]

        # Write back
        self.cells[by, bx, 0], self.cells[by, bx, 1] = c[0][0], c[0][1]
        self.cells[by, bx + 1, 0], self.cells[by, bx + 1, 1] = c[1][0], c[1][1]
        self.cells[by + 1, bx, 0], self.cells[by + 1, bx, 1] = c[2][0], c[2][1]
        self.cells[by + 1, bx + 1, 0], self.cells[by + 1, bx + 1, 1] = c[3][0], c[3][1]

    def _step_particles(self) -> None:
        survivors: list[RefParticle] = []
        for p in self.particles:
            p.ttl -= 1
            mid = p.cell_x & 0x3FF
            spec = self.compiler.materials_by_id[mid]
            if not (spec.traits & Trait.NO_GRAVITY):
                p.vel_y = min(24.0, p.vel_y + 1.2)

            steps = max(1, int(max(abs(p.vel_x), abs(p.vel_y))))
            dx = p.vel_x / steps
            dy = p.vel_y / steps
            last_x, last_y = int(round(p.pos_x)), int(round(p.pos_y))
            hit = False
            for _ in range(steps):
                nx_f = p.pos_x + dx
                ny_f = p.pos_y + dy
                nx, ny = int(round(nx_f)), int(round(ny_f))
                if nx < 0 or nx >= self.width or ny < 0 or ny >= self.height:
                    hit = True
                    break
                if (int(self.cells[ny, nx, 0]) & 0x3FF) != 0:
                    hit = True
                    break
                p.pos_x, p.pos_y = nx_f, ny_f
                last_x, last_y = nx, ny

            if hit or p.ttl <= 0:
                p.vel_x *= -spec.elasticity * 0.5
                p.vel_y *= -spec.elasticity * 0.5
                if (p.vel_x * p.vel_x + p.vel_y * p.vel_y) < 4.0 or p.ttl <= 0:
                    cx = max(0, min(self.width - 1, last_x))
                    cy = max(0, min(self.height - 1, last_y))
                    if (int(self.cells[cy, cx, 0]) & 0x3FF) == 0:
                        # Reset powder packed vel on settle
                        phase = Phase((p.cell_x >> 10) & 0x3)
                        cell_y = p.cell_y
                        if phase == Phase.POWDER:
                            cell_y = (cell_y & ~0xFFF) | pack_powder_scalar(0, 0, 0)
                        self.cells[cy, cx, 0] = p.cell_x | (int(CellFlag.JUST_DEPOSITED) << 28)
                        self.cells[cy, cx, 1] = cell_y
                        continue
            survivors.append(p)
        self.particles = survivors

    def query_semantic_snapshot(self, cx: int, cy: int, radius: int = 24) -> WorldSemanticSnapshot:
        x0, x1 = max(0, cx - radius), min(self.width, cx + radius)
        y0, y1 = max(0, cy - radius), min(self.height, cy + radius)
        mids = self.cells[y0:y1, x0:x1, 0] & 0x3FF
        total = max(1, mids.size)
        counts: dict[str, float] = {}
        unique_ids, cnts = np.unique(mids, return_counts=True)
        for uid, cnt in zip(unique_ids.tolist(), cnts.tolist()):
            if uid == 0:
                continue
            slug = self.compiler.materials_by_id[uid].id_slug
            counts[slug] = round(cnt / total, 4)

        ex0, ex1 = x0 // COARSE_ENV_DIV, max(x0 // COARSE_ENV_DIV + 1, x1 // COARSE_ENV_DIV)
        ey0, ey1 = y0 // COARSE_ENV_DIV, max(y0 // COARSE_ENV_DIV + 1, y1 // COARSE_ENV_DIV)
        gases: dict[str, float] = {}
        for gs in GasSpecies:
            val = float(np.mean(self.gas_conc[ey0:ey1, ex0:ex1, int(gs)]))
            if val > 0.01:
                gases[gs.name.lower()] = round(val, 4)

        ox0, ox1 = x0 // OPTICS_DIV, max(x0 // OPTICS_DIV + 1, x1 // OPTICS_DIV)
        oy0, oy1 = y0 // OPTICS_DIV, max(y0 // OPTICS_DIV + 1, y1 // OPTICS_DIV)
        lights = {
            ch.name.lower(): round(float(np.mean(self.light_dose[oy0:oy1, ox0:ox1, int(ch)])), 4)
            for ch in LightChannel
        }

        anchors: list[dict[str, Any]] = []
        if counts.get("water_liquid", 0.0) > 0.05:
            anchors.append({"type": "pool", "x": cx, "y": cy})
        if counts.get("log_solid", 0.0) > 0.02 or counts.get("leaf_solid", 0.0) > 0.02:
            anchors.append({"type": "tree", "x": cx, "y": cy})
        return WorldSemanticSnapshot(
            center_x=cx,
            center_y=cy,
            dominant_materials=counts,
            dominant_gases=gases,
            mean_light_dose=lights,
            detected_anchors=anchors,
        )
