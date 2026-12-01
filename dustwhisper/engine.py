"""ModernGL GPU pipeline orchestrator for Dustwhisper (~17 steady-state compute passes, 0 frame-end readbacks).

Supports toroidal ring-buffer addressing (`ring_origin`), smooth floating-point camera viewports,
per-chunk slot read/write for open-world streaming, and lossless GPU optimizations (precomputed optics
opacity/emission, LDS-cached coarse velocities, empty/static tile skips, frame-stamped particle locks).
"""

from __future__ import annotations

import struct
from typing import Any

import numpy as np

from dustwhisper.compiler import CompiledWorldTables, SpellMaterialCompiler
from dustwhisper.constants import (
    COARSE_ENV_DIV,
    COARSE_LIQ_DIV,
    COARSE_SUPPORT_DIV,
    MAX_FORCE_SOURCES,
    MAX_PARTICLES,
    OPTICS_DIV,
)
from dustwhisper.schema import ForceSource
from dustwhisper.shader_loader import load_shader_source

_PARTICLE_BYTES = 32
_FORCE_BYTES = 32
_FORCE_STRUCT = struct.Struct("<4f 4I")


def _div_ceil(a: int, b: int) -> int:
    return (a + b - 1) // b


class DustwhisperEngine:
    """Zero-bridge, unified-texture ModernGL 4.3 compute pipeline for Dustwhisper."""

    def __init__(self, ctx: Any, width: int, height: int, compiler: SpellMaterialCompiler) -> None:
        self.ctx = ctx
        self.width = int(width)
        self.height = int(height)
        self.compiler = compiler
        self.frame_id = 0
        self.terrain_dirty = True
        self.open_world = False

        # Toroidal ring-buffer origin (in cells; always a multiple of 8/CHUNK_SIZE)
        self.ring_origin: tuple[int, int] = (0, 0)
        # Camera viewport in logical simulation coordinates (default: full simulation grid)
        self.cam_origin: tuple[float, float] = (0.0, 0.0)
        self.cam_size: tuple[float, float] = (float(self.width), float(self.height))
        # Pending particle coordinate rebase delta (consumed on next step())
        self.pending_shift_delta: tuple[float, float] = (0.0, 0.0)

        self.lc_w = _div_ceil(self.width, COARSE_LIQ_DIV)
        self.lc_h = _div_ceil(self.height, COARSE_LIQ_DIV)
        self.sup_w = _div_ceil(self.width, COARSE_SUPPORT_DIV)
        self.sup_h = _div_ceil(self.height, COARSE_SUPPORT_DIV)
        self.env_w = _div_ceil(self.width, COARSE_ENV_DIV)
        self.env_h = _div_ceil(self.height, COARSE_ENV_DIV)
        self.opt_w = _div_ceil(self.width, OPTICS_DIV)
        self.opt_h = _div_ceil(self.height, OPTICS_DIV)

        # Primary 64-bit rg32ui ping-pong textures (no private solver texture pools!)
        self.cells_a = ctx.texture((self.width, self.height), 2, dtype="u4")
        self.cells_b = ctx.texture((self.width, self.height), 2, dtype="u4")
        self.cells_a.filter = (ctx.NEAREST, ctx.NEAREST)
        self.cells_b.filter = (ctx.NEAREST, ctx.NEAREST)

        # Coarse multiscale textures
        self.liq_coarse = ctx.texture((self.lc_w, self.lc_h), 4, dtype="f2")
        self.sup_a = ctx.texture((self.sup_w, self.sup_h), 1, dtype="u2")
        self.sup_b = ctx.texture((self.sup_w, self.sup_h), 1, dtype="u2")
        self.gas_c0_a = ctx.texture((self.env_w, self.env_h), 4, dtype="f2")
        self.gas_c0_b = ctx.texture((self.env_w, self.env_h), 4, dtype="f2")
        self.gas_c1_a = ctx.texture((self.env_w, self.env_h), 4, dtype="f2")
        self.gas_c1_b = ctx.texture((self.env_w, self.env_h), 4, dtype="f2")
        self.env_th_a = ctx.texture((self.env_w, self.env_h), 2, dtype="f2")
        self.env_th_b = ctx.texture((self.env_w, self.env_h), 2, dtype="f2")
        self.gas_flow = ctx.texture((self.env_w, self.env_h), 4, dtype="f2")
        self.light_a = ctx.texture((self.opt_w, self.opt_h), 4, dtype="f2")
        self.light_b = ctx.texture((self.opt_w, self.opt_h), 4, dtype="f2")
        # Precomputed half-res opacity (r8, 518 KB at 1080p) & emission for 25x lower optics VRAM traffic
        self.optics_opq = ctx.texture((self.opt_w, self.opt_h), 1, dtype="f1")
        self.optics_emit = ctx.texture((self.opt_w, self.opt_h), 4, dtype="f2")

        # Enable GL_REPEAT on sampled textures so render_composite.frag wraps cleanly across ring seams
        for tex in (self.gas_c0_a, self.gas_c0_b, self.gas_c1_a, self.gas_c1_b, self.light_a, self.light_b):
            tex.repeat_x = True
            tex.repeat_y = True

        # SSBOs
        tables = compiler.pack_gpu_tables()
        self.material_ssbo = ctx.buffer(tables.material_buffer)
        self.rule_ssbo = ctx.buffer(tables.custom_rule_buffer)
        self.force_ssbo = ctx.buffer(reserve=16 + MAX_FORCE_SOURCES * _FORCE_BYTES)
        self.particles_a = ctx.buffer(reserve=16 + MAX_PARTICLES * _PARTICLE_BYTES)
        self.particles_b = ctx.buffer(reserve=16 + MAX_PARTICLES * _PARTICLE_BYTES)
        # Frame-stamped deposit lock: zeroed once at init; never cleared per frame!
        self.deposit_lock = ctx.buffer(reserve=self.width * self.height * 4)
        self.deposit_lock.clear(chunk=b"\x00\x00\x00\x00")

        self._textures = (
            self.cells_a,
            self.cells_b,
            self.liq_coarse,
            self.sup_a,
            self.sup_b,
            self.gas_c0_a,
            self.gas_c0_b,
            self.gas_c1_a,
            self.gas_c1_b,
            self.env_th_a,
            self.env_th_b,
            self.gas_flow,
            self.light_a,
            self.light_b,
            self.optics_opq,
            self.optics_emit,
        )
        self._buffers = (
            self.material_ssbo,
            self.rule_ssbo,
            self.force_ssbo,
            self.particles_a,
            self.particles_b,
            self.deposit_lock,
        )

        # Zero-initialize all textures so no driver/llvmpipe garbage or NaNs persist
        for tex in self._textures:
            tex.write(bytes(tex.size[0] * tex.size[1] * tex.components * int(tex.dtype[1:])))

        # Initialize particle header: (count=0, max=MAX_PARTICLES, 0, 0)
        hdr = struct.pack("<4I", 0, MAX_PARTICLES, 0, 0)
        self.particles_a.write(hdr, offset=0)
        self.particles_b.write(hdr, offset=0)
        self.force_ssbo.write(struct.pack("<4I", 0, 0, 0, 0), offset=0)

        # Compile GLSL 430 compute shaders
        self.prog_gas_env = ctx.compute_shader(load_shader_source("gas_env_step.comp"))
        self.prog_optics = ctx.compute_shader(load_shader_source("optics_gi.comp"))
        self.prog_support = ctx.compute_shader(load_shader_source("support_coarse_jfa.comp"))
        self.prog_reactions = ctx.compute_shader(load_shader_source("reactions_lds.comp"))
        self.prog_liq_down = ctx.compute_shader(load_shader_source("liquid_coarse_downsample.comp"))
        self.prog_liq_sor = ctx.compute_shader(load_shader_source("liquid_coarse_sor.comp"))
        self.prog_motion = ctx.compute_shader(load_shader_source("motion_lds.comp"))
        self.prog_particles = ctx.compute_shader(load_shader_source("particles_step.comp"))
        self.prog_render = ctx.program(
            vertex_shader=load_shader_source("render_composite.vert"),
            fragment_shader=load_shader_source("render_composite.frag"),
        )
        self.fullscreen_vao = ctx.vertex_array(self.prog_render, [])

        self._programs = (
            self.prog_gas_env,
            self.prog_optics,
            self.prog_support,
            self.prog_reactions,
            self.prog_liq_down,
            self.prog_liq_sor,
            self.prog_motion,
            self.prog_particles,
            self.prog_render,
        )

        # Staging FBOs for fast sub-region readback during chunk eviction
        self._fbo_cells_a = ctx.framebuffer(color_attachments=[self.cells_a])
        self._fbo_cells_b = ctx.framebuffer(color_attachments=[self.cells_b])

    def set_camera(self, origin_x: float, origin_y: float, view_w: float, view_h: float) -> None:
        """Sets the floating-point camera viewport inside logical simulation coordinates."""
        self.cam_origin = (float(origin_x), float(origin_y))
        self.cam_size = (float(view_w), float(view_h))

    def sim_to_ring(self, sx: int, sy: int) -> tuple[int, int]:
        """Maps a logical simulation coordinate to its physical toroidal texture coordinate."""
        rx = (sx + self.ring_origin[0]) % self.width
        ry = (sy + self.ring_origin[1]) % self.height
        return rx, ry

    def write_logical_rect(self, x0: int, y0: int, patch: np.ndarray) -> None:
        """Writes a (h, w, 2) uint32 patch at logical sim coords (x0, y0), splitting across ring seams."""
        arr = np.ascontiguousarray(patch, dtype=np.uint32)
        ph, pw = arr.shape[:2]
        if ph <= 0 or pw <= 0:
            return
        rx0 = (x0 + self.ring_origin[0]) % self.width
        ry0 = (y0 + self.ring_origin[1]) % self.height

        # Split along Y if crossing vertical seam, and along X if crossing horizontal seam
        y_segs = [(0, min(ph, self.height - ry0), ry0)]
        if y_segs[0][1] < ph:
            y_segs.append((y_segs[0][1], ph, 0))
        x_segs = [(0, min(pw, self.width - rx0), rx0)]
        if x_segs[0][1] < pw:
            x_segs.append((x_segs[0][1], pw, 0))

        for ys0, ys1, rdy in y_segs:
            for xs0, xs1, rdx in x_segs:
                sub = np.ascontiguousarray(arr[ys0:ys1, xs0:xs1])
                self.cells_a.write(sub.tobytes(), viewport=(rdx, rdy, xs1 - xs0, ys1 - ys0))
        self.terrain_dirty = True

    def write_ring_slot(
        self,
        rx: int,
        ry: int,
        chunk_size: int,
        cells: np.ndarray,
        *,
        gas_c0: np.ndarray | None = None,
        gas_c1: np.ndarray | None = None,
        env_th: np.ndarray | None = None,
    ) -> None:
        """Writes a chunk directly into a chunk-aligned physical ring slot and clears derived fields."""
        arr = np.ascontiguousarray(cells, dtype=np.uint32)
        self.cells_a.write(arr.tobytes(), viewport=(rx, ry, chunk_size, chunk_size))

        # 1/4x gas & env_th slot
        gx, gy, gsz = rx // COARSE_ENV_DIV, ry // COARSE_ENV_DIV, chunk_size // COARSE_ENV_DIV
        if gas_c0 is not None:
            self.gas_c0_a.write(np.ascontiguousarray(gas_c0, dtype=np.float16).tobytes(), viewport=(gx, gy, gsz, gsz))
        else:
            default_c0 = np.zeros((gsz, gsz, 4), dtype=np.float16)
            default_c0[:, :, 0] = 1.0  # background air = 1.0
            self.gas_c0_a.write(default_c0.tobytes(), viewport=(gx, gy, gsz, gsz))

        if gas_c1 is not None:
            self.gas_c1_a.write(np.ascontiguousarray(gas_c1, dtype=np.float16).tobytes(), viewport=(gx, gy, gsz, gsz))
        else:
            self.gas_c1_a.write(bytes(gsz * gsz * 8), viewport=(gx, gy, gsz, gsz))

        if env_th is not None:
            self.env_th_a.write(np.ascontiguousarray(env_th, dtype=np.float16).tobytes(), viewport=(gx, gy, gsz, gsz))
        else:
            default_th = np.zeros((gsz, gsz, 2), dtype=np.float16)
            default_th[:, :, 0] = 24.0  # ambient 24C
            self.env_th_a.write(default_th.tobytes(), viewport=(gx, gy, gsz, gsz))

        # Clear transient derived fields in the incoming slot so no stale pressure/wind/light leaks in
        self.gas_flow.write(bytes(gsz * gsz * 8), viewport=(gx, gy, gsz, gsz))
        lx, ly, lsz = rx // COARSE_LIQ_DIV, ry // COARSE_LIQ_DIV, chunk_size // COARSE_LIQ_DIV
        self.liq_coarse.write(bytes(lsz * lsz * 8), viewport=(lx, ly, lsz, lsz))
        ox, oy, osz = rx // OPTICS_DIV, ry // OPTICS_DIV, chunk_size // OPTICS_DIV
        self.light_a.write(bytes(osz * osz * 8), viewport=(ox, oy, osz, osz))

    def read_ring_slot_cells(self, rx: int, ry: int, chunk_size: int) -> np.ndarray:
        """Reads a chunk-aligned physical ring slot from the active cells_a texture via FBO sub-read."""
        fbo = self._fbo_cells_a if self.cells_a is self._textures[0] else self._fbo_cells_b
        fbo.use()
        raw = fbo.read(viewport=(rx, ry, chunk_size, chunk_size), components=2, dtype="u4")
        return np.frombuffer(raw, dtype=np.uint32).reshape((chunk_size, chunk_size, 2)).copy()

    def load_cells(self, grid: np.ndarray) -> None:
        """Uploads a (height, width, 2) uint32 cell grid into the active GPU texture (logical space)."""
        arr = np.ascontiguousarray(grid, dtype=np.uint32)
        if arr.shape != (self.height, self.width, 2):
            raise ValueError(f"Expected grid shape {(self.height, self.width, 2)}, got {arr.shape}")
        if self.ring_origin == (0, 0):
            self.cells_a.write(arr.tobytes())
        else:
            self.write_logical_rect(0, 0, arr)
        self.terrain_dirty = True

    def read_cells(self) -> np.ndarray:
        """Reads back the active (height, width, 2) uint32 cell grid in logical window coordinates."""
        raw = np.frombuffer(self.cells_a.read(), dtype=np.uint32).reshape((self.height, self.width, 2))
        if self.ring_origin == (0, 0):
            return raw.copy()
        rx, ry = self.ring_origin
        return np.roll(np.roll(raw, -ry, axis=0), -rx, axis=1).copy()

    def release(self) -> None:
        """Releases all GPU textures, SSBOs, FBOs, shaders, and VAO owned by this engine."""
        self._fbo_cells_a.release()
        self._fbo_cells_b.release()
        self.fullscreen_vao.release()
        for prog in self._programs:
            prog.release()
        for buf in self._buffers:
            buf.release()
        for tex in self._textures:
            tex.release()

    def hot_reload_tables(self, tables: CompiledWorldTables) -> None:
        """Zero-stall SSBO hot reload when LLM compiles new materials/spells."""
        self.material_ssbo.write(tables.material_buffer)
        self.rule_ssbo.write(tables.custom_rule_buffer)

    def upload_force_sources(self, forces: list[ForceSource]) -> None:
        count = min(len(forces), MAX_FORCE_SOURCES)
        buf = bytearray(16 + count * _FORCE_BYTES)
        struct.pack_into("<4I", buf, 0, count, 0, 0, 0)
        for i, f in enumerate(forces[:count]):
            _FORCE_STRUCT.pack_into(
                buf, 16 + i * _FORCE_BYTES, f.pos_x, f.pos_y, f.radius, f.strength, int(f.mode), int(f.ttl), 0, 0
            )
        self.force_ssbo.write(bytes(buf))

    def step(self, dt: float = 1.0) -> None:
        """Executes 1 full v2 frame (~17 steady-state compute dispatches, zero CPU readbacks)."""
        self.frame_id += 1
        rx, ry = self.ring_origin
        self.material_ssbo.bind_to_storage_buffer(0)

        # 1) 1/4x Gas, Wind, Macro Temp & Moisture (2 RK2 CFL-safe substeps)
        self.cells_a.bind_to_image(0, read=True, write=False)
        self.gas_flow.bind_to_image(7, read=True, write=True)
        self.force_ssbo.bind_to_storage_buffer(1)
        self.prog_gas_env["u_grid_size"].value = (self.width, self.height)
        self.prog_gas_env["u_ring_origin"].value = (rx, ry)
        for _ in range(2):
            self.gas_c0_a.bind_to_image(1, read=True, write=False)
            self.gas_c0_b.bind_to_image(2, read=False, write=True)
            self.gas_c1_a.bind_to_image(3, read=True, write=False)
            self.gas_c1_b.bind_to_image(4, read=False, write=True)
            self.env_th_a.bind_to_image(5, read=True, write=False)
            self.env_th_b.bind_to_image(6, read=False, write=True)
            self.prog_gas_env.run(_div_ceil(self.env_w, 16), _div_ceil(self.env_h, 16), 1)
            self.gas_c0_a, self.gas_c0_b = self.gas_c0_b, self.gas_c0_a
            self.gas_c1_a, self.gas_c1_b = self.gas_c1_b, self.gas_c1_a
            self.env_th_a, self.env_th_b = self.env_th_b, self.env_th_a
            self.ctx.memory_barrier()

        # 2) 1/2x 4-Channel Typed Optics BEFORE reactions:
        #    stride=0 precomputes opacity + emit once from u_cells; strides 1,2,4,8 never touch u_cells!
        self.cells_a.bind_to_image(0, read=True, write=False)
        self.optics_opq.bind_to_image(3, read=True, write=True)
        self.optics_emit.bind_to_image(4, read=True, write=True)
        self.prog_optics["u_grid_size"].value = (self.width, self.height)
        self.prog_optics["u_ring_origin"].value = (rx, ry)
        for stride in (0, 1, 2, 4, 8):
            self.light_a.bind_to_image(1, read=True, write=False)
            self.light_b.bind_to_image(2, read=False, write=True)
            self.prog_optics["u_step"].value = stride
            self.prog_optics.run(_div_ceil(self.opt_w, 16), _div_ceil(self.opt_h, 16), 1)
            if stride > 0:
                self.light_a, self.light_b = self.light_b, self.light_a
            self.ctx.memory_barrier()

        # 3) Event-driven 1/8x Coarse Structural Support (0 passes if clean)
        if self.terrain_dirty:
            self.cells_a.bind_to_image(0, read=True, write=False)
            self.prog_support["u_grid_size"].value = (self.width, self.height)
            self.prog_support["u_ring_origin"].value = (rx, ry)
            self.prog_support["u_open_world"].value = 1 if self.open_world else 0
            for stride in (0, 8, 4, 2, 1):
                self.sup_a.bind_to_image(1, read=True, write=False)
                self.sup_b.bind_to_image(2, read=False, write=True)
                self.prog_support["u_stride"].value = stride
                self.prog_support.run(_div_ceil(self.sup_w, 16), _div_ceil(self.sup_h, 16), 1)
                self.sup_a, self.sup_b = self.sup_b, self.sup_a
                self.ctx.memory_barrier()
            self.terrain_dirty = False

        # 4) Unified 32x32 LDS Two-Tier Reactions & Fine Support (1 pass)
        self.cells_a.bind_to_image(0, read=True, write=False)
        self.cells_b.bind_to_image(1, read=False, write=True)
        self.env_th_a.bind_to_image(2, read=True, write=False)
        self.light_a.bind_to_image(3, read=True, write=False)
        self.sup_a.bind_to_image(4, read=True, write=False)
        self.gas_c0_a.bind_to_image(5, read=True, write=False)
        self.gas_c1_a.bind_to_image(6, read=True, write=False)
        self.rule_ssbo.bind_to_storage_buffer(1)
        self.force_ssbo.bind_to_storage_buffer(2)
        self.prog_reactions["u_grid_size"].value = (self.width, self.height)
        self.prog_reactions["u_ring_origin"].value = (rx, ry)
        self.prog_reactions["u_frame_id"].value = self.frame_id
        self.prog_reactions["u_fire_mat_id"].value = self.compiler.material_id("fire_powder")
        self.prog_reactions.run(_div_ceil(self.width, 32), _div_ceil(self.height, 32), 1)
        self.cells_a, self.cells_b = self.cells_b, self.cells_a
        self.ctx.memory_barrier()

        # 5) 1/8x Coarse Liquid Pressure (downsample + 8x Red-Black SOR + velocity)
        self.cells_a.bind_to_image(0, read=True, write=False)
        self.liq_coarse.bind_to_image(1, read=True, write=True)
        self.prog_liq_down["u_grid_size"].value = (self.width, self.height)
        self.prog_liq_down["u_ring_origin"].value = (rx, ry)
        self.prog_liq_down.run(_div_ceil(self.lc_w, 16), _div_ceil(self.lc_h, 16), 1)
        self.ctx.memory_barrier()

        self.liq_coarse.bind_to_image(0, read=True, write=True)
        self.prog_liq_sor["u_ring_origin"].value = (rx, ry)
        self.prog_liq_sor["u_omega"].value = 1.65
        self.prog_liq_sor["u_stage"].value = 0
        for _ in range(8):
            for color in (0, 1):
                self.prog_liq_sor["u_color"].value = color
                self.prog_liq_sor.run(_div_ceil(self.lc_w, 16), _div_ceil(self.lc_h, 16), 1)
                self.ctx.memory_barrier()
        self.prog_liq_sor["u_stage"].value = 1
        self.prog_liq_sor.run(_div_ceil(self.lc_w, 16), _div_ceil(self.lc_h, 16), 1)
        self.ctx.memory_barrier()

        # 6) Tile-Shifted 32x32 LDS Motion & Compressible-Mass Liquid (2 passes = 16 substeps)
        self.force_ssbo.bind_to_storage_buffer(1)
        self.particles_a.bind_to_storage_buffer(2)
        self.liq_coarse.bind_to_image(2, read=True, write=False)
        self.gas_flow.bind_to_image(3, read=True, write=False)
        self.prog_motion["u_grid_size"].value = (self.width, self.height)
        self.prog_motion["u_ring_origin"].value = (rx, ry)
        self.prog_motion["u_frame_id"].value = self.frame_id
        for pass_id, shift in ((0, (0, 0)), (1, (16, 16))):
            self.cells_a.bind_to_image(0, read=True, write=False)
            self.cells_b.bind_to_image(1, read=False, write=True)
            self.prog_motion["u_pass_id"].value = pass_id
            self.prog_motion["u_tile_shift"].value = shift
            gx = _div_ceil(self.width + shift[0], 32)
            gy = _div_ceil(self.height + shift[1], 32)
            self.prog_motion.run(gx, gy, 1)
            self.cells_a, self.cells_b = self.cells_b, self.cells_a
            self.ctx.memory_barrier()

        # Clear transient force impulses after motion_lds consumes them
        self.force_ssbo.write(struct.pack("<4I", 0, 0, 0, 0), offset=0)

        # 7) Ballistic ActiveParticles Step & Frame-Stamped Atomic Re-Deposit (0 buffer clear!)
        self.particles_b.write(struct.pack("<4I", 0, MAX_PARTICLES, 0, 0), offset=0)
        self.cells_a.bind_to_image(0, read=True, write=True)
        self.gas_flow.bind_to_image(1, read=True, write=False)
        self.particles_a.bind_to_storage_buffer(1)
        self.particles_b.bind_to_storage_buffer(2)
        self.deposit_lock.bind_to_storage_buffer(3)
        self.prog_particles["u_grid_size"].value = (self.width, self.height)
        self.prog_particles["u_ring_origin"].value = (rx, ry)
        self.prog_particles["u_shift_delta"].value = self.pending_shift_delta
        self.prog_particles["u_frame_id"].value = self.frame_id
        self.prog_particles["u_dt"].value = float(dt)
        self.prog_particles.run(_div_ceil(MAX_PARTICLES, 128), 1, 1)
        self.pending_shift_delta = (0.0, 0.0)
        self.particles_a, self.particles_b = self.particles_b, self.particles_a
        self.ctx.memory_barrier()

    def render(self) -> None:
        self.material_ssbo.bind_to_storage_buffer(0)
        self.cells_a.use(location=0)
        self.gas_c0_a.use(location=1)
        self.gas_c1_a.use(location=2)
        self.light_a.use(location=3)
        self.prog_render["u_cells"].value = 0
        self.prog_render["u_gas_c0"].value = 1
        self.prog_render["u_gas_c1"].value = 2
        self.prog_render["u_light_dose"].value = 3
        self.prog_render["u_grid_size"].value = (self.width, self.height)
        self.prog_render["u_ring_origin"].value = self.ring_origin
        self.prog_render["u_cam_origin"].value = self.cam_origin
        self.prog_render["u_cam_size"].value = self.cam_size
        self.fullscreen_vao.render(vertices=3)


# Backward-compatible alias for earlier v2 prototype imports/tests
V2GpuEngine = DustwhisperEngine
