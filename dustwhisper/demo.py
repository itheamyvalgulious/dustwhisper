"""Interactive GPU window for Dustwhisper (supports both preset sandbox and infinite open-world mode)."""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any

import numpy as np

from dustwhisper.compiler import SpellMaterialCompiler, build_default_compiler
from dustwhisper.constants import (
    LIQUID_MASS_FULL,
    SUPPORT_ANCHOR,
    CellFlag,
    ForceMode,
    Phase,
    Trait,
    encode_temp,
    pack_cell_x,
    pack_cell_y,
)
from dustwhisper.engine import DustwhisperEngine
from dustwhisper.schema import ForceSource
from dustwhisper.world_stream import OpenWorldStreamer, compute_sim_dimensions

BRUSH_PALETTE: list[tuple[str, str]] = [
    ("water_liquid", "Water"),
    ("sand_powder", "Sand"),
    ("oil_liquid", "Oil"),
    ("acid_liquid", "Acid"),
    ("fire_powder", "Fire"),
    ("explosive_solid", "Explosive"),
    ("iron_liquid", "Molten Iron"),
    ("log_solid", "Plant Log"),
    ("raw_stone_solid", "Stone"),
    ("vortex_heart_solid", "Vortex Heart"),
]


def build_preset_grid(width: int, height: int, compiler: SpellMaterialCompiler, preset: int = 1) -> np.ndarray:
    """Builds a ready-to-play 2D preset grid for interactive GPU benchmarking and testing."""
    grid = np.zeros((height, width, 2), dtype=np.uint32)

    def put(x: int, y: int, slug: str, *, aux: int = 200, temp: float | None = None) -> None:
        if not (0 <= x < width and 0 <= y < height):
            return
        spec = compiler.materials_by_slug[slug]
        flags = CellFlag.HAS_CUSTOM_RULE if (spec.traits & Trait.HAS_CUSTOM_RULE) else CellFlag.NONE
        if spec.traits & Trait.BURNING:
            flags |= CellFlag.BURNING
        tq = encode_temp((1350.0 if slug == "iron_liquid" else 24.0) if temp is None else temp)
        core = (
            LIQUID_MASS_FULL
            if spec.default_phase == Phase.LIQUID
            else (SUPPORT_ANCHOR if spec.default_phase in (Phase.STATIC_SOLID, Phase.BIO_SOLID) else 0)
        )
        grid[y, x, 0] = pack_cell_x(
            spec.material_id, spec.default_phase, int(min(255, round(spec.base_integrity))), tq, flags
        )
        grid[y, x, 1] = pack_cell_y(core, aux, (x * 37 + y * 17) & 0xFF, 0)

    for x in range(width):
        for y in range(max(0, height - 6), height):
            put(x, y, "obsidian_solid")

    cx, cy = width // 2, height // 2
    if preset == 1:
        for y in range(cy - 100, cy + 120):
            for x in range(cx - 200, cx - 20):
                in_l = (cx - 180 <= x <= cx - 150) and (cy - 100 <= y <= cy + 100)
                in_r = (cx - 70 <= x <= cx - 40) and (cy - 100 <= y <= cy + 100)
                in_b = (cx - 180 <= x <= cx - 40) and (cy + 70 <= y <= cy + 100)
                if not (in_l or in_r or in_b):
                    put(x, y, "raw_stone_solid")
        for y in range(cy - 80, cy + 100):
            for x in range(cx - 180, cx - 150):
                put(x, y, "water_liquid")
        for y in range(cy + 70, cy + 100):
            for x in range(cx - 150, cx - 40):
                put(x, y, "water_liquid")
        for y in range(cy - 60, cy + 110):
            for x in range(cx + 30, cx + 40):
                put(x, y, "raw_stone_solid")
            for x in range(cx + 210, cx + 220):
                put(x, y, "raw_stone_solid")
        for x in range(cx + 30, cx + 220):
            for y in range(cy + 100, cy + 110):
                put(x, y, "raw_stone_solid")
        for y in range(cy - 10, cy + 45):
            for x in range(cx + 40, cx + 210):
                put(x, y, "water_liquid")
        for y in range(cy + 45, cy + 100):
            for x in range(cx + 40, cx + 210):
                put(x, y, "oil_liquid")
        for y in range(cy - 90, cy - 50):
            for x in range(cx + 95, cx + 155):
                put(x, y, "sand_powder")
    elif preset == 2:
        for y in range(height - 60, height - 6):
            for x in range(width):
                put(x, y, "soil_powder")
        for y in range(height - 84, height - 60):
            for x in range(40, width // 3):
                put(x, y, "water_liquid")
        for x in range(40, width - 40, 8):
            put(x, 24, "obsidian_solid")
            put(x, 23, "phosphor_visible_powder")
        for tx in (cx - 60, cx + 40):
            for y in range(height - 105, height - 60):
                put(tx, y, "log_solid", aux=240)
                put(tx + 1, y, "log_solid", aux=240)
    else:
        for y in range(cy - 120, cy - 60):
            for x in range(cx - 120, cx - 40):
                put(x, y, "iron_liquid", temp=1350.0)
        for y in range(cy - 20, cy + 4):
            for x in range(cx - 160, cx):
                put(x, y, "water_solid", temp=-18.0)
        for y in range(cy + 60, height - 6):
            for x in range(cx - 180, cx + 10):
                put(x, y, "water_liquid", temp=18.0)
        for y in range(cy - 8, cy + 8):
            for x in range(cx + 100, cx + 116):
                put(x, y, "vortex_heart_solid")
        for y in range(cy + 40, cy + 80):
            for x in range(cx + 60, cx + 160):
                put(x, y, "explosive_solid" if x < cx + 110 else "sand_powder")

    return grid


def main() -> None:
    parser = argparse.ArgumentParser(description="Dustwhisper GPU-Native Engine", add_help=False)
    parser.add_argument("--width", type=int, default=960, help="Viewport width in cells")
    parser.add_argument("--height", type=int, default=540, help="Viewport height in cells")
    parser.add_argument("--scale", type=int, default=2, help="Window pixel scale factor")
    parser.add_argument("--preset", type=int, default=1, choices=(1, 2, 3), help="Initial preset scene")
    parser.add_argument("--open-world", action="store_true", help="Enable infinite chunk-streamed open world (WASD pan)")
    args, remaining_argv = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining_argv]

    import moderngl_window as mglw

    class DustwhisperWindow(mglw.WindowConfig):
        gl_version = (4, 3)
        title = "Dustwhisper"
        window_size = (args.width * args.scale, args.height * args.scale)
        resizable = False
        vsync = False

        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.compiler = build_default_compiler()
            self.open_world = bool(args.open_world)
            if self.open_world:
                sim_w, sim_h = compute_sim_dimensions(args.width, args.height, apron_chunks=1)
                self.engine = DustwhisperEngine(self.ctx, sim_w, sim_h, self.compiler)
                self.streamer: OpenWorldStreamer | None = OpenWorldStreamer(self.engine, args.width, args.height)
                self.streamer.initialize_around(0.0, 0.0)
            else:
                self.engine = DustwhisperEngine(self.ctx, args.width, args.height, self.compiler)
                self.streamer = None
                self.load_preset(args.preset)

            self.brush_idx = 0
            self.brush_radius = 8
            self.left_down = False
            self.right_down = False
            self.pan_keys: set[str] = set()
            self.mouse_pos = (args.width // 2, args.height // 2)
            self._fps_t0 = time.perf_counter()
            self._fps_frames = 0

        def load_preset(self, preset_id: int) -> None:
            if self.streamer is not None:
                self.streamer.initialize_around(0.0, 0.0)
                return
            grid = build_preset_grid(args.width, args.height, self.compiler, preset_id)
            self.engine.load_cells(grid)

        def _screen_to_grid(self, x: int, y: int) -> tuple[int, int]:
            ww = max(1, int(getattr(self.wnd, "width", args.width * args.scale)))
            wh = max(1, int(getattr(self.wnd, "height", args.height * args.scale)))
            if self.streamer is not None:
                return self.streamer.screen_to_sim(x, y, ww, wh)
            gx = max(0, min(args.width - 1, int(x * args.width / ww)))
            gy = max(0, min(args.height - 1, int(y * args.height / wh)))
            return gx, gy

        def paint_at(self, gx: int, gy: int, *, erase: bool = False) -> None:
            r = self.brush_radius
            x0, x1 = max(0, gx - r), min(self.engine.width, gx + r + 1)
            y0, y1 = max(0, gy - r), min(self.engine.height, gy + r + 1)
            if x0 >= x1 or y0 >= y1:
                return

            patch = np.zeros((y1 - y0, x1 - x0, 2), dtype=np.uint32)
            if not erase:
                slug, _ = BRUSH_PALETTE[self.brush_idx]
                spec = self.compiler.materials_by_slug[slug]
                flags = CellFlag.HAS_CUSTOM_RULE if (spec.traits & Trait.HAS_CUSTOM_RULE) else CellFlag.NONE
                if spec.traits & Trait.BURNING:
                    flags |= CellFlag.BURNING
                tq = encode_temp(1350.0 if slug == "iron_liquid" else (500.0 if slug == "fire_powder" else 24.0))
                core = (
                    LIQUID_MASS_FULL
                    if spec.default_phase == Phase.LIQUID
                    else (SUPPORT_ANCHOR if spec.default_phase in (Phase.STATIC_SOLID, Phase.BIO_SOLID) else 0)
                )
                cx_w = pack_cell_x(spec.material_id, spec.default_phase, int(min(255, round(spec.base_integrity))), tq, flags)
                cy_w = pack_cell_y(core, 200, (gx * 37 + gy * 17) & 0xFF, 0)
                for py in range(y0, y1):
                    for px in range(x0, x1):
                        if (px - gx) ** 2 + (py - gy) ** 2 <= r * r:
                            patch[py - y0, px - x0, 0] = cx_w
                            patch[py - y0, px - x0, 1] = cy_w

            self.engine.write_logical_rect(x0, y0, patch)

        def on_key_event(self, key: Any, action: Any, modifiers: Any) -> None:
            keys = self.wnd.keys
            pan_map = {keys.W: "W", keys.S: "S", keys.A: "A", keys.D: "D", keys.UP: "W", keys.DOWN: "S", keys.LEFT: "A", keys.RIGHT: "D"}
            if key in pan_map:
                if action == keys.ACTION_PRESS:
                    self.pan_keys.add(pan_map[key])
                elif action == keys.ACTION_RELEASE:
                    self.pan_keys.discard(pan_map[key])
                return

            if action != keys.ACTION_PRESS:
                return
            num_keys = [keys.NUMBER_1, keys.NUMBER_2, keys.NUMBER_3, keys.NUMBER_4, keys.NUMBER_5,
                        keys.NUMBER_6, keys.NUMBER_7, keys.NUMBER_8, keys.NUMBER_9, keys.NUMBER_0]
            for idx, nk in enumerate(num_keys):
                if key == nk and idx < len(BRUSH_PALETTE):
                    self.brush_idx = idx
            if key == keys.F1:
                self.load_preset(1)
            elif key == keys.F2:
                self.load_preset(2)
            elif key == keys.F3:
                self.load_preset(3)
            elif key == keys.SPACE:
                self.engine.upload_force_sources([
                    ForceSource(float(self.mouse_pos[0]), float(self.mouse_pos[1]), 32.0, 24.0, ForceMode.RADIAL, 2)
                ])

        def on_mouse_position_event(self, x: int, y: int, dx: int, dy: int) -> None:
            self.mouse_pos = self._screen_to_grid(x, y)

        def on_mouse_press_event(self, x: int, y: int, button: int) -> None:
            self.mouse_pos = self._screen_to_grid(x, y)
            if button == 1:
                self.left_down = True
                self.paint_at(*self.mouse_pos, erase=False)
            elif button == 2:
                self.right_down = True
                self.paint_at(*self.mouse_pos, erase=True)

        def on_mouse_release_event(self, x: int, y: int, button: int) -> None:
            if button == 1:
                self.left_down = False
            elif button == 2:
                self.right_down = False

        def on_mouse_drag_event(self, x: int, y: int, dx: int, dy: int) -> None:
            self.mouse_pos = self._screen_to_grid(x, y)
            if self.left_down:
                self.paint_at(*self.mouse_pos, erase=False)
            elif self.right_down:
                self.paint_at(*self.mouse_pos, erase=True)

        def on_mouse_scroll_event(self, x_offset: float, y_offset: float) -> None:
            self.brush_radius = max(2, min(40, self.brush_radius + (2 if y_offset > 0 else -2)))

        def on_render(self, time_sec: float, frame_time: float) -> None:
            if self.streamer is not None and self.pan_keys:
                speed = 260.0 * max(0.001, min(0.05, frame_time))
                dx = (speed if "D" in self.pan_keys else 0.0) - (speed if "A" in self.pan_keys else 0.0)
                dy = (speed if "S" in self.pan_keys else 0.0) - (speed if "W" in self.pan_keys else 0.0)
                self.streamer.update_camera(self.streamer.cam_world_x + dx, self.streamer.cam_world_y + dy)

            if self.left_down:
                self.paint_at(*self.mouse_pos, erase=False)
            elif self.right_down:
                self.paint_at(*self.mouse_pos, erase=True)
            self.engine.step()
            self.ctx.screen.use()
            self.engine.render()

            self._fps_frames += 1
            now = time.perf_counter()
            if now - self._fps_t0 >= 0.5:
                fps = self._fps_frames / (now - self._fps_t0)
                _, mat_label = BRUSH_PALETTE[self.brush_idx]
                mode_tag = (
                    f"OpenWorld Cam=({int(self.streamer.cam_world_x)},{int(self.streamer.cam_world_y)}) "
                    f"Chunks={self.streamer.store.count()} Shifts={self.streamer.total_shifts} | WASD:Pan"
                    if self.streamer is not None
                    else "F1/F2/F3"
                )
                self.wnd.title = (
                    f"Dustwhisper ({args.width}x{args.height}) | "
                    f"{fps:.1f} FPS ({1000.0 / max(1e-3, fps):.2f} ms) | "
                    f"Brush[1-0]: {mat_label} | {mode_tag} | Blast:Space"
                )
                self._fps_t0 = now
                self._fps_frames = 0

    mglw.run_window_config(DustwhisperWindow)


if __name__ == "__main__":
    main()
