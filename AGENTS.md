# Project Instructions

- Do not reduce simulation density, resolution, active region size, solver coverage, realtime budget thresholds, visual fidelity, or configured behavior to claim a performance win.
- Performance target: `1920x1080` simulation viewport sustaining `60 FPS` on the GPU-native `DustwhisperEngine` path (`dustwhisper/engine.py`) with zero per-frame CPU readbacks.
- Performance work must start from pass-level profiling evidence and optimize the measured hot passes directly. Do not skip solver stages or lower configuration as a substitute for optimization.
- Do not write benchmark artifacts, timing outputs, or temporary work files to `/tmp`. Use the project-local `./tmp/` directory for temporary output.

# Architecture & Specifications

- Engine specification: `plan/v2_architecture_spec.md` (GPU-native 64-bit `rg32ui` grid, tile-shifted `32x32` LDS sub-stepping, `ActiveParticles` SSBO, `1/8x` coarse liquid SOR & support JFA, `1/4x` RK2 gas/wind, `1/2x` 4-channel GI optics, two-tier reactions, and `SpellMaterialCompiler`).
- Gameplay specification: `plan/game_plan.md`.
- Open-world streaming blueprint: `plan/open_world_streaming_design.md`.

# Tooling

- Interactive app: `uv run dustwhisper` or `python -m dustwhisper --width 960 --height 540 --scale 2 --preset 1`.
- Lint/format: `ruff check` and `ruff format` (config in `pyproject.toml`, line-length 100, rules F+I). Keep them clean.
- Tests: `pytest` (config in `pyproject.toml`). GPU-dependent tests run on hardware OpenGL 4.3+ or Mesa `llvmpipe` EGL (`tests/test_gpu_llvmpipe.py`) and skip cleanly if no GL 4.3+ context is available.
- Shader integrity: `python scripts/verify_shaders.py` validates every `dustwhisper/shaders/*.{comp,vert,frag}` entry point after `// #include` expansion using `glslangValidator`.
- Benchmark: `python scripts/benchmark_engine.py --width 1920 --height 1080 --frames 120` measures steady-state GPU frame times.
