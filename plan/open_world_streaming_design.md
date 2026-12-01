# Dustwhisper v2 开放大世界架构设计：视窗移动、模拟区块切换与零卡顿流式管线

## 1. 复盘：为什么 v1（`oracle_game`）的大世界分页难以演进？

v1 尝试用 `RingPagingWindow` + `PageStripeUpdate` + `InMemoryPageStore` 解决大世界问题，但在架构层面存在三个结构性死结：

1. **多池状态碎片化**：v1 将状态拆分在 10+ 个独立求解器纹理/缓冲中（`cell_core`、`cell_aux`、`cell_vel`、`gas`、`heat`、`optics`、`island_id` 等），每次窗口平移都要触发 `page_stripes/normalize.comp` 归一化与多路同步回读，极易产生状态失配和掉帧。
2. **一维条带（Stripe）作为持久化键**：v1 按 `(axis, world_start, world_end, cross_world_start, cross_world_end)` 存条带。一旦相机沿对角线移动或在不同 Y 偏移下折返，历史条带的 `cross_world` 区间无法对齐，导致缓存失效或错位覆盖。
3. **全局连通分量 ID 与同步回读**：v1 的 23 轮 Union-Find 坍塌依赖全局 `island_id` 分配器，区块边界切换直接破坏连通性并触发重算；同时同步回读在部分驱动（如 NVIDIA EGL）上既阻塞管线又不稳定。

---

## 2. v2 的天然优势：为什么 v2 极度适合 GPU 原生大世界？

v2 的数据模型已经把 80% 的历史包袱彻底剥离：

| 数据层 | 分辨率 | 单 `256×256` 区块体积 | 是否需要持久化 |
| :--- | :---: | :---: | :--- |
| **`cells_a` (`rg32ui`)** | `1×` (`256×256`) | **512 KB**（LZ4 压缩后约 60–150 KB） | **是**（唯一权威源） |
| **`gas_conc[0..1]` + `env_th`** | `1/4×` (`64×64`) | **80 KB** | **可选**（默认可存；首次生成按生态群系初始化） |
| **`gas_flow`** | `1/4×` (`64×64`) | 32 KB | **否**（新区块清零，2–3 帧内在屏外自然重建） |
| **`liq_coarse`** | `1/8×` (`32×32`) | 8 KB | **否**（每帧由 `cells_a` 下采样 + SOR 重算） |
| **`support_coarse`** | `1/8×` (`32×32`) | 2 KB | **否**（切块时设 `terrain_dirty = True`，1 帧 4 pass JFA 重算） |
| **`light_dose`** | `1/2×` (`128×128`) | 128 KB | **否**（新区块清零，1–2 帧内在屏外 GI 重填） |

最关键的数学对齐：**选定标准区块尺寸 `CHUNK_SIZE = 256`（即 `256×256` cells）**。
`256` 同时被 v2 所有多尺度除数整除：`32`（LDS Tile）、`16`（半 Tile 偏移）、`8`（液体/支撑粗网格）、`4`（气体/温湿度网格）、`2`（光照半分辨率网格）——**零跨块对齐余数**。

---

## 3. 核心架构：三层解耦（视窗 ≠ 模拟环窗 ≠ 区块存储）

不要把“相机移动”与“GPU 纹理平移”绑成 1:1！拆分为三个严格解耦的矩形层：

```text
+-------------------------------------------------------------------+
|  Layer C: 世界区块存储 ChunkStore[(cx, cy)] (CPU RAM / 磁盘 / 过程生成) |
|                                                                   |
|    +-------------------------------------------------------+      |
|    |  Layer B: GPU 常驻模拟环窗 (Toroidal Ring Buffer)       |      |
|    |  例: 10×7 chunks = 2560×1792 (或 2048×1024 / 2560×1536) |      |
|    |  四周自带 >= 1 chunk (256px) 屏外护城河 (Apron)          |      |
|    |                                                       |      |
|    |        +-----------------------------------+          |      |
|    |        |  Layer A: 相机视窗 (Viewport)      |          |      |
|    |        |  例: 1920×1080 浮点平滑相机         |          |      |
|    |        +-----------------------------------+          |      |
|    +-------------------------------------------------------+      |
+-------------------------------------------------------------------+
```

### 3.1 Layer A：浮点平滑相机视窗（每帧零拷贝）
- 相机维护世界坐标 `cam_world_pos: (float, float)` 与缩放 `zoom`。
- `render_composite.frag` 接收 `u_cam_origin_in_sim`（相机左下/左上角相对模拟窗口原点的浮点偏移）、`u_ring_origin` 与 `u_sim_size`，直接将屏幕 UV 映射到模拟窗口的物理环形纹素。
- **结果**：玩家每帧丝滑移动、冲刺、缩放镜头时，GPU 端 **0 次纹理拷贝、0 次 CPU 交互**。

### 3.2 Layer B：GPU 环形常驻模拟窗（Toroidal Ring Buffer，零拷贝平移）
- 模拟窗原点 `sim_origin = (origin_cx * 256, origin_cy * 256)` 严格按 `256` 量子化对齐。
- 物理纹理内部维护环形偏移 `ring_origin = (ring_cx * 256, ring_cy * 256) % sim_size`。
- **迟滞切换（Hysteresis）**：仅当相机中心偏离模拟窗中心超过 `>= 0.5 ~ 0.75 chunk`（约 `128–192 px`）时，才触发一次 `±1 chunk` 的平移。玩家在区块交界处反复横跳时**完全不会抖动换入换出**。
- **所有 Shader 保持逻辑坐标，仅读写入口做环形映射**：
  在 `_common.comp` 增加 2 行辅助函数：
  ```glsl
  ivec2 sim_to_ring(ivec2 p, ivec2 ring_origin, ivec2 sim_size) {
      ivec2 r = p + ring_origin;
      if (r.x >= sim_size.x) r.x -= sim_size.x;
      if (r.y >= sim_size.y) r.y -= sim_size.y;
      return r;
  }
  ```
  - **严格杜绝“甜甜圈穿帮”**：所有计算着色器（`motion_lds`、`reactions_lds`、`gas_env_step`、`optics_gi`、`liquid_coarse_sor`、`support_coarse_jfa`）依然在逻辑坐标 `p ∈ [0, sim_size)` 内执行边界检查（越界视为不透水实心边界）。
  - 仅在最终 `imageLoad` / `imageStore` 时把合法逻辑坐标 `p` 映射为 `sim_to_ring(p, u_ring_origin, u_sim_size)`（粗网格对应 `u_ring_origin / DIV`）。
  - **收益**：`32×32` LDS 分块、`(0,0) ↔ (16,16)` 半格偏移、守恒液体、RK2 气体、JFA 支撑的数学逻辑 **100% 不变**，且窗口平移时 **无需搬运任何已有显存数据**！

### 3.3 Layer C：规范二维区块存储 `ChunkStore[(cx, cy)]`
- 彻底抛弃 v1 的一维 Stripe 键，统一以二维整数区块坐标 `(cx, cy)` 作为唯一主键。
- 每个 `ChunkRecord` 包含：
  - `cells`: `256×256×2 uint32`（512 KB，冷区块后台 LZ4 压缩后驻留内存或落盘 SQLite/Region 文件）
  - `gas_env`（可选）: `64×64` 气体浓度与温湿度（80 KB）
  - `version / last_tick`: 用于大世界离线轻量结算（如火焰熄灭、植物缓慢生长）
- 无论窗口水平移动、垂直移动还是对角线同时移动，换出集合都是 `old_chunks - new_chunks`，换入集合都是 `new_chunks - old_chunks`——**彻底消除对角线错位 Bug**。

---

## 4. 零卡顿异步流式换入换出（PBO 双缓冲 + 预取）

一次平移 1 个水平区块（以 `10×7` 模拟窗为例）仅涉及 7 个 `256×256` 区块（`7 × 512 KB = 3.5 MB`）。为了做到 **0 ms 主线程卡顿**：

1. **提前预取（Predictive Prefetch）**：
   - 当相机偏离模拟窗中心达到 `0.25 chunk`（早于触发切换的 `0.75 chunk`）时，后台 Worker 线程就提前把前方一列区块从磁盘解压或过程生成好，并写入映射好的 `GL_PIXEL_UNPACK_BUFFER`（上传 PBO）。
2. **换出与换入的严格 GPU 命令序（零 `glFinish`）**：
   在触发 `sim_origin` 平移的那一帧开头（`step()` 之前）：
   - **Step 1（异步回读换出块）**：对每个被淘汰的 `(cx, cy)`，绑定一个空闲的 `GL_PIXEL_PACK_BUFFER`（下载 PBO），发起非阻塞 `glGetTextureSubImage` / `glReadPixels` 将其环形槽位拷入 PBO，并插入 `glFenceSync`。**不等待！**
   - **Step 2（就地覆盖换入块）**：更新 `sim_origin` 和 `ring_origin`，立即从已预热好的 `GL_PIXEL_UNPACK_BUFFER` 调用 `glTexSubImage2D` 写入同一组环形槽位。OpenGL 驱动保证流内顺序：Step 1 的显存读一定在 Step 2 覆盖之前完成，CPU 端零阻塞。
   - **Step 3（派生场局部清零）**：仅对新写入的环形槽位清零 `gas_flow`、`liq_coarse`、`light_dose`，并将 `terrain_dirty = True`（下一帧自动跑 4 pass `1/8×` JFA 支撑，耗时 `< 0.1 ms`）。
   - **Step 4（2 帧后回收 PBO）**：每帧开头轮询已完成 Fence 的下载 PBO，把旧区块字节异步交给后台 Worker 压缩入库。

---

## 5. 必须处理的 4 个大世界物理边界难题

1. **粒子与力场的坐标重基准（Rebasing）**：
   - `ActiveParticles` 的 `pos` 保持为**模拟窗局部浮点坐标 `[0, sim_size)`**，避免大世界坐标超过 `10^6` 后 `float32` 亚像素精度崩塌。
   - 窗口平移 `delta_cells = (dcx * 256, dcy * 256)` 的那一帧，向 `particles_step.comp` 传入 `u_shift_delta = vec2(delta_cells)`，每个粒子自动执行 `pos -= u_shift_delta`。
   - 移出 `[0, sim_size)` 的粒子：普通碎屑/火花直接丢弃；若带有持久化标志（如重要法术投射物），可在换出前强制降落或转入区块实体表。`force_sources`（最多 64 个）在 CPU 端同步减去 `delta_cells`。
2. **结构支撑的“地平线假坍塌”防护**：
   - 如果一座山脉或桥梁延伸到模拟窗之外，其远端桥墩尚未加载，直接按空地算会导致桥面从屏幕外开始连锁崩塌。
   - **解法**：在 `support_coarse_jfa.comp` 的初始化步（`u_stride == 0`）中，凡位于模拟窗最外圈（1 个粗网格边界）的 `STATIC_SOLID / BIO_SOLID`，自动赋予临时边界锚点 `SUPPORT_ANCHOR`。配合 256px 屏外护城河，屏幕内看到的真实悬空桥会正常坍塌，而延伸出世界视界的地形不会误塌。
3. **液体的“视界边缘漏水”防护**：
   - 模拟窗最外圈外侧一律视为不透水硬边界，液体不会在视界边缘凭空流失；由于屏外有 256px 护城河，玩家永远看不到这条隐形边界。
4. **大模拟窗的性能守恒（Active Chunk / Tile 休眠）**：
   - 当模拟窗从 `1920×1080` 扩大到 `2560×1792`（面积约 `2.2×`）时，全屏无差别跑 `motion_lds` 与 `reactions_lds` 会增加带宽。
   - **解法**：为每个 `32×32` LDS Tile 维护 1 个 `uint8` 活跃计数器（`80×56 = 4480` 字节，微不足道）：当 Tile 内有粒子写入、液体流动、燃烧或笔刷/法术命中时置为 `4`（同时唤醒 8 邻域），否则每帧递减至 `0` 进入休眠，Shader 开头 1 条分支直接 `return`。静态地形与静止屏外区域几乎零开销，确保 `1080p + 256px 护城河` 稳定 60 FPS。

---

## 6. 建议的落地实施顺序（增量迭代，每步可单测验证）

1. **Phase 1（环形寻址抽象）**：在 `_common.comp` 与全部 8 个计算着色器 + `render_composite.frag` 加入 `u_ring_origin` 与 `u_cam_rect`，保持 `sim_size == viewport` 验证全部 25 个现有测试 100% 通过。
2. **Phase 2（相机与模拟窗解耦）**：在 `demo.py` 中启用 `WASD`/中键拖拽平滑移动相机，`sim_size` 设为 `viewport + 512`，实现 `ChunkStore` 内存字典 + 同步 `TexSubImage` 切换，验证穿越区块时流体/植物/光照无缝衔接、质量严格守恒。
3. **Phase 3（异步 PBO 流式 + 过程地形生成）**：接入双缓冲 PBO 异步换出与预取 Worker，接入 2D Perlin/Simplex 洞穴/地表生成器与磁盘区域存储。
4. **Phase 4（Tile 休眠与大世界实体/法术锚点集成）**：加入 `32×32` Tile 活跃掩码，并让 `WorldSemanticSnapshot` 按相机局部 `3×3` 区块直接采样。
