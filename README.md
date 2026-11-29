# CrossRender

基于 `wgpu` 的多平台实时渲染引擎内核。一个平台无关的渲染核心，加上若干只负责「创建 surface + 驱动帧循环」的平台壳。

MMD（PMX / VMD）是第一个完整接入的格式与着色模型；它的专有逻辑已剥离到独立的 `mmd` crate，内核只认识「网格 + 材质 + 着色模型 + pass」，换模型格式或换着色风格不需要改渲染代码。

当前版本：workspace `0.1.0`，最近发布 tag `v0.10.0`。

---

## 状态一览

| 能力 | 状态 | 说明 |
|---|---|---|
| 网格装载（OBJ / glTF / GLB） | ✅ | `import::ImportRegistry` 按扩展名分发 |
| PMX 装载 | ✅ | 独立 `mmd` crate：几何、材质、骨骼、贴图路径 |
| VMD 动画 | ⚠️ | 能解析能播；秒→帧按 `AnimationClip.frame_rate`（VMD 取 30）换算，`Loop`（默认）循环、`Once` 停在末帧；关键帧之间仍是线性插值，贝塞尔未生效 |
| 骨骼蒙皮 | ✅ | CPU 算矩阵 + storage buffer，最多 4 权重 |
| Toon 明暗 | ⚠️ | `mmd` crate 的 toon 后端：ramp 查表 + 逐贴图轴向检测 + Clamp 采样；已接阴影图，但阴影是整体乘在颜色上，不参与 ramp 取样坐标 |
| 描边 | ✅ | 独立 pass，`cull Front`，跳过透明材质 |
| Sphere map | ⚠️ | 相机空间反射已修；采样器与 ramp 共用 Clamp，轮廓边缘会糊 |
| 高光 | ⚠️ | 有强度门控与指数钳制；不参与 ramp 调制；已衰减进阴影 |
| 深度预通道 | ✅ | 仅在有描边的场景构建 |
| 半透明 | ⚠️ | 仅按材质组质心从远到近排序 |
| 离屏渲染 | ✅ | 场景画到 `scene_color`，再由全屏三角形 blit 到 surface |
| MSAA | ⚠️ | 只在 HDR 场景目标上开：按 `Rgba16Float` 的采样特性取 4x→2x→单采样，深度附件跟不上就整体退回 1；blit 到 surface 仍是单采样 |
| 阴影图 | ⚠️ | 单级 1024 `Depth32Float`，比较采样 + 法线偏移，只有第一盏灯投影、只有不透明分组进阴影图；硬边、无 PCF、无级联 |
| 受光着色（内核） | ✅ | 内置 `lit` 后端：半兰伯特 + 阴影图，环境光与方向光分开算，供内核自己验收阴影 |
| 后处理 | ✅ | HDR 中间目标 `Rgba16Float` + tonemap pass（`None` / `Reinhard` / `ACES` + 曝光）；默认 `None`，与旧的 8 位直出画面等价 |
| 多模型 / 多实例 | ✅ | `GpuMesh` 资源 + `Instance` 实例，每实例自带 model 矩阵；同模多实例共享几何 |
| 场景图 / 父子层级 | ⚠️ | `node::NodeTree`：单次前向遍历算世界变换。只能往已有节点下挂新节点，不支持换父级 |
| 光源列表 | ⚠️ | 最多 4 盏方向光；第一盏决定 toon 色阶轴与阴影方向，其余只叠颜色 |
| 视锥剔除 | ✅ | 实例 AABB × 6 个视锥平面；透明分组复用同一份可见性结果 |
| 材质变体 | ✅ | 逐材质 `Cull`：`None`（双面）/ `Back`（闭合网格）。PMX 按 `flags & 0x01` 分流，双面材质同时不画描边壳 |
| 贴图 mipmap | ✅ | 漫反射贴图上传时生成完整 mip 链，2×2 盒式滤波在线性空间做（sRGB 解码→平均→编码）；ramp / 渐变查找表保持单层，避免污染采样 |
| 贴图块压缩 | ⚠️ | 设备支持 BC 时，不透明且尺寸是 4 的整数倍的贴图走 BC1（带 mip 链）；带 alpha 或非 4 倍数回退 `Rgba8UnormSrgb`；BC7 未做 |
| 贴图并行装载 | ⚠️ | 解码 / mip 生成 / BC1 编码按贴图分给 `available_parallelism()` 个工作线程，主线程只做上传；**启动仍然阻塞**等全部贴图就绪，没有占位贴图与流式替换 |
| 无头渲染 | ✅ | `Renderer::new_headless` + `render_offscreen`，不需要窗口与交换链 |
| 画面读回 / 截图 | ✅ | `read_scene_rgba` 返回 RGBA8，`capture_png` 直接落盘 |
| 画面回归测试 | ✅ | `tests/golden.rs`，基线图在 `tests/golden/` |
| GPU 帧计时 | ⚠️ | 时间戳查询路径已就绪；本机驱动读回恒为 0，按「不可用」上报 |

---

## 平台

| 平台 | 后端 | 入口 crate | 验证状态 |
|---|---|---|---|
| Windows 桌面 | Vulkan（强制） | `app-desktop` | **已在本机验证** |
| Linux 桌面 | Vulkan | `app-desktop` | 代码可用，未验证 |
| Web (wasm32) | WebGPU | `app-web` | 仅渲染内置三角形，未验证 |
| Android | Vulkan / GLES | `app-android` | 缺 `settings.gradle`、wrapper 与 app 模块 |
| iOS / macOS | Metal | `app-apple` | 不成立：`winit` 无 iOS 后端，构建脚本只是把 `main.rs` 交给 xcodebuild |

---

## 快速开始

前置：Rust **1.89+**（toolchain 由 `rust-version` 约束），Windows 桌面需要支持 Vulkan 1.1 以上的驱动。

```bash
# 默认：内置三角形
cargo run -p app-desktop

# 指定模型（也可用 MODEL_PATH 环境变量）
cargo run -p app-desktop -- models/test_cube_stack.obj

# 指定模型 + 动作（也可用 VMD_PATH）
cargo run -p app-desktop -- path/to/model.pmx path/to/motion.vmd

# 渲染固定帧数后退出，适合脚本与回归
MAX_FRAMES=5 cargo run -p app-desktop -- models/test_cube.obj

# 跑完顺便存一张截图
MAX_FRAMES=5 CROSS_RENDER_CAPTURE=target/frame.png cargo run -p app-desktop -- models/test_cube_stack.obj
```

> Windows PowerShell 用 `$env:MAX_FRAMES='5'` 这类写法设置变量，`A=1 cmd` 的语法只在 bash 里成立。

典型输出：

```text
Model: test_cube_stack (72 vertices, 36 triangles, 1 materials, 0 textures, 0 bones)
Overlay: FPS
Backend: Vulkan
Adapter: AMD Radeon RX 5700 XT
Window: 800x600
rendered 5 frames
```

> 若本地 `~/.cargo/config.toml` 里配了 `rustc-wrapper = "sccache"` 但机器上没装 sccache，构建会报 `program not found`。临时清空即可：`RUSTC_WRAPPER= CARGO_BUILD_RUSTC_WRAPPER= cargo build`。

测试分两步跑，内核与插件各测各的：

```bash
cargo test -p renderer-core    # 内核，72 个：不含任何 MMD 依赖
cargo test -p mmd              # 插件，10 个：PMX/VMD 解析、toon 表与后端
```

内核的依赖图里没有 `mmd`（`cargo tree -p renderer-core -e normal,dev,build` 里搜不到它），所以内核的用例不会因为插件改动而红，插件坏了也不会拖住内核的门禁。内核这一侧覆盖 OBJ/glTF 解析、内置网格、骨骼蒙皮、相机、FPS 统计、节点树、光源列表、视锥剔除、阴影图、画面回读与像素封装、黄金图回归、GPU 计时契约，以及一个 Vulkan 适配器冒烟测试；PMX/VMD 与 toon 的用例都在 `mmd` 里。

### 验证与回归

一个命令跑完格式、lint、构建、分层约束、内核测试、插件测试：

```powershell
pwsh -File scripts/check.ps1              # 全部
pwsh -File scripts/check.ps1 -SkipTests   # 没有 GPU 的机器上跳过画面测试
pwsh -File scripts/check.ps1 -UpdateGolden  # 改了内核着色后重生成基线图
```

| 手段 | 命令 | 判据 |
|---|---|---|
| 格式 | `cargo fmt --all --check` | 有差异即失败 |
| Lint | `cargo clippy --workspace --all-targets -- -D warnings` | 任何 warning 即失败 |
| 构建 | `cargo build --workspace` | — |
| 分层约束 | `cargo tree -p renderer-core -e normal,dev,build` | 依赖图里出现 `mmd` 即失败 |
| 内核测试 | `cargo test -p renderer-core` | 72 个测试 |
| 插件测试 | `cargo test -p mmd` | 10 个测试 |
| 多实例 | `cargo test -p renderer-core --test scene` | 加实例/加网格后画面必须多出内容，错下标必须报错，父节点移动必须带动子实例，视锥外实例必须被剔除且画面逐像素不变 |
| 阴影图 | `cargo test -p renderer-core --test shadow` | 光源 pass 必须往深度图里写进纹素；受光后端画墙 + 立方体时，墙上至少 150 个像素要比"只有墙"暗 20 以上 |
| 画面回归 | `cargo test -p renderer-core --test golden` | 平均通道差 ≤ 3，且单像素差 > 8 的占比 ≤ 1% |

黄金图的基线是仓库里提交的 PNG（`tests/golden/`），由无头渲染生成：320×240、默认轨道相机再偏转成三分之四视角。改了着色确实该变画面时，用 `-UpdateGolden` 重生成，并把新图和代码一起提交、在提交信息里写清为什么变。

内核的画面验收只看 OBJ 黄金图与 `renderer-core` 自己的集成测试；PMX 截图属于 `mmd` 与 app 层的验收，不参与内核的门禁。

---

## 操作

| 输入 | 行为 |
|---|---|
| 左键拖拽 | 绕模型旋转 |
| 右键 / 中键拖拽 | 平移视口 |
| 滚轮 | 拉近 / 推远 |
| `R` | 复位相机 |
| `Esc` | 退出 |

交互模式按 `16.667 ms` 截止时间对齐，目标 60 fps；`MAX_FRAMES` 模式下不限速，用于跑帧与测耗时。截止时间按「上一个目标时刻 + 间隔」推进，不按「这一帧跑完的时刻 + 间隔」——后者会把渲染耗时叠到等待上，实测只有 44 fps 左右。`RUST_LOG=app=debug` 会打印每帧间隔，可用来核对节奏。

---

## 环境变量

| 变量 | 作用 |
|---|---|
| `MODEL_PATH` | 模型路径（等价于第一个命令行参数） |
| `VMD_PATH` | 动作路径（等价于第二个命令行参数） |
| `MAX_FRAMES` | 渲染 N 帧后自动退出；旧名 `TRIANGLE_MAX_FRAMES` 仍兼容 |
| `FONT_PATH` | FPS 叠加使用的 OpenType 字体 |
| `CROSS_RENDER_FPS=0` | 关闭 FPS 叠加 |
| `CROSS_RENDER_CAPTURE` | 跑完 `MAX_FRAMES` 后把帧存成 PNG 到该路径 |
| `CROSS_RENDER_GPU_TIME` | 跑完打印一次 GPU 帧耗时；驱动没有可用时钟时打印 `unavailable` |

`VMD_PATH` 不要设成空串——空串会被当成路径，报 `os error 3`。

---

## 模型与动画

| 格式 | 装载 | 支持内容 | 限制 |
|---|---|---|---|
| `.obj` | 内核 | `v` / `vt` / `vn` / `f`，多边形自动三角化 | 忽略 `mtl` 与 `usemtl`，无贴图 |
| `.gltf` / `.glb` | 内核 | 网格、索引、顶点法线 | 无材质与贴图 |
| `.pmx` | `mmd` crate | 几何、材质、贴图、骨骼、toon 索引 | 表情、刚体、IK 未实现 |
| `.vmd` | `mmd` crate | 骨骼旋转 / 平移轨道 | 2× 速、不循环、无混合 |

仓库内自带的测试模型：

| 文件 | 规模 | 用途 |
|---|---|---|
| `models/test_cube.obj` | 24 顶点 / 12 三角形 | 每面独立法线 + 完整 0..1 UV，验证朝向与 UV |
| `models/test_cube_stack.obj` | 72 顶点 / 36 三角形 | 三个互相穿插的立方体，验证深度、遮挡与描边壳 |
| `models/cube.obj` | 8 顶点 / 12 三角形 | 极简立方体，验证装载链路 |
| `models/triangle.gltf`、`models/triangle.pmx` | 单三角形 | 各格式的最小冒烟样例 |

`models/56e/`（MMD 测试模型与贴图）和 `models/M.obj`、`models/a.obj` 等大素材因体积与版权不入库。

---

## 项目结构

| crate | 职责 | 关键文件 |
|---|---|---|
| `renderer-core` | 平台无关内核：设备、surface、场景、管线、材质、pass、帧呈现 | `gpu.rs`、`renderer/`（`mod` / `encode` / `readback`）、`scene.rs`、`pass.rs`、`pipeline.rs`、`material.rs`、`frame.rs`、`tonemap.rs`、`model/texture/`（`mod` / `mips` / `upload`）、`model/bc1.rs`、`animation/mod.rs`、`renderer_helpers.rs` |
| `mmd` | MMD 资源层：PMX / VMD 解析 + toon 着色后端 | `pmx.rs`、`vmd.rs`、`toon.rs` |
| `app-desktop` | `winit` 窗口、输入、帧循环 | `main.rs` |
| `app-web` | wasm32 + canvas | `lib.rs` |
| `app-android` | `android_main` 入口 | `lib.rs` |
| `app-apple` | Apple 平台脚手架 | `main.rs` |

依赖方向单向：`app-* → renderer-core`，`mmd → renderer-core`，内核不反向依赖任何格式。

模块职责、目录约定与「新代码该放哪儿」的规则见 [`docs/STRUCTURE.md`](docs/STRUCTURE.md)；本文只讲能力与验收。

关键版本：`wgpu 30.0.2`、`winit 0.30.13`、`glyphon 0.12`（依赖 `cosmic-text 0.19`）、`glam 0.29`。

---

## 渲染管线

一帧的流程：

1. **CPU 准备**：对每个实例——绑定了动画的采样姿态并算骨骼矩阵（622 骨约 40 KB）→ 写入该实例的每对象 uniform（MVP / model，相机位置与光照全帧共享）→ 透明分组跨实例按距相机的距离从远到近排一遍。
2. **场景 pass**（颜色目标是离屏 HDR 目标 `Rgba16Float`；开了 MSAA 时先画进多采样附件，pass 结束后 resolve 成单采样浮点纹理）：
   - `depth-prepass`：只在场景存在描边材质时构建。写深度、不写颜色，`Less`。
   - `outline`：`cull Front`，只测不写深度。跳过半透明材质。
   - `opaque`：有 prepass 时只测不写；没有 prepass 时自己写深度（`Less`）。
   - `transparent`：`ALPHA_BLENDING`，按上一步排好的 (实例, 分组) 顺序绘制。
   - FPS 叠加：`glyphon`，在同一个 pass 末尾用 `depth Always` 绘制。
   每个实例绘制前换一次 group 0（它自己的 uniform 与骨骼）与顶点/索引绑定，材质分组仍按 group 1 逐段切换。
3. **tonemap pass**：全屏三角形把 HDR 目标映射进 8 位 sRGB 的呈现目标——曝光 × 曲线（`None` / `Reinhard` / `ACES`），线性→sRGB 的编码交给目标格式。
4. **blit pass**：全屏三角形把呈现目标搬到 surface，1:1 采样，视觉结果与直画表面一致。

有窗口与无头两条路径共用同一段场景编码：`prepare_frame`（FPS 文本、动画姿态、uniforms、tonemap 参数）→ `encode_scene` → `encode_tonemap` → 有 surface 时再 `encode_blit`。无头模式停在 tonemap 之后的呈现目标上（`scene_color`），等回读；`capture_png` 就是"渲染一帧 → 读回 → 写盘"，`read_scene_rgba` 读呈现目标、`read_hdr_rgba` 读 tonemap 之前的浮点结果。

pass 的顺序、管线 key 和绘制范围由 `pass::ScenePasses` 描述，`render_frame` 只做分发；新增一个 pass 是在计划里插一条，而不是改动帧函数内部。

绑定布局：

| 组 | 内容 | 归属 |
|---|---|---|
| `group 0` | 每对象 uniform（MVP / model，208 B）+ 骨骼矩阵 storage buffer | 每个实例一份 |
| `group 1` | 材质 uniform（80 B）+ diffuse 贴图/采样器（Repeat+Linear）+ extra0 / extra1 两个后端专用槽 + shading 采样器（Clamp+Linear） | 每份网格资源一份 |

顶点格式 76 字节：`position` / `normal` / `color` / `uv` + 4×`u32` 骨骼索引 + 4×`f32` 权重。顶点与索引 buffer 属于 `GpuMesh`，同模多实例共用。

---

## 着色与材质

以下 Toon / 高光 / Sphere map 都是 `mmd` crate 的 toon 后端（`mmd/src/toon.wgsl`）实现的着色效果，内核不持有这些逻辑。

**Toon 斜坡**：toon 图是明暗查找表，不是可平铺纹理。

- 采样坐标 `t = clamp(N·L * 0.5 + 0.5, 0, 1)`（半兰伯特）。
- 贴图的渐变轴与亮端位置在 CPU 侧用 16×16 降采样网格检测，编码成 4 种轴向，随 `ambient.w` 传给 shader。
- 采样器固定 `ClampToEdge`——用 Repeat 时端点会回卷，白端会串进暗部。
- 颜色计算是纯乘法：`base * ramp`。亮部白 → 保持原色，暗部影色 → 乘上影色，色阶数量决定阴影硬度。

**高光**：`specular_strength > 0` 才计算，指数钳制在 `[1, 100]`，与半程向量求幂后加到颜色上，出口统一 `clamp(0, 1)`。

**Sphere map**：法线转到相机空间，对视线方向 `(0,0,-1)` 求反射，`uv = (r.x*0.5+0.5, 0.5-r.y*0.5)`。模式 1 乘算、模式 2 加算。

**着色扩展槽**：`MaterialProfile.shading` 是 `Option<Box<dyn ShadingData>>`，`None` 表示无光照。内核内置两个后端：`Unlit`（贴图 × 顶点色 × 漫反射）与 `lit`（半兰伯特 + 阴影图，环境光与方向光分开算）；toon 由 `mmd` crate 以插件形式提供——`mmd::toon::ToonParams` 实现 `ShadingData`，`mmd::toon::ToonBackend` 实现 `ShadingBackend` 并注册进 `ShadingRegistry`。PMX 的 `toon_reference`、索引 `-1`、内置表回落到这些约定由 `mmd::pmx::toon_params` 翻译，内核代码里不出现 MMD 的名字。

`lit` 存在的意义是可自证：内核要验收 shadow map，就得有一个自己会采样阴影图的着色后端，否则阴影对不对只能靠插件的截图肉眼确认。它的画面基线是 `tests/golden/test_wall_shadow.png`，数值判据在 `tests/shadow.rs`。

**贴图表**：`TextureTable` 只持有模型漫反射贴图与一张白色兜底；ramp 这类着色专用查找表由各后端在构建材质绑定时自己准备。

**mip 链**：漫反射贴图上传时逐层生成到 1×1（层数 = `log2(最长边)+1`）。盒式滤波在**线性空间**做：先把 sRGB 像素解码成线性值求平均，再编码回去——直接在编码值上平均会让高对比区域的 mip 偏暗（2×2 黑白块会得到 128 而不是 188）。编码走 64K 项 LUT（`OnceLock`）而不是逐像素 `powf`。渐变 / 查找表贴图不能带 mip：ramp 靠 UV 取一次，mip 会按导数选层，取样值就不再是"色阶"。

**块压缩**：设备启用 `TEXTURE_COMPRESSION_BC` 时（`GpuContext` 在拿到适配器后按能力申请），不透明贴图走 `Bc1RgbaUnormSrgb`。编码器在 `model::bc1`：4×4 块取每通道 min/max 作 RGB565 端点、逐像素选最近色，纯 CPU、可单测。两条硬约束：尺寸必须是 4 的整数倍（否则回退 `Rgba8UnormSrgb`），mip 链只能缩到"还是 4 倍数"的那一层（块压缩纹理补边会改变 UV 取到的像素）。`Renderer::texture_memory_bytes()` / `compressed_texture_count()` 报告实际占用，桌面端启动时打印一行 `Textures: 11 compressed of 14, 23.9 MiB`。

**并行装载**：解码、mip 生成、BC1 编码是纯 CPU 活，`load_textures` 起 `available_parallelism()` 个工作线程，用原子下标领路径，结果经 `sync_channel(2×线程数)` 回到主线程边收边传——主线程只建纹理和 `write_texture`，不把整套贴图攒在内存里。落 GPU 的顺序由路径下标决定，所以并行与否画面逐像素相同（实测 0 像素差）。`tests/textures.rs` 锁的是"上传后那张纹理"的格式、尺寸、mip 层数、兜底行为与显存账。

**描边**：沿蒙皮后的法线外扩出壳，宽度 = `0.012 × 材质 edge_scale`（CPU 侧算好绝对值），`cull Front` 只留背面壳，深度由 prepass 提供。

**材质变体**：`MaterialProfile.cull` 只有两态——`None` 双面、`Back` 剔除背面，默认 `None`（改默认会静默改变历史画面）。`ScenePasses` 为「每个后端 × 两种剔除」预建管线，绘制时按 `mesh.material_cull(group.material_index)` 现取，换材质只换管线、不重建。PMX 的 `flags & 0x01` 翻成 `Cull::None`，其余为 `Cull::Back`；双面材质同时不生成描边壳——“外扩 + 只留背面”对没有体积的薄片不成立，壳会盖在片上变成一团黑。

---

## 帧图与色调映射

场景不再直接画到 surface 格式的 8 位目标，而是画进 `Rgba16Float` 中间目标：着色结果按真实辐射值保留，超过 1 的部分不再被截断。取显示值只有一处——`tonemap` pass，参数是一个 16 字节 uniform（曝光 + 模式），改参数不重建管线。

| 模式 | 公式 | 用途 |
|---|---|---|
| `None`（默认） | `clamp(exposure * c, 0, 1)` | 与旧路径等价，toon 平涂不被压灰 |
| `Reinhard` | `c / (1 + c)` | 单调、不过曝，但中高调整体压暗，红色会明显变闷 |
| `ACES` | Narkowicz 2015 拟合 | 高光滚降更陡、暗部略抬，适合有强光斑的场景 |

同一个 HDR 像素（线性 4.0）在三条曲线上的落点：`None` = 255、`ACES` ≈ 252、`Reinhard` ≈ 231（sRGB）。数值判据在 `tests/tonemap.rs`，三条都锁了理论值，且要求 `None ≥ ACES > Reinhard`。

桌面端用环境变量切换：`CROSS_RENDER_TONEMAP=none|reinhard|aces`、`CROSS_RENDER_EXPOSURE=1.5`；默认是 `none` + 曝光 1.0，所以旧截图逐像素不变（黄金图实测平均差 0.00、0% 像素越界）。

---

## 已知限制

1. 关键帧之间是线性插值，VMD 的贝塞尔控制点读进来但不生效；`Loop` 用末帧号取模，首尾帧不重叠时会有一次跳变。
2. 光照只有方向光，最多 4 盏（uniform 里的定长数组）；第 0 盏决定 toon 色阶轴、高光与阴影方向，其余只叠颜色，没有逐光衰减，也不投影。
3. 阴影只有单级：1024 深度图、一盏灯、只覆盖不透明分组；硬边（比较采样线性过滤，无 PCF）、无级联、透明材质只采样不投影。toon 侧的阴影是整体乘在最终颜色上，不参与 ramp 取样坐标，所以观感是"压暗"而不是"落到影色端"。
4. 颜色空间规则仍不完整：贴图按 sRGB 解码、材质色与顶点色当线性值直接用；场景是线性 HDR（`Rgba16Float`），sRGB 编码只发生在 tonemap 的输出目标上，中间没有逐材质的色彩管理。
5. 贴图的解码 / mip / BC1 编码已分给工作线程，但装载仍是阻塞的：主线程在 `load_textures` 里等所有贴图就绪才开始渲染，没有占位贴图、没有流式替换，也没有 loading UI。本机 14 张（有效 13 张、41.8M 像素）贴图段 debug 3.9 秒 / release 0.23 秒，整次运行（5 帧 + 截图）debug 7.9 秒 / release 2.0 秒。
6. MSAA 只在场景目标上开（4x→2x→关，由 HDR 格式的采样特性决定）；blit 到 surface 仍是单采样，不改变最终呈现的采样数。
7. 每个实例一份 uniform buffer 与一个 group 0 绑定；实例上千时这部分开销随实例数线性增长，下一步是把每对象数据并进一张 storage buffer，用索引或动态 offset 取。
8. 每个材质一个 uniform buffer 与一个 bind group，材质数量上升后绑定开销线性增长。
9. 剔除是逐材质的二值开关，没有逐三角形的绕序归一。实测本机 PMX 模型 54 个材质、85907 个三角形里 413 个（0.5%）三角形几何法线与顶点法线反向，单材质最高 95.6% 同向；这些“孤立反三角”在 `Cull::Back` 下会被剔除，薄片材质靠 `flags & 0x01` 走 `Cull::None` 兜住，但导入器不保证任意 PMX 的绕序都与 CCW 约定一致。
10. Web / Android / iOS 均未在本机验证。
11. 实例有父子节点层级、有整实例级的视锥剔除，但没有逐材质分组剔除、没有 LOD。`docs/` 部分滞后于代码。
12. GPU 计时在本机（RX 5700 XT / Vulkan）读回恒为 0，接口对外报「不可用」；换设备或驱动才能拿到真实数字。
13. 黄金图基线是本机生成的，跨驱动的容差（平均差 3）刻意放宽，因此它对 1~2 级的颜色偏移不敏感。
14. 后处理只有 tonemap 一条：没有 bloom、没有 FXAA/TAA、没有调色；HDR 目标固定 `Rgba16Float`，不按设备能力降级，也不做 HDR 显示器输出（present 仍是 sRGB 8 位）。
15. 场景管线的颜色格式固定为 `Rgba16Float`，所以 MSAA 级别取决于该格式的采样支持，而不是 surface 格式的支持情况。

---

## 开发路线

| 里程碑 | 版本 | 主题 | 核心交付 | 状态 |
|---|---|---|---|---|
| M0 | v0.8.0 | 可验证性 | 离屏读回、黄金图回归、`check` 脚本、GPU 计时 | **完成**（tag `v0.8.0`） |
| M1 | v0.9.0 | 内核与资源分层 | `GpuContext`、统一贴图表、`ShadingData::Toon`、骨骼精简、多网格/场景实例 | **完成**（tag `v0.9.0`） |
| M2 | v0.10.0 | MMD 插件化 | 导入器注册表、材质多 pass、着色扩展点、toon 整体下沉 mmd | **完成**（tag `v0.10.0`） |
| M2.5 | v0.11.0 | 帧图与后处理 | 颜色目标参数化、多 pass、HDR 中间目标与 tonemap | **完成**（与 M3 同 tag `v0.11.0`）：颜色目标参数化、tonemap 作为真实第二条全屏 pass、三条曲线 + 曝光 |
| M3 | v0.11.0 | 场景与光照 | 节点树、光源列表、视锥剔除、shadow map、材质变体 | **完成**（tag `v0.11.0`）：阴影为单级硬边、内核 `lit` 后端自验收；材质变体只做剔除分流，未做绕序归一 |
| M4 | v0.12.0 | 资产与动画 | 异步加载、mipmap、压缩纹理、动画修正 | **四项已交付，待打 tag**：动画修正（30 fps + `Loop`/`Once`）、mipmap、BC1 压缩、贴图并行装载；启动仍阻塞、无 loading UI |
| M5 | v1.0.0 | 平台与发布 | 多平台验证、文档重写、版本与性能基线 | 未开始 |

每个里程碑以「先有验收手段，再谈功能」为原则；M0 排在最前就是为了让后续每一步都有可自动判定的依据。

---

## 文档

| 文件 | 内容 | 状态 |
|---|---|---|
| `docs/ARCHITECTURE.md` | 架构与 API | 已对齐 M2 后的扩展点设计（导入器注册表 / 着色后端注册表 / pass） |
| `docs/BUILD.md` | 各平台构建 | 基本可用 |
| `docs/PLATFORMS.md` | 平台矩阵 | 基本可用 |
| `docs/MMD_ROADMAP.md` | MMD 兼容路线 | 部分过期 |

`docs/` 会在 M5 统一重写；在此之前，以本 README 与代码为准。

---

## 设计原则

1. **单一内核**：平台 crate 只创建 surface 并驱动帧循环，渲染逻辑不重复。
2. **不另建 RHI 层**：`wgpu` 就是抽象边界，分层只做「资源 / 场景 / 帧图」。
3. **无重型工具链**：WGSL 直接编译，不需要 cmake / shaderc / glslc；desktop 强制 Vulkan 以避开 dxc 依赖。
4. **每一步可独立回滚**：功能与修正按最小可验证单元提交，历史保持线性可读。
