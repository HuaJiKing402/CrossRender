# 代码结构

这份文档只回答一个问题：**一段代码该放哪儿**。README 讲能力与验收，这里讲目录、边界与命名。

## 1. crate 分层

依赖方向严格单向，反过来就是结构错误：

```text
app-desktop / app-web / app-android / app-apple
                  │
                  ▼
           renderer-core  ◀── mmd
```

| crate | 边界 | 不允许做的事 |
|---|---|---|
| `renderer-core` | 设备、场景、资源、pass、帧呈现、回读；只认「网格 + 材质 + 骨骼 + 着色模型」 | 出现 PMX / VMD / toon 这类格式或风格名词；依赖 `mmd` |
| `mmd` | PMX / VMD 解析、MMD 的 toon 后端与渐变表 | 直接碰 `wgpu::Device` 之外的渲染编排（管线与 pass 由内核给） |
| `app-*` | 窗口、输入、帧循环、诊断 UI | 自己写渲染逻辑；跨 crate 偷内核的私有类型 |

`scripts/check.ps1` 的第 4 步用 `cargo tree` 守住「内核不依赖 mmd」这一条。

## 2. renderer-core 模块树

目录按「一帧的哪个阶段」组织，文件名就是职责名：

| 路径 | 职责 | 关键类型 |
|---|---|---|
| `gpu.rs` / `backend.rs` | 拿到设备、按能力申请特性、后端名 | `GpuContext` |
| `renderer/` | 一个 `Renderer` 的全部行为 | `Renderer` |
| `renderer/mod.rs` | 字段、帧编排、场景增删、杂项接口 | — |
| `renderer/build.rs` | 构造：设备特性、管线布局、目标与阴影图、blit/tonemap 绑定 | `GpuTimer`、`TargetInfo` |
| `renderer/encode.rs` | 一帧里编码什么：阴影 → 场景 → blit → tonemap | — |
| `renderer/readback.rs` | 从 GPU 取数据：RGBA8、HDR 浮点、阴影深度、截图、计时 | `half_to_f32` |
| `scene.rs` | 场景数据的 GPU 侧形态：网格资源、实例、光照 uniform | `GpuMesh`、`Instance`、`Light` |
| `node.rs` / `cull.rs` | 变换层级、视锥剔除 | `NodeTree`、`Frustum` |
| `model.rs` | 格式无关的网格/材质/骨骼模型 | `Mesh`、`MaterialProfile`、`Cull` |
| `model/{obj,gltf}.rs` | 内置格式解析 | — |
| `model/texture/` | 贴图：类型与表、mip、上传 | `TextureTable`、`TextureSlot` |
| `model/texture/mips.rs` | 纯 CPU 的 mip 链与 sRGB 编码 | `MipLevel` |
| `model/texture/upload.rs` | 文件 → 显存：上传、BC1、并行装载、显存账 | `PreparedTexture` |
| `model/bc1.rs` | BC1 编解码（纯 CPU） | `Bc1Image` |
| `pass.rs` / `pipeline.rs` | pass 计划与管线缓存 | `ScenePasses`、`PipelineCache` |
| `shading.rs` / `lit.rs` | 着色后端注册表与内核自带的受光后端 | `ShadingData`、`ShadingBackend` |
| `shadow.rs` / `tonemap.rs` / `present.rs` / `frame.rs` | 阴影图、色调映射、呈现与 blit、颜色目标 | `ShadowMap`、`TonemapPass` |
| `material.rs` / `skinning.rs` / `overlay.rs` / `fps.rs` / `capture.rs` | 材质绑定、蒙皮、FPS 浮层、画面读回 | — |
| `animation/` | 关键帧、帧率、循环策略 | `AnimationClip`、`LoopMode` |
| `import.rs` | 扩展名 → 导入器的注册表 | `ImportRegistry` |

`lib.rs` 只做两件事：声明模块、把对外稳定的类型 `pub use` 出去。新增公开类型时先想它属于哪个模块，再决定要不要进 `lib.rs` 的再导出。

`app-desktop` 按「启动 / 循环 / UI」三段分，入口只留一行调用：

| 路径 | 职责 | 关键类型 |
|---|---|---|
| `main.rs` | 起日志、读配置、把事件循环交给 `app` | — |
| `boot.rs` | 环境变量与路径解析；建窗口/surface、装模型与贴图、配 tonemap、装动画、建 UI | `AppConfig`、`Scene` |
| `app.rs` | 事件顺序（快捷键 → egui → 场景输入 → 重绘）、无头帧数上限、截图退出 | `App` |
| `ui/` | egui 诊断面板：浮层、面板数据、i18n、输入路由 | `EguiOverlay`、`DiagnosticsCollector` |

边界：`boot.rs` 只做「配置 → 可渲染的现场」，不碰事件循环、不决定何时退出；`app.rs` 只做时序与撤场，不自己装资源。


## 3. 命名与拆分规则

写新代码时按这四条判断位置：

1. **按阶段分文件**：构造 / 编码 / 回读 / 查询四类行为不混在一个文件里。`renderer/` 就是这条规则的样板。
2. **纯 CPU 逻辑单独放**：能脱离 `wgpu` 单测的东西（mip、BC1、动画采样、剔除、路径解析）不进 `encode.rs` 或 `renderer/mod.rs`。
3. **一个文件只放一类数据**：类型与表放 `mod.rs`，算法放同级子文件；子文件通过 `pub use` 回到父模块，外部路径不变。
4. **对父模块可见用 `pub(super)`**：跨文件调用的内部方法用它，不用 `pub(crate)` 放大可见性；公共 API 才用 `pub`。

文件长度参考线：**超过 600 行就该找缝**。当前最长的是 `renderer-core/src/scene.rs`（505 行）和 `mmd/src/pmx.rs`（451 行）：前者要按 `mesh/instance/lighting` 分，后者是单一格式的解析器。`app-desktop` 三个文件都在 300 行以内（`app.rs` 286、`boot.rs` 230、`main.rs` 14），不需要再切。

## 4. 一帧的数据流与模块对应

```text
prepare_frame         renderer/mod.rs     采样动画、算骨骼、写 uniform、剔除
  ↓
encode_shadow         renderer/encode.rs  只画不透明分组，不看视锥
  ↓
encode_scene          renderer/encode.rs  prepass → 描边 → 不透明 → 透明 → FPS
  ↓
encode_tonemap        renderer/encode.rs  HDR → 呈现目标（唯一的换显示值）
  ↓
encode_blit           renderer/encode.rs  呈现目标 → surface
  ↓
read_* / capture_png  renderer/readback.rs 测试与截图专用，不放进每帧循环
```

## 5. 已知的结构债

| 位置 | 现状 | 下一步 |
|---|---|---|
| `scene.rs`（505 行） | 网格资源、实例、光照 uniform 混在一起 | 按 `mesh/instance/lighting` 三分 |
| `model.rs`（280 行） | 顶点、骨骼、材质、剔除四类类型 | 拆 `model/{mesh,material,bone}.rs`，`mod.rs` 只留再导出 |
| `mmd/src/pmx.rs`（451 行） | 解析 + toon 参数翻译 + 导入器 | 拆 `pmx/{parser,toon}.rs` |
| `docs/ARCHITECTURE.md` | 早于 M2.5/M3/M4 的插图版说明 | 由维护者重写，本文档只做目录与边界 |

拆分原则与已完成的 `renderer/`、`model/texture/`、`app-desktop/` 一致：**纯搬运、公共路径不变、每一步 `scripts/check.ps1` 通过再提交**。`app-desktop` 没有单测，那次是靠「同一模型同一帧的截图与拆分前 0 像素差」自证的。
