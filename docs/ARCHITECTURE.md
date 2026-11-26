# Architecture

## 分层

```text
平台 crate（窗口/事件/生命周期）
  └─ 创建 wgpu::Surface<'static> + 驱动帧循环
       └─ renderer-core::Renderer（通用内核）
            ├─ mmd crate（资源层：PMX / VMD 解析 + toon 着色后端）
            └─ wgpu（唯一 GPU 后端）
```

- `renderer-core` 不依赖 winit、SDL、Android SDK 或 Web API，只依赖 wgpu、glam、gltf、image、encoding_rs、glyphon。
- 依赖方向单向：`app-* → renderer-core`，`mmd → renderer-core`；内核不反向依赖任何具体格式或着色模型。
- 平台 crate 把原生窗口/canvas/ANativeWindow 转成 `wgpu::Surface<'static>`，交给同一个 `Renderer`。

## 扩展点

内核只认「网格 + 材质 + 着色模型 + pass」，具体格式与着色模型以插件接入：

- **模型导入**：`renderer_core::import::{ModelImporter, ImportRegistry}` 按扩展名分发。内核内置 OBJ / glTF / GLB 导入器；`mmd` crate 注册 `PmxImporter`。
- **着色后端**：`renderer_core::shading::{ShadingData, ShadingBackend, ShadingRegistry}`。`MaterialProfile.shading` 是 `Option<Box<dyn ShadingData>>`（`None` = 无光照）；内核内置 `Unlit` / `UnlitBackend`，`mmd::toon::{ToonParams, ToonBackend, register}` 把 toon 着色器（`mmd/src/toon.wgsl` + 内置 ramp BMP）整体注册进来。
- **pass**：`renderer_core::pass::{PassSet, plan_passes}` 声明式组装 depth-prepass / outline / opaque / transparent。

## 关键类型

- `renderer_core::backend::create_instance_for(backends)`：按目标平台创建 `wgpu::Instance`。
- `Renderer::new*` 与 `new_headless`：有窗口 / 无头两种入口，均收 `ShadingRegistry`，网格经 `ImportRegistry` 载入。
- `model::Mesh`：位置/法线/颜色/UV/骨骼索引/权重 + u32 索引 + 材质分组 + 骨骼列表。
- `model::texture::TextureTable`：只持有漫反射贴图与白色兜底；着色专用查找表由各后端自备。
- `Renderer::set_light([f32; 4])`：设置全帧方向光；内核默认中性白光，MMD 由 app 层设为 `[0.6, 0.6, 0.6, 1.0]`。
- `Renderer::set_animation(clip)` / `set_pose(pose)`：绑定 `AnimationClip` 或直接写入骨骼姿态。
- `Renderer::render_frame()`：采样动画、计算相机 view/projection 与 MVP、写 uniform/骨骼矩阵，按后端逐组挑选管线绘制。

## 着色器

内核 `src/shaders/` 只保留通用着色器：`unlit.wgsl`（无光照）、`outline.wgsl`（inverted-hull 描边，通用 NPR）、`depth.wgsl`（深度预通道）、`blit.wgsl`（离屏到 surface）。MMD 的 `toon.wgsl` 随 `mmd` crate 提供。WGSL 是 wgpu 全后端保证的语言；不引入 GLSL/SPIR-V 预编译步骤。

## 后端策略

- 桌面：`Backends::VULKAN` 写死，日志打印 `Backend: Vulkan`。
- Web：`Backends::BROWSER_WEBGPU`。
- Android：`Backends::VULKAN`。
- Apple：`Backends::METAL`（原生 Metal，不需要 MoltenVK）。

## 为什么不做自研 RHI

同时维护 Vulkan/Metal/DX12 三套语义（descriptor、同步、render pass、shader 交叉编译）等同于重造 wgpu。本项目把精力放在内核抽象和平台脚手架上，而不是重复实现后端。
