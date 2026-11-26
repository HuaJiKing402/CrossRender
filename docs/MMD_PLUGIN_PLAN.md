# MMD 插件化方案（M2）

> 目标：让 MMD 成为 CrossRender 的第一个插件。内核不认识任何 MMD 概念。
>
> 验收标准：删掉 `mmd` crate，内核仍能用 Unlit 跑 OBJ/glTF；把 MMD 换成 VRM，只需新写一个插件，内核一行不改。

## 一、现状

- 依赖方向已正确：`mmd → renderer-core`，内核不依赖 mmd，所以"换模型格式"这一层已经对了一半。
- M1 已清掉**数据结构层**的 MMD 词汇：删除 `mmd.rs`、`Bone` 精简、`ShadingData::Mmd` 改名为 `Toon`。
- 剩余泄漏全在**着色层**，仍硬编码在 `renderer-core` 源码里：

| 泄漏点 | 位置 |
| --- | --- |
| toon 着色器 | `pipeline.rs` 的 `TOON_SOURCE` / `ShadingModel::Toon` |
| ramp/sphere 参数 | `model.rs` 的 `ToonParams`/`RampSlot`/`SphereMap`/`SphereMode` |
| toon 贴图管线 | `model/texture.rs` 的 `detect_toon_sampling`/`ToonSampling` |
| 内置 toon01–10 | `model/texture.rs` 的 `BUILTIN_TOON`（`include_bytes!` 编译进内核） |
| toon 目录扫描 | `scan_toon_dir`/`toon_search_dirs`/环境变量 `MMD_TOON_DIR` |
| 材质绑定构建 | `material.rs` 的 `create_material_state` 硬编码 toon/sphere 编码 |
| MMD 常量/API | `renderer.rs` 的 `MMD_DEFAULT_LIGHT=0.6`、`toon_texture_count()` |

## 二、扩展点设计

内核只定义扩展点，不硬编码具体格式或着色模型。本轮只做前两个 + 最小 pass 注入，其余后置。

| 扩展点 | 本轮 | 后置（M3+） |
| --- | --- | --- |
| ① 资源格式注册表 | ✅ S1 | — |
| ② 资产 IR | — | MorphIR、可变骨骼通道、材质参数通道化、材质 extra_passes 列表 |
| ③ 动画求值钩子 | — | 插值器注册、IK、physics |
| ④ 蒙皮后端 | — | SDEF/QDEF |
| ⑤ RenderGraph 注入点 | ✅ 最小版（pass 由材质声明、内核排序，S2/第一刀） | 全量 RenderGraph（依赖声明、资源屏障） |
| ⑥ 材质 shader 模块 + 多 Pass | ✅ 第一刀 | — |

## 三、两个内核抽象

```rust
// import.rs —— 换模型格式不改内核
pub trait ModelImporter: Send + Sync {
    fn name(&self) -> &'static str;
    fn extensions(&self) -> &'static [&'static str];
    fn load(&self, path: &Path) -> Result<Mesh>;
}

// shading.rs —— 换着色模型不改内核（第一刀落地）
pub trait ShadingData: Debug + Send + Sync {
    fn backend_name(&self) -> &'static str;
    fn as_any(&self) -> &dyn Any;
    fn clone_box(&self) -> Box<dyn ShadingData>;
}

pub trait ShadingBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn shader(&self) -> &'static str;                 // 主体颜色 WGSL
    // group 1 固定 6 槽（uniform/diffuse/sampler/extra0/extra1/shading sampler），
    // 所有后端共用，避免 outline/depth 与后端自定布局打架。
    fn material_bind_group(&self, /* device/queue/layout/material/shading/textures/采样器 */) -> BindGroup;
}

pub struct ShadingRegistry { /* name -> Box<dyn ShadingBackend> */ }
```

**边界规则（Host Facade）**：插件 crate 只允许 import `renderer-core` 的 `pub` 项；`material`/`scene`/`pipeline`/`pass` 保持 `pub(crate)`，只有 trait 是 `pub`，由编译器守住。

## 四、分阶段（M2 S1–S6）

每刀独立提交、可回滚。固定流程：`cargo check` → `fmt` → `clippy -D warnings` → `cargo test --workspace`，关键刀加阿哈 PMX 截图逐像素 diff = 0。

> S3/S4/S5 有顺序耦合：toon 一旦移出内核，内核就渲染不了 toon，必须同一刀把着色后端注册表一起落下。因此执行时重排为三刀：**着色扩展点落内核 → toon 整体下沉 mmd → 收尾**。

| 切片 | 内容 | 验收 |
| --- | --- | --- |
| S1 | 内核加 `ModelImporter`+`ImportRegistry`；OBJ/glTF 先注册成内置导入器当验收对象；`app-desktop` 删 `.pmx` 特判；mmd 提供 `PmxImporter` | 黄金图零 diff；内核不认 `.pmx` |
| S2 | pass 计划由材质声明汇总成的 `PassSet` 驱动（`plan_passes` 纯函数、可单测）；`renderer.rs` 不再传 `has_outline` 布尔 | 描边仍是通用 pass；阿哈 PMX 逐像素 diff=0 |
| S3 | `ShadingData` enum→trait；`ShadingBackend`+`ShadingRegistry`；内核加 `UnlitBackend`+unlit.wgsl；`MaterialUniform` 上移 model.rs；toon 后端/wgsl/参数暂留内核，app 显式注册 | 黄金图零 diff；阿哈 PMX 逐像素 diff=0 |
| S4 | `ToonParams`/`RampSlot`/`SphereMap`/`SphereMode` + `ToonBackend`/toon.wgsl + `BUILTIN_TOON`/`MMD_TOON_DIR`/ramp 检测与加载管线 整体下沉 mmd；PMX importer 注册 toon 后端 | 内核 `model.rs`/`texture.rs` 无 toon/ramp/sphere 字样 |
| S5 | 收尾：删 `MMD_DEFAULT_LIGHT`（改 `set_light`）、删 `toon_texture_count`、清注释；README/ARCHITECTURE 对齐 | 三条判据 + grep 检查 |
| S6 | 删 `MMD_DEFAULT_LIGHT`（改 `set_light`）、删 `toon_texture_count`、清注释；README/ARCHITECTURE 对齐 | 三条判据 + grep 检查 |

## 五、验收标准

1. **换着色模型不改内核**：加一个 PBR = 新 crate 实现 `ShadingBackend`，内核零改动。
2. **换模型格式不改内核**：加 FBX = 新 crate 实现 `ModelImporter`，内核零改动。
3. **`--no-default-features` 出极简渲染器**：renderer-core 无 mmd 依赖、无 toon 源码，只剩 Unlit。
4. **grep 检查（最硬）**：`rg -i "toon|ramp|sphere|pmx|vmd" crates/renderer-core/src` 返回空（只允许"内核不认识 MMD"这类说明性注释）。

## 六、后置清单（M3+，本轮不碰）

- 全量 RenderGraph（依赖声明、资源屏障、自动排序）
- 资产 IR 升级：可变骨骼通道（1/2/4）、MorphIR、材质参数通道化
- 插值器注册（`BezierVmd` 注册而非写死）+ morph 求值
- 蒙皮后端注册（SDEF/QDEF compute pass）
- IK / physics 阶段钩子（CCD IK、Bullet 头发物理）
- ECS 场景（当前 `Vec<Instance>` 够用，是否上 ECS 另议）
- 插件 manifest / 动态加载 / 隔离 / 热重载（Rust 静态 crate 阶段不需要）

## 七、保留的异议

文档把"描边"与 toon/球面并列为 MMD 语义。本方案不采纳：**倒角壳描边（inverted hull + 边缘色/宽度）是通用 NPR 技术**，VRM、Live2D、卡通角色都要用；真正 MMD 特有的是 ramp 查表与 sphere 球面贴图。所以描边 pass 留在内核当通用能力，只有 toon 颜色 pass 下沉。
