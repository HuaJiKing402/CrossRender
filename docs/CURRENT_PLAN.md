# CrossRender 当前方案

> 更新时间：2026-11-29  
> 当前 HEAD：`1a791c1 chore: finish the MMD plugin cut`  
> 当前阶段：M2 完成，准备进入 M3  
> 事实来源：代码与 `README.md` 优先；本文用于收敛方案，不替代 API 文档

---

## 1. 一句话方案

内核只认识“网格 + 材质 + 着色后端 + pass 计划”，MMD 是第一个通过扩展点接入的插件。

```text
app-*  ->  renderer-core  <-  mmd
                 ^
                 |
        ImportRegistry / ShadingRegistry
```

冻结的边界：

- `renderer-core` 不出现 PMX / VMD / toon / ramp / sphere 等格式或风格专有名词。
- `mmd` 负责 PMX / VMD 解析，以及 toon 着色后端。
- 平台 crate 只创建 surface、驱动帧循环，不复制渲染逻辑。
- 换模型格式 = 新 crate 实现 `ModelImporter` 并注册。
- 换着色模型 = 新 crate 实现 `ShadingData + ShadingBackend` 并注册。
- 描边是通用 NPR 能力，留在内核；toon ramp / sphere 是 MMD 后端能力，放在 `mmd`。

---

## 2. 已完成的能力

### 2.1 里程碑

| 里程碑 | 主题                                       | 状态   |
| --- | ---------------------------------------- | ---- |
| M0  | 可验证性：离屏读回、黄金图、`check.ps1`、GPU 计时接口       | 代码完成 |
| M1  | 内核与资源分层：`GpuContext`、统一贴图表、骨骼精简、多网格/场景实例 | 代码完成 |
| M2  | MMD 插件化：导入器注册表、材质声明 pass、着色扩展点、toon 下沉   | 代码完成 |
| M3  | 场景与光照：节点树、光源、阴影、剔除、材质变体                  | 未开始  |
| M4  | 资产与动画：异步加载、mipmap、压缩纹理、动画修正              | 未开始  |
| M5  | 平台与发布                                    | 未开始  |

### 2.2 关键提交

| 提交        | 内容                                                      |
| --------- | ------------------------------------------------------- |
| `9e177ac` | `ModelImporter` + `ImportRegistry`，app 不再特判 `.pmx`      |
| `301c21b` | pass 计划由材质声明汇总，`renderer` 不再传 `has_outline`             |
| `7af538f` | `ShadingData` trait + `ShadingBackend` + 注册表，内核自带 Unlit |
| `1bd15f4` | toon 后端、WGSL、ramp/sphere、内置 toon 整体下沉 `mmd`             |
| `1a791c1` | MMD 插件化收尾，清常量/注释，文档对齐                                   |

### 2.3 渲染基线

```text
CPU:
  动画采样 -> 骨骼矩阵 -> 每实例 uniform -> 透明分组跨实例排序

场景 pass:
  1. depth prepass（有描边材质时）
  2. outline（cull Front，跳透明）
  3. opaque
  4. transparent（远到近）
  5. FPS overlay（depth Always）

后处理:
  scene_color -> 全屏三角形 blit -> surface
```

固定布局：

| Group   | 内容                                                               |
| ------- | ---------------------------------------------------------------- |
| group 0 | 每实例 uniform（MVP / model / 相机 / 光照旋转）+ 骨骼 storage buffer          |
| group 1 | 材质 uniform（80 B）+ diffuse 贴图/采样器 + extra0 / extra1 + shading 采样器 |

验证基线：

- `cargo test --workspace`：42 个测试。
- `tests/golden/`：无头渲染 320×240 黄金图，平均通道差 ≤ 3，单像素差 > 8 的占比 ≤ 1%。
- `scripts/check.ps1`：fmt + clippy -D warnings + build + test。
- 结构性重构要求阿哈 PMX 截图逐像素 diff = 0。

---

## 3. 当前问题的优先级

### P0：影响“能不能正确看”

| 问题             | 现状                                            | 方案                                     |
| -------------- | --------------------------------------------- | -------------------------------------- |
| VMD 播放速度 2×    | `clip.sample(elapsed * 60.0)`，VMD 是 30 fps 语义 | 改为 30 fps 时钟，明确 clamp / loop 策略，加时间轴测试 |
| VMD 不循环        | 到尾帧直接 clamp                                   | 增加播放模式：Once / Loop；循环时对轨道时间取模          |
| 贝塞尔插值文档滞后      | 代码已实现四通道贝塞尔，README 仍写“未生效”                    | 更新 README 状态；补一条真实 VMD 采样回归            |
| 表情 / morph 未驱动 | PMX morph 与 VMD 表情轨道未接入                       | 放入 M4；先补 morph IR 与权重叠加                |

### P1：影响“像不像 MMD”

| 问题              | 现状                                 | 方案                                             |
| --------------- | ---------------------------------- | ---------------------------------------------- |
| 无阴影             | 无 shadow map、无 ground shadow、无自阴影  | M3 引入光源与 shadow pass；ground shadow 单独作为投影 pass |
| 双面材质 culling 错误 | `cull Front` 对 `flags & 0x01` 薄片无效 | 按材质声明生成 cull 变体，扩展 `PipelineKey`               |
| 透明排序粗           | 只按材质组质心排序                          | 先保留；后续按三角形/深度桶或 OIT                            |
| 颜色空间不统一         | 贴图 sRGB，材质色/顶点色按线性使用               | M3 明确线性工作流与输出转换                                |
| 光照硬编码           | `toon.wgsl` 内固定方向                  | 内核加 `Light` 抽象，后端从 uniform 读取                  |

### P2：工程与平台

| 问题                      | 方案                              |
| ----------------------- | ------------------------------- |
| 每实例/每材质一个 bind group    | 后续合并 storage buffer / 动态 offset |
| GPU 计时本机恒 0             | 保留接口，按“不可用”上报；换设备验证             |
| 贴图无 mipmap / 压缩         | M4 资产阶段处理                       |
| Web / Android / iOS 未验证 | M5 平台阶段                         |
| 文档滞后                    | 以 README 为当前事实来源，M5 统一重写        |

---

## 4. 下一阶段方案

### M3.1 场景与光照基础

目标：把“一个模型 + 固定光”升级为“场景 + 可配置光”。

1. **Light 抽象**
   - 内核定义 `DirectionalLight { direction, color, intensity }`。
   - group 0 uniform 增加光照参数。
   - `toon` 后端不再硬编码 `(0.4, 0.8, 1.0)`。
   - 验收：默认光参数与当前截图逐像素 diff = 0。
2. **节点树 / 父子变换**
   - `Instance` 从平铺列表升级为可选父子层级。
   - 先做 `Transform` + 递归更新，不引入 ECS。
   - 验收：父子旋转/缩放测试；多实例黄金图更新。
3. **材质变体**
   - `PipelineKey` 增加 cull / blend / shading 已有维度，按材质声明取变体。
   - 双面材质走 `CullMode::None`。
   - 验收：双面薄片从两侧可见；单面材质保持背面剔除。

### M3.2 阴影与剔除

1. Shadow map（方向光）
   - 独立 depth-only pass，场景 pass 采样。
   - 先做单级、固定分辨率；不做级联。
2. Ground shadow
   - 作为材质/场景级投影 pass，不混入 toon 后端。
3. 视锥剔除
   - 先按实例包围盒；GPU 侧暂不做。
4. 透明策略
   - 保持材质组排序；如仍不足，再评估 OIT。

### M4 资产与动画

优先级高于“更多格式”：

1. VMD 30 fps 时钟 + Loop / Once。
2. Morph / 表情驱动。
3. 插值器注册（当前 Bezier 写在内核，后续可注册）。
4. mipmap、压缩纹理、异步加载。
5. 动画混合（过渡、优先级）。

### M5 平台与发布

- Windows 桌面稳定基线。
- Web / Android / iOS 逐个验证，不把脚手架写成已支持。
- 统一重写 `docs/`，打 tag。

---

## 5. 最近三个可执行任务

按顺序做，每刀独立提交、可回滚：

1. **修 VMD 时钟**
   - `elapsed * 30.0`。
   - 增加 `PlaybackMode::{Once, Loop}`。
   - 测试：0/15/30 帧采样、循环回绕、尾帧行为。
2. **抽离光照**
   - 内核 `Light` + group 0 字段。
   - toon 后端读 uniform，删除硬编码方向。
   - 验收：默认参数黄金图 diff = 0。
3. **材质 cull 变体**
   - 从材质声明生成 `PipelineKey.cull`。
   - 双面材质不剔除；描边仍只对启用 edge 的材质。
   - 验收：双面薄片两面可见，单面材质不回归。

---

## 6. 方案边界

本轮明确不做：

- 动态插件 / 热重载 / 插件 manifest。
- 全量 RenderGraph（依赖声明、自动屏障、自动排序）。
- ECS 场景（当前 `Vec<Instance>` 够用）。
- 物理、IK、布料。
- 多级阴影 / 后处理链 / tonemap。
- 为了“支持更多格式”而提前抽象资产 IR。

原则：

1. 先有验收手段，再加功能。
2. 每个能力有明确的“不支持”边界，不把脚手架写成已支持。
3. 内核扩展点只加真正跨格式/跨风格复用的抽象。
4. 结构性重构必须黄金图零 diff；功能变更才更新基线并说明原因。

---

## 7. 文档关系

| 文档                             | 定位              |
| ------------------------------ | --------------- |
| `README.md`                    | 当前能力与限制的事实来源    |
| `docs/CURRENT_PLAN.md`         | 本文，当前方案与下一步     |
| `docs/MMD_PLUGIN_PLAN.md`      | M2 插件化设计记录，已完成  |
| `docs/ARCHITECTURE.md`         | 架构说明，部分滞后，M5 重写 |
| `docs/CONVERSATION_CONTEXT.md` | 历史对话上下文，非当前事实来源 |
| `MMD渲染修复-上下文总结.md`             | 历史修复记录，非当前事实来源  |
