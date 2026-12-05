# RenderGraph 完整设计方案

> 状态：**待评审**（Cut5 开工前的接口与架构定稿）。
> 范围：把 cross-render 的一帧从「手写顺序表」升级为「声明式帧图 + 编译 + 执行」，
> 覆盖资源模型、pass 模型、编译管线、执行器、RT 池化、后端/材质 IR 集成、GUI 叠加、
> 迁移路线与后续扩展。**不是最小形态**——最小形态只是本方案的第一阶段落地切片。

---

## 0. 设计立场（先说清楚边界，避免过度承诺）

1. **wgpu 没有显式屏障 API。** 与 Vulkan/D3D12 不同，wgpu 在 pass 之间自动插入
   资源同步（写后读、附件→采样）。所以本图的职责是 **排序 + 生命周期 + 池化 + 校验**，
   **不是**手写 barrier/transition 图。任何「自动屏障推导」的说法在 wgpu 上都是伪需求；
   我们只做「usage 标志正确 + pass 顺序正确」，同步交给 wgpu。
2. **一个图节点 = 一个 wgpu render pass；场景四条 pass 拆成四个独立节点。**（用户决策）
   深度预通道 / 描边 / 不透明 / 透明各自是一个 Raster 节点，可独立剔除、排序、插入后处理。
   拆开后附件不再共享，**必须由编译期推导 load/store/resolve 语义**（§6.3）才能保持画面正确：
   - 深度：首个写者 Clear(1.0)+Store，后续 Load（Depth32Float store/load 无损）。
   - 颜色：首个写者 Clear(背景)+Store，后续 Load；MSAA 仅在**最后一个写 hdr 的节点**解析一次。
   - 深度预通道是 **depth-only 节点**（无颜色附件），不碰 hdr；hdr 的首个颜色写者是描边（无描边则不透明）。
   **零 diff 风险（须复核）**：本机 MSAA 默认 4x。单 pass 一次解析 vs 多 pass 累积 msaa 后末次解析，
   理论上等价（msaa 内容逐 pass Store/Load 保留，解析只是对最终样本求平均），但**跨驱动不保证逐位一致**。
   Cut5b 必须在 AMD + 阿哈 PMX 上复核 MSAA 路径零 diff；若不一致，回退方案见 §13（执行器合并兼容节点）。
3. **声明与编译 GPU-free，执行在 core。** `cross-types` 只放纯数据声明 + 编译算法
   （已落地的 `render_graph.rs` 是它的种子）；`renderer-core` 放执行器、资源池、wgpu 映射。
   着色后端（unlit/lit/toon）通过受控接口贡献 pass 内容，不反向依赖图。
4. **CPU 帧准备不进图。** `prepare_frame`（动画采样、骨骼上传、逐对象 uniform、视锥剔除、
   阴影取景拟合）仍是 CPU 侧逻辑；图只描述 GPU 编码阶段。节点执行回调借用 renderer 状态。

---

## 1. 目标与非目标

### 目标
- 一帧由 **资源声明 + pass 声明** 完整描述，新增后处理 / 调试视图 / 多相机只改声明，不改绘制代码。
- 编译期完成 **死 pass 剔除、拓扑排序、资源生命周期分析、瞬态资源别名池化**，运行期零分配抖动。
- 与 **材质 IR / 着色后端** 正交集成：后端决定「画什么、用什么管线」，图决定「画到哪、按什么顺序」。
- 结构重构阶段 **黄金图 / 阿哈 PMX 逐像素零 diff**；行为变更（如真正启用剔除/池化）单独成刀、单独验证。
- 为后续 **后处理链、TAA 历史帧、异步计算、多相机/分屏** 预留接口，但本阶段不实现这些功能本身。

### 非目标（本阶段不做）
- 不生成 WGSL、不做节点图材质编辑器（材质 IR 已覆盖参数化，shader 由后端手写）。
- 不做 shader 变体排列组合编译。
- 不做异步计算队列 / 多队列同步（wgpu 当前单队列；接口预留 `QueueClass` 枚举但执行器只走 Graphics）。
- 不做自动屏障推导（见 §0.1）。
- 不引入 render graph 的「subpass / framebuffer fetch」高级特性（wgpu 无对应原语）。

---

## 2. 分层架构

```
┌─────────────────────────────────────────────────────────────┐
│ cross-types (GPU-free)                                       │
│  ├─ material_ir   : MaterialIr → MaterialProfile (Cut3 已落地) │
│  └─ render_graph  : 资源/pass 声明 + compile()                 │
│       ResourceDesc / PassNode / RenderGraph / CompiledGraph   │
│       校验 · 死pass剔除 · 拓扑排序 · 生命周期 · 别名规划        │
└───────────────────────────┬─────────────────────────────────┘
                            │ CompiledGraph (纯数据)
┌───────────────────────────▼─────────────────────────────────┐
│ renderer-core (执行器)                                       │
│  ├─ graph::executor  : 消费 CompiledGraph，录制 wgpu 命令      │
│  ├─ graph::pool      : 瞬态 RT 池（按 format/size/samples 复用）│
│  ├─ graph::resources : 声明 → wgpu::Texture/View 映射 + 导入   │
│  └─ graph::passes    : 内置节点执行回调（shadow/scene/tonemap…）│
│       借用 Renderer 状态；调用 shading 后端 / ScenePasses      │
└───────────────────────────┬─────────────────────────────────┘
                            │ ShadingBackend (material_layout / pipelines)
┌───────────────────────────▼─────────────────────────────────┐
│ 着色后端: unlit / lit (core)  ·  toon (core::mmd, feature)     │
│  解析前端: mmd crate → MaterialIr → compile (Cut3)            │
└─────────────────────────────────────────────────────────────┘
```

依赖方向单向向下：`cross-types` 不依赖 wgpu；`renderer-core` 依赖 `cross-types`；
后端依赖 core 的 `ShadingBackend` 契约；`mmd` 解析前端只依赖 `cross-types`。无环（Cut2 已确立）。

---

## 3. 资源模型

### 3.1 资源类别

| 类别 | 含义 | 生命周期 | 例子 |
|---|---|---|---|
| `Transient` | 帧内临时 RT，可被池化/别名复用 | 首写 pass → 末读 pass | HDR 颜色、屏幕深度、后处理中间图 |
| `Persistent` | 跨帧保留，每帧重写但不释放 | 整个 renderer 生命周期 | 阴影图（固定 1024²）、TAA 历史帧（未来） |
| `Imported` | 外部创建、图只引用不拥有 | 由外部管理 | surface 纹理（每帧 acquire）、外部传入纹理 |

> 当前 `shadow` 是固定尺寸每帧重画 → 归 `Persistent`（不参与瞬态池化，避免每帧重建比较采样绑定）。
> `hdr_target` / `depth` / `present_target` → `Transient`（窗口尺寸变化时由池重建）。
> surface → `Imported`（每帧 `get_current_texture`，图不分配）。

### 3.2 资源描述（扩展后的 `ResourceDesc`）

```rust
pub struct ResourceDesc {
    pub name: String,
    pub format: ResourceFormat,          // GPU-free 枚举，执行器映射 wgpu::TextureFormat
    pub size: SizeSource,                // 见 3.3
    pub samples: u32,                    // 1 = 单采样；>1 = MSAA，自动带 resolve
    pub usage: ResourceUsage,            // 位标志：COLOR_ATTACHMENT | DEPTH_ATTACHMENT | SAMPLED | COPY_SRC | COPY_DST
    pub kind: ResourceKind,              // Color | Depth（决定附件语义与默认 clear）
    pub persistence: Persistence,        // Transient | Persistent | Imported
    pub clear: Option<ClearValue>,       // 首次写入时的 clear；None = Load（保留上一帧/上一 pass）
}

pub enum SizeSource {
    Window { scale: f32 },               // 跟随 surface，scale=1.0 全分辨率，0.5 半分辨率（ SSAO/ bloom 未来用）
    Fixed { width: u32, height: u32 },   // 固定，如阴影 1024²
}

pub enum ClearValue {
    Color([f32; 4]),
    Depth(f32),
    DepthStencil(f32, u32),
}
```

### 3.3 MSAA 与解析（一等公民）

- `samples > 1` 的资源，执行器创建 **两张纹理**：多重采样附件 + 单采样解析目标
  （复用现有 `ColorTarget` 的 msaa_view / resolve 结构）。
- **读资源（sampled）永远看解析后的单采样视图**；写附件看 msaa 视图。
- 解析在 **该资源作为附件的最后一个写者节点末尾** 由 wgpu `resolve_target` 完成；
  中间写者只 Store msaa、不解析（`resolve_target=None`）。哪个节点是末写者由编译期推导（§6.3）。
- 深度资源 `samples` 必须与同 pass 的颜色附件一致（wgpu 约束），编译期校验。

### 3.4 资源句柄与导入

```rust
pub struct ResourceId(pub usize);                 // 指向 RenderGraph::resources
// 导入资源：声明占位 + 执行期绑定真实视图
RenderGraph::import_resource(name, desc) -> ResourceId   // persistence = Imported
Executor::bind_imported(id, &TextureView)                // 每帧把 surface view 绑进来
```

---

## 4. Pass 模型

### 4.1 节点类型

```rust
pub enum PassKind {
    Raster,      // 一个 wgpu render pass（场景四 pass 各为一个节点；普通节点单 stage）
    External,    // 应用层叠加（GUI），借用 encoder 往导入目标画，内核不认识具体框架
    Compute,     // 预留：异步计算（本阶段执行器拒绝，编译期标记 unsupported）
}
```

### 4.2 光栅 pass 描述

```rust
pub struct PassNode {
    pub name: String,
    pub kind: PassKind,
    pub reads: Vec<ResourceId>,          // sampled 输入（建依赖边）
    pub writes: Vec<ResourceId>,         // 输出资源（建依赖边 + 生命周期）
    pub attachments: Attachments,        // 光栅附件（color[] + depth），引用 writes 中的资源
    pub stages: Vec<DrawStage>,          // 有序 draw 阶段（场景节点用；普通节点单 stage）
    pub queue: QueueClass,               // Graphics（默认）| Compute（预留）
}

pub struct Attachments {
    pub color: Vec<ColorAttachment>,     // { resource, load: LoadOp, store: StoreOp, resolve: Resolve }
    pub depth: Option<DepthAttachment>,  // { resource, load, store, stencil }
}

// load/store/resolve 可声明为 Auto，由编译期按资源首写/末写推导（§6.3）；
// 也可显式指定覆盖（如历史帧 Load 保留上一帧）。
pub enum LoadOp { Auto, Clear(ClearValue), Load }
pub enum Resolve { Auto, Never, Always }

pub enum DrawStage {
    SceneDepthPrepass,                   // depth-only 节点：不透明几何写深度（per-backend，Cut4）
    SceneOutline,                        // 描边节点（per-backend，cull Front）
    SceneOpaque,                         // 不透明 surface 节点（绑阴影 group2）
    SceneTransparent,                    // 全局排序透明节点
    ShadowCast,                          // 阴影投射节点（depth-only）
    FullscreenTriangle,                  // 全屏三角形（tonemap/blit/后处理）
    Custom(&'static str),                // 后端/应用扩展 stage 名
}
```

> **场景四 pass 各为独立节点**（用户决策）：`depth_prepass`（depth-only）→ `outline` →
> `opaque` → `transparent`，每个节点单 stage。它们读写同一组 `hdr`/`scene_depth` 资源，
> 依赖边由 reads/writes 自动建立（写者→读者），拓扑排序保证顺序；附件的 load/store/resolve
> 由编译期推导（§6.3），无需手写。`stages` 仍保留给「一个节点内多阶段」的少数情况（如 FPS 叠加）。

### 4.3 执行回调（core 侧，不进 cross-types）

声明是纯数据；「怎么画」由 core 注册的执行回调提供：

```rust
// renderer-core::graph
type PassExecFn = fn(&Renderer, &mut PassContext, &CompiledPass) -> Result<()>;

struct PassContext<'a> {
    encoder: &'a mut wgpu::CommandEncoder,
    // 资源 id → 实际视图（瞬态池分配 / 导入绑定 / 持久资源）
    views: &'a ResourceViews,
    // 光栅 pass 已 begin，回调拿到 &mut RenderPass 录制 draw
}
```

- `Raster` 节点：执行器按 `attachments` 解析视图、`begin_render_pass`，然后回调逐 stage 录制。
- `External` 节点：执行器把 `PresentFrame`（encoder + 导入 surface view + format/size）交给
  `PresentOverlay::encode`（现有 trait，GUI 走这里）。
- 回调借用 `&Renderer`（只读 meshes/instances/pipelines/shading/shadow…），与现有
  `encode_scene`/`encode_shadow`/`encode_tonemap`/`encode_blit` 一一对应，**逻辑逐字搬，不重写**。

---

## 5. 构建器 API（声明侧，fluent）

```rust
let mut g = RenderGraph::new();

// 资源
let shadow = g.add_resource(ResourceDesc::fixed_depth("shadow", 1024, 1024)
    .persistent().clear_depth(1.0));
let depth  = g.add_resource(ResourceDesc::window_depth("scene_depth", 1.0)
    .samples(msaa).clear_depth(1.0));
let hdr    = g.add_resource(ResourceDesc::window_color("hdr", HDR, 1.0)
    .samples(msaa).clear_color([0.02, 0.02, 0.06, 1.0]));
let present = g.add_resource(ResourceDesc::window_color("present", surface_fmt, 1.0));
let surface = g.import_resource("surface", ResourceDesc::window_color("surface", surface_fmt, 1.0));

// pass
g.add_pass(PassNode::raster("shadow_cast")
    .writes([shadow]).depth_attachment(shadow, Clear(1.0), Store)
    .stage(DrawStage::ShadowCast));

// 场景四 pass 各为独立节点；附件 load/store/resolve 用 Auto，由编译期推导
g.add_pass(PassNode::raster("depth_prepass")
    .writes([depth]).depth_attachment(depth, Auto, Auto)   // depth-only，无颜色附件
    .stage(DrawStage::SceneDepthPrepass));

g.add_pass(PassNode::raster("outline")
    .reads([shadow]).writes([hdr, depth])
    .color_attachment(hdr, Auto, Auto, Resolve::Auto)
    .depth_attachment(depth, Auto, Auto)
    .stage(DrawStage::SceneOutline));

g.add_pass(PassNode::raster("opaque")
    .reads([shadow]).writes([hdr, depth])
    .color_attachment(hdr, Auto, Auto, Resolve::Auto)
    .depth_attachment(depth, Auto, Auto)
    .stage(DrawStage::SceneOpaque));

g.add_pass(PassNode::raster("transparent")
    .reads([shadow]).writes([hdr, depth])
    .color_attachment(hdr, Auto, Auto, Resolve::Auto)      // 末写者 → 此处解析 MSAA
    .depth_attachment(depth, Auto, Auto)
    .stage(DrawStage::SceneTransparent));

g.add_pass(PassNode::raster("tonemap")
    .reads([hdr]).writes([present])
    .color_attachment(present, Clear(BLACK), Store)
    .stage(FullscreenTriangle));

g.add_pass(PassNode::raster("blit")
    .reads([present]).writes([surface])
    .color_attachment(surface, Clear(BLACK), Store)
    .stage(FullscreenTriangle));

g.add_pass(PassNode::external("gui").reads([surface]).writes([surface]));

g.outputs = vec![surface];        // 离屏路径 outputs = [present]，blit/gui 自动被剔除
let compiled = g.compile()?;
```

- **离屏 vs 窗口同一张图**：只换 `outputs`（`[present]` vs `[surface]`）。
  死 pass 剔除自动砍掉 blit/gui（离屏）或保留（窗口）。这取代当前 `render_offscreen` /
  `render_frame_inner` 两条手写路径的分叉。
- GUI 不进离屏 outputs → 黄金图不受诊断 UI 影响（保持现有不变量）。

---

## 6. 编译管线（cross-types，纯算法）

```
声明 RenderGraph
   │
   ├─[1] 校验      资源句柄合法；附件 samples 一致；depth 格式合法；
   │               Imported 必须有绑定；Compute 节点本阶段报错
   ├─[2] 死pass剔除 从 outputs 反向可达（已落地算法）
   ├─[3] 拓扑排序   写者→读者建边，Kahn（已落地）；环检测
   ├─[4] 附件推导   按执行顺序定每个资源的首写/末写节点 →
   │               load(Clear/Load)、store、resolve(末写者解析) （§6.3）
   ├─[5] 生命周期   每个瞬态资源 [first_write_pass, last_read_pass]
   ├─[6] 别名规划   生命周期不重叠 + format/size/samples/usage 兼容 → 共享池槽
   └─[7] 调度输出   CompiledGraph { order, live_resources, resolved_ops, lifetimes, alias_slots }
```

### 6.1 扩展 `CompiledGraph`

```rust
pub struct CompiledGraph {
    pub order: Vec<usize>,                  // 存活 pass 执行顺序（已有）
    pub live_resources: Vec<ResourceId>,    // 存活资源（已有）
    pub resolved_ops: Vec<ResolvedPass>,    // 新增：每节点附件的最终 load/store/resolve
    pub lifetimes: Vec<Lifetime>,           // 新增：每资源首写/末读 pass 序号
    pub alias_slots: Vec<AliasSlot>,        // 新增：瞬态资源 → 池槽映射
}
pub struct ResolvedPass { pub pass: usize, pub color: Vec<ResolvedColor>, pub depth: Option<ResolvedDepth> }
pub struct Lifetime { pub resource: ResourceId, pub first: usize, pub last: usize }
pub struct AliasSlot { pub slot: usize, pub resources: Vec<ResourceId>, pub desc: ResourceDesc }
```

### 6.2 别名池化规则（Cut6 启用）

- 仅 `Transient` 参与；`Persistent`/`Imported` 独占。
- 两资源可共享槽 ⇔ 生命周期区间不重叠 **且** format/size/samples/usage 完全一致。
- 贪心区间图着色：按 first 排序，复用已释放且兼容的槽。
- 池槽数 = 最大并发存活瞬态资源数（按兼容类分组）。窗口尺寸变化 → 池重建。
- **第一阶段（Cut5）不启用别名**：`alias_slots` 退化为「每资源一槽」，先保证排序/剔除正确、零 diff；
  Cut6 再开真正的复用，单独验证显存与画面。

### 6.3 附件 load/store/resolve 推导（拆分四 pass 的正确性核心）

> **依赖边来自附件**：场景节点声明里只 `reads=[shadow]`，但都 attach `hdr`/`scene_depth`。
> 编译期把「attach 某资源（color 或 depth）」视为对该资源的**读+写**依赖（保守：首写者虽 Clear
> 不读旧值，但其前无写者，保守无害）。据此建 写者→读者 边，才能排出
> `depth_prepass→outline→opaque→transparent`（否则仅凭 reads[] 缺乏边，拓扑无法定序）。
> 同资源多写者按声明顺序做 Kahn 稳定 tie-break，得到确定顺序。

按 `order` 扫描每个资源的写者节点序列，对 `Auto` 项推导最终值：

| 项 | 规则 |
|---|---|
| 颜色 load | 该资源的**首个颜色写者** → `Clear(desc.clear)`；后续写者 → `Load`（保留前序结果） |
| 颜色 store | 一律 `Store`（后续要采样/解析）；纯中间且无读者可 `Discard`（优化，暂不启用） |
| 颜色 resolve | `samples>1` 时，**最后一个颜色写者** → `resolve_target=Some(解析视图)`；其余 → `None` |
| 深度 load | 该资源的**首个深度写者** → `Clear(1.0)`；后续 → `Load`（Depth32Float 无损） |
| 深度 store | 一律 `Store` |
| 显式覆盖 | 声明非 `Auto`（如历史帧 `Load`）则尊重声明，不参与推导 |

落到标准帧：
- `scene_depth`：首写者 = `depth_prepass`（有描边时）或 `opaque`（无描边时）→ Clear；其余 Load。
- `hdr`：首颜色写者 = `outline`（有描边）或 `opaque`（无描边）→ Clear(bg)；末颜色写者 = `transparent`
  （有透明）或 `opaque`/`outline` → 解析 MSAA。
- **剔除联动**：若某 pass 被死 pass 剔除（如无透明材质），首/末写者自动顺延到存活节点，
  clear/resolve 责任随之转移——这正是拆分后图的优势，单节点做不到。

> 推导是纯算法、GPU-free，进 cross-types 单测：构造「有/无描边 × 有/无透明」四种组合，
> 断言首写 Clear、末写 resolve、中间 Load，且剔除后责任正确转移。

---

## 7. 执行器（renderer-core）

### 7.1 职责
1. 按 `CompiledGraph.order` 遍历存活节点。
2. 资源准备：瞬态从池取/建（按 alias_slot），持久复用，导入用 `bind_imported` 的视图。
3. `Raster`：组装 `RenderPassDescriptor`（附件视图 + load/store + resolve），`begin_render_pass`，
   调执行回调逐 stage 录制。
4. `External`：构造 `PresentFrame` 调 `PresentOverlay`。
5. 统一 `encoder.finish()` → `queue.submit` →（窗口）`present`。

### 7.2 资源池

```rust
struct TexturePool {
    // key = (format, width, height, samples, usage)
    free: HashMap<PoolKey, Vec<wgpu::Texture>>,
    // 每帧按 alias_slot 取/还；尺寸变化清空重建
}
```
- 复用现有 `create_scene_color` / `create_resolve_target` / `create_depth_texture`。
- MSAA 资源池化时附件与解析目标成对管理（沿用 `ColorTarget`）。
- 池只缓存纹理对象；绑定组（tonemap/blit/shadow）在资源视图变化时重建（沿用 `rebind` 逻辑）。

### 7.3 与现有渲染主流程的对接

| 现状 | 图化后 |
|---|---|
| `prepare_frame()` | 不变（CPU 侧） |
| `encode_shadow` | `shadow_cast` 节点回调 |
| `encode_scene(hdr)`（含 4 stage + FPS） | `scene` 节点回调（逐字搬） |
| `encode_tonemap` | `tonemap` 节点回调 |
| `encode_blit(view)` | `blit` 节点回调（surface 为导入资源） |
| `overlay.encode(PresentFrame)` | `gui` External 节点 |
| `render_offscreen` / `render_frame_inner` 分叉 | 同一图，换 `outputs` |
| `recreate_targets` | 池失效 + 导入重绑 |

---

## 8. 与材质 IR / 着色后端的集成

- **正交两层**：材质 IR（Cut3）决定 `MaterialProfile`（参数 + 状态 + 后端名）；
  RenderGraph 决定 pass 拓扑与目标。二者在 `scene` 节点汇合：
  节点回调按 `mesh.material_backend(group)` 选 per-backend 管线（Cut4 已落地）。
- **后端贡献 stage 内容**：`ShadingBackend` 已有 `material_layout` / `material_bind_group` /
  shader module。图节点不新增后端契约——后端仍只负责「材质怎么绑、管线怎么建」，
  「画到哪张 RT、按什么顺序」由图声明。未来后端可注册 `Custom` stage（如 toon 专用描边变体），
  通过 stage 名 → 回调注册表接入，**不反向依赖图**。
- **mmd 扩展直插**：mmd 解析前端产 `MaterialIr` → compile → `MaterialProfile`（后端名 "toon"），
  图里 toon 材质自动走 toon 管线与 6 槽布局。新增扩展无需改图核心，只需注册后端 + stage 回调。

---

## 9. 标准帧的图表达（落地对照表）

| 节点 | 类型 | reads | writes | 附件（Auto→编译推导） | stages | 备注 |
|---|---|---|---|---|---|---|
| `shadow_cast` | Raster | — | shadow | depth=shadow(Clear1,Store) | ShadowCast | 固定1024²，持久，不看相机 |
| `depth_prepass` | Raster | — | scene_depth | depth=scene_depth(首写Clear1,Store) | SceneDepthPrepass | depth-only，无颜色附件 |
| `outline` | Raster | shadow | hdr, scene_depth | color=hdr(首写Clear bg), depth=scene_depth(Load) | SceneOutline | 有描边才存活；cull Front |
| `opaque` | Raster | shadow | hdr, scene_depth | color=hdr(Load), depth=scene_depth(Load) | SceneOpaque | 绑阴影 group2 |
| `transparent` | Raster | shadow | hdr, scene_depth | color=hdr(末写→resolve), depth=scene_depth(Load) | SceneTransparent | 有透明才存活；MSAA 在此解析 |
| `tonemap` | Raster | hdr | present | color=present(Clear black,Store) | FullscreenTriangle | hdr→显示值，唯一换值步 |
| `blit` | Raster | present | surface | color=surface(Clear black,Store) | FullscreenTriangle | 仅窗口路径存活 |
| `gui` | External | surface | surface | — | — | 应用叠加，仅窗口路径存活 |

> 附件 load/store/resolve 全部声明 `Auto`，由 §6.3 按执行顺序推导；首/末写者随死 pass 剔除自动顺延。
> 无描边时 `outline` 被剔除，hdr 首写责任落到 `opaque`；无透明时 `transparent` 被剔除，resolve 落到 `opaque`。

```
shadow_cast ─► depth_prepass ─► outline ─► opaque ─► transparent ─► tonemap ─► blit ─► gui ─► [surface]
  (shadow)      (scene_depth)   (hdr,depth) (hdr,depth) (hdr,depth)   (present)  (surface)
                                                                   └─ outputs=[present] 离屏：blit/gui 剔除
```

---

## 10. GUI / 叠加 / FPS 处理

- **GUI（egui）**：`External` 节点，消费导入 surface，走现有 `PresentOverlay` trait。
  内核不认识 egui；应用层（app-desktop）实现 trait。离屏 outputs 不含 surface → GUI 节点被剔除，
  黄金图不变。
- **FPS / 诊断叠加**：内置 FPS 文字层已剔除（与应用层 egui 诊断面板冗余）。帧率/帧时由
  egui 面板独立测量显示（`External` gui 节点），内核不再渲染任何诊断文字，也不背 glyphon 依赖。
- **多叠加顺序**：External 节点按声明顺序排在 blit 之后；多个 GUI 层可声明多个 External 节点。

---

## 11. 迁移路线（分刀，每刀独立提交 + 验证）

| 刀 | 内容 | 验证门禁 | 行为变更 |
|---|---|---|---|
| **Cut5a** | 扩展 cross-types 资源/pass 声明 + 编译（生命周期/别名规划算法，单测） | cross-types 单测全绿 | 无（纯 additive） |
| **Cut5b** | core 执行器 + 资源映射 + 内置节点回调（逐字搬 encode_*），**池=每资源一槽，不启用别名/剔除开关** | 全量测试 + lit 黄金图零 diff + 阿哈 PMX 零 diff | 无（表达等价） |
| **Cut5c** | 渲染主流程切到图（render_offscreen/frame 统一），删手写顺序分叉 | 同上零 diff | 无 |
| **Cut6** | 启用死 pass 剔除（离屏砍 blit/gui）+ 瞬态别名池化 | 零 diff + 显存占用下降断言 + resize 压力测试 | 有（资源复用），单独验证 |
| **Cut7** | 门禁脚本 / 文档 / 可选 serde 序列化图 + inspector 调试视图 | check.ps1 全绿 | 视情况 |

> 每刀严格 `cargo fmt` + `clippy -D warnings` + `cargo test`；结构刀要求阿哈 PMX 逐像素 diff=0（用户自验）。
> 用户工作区自有改动（docs / scene.rs 注释 / .idea）全程不卷入提交。

---

## 12. 后续扩展（接口预留，本阶段不实现）

- **后处理链**：bloom/SSAO/AA 只是新增 Transient 资源 + Raster 节点（FullscreenTriangle stage），
  `SizeSource::Window{scale:0.5}` 支持半分辨率中间图。声明即接入，不改执行器。
- **TAA / 历史帧**：`Persistence::Persistent` + `ClearValue::None(Load)` 保留上一帧；
  新增 `history` 资源与「读历史→写当前→交换」节点对。编译期生命周期跨帧需特殊标记（预留 `cross_frame: bool`）。
- **异步计算**：`QueueClass::Compute` + `PassKind::Compute` 已在枚举预留；执行器待 wgpu 多队列支持后接入。
- **多相机 / 分屏**：同一图声明多组 scene/tonemap 节点，写不同导入 surface 区域；资源按相机分组。
- **调试视图**：inspector 把 `CompiledGraph`（order/lifetimes/alias_slots）序列化（可选 serde）可视化。
- **图序列化**：可选 `serde` feature，把声明导出 JSON 供离线分析与回归对比。

---

## 13. 风险与对策

| 风险 | 对策 |
|---|---|
| 拆分四 pass 的 MSAA/深度跨驱动一致性 | §6.3 推导首写 Clear/末写 resolve/中间 Load；Cut5b 在 AMD+阿哈 PMX 复核零 diff；不一致则执行器合并兼容节点回退（见下） |
| 池化复用引入残影/未清资源 | 别名槽兼容类严格匹配 format/size/samples/usage；首写 pass 强制 Clear；Cut6 单独验证 |
| 执行回调借用 Renderer 与池可变借用冲突 | 视图先解析进 `ResourceViews`（不可变快照），回调只读 Renderer + 可变 encoder/pass |
| 导入 surface 每帧视图变化 | `bind_imported` 每帧重绑；blit/gui 绑定组随视图重建 |
| 编译算法复杂度随 pass 数增长 | pass 数个位数～十几，O(P+R) 拓扑 + 贪心着色足够；不做通用图优化 |
| 过度设计（屏障/异步/节点图） | §0/§1 明确非目标；wgpu 自动同步，不造伪需求 |
| MSAA 跨驱动多 pass 累积非逐位一致（回退） | 执行器把「共享同一 MSAA 颜色+深度、load/store 兼容」的相邻节点合并回一个 render pass（声明仍是 4 节点，执行合并），等价旧单 pass 路径；以开关控制，黄金图复核后决定默认 |

---

## 14. 待用户拍板的决策点

1. **场景节点粒度**：✅ 已决策——拆成 4 个独立节点（depth_prepass/outline/opaque/transparent），零 diff 靠 §6.3 推导 load/store/resolve 保证，Cut5b 在 AMD+阿哈 PMX 复核 MSAA。
2. **资源类别三分**（Transient/Persistent/Imported）与阴影归 Persistent，是否认可。
3. **MSAA 解析建模**（samples + 自动 resolve，读看解析视图）是否符合预期。
4. **Cut5 拆 a/b/c 三小刀**（声明→执行器→主流程切换）还是合并为一刀提交。
5. **别名池化放 Cut6**（Cut5 先每资源一槽保零 diff），是否同意此切分。
6. **Compute/异步/serde/inspector** 仅预留接口、本阶段不实现，是否认可。
7. 文档落点 `docs/RENDERGRAPH.md`（本文件）是否合适，是否随 Cut5a 一起提交。

> 认可后按 §11 逐刀推进；任一决策点要改，现在调整声明/接口，避免返工。