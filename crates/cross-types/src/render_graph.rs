//! RenderGraph：声明式帧图（无 GPU 的声明 + 编译）。
//!
//! 这里只描述「一帧由哪些 pass 组成、各自读写哪些资源、附件怎么 load/store/resolve」，
//! 并把它编译成一个可执行计划：校验 → 死 pass 剔除 → 拓扑排序 → 附件语义推导 →
//! 生命周期分析 → 瞬态资源别名规划。真正的资源分配与执行由 renderer-core 的执行器
//! 消费 [`CompiledGraph`] 完成。
//!
//! 不做自动屏障推导（wgpu 在 pass 之间自动同步）、不做异步计算队列——那是后续阶段的事。
//! 场景四阶段（深度预通道 / 描边 / 不透明 / 透明）各为独立节点，附件 load/store/resolve
//! 声明为 [`LoadOp::Auto`] / [`Resolve::Auto`]，由编译期按执行顺序推导（见 [`RenderGraph::compile`]）。

use anyhow::{bail, Result};

/// 资源句柄：指向 [`RenderGraph::resources`] 的下标。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ResourceId(pub usize);

/// 资源格式（GPU 无关的枚举，执行器映射到 `wgpu::TextureFormat`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResourceFormat {
    Rgba8Unorm,
    Rgba8UnormSrgb,
    Bgra8UnormSrgb,
    Rgba16Float,
    R32Float,
    Depth32Float,
    Depth24PlusStencil8,
}

/// 资源尺寸来源。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SizeSource {
    /// 跟随呈现目标尺寸，`scale` 为分辨率倍率（1.0 全分辨率，0.5 半分辨率）。
    Window { scale: f32 },
    /// 固定尺寸（如阴影图 1024²）。
    Fixed { width: u32, height: u32 },
}

/// 资源用途位标志（执行器映射到 `wgpu::TextureUsages`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ResourceUsage(u8);

impl ResourceUsage {
    pub const NONE: Self = Self(0);
    pub const COLOR_ATTACHMENT: Self = Self(1);
    pub const DEPTH_ATTACHMENT: Self = Self(2);
    pub const SAMPLED: Self = Self(4);
    pub const COPY_SRC: Self = Self(8);
    pub const COPY_DST: Self = Self(16);

    pub fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

impl std::ops::BitOr for ResourceUsage {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

/// 资源语义类别：颜色附件还是深度附件。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResourceKind {
    Color,
    Depth,
}

/// 资源生命周期类别。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Persistence {
    /// 帧内临时 RT，可被池化 / 别名复用。
    Transient,
    /// 跨帧保留，每帧重写但不释放（阴影图、未来的历史帧）。
    Persistent,
    /// 外部创建、图只引用不拥有（surface 纹理）。
    Imported,
}

/// 首次写入时的清屏值。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ClearValue {
    Color([f32; 4]),
    Depth(f32),
    DepthStencil(f32, u32),
}

/// 一个帧资源的描述。
#[derive(Clone, Debug, PartialEq)]
pub struct ResourceDesc {
    pub name: String,
    pub format: ResourceFormat,
    pub size: SizeSource,
    pub samples: u32,
    pub usage: ResourceUsage,
    pub kind: ResourceKind,
    pub persistence: Persistence,
    /// 首写者的清屏值；`None` 时按 kind 取默认（颜色黑、深度 1.0）。
    pub clear: Option<ClearValue>,
}

impl ResourceDesc {
    /// 固定尺寸深度资源（默认瞬态、单采样、深度附件 + 采样）。
    pub fn fixed_depth(name: impl Into<String>, width: u32, height: u32) -> Self {
        Self {
            name: name.into(),
            format: ResourceFormat::Depth32Float,
            size: SizeSource::Fixed { width, height },
            samples: 1,
            usage: ResourceUsage::DEPTH_ATTACHMENT | ResourceUsage::SAMPLED,
            kind: ResourceKind::Depth,
            persistence: Persistence::Transient,
            clear: Some(ClearValue::Depth(1.0)),
        }
    }

    /// 窗口尺寸深度资源。
    pub fn window_depth(name: impl Into<String>, scale: f32) -> Self {
        Self {
            size: SizeSource::Window { scale },
            ..Self::fixed_depth(name, 1, 1)
        }
    }

    /// 窗口尺寸颜色资源。
    pub fn window_color(name: impl Into<String>, format: ResourceFormat, scale: f32) -> Self {
        Self {
            name: name.into(),
            format,
            size: SizeSource::Window { scale },
            samples: 1,
            usage: ResourceUsage::COLOR_ATTACHMENT | ResourceUsage::SAMPLED,
            kind: ResourceKind::Color,
            persistence: Persistence::Transient,
            clear: Some(ClearValue::Color([0.0, 0.0, 0.0, 1.0])),
        }
    }

    /// 固定尺寸颜色资源。
    pub fn fixed_color(
        name: impl Into<String>,
        format: ResourceFormat,
        width: u32,
        height: u32,
    ) -> Self {
        Self {
            size: SizeSource::Fixed { width, height },
            ..Self::window_color(name, format, 1.0)
        }
    }

    pub fn samples(mut self, samples: u32) -> Self {
        self.samples = samples.max(1);
        self
    }

    pub fn persistent(mut self) -> Self {
        self.persistence = Persistence::Persistent;
        self
    }

    pub fn imported(mut self) -> Self {
        self.persistence = Persistence::Imported;
        self
    }

    pub fn usage(mut self, usage: ResourceUsage) -> Self {
        self.usage = usage;
        self
    }

    pub fn clear_color(mut self, rgba: [f32; 4]) -> Self {
        self.clear = Some(ClearValue::Color(rgba));
        self
    }

    pub fn clear_depth(mut self, depth: f32) -> Self {
        self.clear = Some(ClearValue::Depth(depth));
        self
    }

    /// 首写者实际使用的清屏值（`clear` 为 `None` 时按 kind 取默认）。
    fn effective_clear(&self) -> ClearValue {
        self.clear.unwrap_or(match self.kind {
            ResourceKind::Color => ClearValue::Color([0.0, 0.0, 0.0, 1.0]),
            ResourceKind::Depth => ClearValue::Depth(1.0),
        })
    }

    /// 别名兼容：格式 / 尺寸 / 采样 / 用途 / 类别完全一致才可共享池槽。
    fn alias_compatible(&self, other: &Self) -> bool {
        self.format == other.format
            && self.size == other.size
            && self.samples == other.samples
            && self.usage == other.usage
            && self.kind == other.kind
    }
}

/// pass 节点类型。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassKind {
    /// 一个 wgpu render pass（可含多个有序 draw stage）。
    Raster,
    /// 应用层叠加（GUI），借用 encoder 往导入目标画。
    External,
    /// 预留：异步计算（本阶段执行器拒绝，编译期报错）。
    Compute,
}

/// 队列类别（预留多队列；本阶段只走 Graphics）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueueClass {
    Graphics,
    Compute,
}

/// 附件加载操作。`Auto` 由编译期按资源首写 / 末写推导。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LoadOp {
    Auto,
    Clear(ClearValue),
    Load,
}

/// 附件存储操作。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreOp {
    Store,
    /// 优化预留：纯中间且无读者可丢弃（本阶段不启用）。
    Discard,
}

/// MSAA 解析策略。`Auto` = 仅最后一个颜色写者解析。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resolve {
    Auto,
    Never,
    Always,
}

/// 颜色附件声明。
#[derive(Clone, Debug)]
pub struct ColorAttachment {
    pub resource: ResourceId,
    pub load: LoadOp,
    pub store: StoreOp,
    pub resolve: Resolve,
}

/// 深度附件声明。
#[derive(Clone, Debug)]
pub struct DepthAttachment {
    pub resource: ResourceId,
    pub load: LoadOp,
    pub store: StoreOp,
}

/// 光栅附件集合。
#[derive(Clone, Debug, Default)]
pub struct Attachments {
    pub color: Vec<ColorAttachment>,
    pub depth: Option<DepthAttachment>,
}

/// FPS 叠加类别（预留多种叠加）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FpsOverlayKind {
    Fps,
}

/// 节点内的有序 draw 阶段。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DrawStage {
    SceneDepthPrepass,
    SceneOutline,
    SceneOpaque,
    SceneTransparent,
    ShadowCast,
    FullscreenTriangle,
    Overlay(FpsOverlayKind),
    Custom(&'static str),
}

/// 一个 pass 节点。
#[derive(Clone, Debug)]
pub struct PassNode {
    pub name: String,
    pub kind: PassKind,
    pub reads: Vec<ResourceId>,
    pub writes: Vec<ResourceId>,
    pub attachments: Attachments,
    pub stages: Vec<DrawStage>,
    pub queue: QueueClass,
}

impl PassNode {
    pub fn raster(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            kind: PassKind::Raster,
            reads: Vec::new(),
            writes: Vec::new(),
            attachments: Attachments::default(),
            stages: Vec::new(),
            queue: QueueClass::Graphics,
        }
    }

    pub fn external(name: impl Into<String>) -> Self {
        Self {
            kind: PassKind::External,
            ..Self::raster(name)
        }
    }

    pub fn compute(name: impl Into<String>) -> Self {
        Self {
            kind: PassKind::Compute,
            queue: QueueClass::Compute,
            ..Self::raster(name)
        }
    }

    pub fn reads(mut self, ids: impl IntoIterator<Item = ResourceId>) -> Self {
        self.reads.extend(ids);
        self
    }

    pub fn writes(mut self, ids: impl IntoIterator<Item = ResourceId>) -> Self {
        self.writes.extend(ids);
        self
    }

    pub fn color_attachment(
        mut self,
        resource: ResourceId,
        load: LoadOp,
        store: StoreOp,
        resolve: Resolve,
    ) -> Self {
        self.attachments.color.push(ColorAttachment {
            resource,
            load,
            store,
            resolve,
        });
        self
    }

    pub fn depth_attachment(mut self, resource: ResourceId, load: LoadOp, store: StoreOp) -> Self {
        self.attachments.depth = Some(DepthAttachment {
            resource,
            load,
            store,
        });
        self
    }

    pub fn stage(mut self, stage: DrawStage) -> Self {
        self.stages.push(stage);
        self
    }

    pub fn stages(mut self, stages: impl IntoIterator<Item = DrawStage>) -> Self {
        self.stages.extend(stages);
        self
    }

    /// 节点有效读集：显式 reads ∪ 附件资源（attach 视为读+写依赖，见模块说明）。
    fn effective_reads(&self) -> Vec<ResourceId> {
        let mut ids = self.reads.clone();
        for color in &self.attachments.color {
            ids.push(color.resource);
        }
        if let Some(depth) = &self.attachments.depth {
            ids.push(depth.resource);
        }
        ids
    }

    /// 节点有效写集：显式 writes ∪ 附件资源。
    fn effective_writes(&self) -> Vec<ResourceId> {
        let mut ids = self.writes.clone();
        for color in &self.attachments.color {
            ids.push(color.resource);
        }
        if let Some(depth) = &self.attachments.depth {
            ids.push(depth.resource);
        }
        ids
    }
}

/// 声明式帧图。
#[derive(Clone, Debug, Default)]
pub struct RenderGraph {
    pub resources: Vec<ResourceDesc>,
    pub passes: Vec<PassNode>,
    /// 最终输出资源；只有能贡献到输出的 pass 才会被保留。
    pub outputs: Vec<ResourceId>,
}

/// 推导后的加载操作（不含 Auto）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ResolvedLoad {
    Clear(ClearValue),
    Load,
}

/// 推导后的颜色附件操作。
#[derive(Clone, Debug)]
pub struct ResolvedColor {
    pub resource: ResourceId,
    pub load: ResolvedLoad,
    pub store: StoreOp,
    /// 是否在此 pass 末尾解析 MSAA（samples>1 且为末写者，或显式 Always）。
    pub resolve: bool,
}

/// 推导后的深度附件操作。
#[derive(Clone, Debug)]
pub struct ResolvedDepth {
    pub resource: ResourceId,
    pub load: ResolvedLoad,
    pub store: StoreOp,
}

/// 一个节点的最终附件操作。
#[derive(Clone, Debug)]
pub struct ResolvedPass {
    pub pass: usize,
    pub color: Vec<ResolvedColor>,
    pub depth: Option<ResolvedDepth>,
}

/// 资源生命周期：在执行顺序中的首写 / 末读位置。
#[derive(Clone, Copy, Debug)]
pub struct Lifetime {
    pub resource: ResourceId,
    pub first: usize,
    pub last: usize,
}

/// 瞬态资源别名槽：生命周期不重叠且兼容的资源共享一个池槽。
#[derive(Clone, Debug)]
pub struct AliasSlot {
    pub slot: usize,
    pub resources: Vec<ResourceId>,
    pub desc: ResourceDesc,
}

/// 编译结果：可执行顺序 + 存活资源 + 附件操作 + 生命周期 + 别名规划。
#[derive(Clone, Debug)]
pub struct CompiledGraph {
    /// 存活 pass 在 [`RenderGraph::passes`] 中的下标，按执行顺序排列。
    pub order: Vec<usize>,
    /// 存活 pass 触及的资源。
    pub live_resources: Vec<ResourceId>,
    /// 每个存活节点的最终附件 load/store/resolve（与 `order` 同序）。
    pub resolved_ops: Vec<ResolvedPass>,
    /// 每个存活资源的生命周期（首写 / 末读的执行位置）。
    pub lifetimes: Vec<Lifetime>,
    /// 瞬态资源别名槽（Cut5 执行器暂按每资源一槽使用，Cut6 启用复用）。
    pub alias_slots: Vec<AliasSlot>,
}

impl RenderGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_resource(&mut self, desc: ResourceDesc) -> ResourceId {
        let id = ResourceId(self.resources.len());
        self.resources.push(desc);
        id
    }

    /// 声明一个导入资源（外部创建，执行期绑定真实视图）。
    pub fn import_resource(&mut self, desc: ResourceDesc) -> ResourceId {
        self.add_resource(desc.imported())
    }

    pub fn add_pass(&mut self, pass: PassNode) -> usize {
        let index = self.passes.len();
        self.passes.push(pass);
        index
    }

    /// 编译：校验 → 死 pass 剔除 → 拓扑排序 → 附件推导 → 生命周期 → 别名规划。
    pub fn compile(&self) -> Result<CompiledGraph> {
        let resource_count = self.resources.len();
        let pass_count = self.passes.len();

        // [1] 校验。
        for pass in &self.passes {
            if pass.kind == PassKind::Compute {
                bail!("pass '{}' 是 Compute 节点，本阶段执行器尚不支持", pass.name);
            }
            for id in pass
                .effective_reads()
                .iter()
                .chain(pass.effective_writes().iter())
            {
                if id.0 >= resource_count {
                    bail!("pass '{}' 引用了不存在的资源 {:?}", pass.name, id);
                }
            }
            // 同一光栅 pass 内颜色附件与深度附件采样数必须一致（wgpu 约束）。
            let mut samples: Option<u32> = None;
            for color in &pass.attachments.color {
                let s = self.resources[color.resource.0].samples;
                if let Some(prev) = samples {
                    if prev != s {
                        bail!("pass '{}' 附件采样数不一致（{} vs {}）", pass.name, prev, s);
                    }
                }
                samples = Some(s);
            }
            if let Some(depth) = &pass.attachments.depth {
                let s = self.resources[depth.resource.0].samples;
                if let Some(prev) = samples {
                    if prev != s {
                        bail!(
                            "pass '{}' 深度与颜色采样数不一致（{} vs {}）",
                            pass.name,
                            prev,
                            s
                        );
                    }
                }
            }
        }
        for id in &self.outputs {
            if id.0 >= resource_count {
                bail!("输出资源 {:?} 不存在", id);
            }
        }

        // 每个资源的有效写者列表（含附件）；读者在剔除/排序时按需取 effective_reads。
        let mut writers: Vec<Vec<usize>> = vec![Vec::new(); resource_count];
        for (index, pass) in self.passes.iter().enumerate() {
            for id in pass.effective_writes() {
                if !writers[id.0].contains(&index) {
                    writers[id.0].push(index);
                }
            }
        }

        // [2] 死 pass 剔除：从输出资源反向可达。
        let mut live_pass = vec![false; pass_count];
        let mut live_resource = vec![false; resource_count];
        let mut stack: Vec<usize> = Vec::new();
        for id in &self.outputs {
            live_resource[id.0] = true;
            for &writer in &writers[id.0] {
                if !live_pass[writer] {
                    live_pass[writer] = true;
                    stack.push(writer);
                }
            }
        }
        while let Some(index) = stack.pop() {
            for id in self.passes[index].effective_reads() {
                if !live_resource[id.0] {
                    live_resource[id.0] = true;
                    for &writer in &writers[id.0] {
                        if !live_pass[writer] {
                            live_pass[writer] = true;
                            stack.push(writer);
                        }
                    }
                }
            }
            for id in self.passes[index].effective_writes() {
                live_resource[id.0] = true;
            }
        }

        // [3] 拓扑排序（只排存活 pass）。
        // 同资源的多个写者按声明顺序串成链（写者[i]→写者[i+1]），表达「后续写者 Load
        // 前序结果」的先后；非写者的读者依赖该资源的全部写者。附件读只用于上面的剔除
        // 可达性，不在此建双向边——否则同资源多写者会互相成环。
        let live_indices: Vec<usize> = (0..pass_count).filter(|&i| live_pass[i]).collect();
        let mut indegree = vec![0usize; pass_count];
        let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); pass_count];
        for (r, writers_r) in writers.iter().enumerate() {
            let ws: Vec<usize> = writers_r
                .iter()
                .copied()
                .filter(|&i| live_pass[i])
                .collect();
            for pair in ws.windows(2) {
                dependents[pair[0]].push(pair[1]);
                indegree[pair[1]] += 1;
            }
            for &reader in &live_indices {
                if ws.contains(&reader) {
                    continue; // 写者之间的先后由链表达
                }
                if self.passes[reader]
                    .effective_reads()
                    .contains(&ResourceId(r))
                {
                    for &writer in &ws {
                        dependents[writer].push(reader);
                        indegree[reader] += 1;
                    }
                }
            }
        }
        let mut queue: Vec<usize> = live_indices
            .iter()
            .copied()
            .filter(|&i| indegree[i] == 0)
            .collect();
        let mut order = Vec::with_capacity(live_indices.len());
        while !queue.is_empty() {
            // 取声明下标最小者，保证同资源多写者按声明顺序定序。
            let pos = queue
                .iter()
                .enumerate()
                .min_by_key(|&(_, &i)| i)
                .map(|(p, _)| p)
                .unwrap();
            let index = queue.remove(pos);
            order.push(index);
            for &next in &dependents[index] {
                indegree[next] -= 1;
                if indegree[next] == 0 {
                    queue.push(next);
                }
            }
        }
        if order.len() != live_indices.len() {
            bail!("RenderGraph 存在循环依赖，无法拓扑排序");
        }

        // [4] 附件 load/store/resolve 推导。
        let resolved_ops = self.resolve_attachments(&order);

        // [5] 生命周期：每个存活资源在执行顺序中的首写 / 末读位置。
        let lifetimes = self.compute_lifetimes(&order, &live_resource);

        // [6] 瞬态资源别名规划（贪心区间着色）。
        let alias_slots = self.plan_aliases(&lifetimes);

        let live_resources = (0..resource_count)
            .filter(|&i| live_resource[i])
            .map(ResourceId)
            .collect();
        Ok(CompiledGraph {
            order,
            live_resources,
            resolved_ops,
            lifetimes,
            alias_slots,
        })
    }

    /// 按执行顺序推导每个节点附件的最终 load/store/resolve。
    fn resolve_attachments(&self, order: &[usize]) -> Vec<ResolvedPass> {
        // 每个资源的首 / 末颜色写者、首深度写者（执行位置）。
        let mut first_color: Vec<Option<usize>> = vec![None; self.resources.len()];
        let mut last_color: Vec<Option<usize>> = vec![None; self.resources.len()];
        let mut first_depth: Vec<Option<usize>> = vec![None; self.resources.len()];
        for (pos, &index) in order.iter().enumerate() {
            let pass = &self.passes[index];
            for color in &pass.attachments.color {
                let r = color.resource.0;
                first_color[r].get_or_insert(pos);
                last_color[r] = Some(pos);
            }
            if let Some(depth) = &pass.attachments.depth {
                first_depth[depth.resource.0].get_or_insert(pos);
            }
        }

        order
            .iter()
            .enumerate()
            .map(|(pos, &index)| {
                let pass = &self.passes[index];
                let color = pass
                    .attachments
                    .color
                    .iter()
                    .map(|att| {
                        let desc = &self.resources[att.resource.0];
                        let load = match att.load {
                            LoadOp::Clear(v) => ResolvedLoad::Clear(v),
                            LoadOp::Load => ResolvedLoad::Load,
                            LoadOp::Auto => {
                                if first_color[att.resource.0] == Some(pos) {
                                    ResolvedLoad::Clear(desc.effective_clear())
                                } else {
                                    ResolvedLoad::Load
                                }
                            }
                        };
                        let resolve = match att.resolve {
                            Resolve::Always => true,
                            Resolve::Never => false,
                            Resolve::Auto => {
                                desc.samples > 1 && last_color[att.resource.0] == Some(pos)
                            }
                        };
                        ResolvedColor {
                            resource: att.resource,
                            load,
                            store: att.store,
                            resolve,
                        }
                    })
                    .collect();
                let depth = pass.attachments.depth.as_ref().map(|att| {
                    let desc = &self.resources[att.resource.0];
                    let load = match att.load {
                        LoadOp::Clear(v) => ResolvedLoad::Clear(v),
                        LoadOp::Load => ResolvedLoad::Load,
                        LoadOp::Auto => {
                            if first_depth[att.resource.0] == Some(pos) {
                                ResolvedLoad::Clear(desc.effective_clear())
                            } else {
                                ResolvedLoad::Load
                            }
                        }
                    };
                    ResolvedDepth {
                        resource: att.resource,
                        load,
                        store: att.store,
                    }
                });
                ResolvedPass {
                    pass: index,
                    color,
                    depth,
                }
            })
            .collect()
    }

    /// 每个存活资源的首写 / 末读执行位置。
    fn compute_lifetimes(&self, order: &[usize], live_resource: &[bool]) -> Vec<Lifetime> {
        let mut first: Vec<Option<usize>> = vec![None; self.resources.len()];
        let mut last: Vec<Option<usize>> = vec![None; self.resources.len()];
        for (pos, &index) in order.iter().enumerate() {
            let pass = &self.passes[index];
            for id in pass.effective_writes() {
                first[id.0].get_or_insert(pos);
                last[id.0] = Some(pos);
            }
            for id in pass.effective_reads() {
                first[id.0].get_or_insert(pos);
                last[id.0] = Some(pos);
            }
        }
        (0..self.resources.len())
            .filter(|&i| live_resource[i])
            .filter_map(|i| {
                Some(Lifetime {
                    resource: ResourceId(i),
                    first: first[i]?,
                    last: last[i]?,
                })
            })
            .collect()
    }

    /// 瞬态资源别名规划：生命周期不重叠且兼容者共享池槽。
    fn plan_aliases(&self, lifetimes: &[Lifetime]) -> Vec<AliasSlot> {
        let mut transient: Vec<&Lifetime> = lifetimes
            .iter()
            .filter(|lt| self.resources[lt.resource.0].persistence == Persistence::Transient)
            .collect();
        transient.sort_by_key(|lt| (lt.first, lt.resource.0));

        let mut slots: Vec<AliasSlot> = Vec::new();
        let mut slot_last: Vec<usize> = Vec::new();
        for lt in transient {
            let desc = &self.resources[lt.resource.0];
            let reuse = slots
                .iter()
                .enumerate()
                .find(|(i, slot)| slot_last[*i] < lt.first && slot.desc.alias_compatible(desc))
                .map(|(i, _)| i);
            match reuse {
                Some(i) => {
                    slots[i].resources.push(lt.resource);
                    slot_last[i] = slot_last[i].max(lt.last);
                }
                None => {
                    let slot = slots.len();
                    slots.push(AliasSlot {
                        slot,
                        resources: vec![lt.resource],
                        desc: desc.clone(),
                    });
                    slot_last.push(lt.last);
                }
            }
        }
        slots
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn color(name: &str) -> ResourceDesc {
        ResourceDesc::window_color(name, ResourceFormat::Rgba8UnormSrgb, 1.0)
    }

    fn pass(name: &str, reads: &[ResourceId], writes: &[ResourceId]) -> PassNode {
        PassNode::raster(name)
            .reads(reads.iter().copied())
            .writes(writes.iter().copied())
    }

    #[test]
    fn linear_chain_orders_by_dependency() {
        let mut graph = RenderGraph::new();
        let a = graph.add_resource(color("a"));
        let b = graph.add_resource(color("b"));
        let out = graph.add_resource(color("out"));
        graph.add_pass(pass("present", &[b], &[out]));
        graph.add_pass(pass("shadow", &[], &[a]));
        graph.add_pass(pass("main", &[a], &[b]));
        graph.outputs = vec![out];
        let compiled = graph.compile().unwrap();
        let names: Vec<_> = compiled
            .order
            .iter()
            .map(|&i| graph.passes[i].name.as_str())
            .collect();
        assert_eq!(names, ["shadow", "main", "present"]);
    }

    #[test]
    fn dead_pass_is_culled() {
        let mut graph = RenderGraph::new();
        let a = graph.add_resource(color("a"));
        let out = graph.add_resource(color("out"));
        let unused = graph.add_resource(color("unused"));
        graph.add_pass(pass("main", &[], &[out]));
        graph.add_pass(pass("debug", &[a], &[unused]));
        graph.outputs = vec![out];
        let compiled = graph.compile().unwrap();
        assert_eq!(compiled.order.len(), 1);
        assert_eq!(graph.passes[compiled.order[0]].name, "main");
        assert!(!compiled.live_resources.contains(&unused));
    }

    #[test]
    fn cycle_is_rejected() {
        let mut graph = RenderGraph::new();
        let a = graph.add_resource(color("a"));
        let b = graph.add_resource(color("b"));
        graph.add_pass(pass("p", &[b], &[a]));
        graph.add_pass(pass("q", &[a], &[b]));
        graph.outputs = vec![a];
        assert!(graph.compile().is_err());
    }

    #[test]
    fn invalid_resource_id_is_rejected() {
        let mut graph = RenderGraph::new();
        let out = graph.add_resource(color("out"));
        graph.add_pass(pass("p", &[ResourceId(99)], &[out]));
        graph.outputs = vec![out];
        assert!(graph.compile().is_err());
    }

    #[test]
    fn compute_pass_is_rejected_this_stage() {
        let mut graph = RenderGraph::new();
        let out = graph.add_resource(color("out"));
        graph.add_pass(PassNode::compute("c").writes([out]));
        graph.outputs = vec![out];
        assert!(graph.compile().is_err());
    }

    #[test]
    fn diamond_keeps_both_branches() {
        let mut graph = RenderGraph::new();
        let src = graph.add_resource(color("src"));
        let left = graph.add_resource(color("left"));
        let right = graph.add_resource(color("right"));
        let out = graph.add_resource(color("out"));
        graph.add_pass(pass("split_l", &[src], &[left]));
        graph.add_pass(pass("split_r", &[src], &[right]));
        graph.add_pass(pass("merge", &[left, right], &[out]));
        graph.outputs = vec![out];
        let compiled = graph.compile().unwrap();
        assert_eq!(compiled.order.len(), 3);
        let merge_pos = compiled
            .order
            .iter()
            .position(|&i| graph.passes[i].name == "merge")
            .unwrap();
        assert_eq!(merge_pos, 2);
    }

    /// 标准场景四节点 + tonemap：顺序与附件推导。
    fn scene_graph(
        outline: bool,
        transparent: bool,
        msaa: u32,
    ) -> (RenderGraph, ResourceId, ResourceId) {
        let mut g = RenderGraph::new();
        let shadow = g.add_resource(ResourceDesc::fixed_depth("shadow", 1024, 1024).persistent());
        let depth = g.add_resource(ResourceDesc::window_depth("scene_depth", 1.0).samples(msaa));
        let hdr = g.add_resource(
            ResourceDesc::window_color("hdr", ResourceFormat::Rgba16Float, 1.0)
                .samples(msaa)
                .clear_color([0.02, 0.02, 0.06, 1.0]),
        );
        let present = g.add_resource(ResourceDesc::window_color(
            "present",
            ResourceFormat::Rgba8UnormSrgb,
            1.0,
        ));

        g.add_pass(
            PassNode::raster("shadow_cast")
                .writes([shadow])
                .depth_attachment(shadow, LoadOp::Auto, StoreOp::Store)
                .stage(DrawStage::ShadowCast),
        );
        g.add_pass(
            PassNode::raster("depth_prepass")
                .writes([depth])
                .depth_attachment(depth, LoadOp::Auto, StoreOp::Store)
                .stage(DrawStage::SceneDepthPrepass),
        );
        if outline {
            g.add_pass(
                PassNode::raster("outline")
                    .reads([shadow])
                    .writes([hdr, depth])
                    .color_attachment(hdr, LoadOp::Auto, StoreOp::Store, Resolve::Auto)
                    .depth_attachment(depth, LoadOp::Auto, StoreOp::Store)
                    .stage(DrawStage::SceneOutline),
            );
        }
        g.add_pass(
            PassNode::raster("opaque")
                .reads([shadow])
                .writes([hdr, depth])
                .color_attachment(hdr, LoadOp::Auto, StoreOp::Store, Resolve::Auto)
                .depth_attachment(depth, LoadOp::Auto, StoreOp::Store)
                .stage(DrawStage::SceneOpaque),
        );
        if transparent {
            g.add_pass(
                PassNode::raster("transparent")
                    .reads([shadow])
                    .writes([hdr, depth])
                    .color_attachment(hdr, LoadOp::Auto, StoreOp::Store, Resolve::Auto)
                    .depth_attachment(depth, LoadOp::Auto, StoreOp::Store)
                    .stage(DrawStage::SceneTransparent),
            );
        }
        g.add_pass(
            PassNode::raster("tonemap")
                .reads([hdr])
                .writes([present])
                .color_attachment(
                    present,
                    LoadOp::Clear(ClearValue::Color([0.0; 4])),
                    StoreOp::Store,
                    Resolve::Never,
                )
                .stage(DrawStage::FullscreenTriangle),
        );
        g.outputs = vec![present];
        (g, hdr, depth)
    }

    fn ops_for<'a>(compiled: &'a CompiledGraph, g: &RenderGraph, name: &str) -> &'a ResolvedPass {
        let pos = compiled
            .order
            .iter()
            .position(|&i| g.passes[i].name == name)
            .unwrap();
        &compiled.resolved_ops[pos]
    }

    #[test]
    fn scene_four_passes_order_and_ops() {
        let (g, hdr, depth) = scene_graph(true, true, 4);
        let c = g.compile().unwrap();
        let names: Vec<_> = c.order.iter().map(|&i| g.passes[i].name.as_str()).collect();
        assert_eq!(
            names,
            [
                "shadow_cast",
                "depth_prepass",
                "outline",
                "opaque",
                "transparent",
                "tonemap"
            ]
        );

        // 深度：首写 prepass Clear，其余 Load。
        assert!(matches!(
            ops_for(&c, &g, "depth_prepass")
                .depth
                .as_ref()
                .unwrap()
                .load,
            ResolvedLoad::Clear(ClearValue::Depth(1.0))
        ));
        assert!(matches!(
            ops_for(&c, &g, "outline").depth.as_ref().unwrap().load,
            ResolvedLoad::Load
        ));
        assert!(matches!(
            ops_for(&c, &g, "opaque").depth.as_ref().unwrap().load,
            ResolvedLoad::Load
        ));

        // hdr：首颜色写者 outline Clear，末写者 transparent 解析，中间不解析。
        let outline_hdr = &ops_for(&c, &g, "outline").color[0];
        assert_eq!(outline_hdr.resource, hdr);
        assert!(matches!(
            outline_hdr.load,
            ResolvedLoad::Clear(ClearValue::Color(_))
        ));
        assert!(!outline_hdr.resolve);
        assert!(!ops_for(&c, &g, "opaque").color[0].resolve);
        assert!(ops_for(&c, &g, "transparent").color[0].resolve);
        let _ = depth;
    }

    #[test]
    fn no_outline_transfers_clear_to_opaque() {
        let (g, hdr, _) = scene_graph(false, true, 4);
        let c = g.compile().unwrap();
        assert!(!c.order.iter().any(|&i| g.passes[i].name == "outline"));
        assert!(matches!(
            ops_for(&c, &g, "opaque").color[0].load,
            ResolvedLoad::Clear(ClearValue::Color(_))
        ));
        assert_eq!(ops_for(&c, &g, "opaque").color[0].resource, hdr);
        assert!(ops_for(&c, &g, "transparent").color[0].resolve);
    }

    #[test]
    fn no_transparent_transfers_resolve_to_opaque() {
        let (g, _, _) = scene_graph(true, false, 4);
        let c = g.compile().unwrap();
        assert!(!c.order.iter().any(|&i| g.passes[i].name == "transparent"));
        assert!(ops_for(&c, &g, "opaque").color[0].resolve);
        assert!(!ops_for(&c, &g, "outline").color[0].resolve);
    }

    #[test]
    fn single_sample_never_resolves() {
        let (g, _, _) = scene_graph(true, true, 1);
        let c = g.compile().unwrap();
        for ops in &c.resolved_ops {
            for color in &ops.color {
                assert!(!color.resolve, "单采样不应解析");
            }
        }
    }

    #[test]
    fn explicit_load_overrides_auto() {
        let mut g = RenderGraph::new();
        let r = g.add_resource(color("r"));
        g.add_pass(PassNode::raster("history").writes([r]).color_attachment(
            r,
            LoadOp::Load,
            StoreOp::Store,
            Resolve::Never,
        ));
        g.outputs = vec![r];
        let c = g.compile().unwrap();
        assert!(matches!(
            c.resolved_ops[0].color[0].load,
            ResolvedLoad::Load
        ));
    }

    #[test]
    fn mismatched_samples_rejected() {
        let mut g = RenderGraph::new();
        let a = g.add_resource(color("a").samples(4));
        let d = g.add_resource(ResourceDesc::window_depth("d", 1.0).samples(1));
        g.add_pass(
            PassNode::raster("p")
                .writes([a, d])
                .color_attachment(a, LoadOp::Auto, StoreOp::Store, Resolve::Auto)
                .depth_attachment(d, LoadOp::Auto, StoreOp::Store),
        );
        g.outputs = vec![a];
        assert!(g.compile().is_err());
    }

    #[test]
    fn alias_disjoint_lifetimes_share_slot() {
        let mut g = RenderGraph::new();
        let a = g.add_resource(color("a"));
        let t = g.add_resource(color("t"));
        let b = g.add_resource(color("b"));
        let out = g.add_resource(color("out"));
        // a 生命期 [0,1]，b 生命期 [2,3]，不重叠 → 共享槽。
        g.add_pass(pass("p0", &[], &[a]));
        g.add_pass(pass("p1", &[a], &[t]));
        g.add_pass(pass("p2", &[t], &[b]));
        g.add_pass(pass("p3", &[b], &[out]));
        g.outputs = vec![out];
        let c = g.compile().unwrap();
        let slot_of = |id: ResourceId| {
            c.alias_slots
                .iter()
                .find(|s| s.resources.contains(&id))
                .map(|s| s.slot)
        };
        assert_eq!(slot_of(a), slot_of(b));
        assert_ne!(slot_of(a), slot_of(out));
    }

    #[test]
    fn alias_overlapping_lifetimes_distinct_slots() {
        let mut g = RenderGraph::new();
        let a = g.add_resource(color("a"));
        let b = g.add_resource(color("b"));
        let out = g.add_resource(color("out"));
        g.add_pass(pass("pa", &[], &[a]));
        g.add_pass(pass("pb", &[], &[b]));
        g.add_pass(pass("merge", &[a, b], &[out]));
        g.outputs = vec![out];
        let c = g.compile().unwrap();
        let slot_of = |id: ResourceId| {
            c.alias_slots
                .iter()
                .find(|s| s.resources.contains(&id))
                .map(|s| s.slot)
        };
        assert_ne!(slot_of(a), slot_of(b));
    }

    #[test]
    fn persistent_resource_not_aliased() {
        let mut g = RenderGraph::new();
        let p = g.add_resource(color("p").persistent());
        let out = g.add_resource(color("out"));
        g.add_pass(pass("p0", &[], &[p]));
        g.add_pass(pass("p1", &[p], &[out]));
        g.outputs = vec![out];
        let c = g.compile().unwrap();
        assert!(!c.alias_slots.iter().any(|s| s.resources.contains(&p)));
    }
}
