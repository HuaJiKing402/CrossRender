use std::{path::Path, time::Instant};

use anyhow::{anyhow, Result};
use glam::{Mat3, Mat4, Vec3};

use crate::{
    animation::{AnimationClip, LoopMode},
    backend::BACKEND_LABEL,
    camera::OrbitCamera,
    capture::FrameImage,
    cull::Frustum,
    frame::ColorTarget,
    gpu::GpuContext,
    model::Mesh,
    node::{NodeId, NodeTree},
    overlay::FpsOverlay,
    pass::{PassDraw, PassLayouts, PassSet, ScenePasses},
    pipeline::{PipelineCache, PipelineKey, ShadingModel},
    present::{PresentFrame, PresentOverlay},
    renderer_helpers::{
        blit_bind_group_layout, create_blit_pipeline, create_depth_texture, HDR_FORMAT,
    },
    scene::{
        transparent_draw_order, validate_mesh, FrameUniforms, GpuMesh, Instance, Light, Lighting,
        LEGACY_LIGHT_DIRECTION,
    },
    shading::ShadingRegistry,
    shadow::{fit_light_projection, ShadowMap, SHADOW_MAP_SIZE},
    skinning::Pose,
    tonemap::{Tonemap, TonemapPass},
};

/// 时间戳查询需要的缓冲区：一个接时间戳解析结果，一个给 CPU 映射读回。
///
/// 两者必须分开——`MAP_READ` 不能和 `COPY_DST` 混在同一个 buffer 上。
///
/// 只在适配器支持 `TIMESTAMP_QUERY` 时创建；不支持的设备上整条链路为 `None`，
/// 计时接口直接返回"不支持"，而不是给一个假数字。
struct GpuTimer {
    query_set: wgpu::QuerySet,
    /// 解析查询结果的目标，只给 GPU 用。
    resolve: wgpu::Buffer,
    /// 拷过来再映射，避免整个 resolve buffer 变成 CPU 可读。
    readback: wgpu::Buffer,
}

/// 渲染目标的尺寸与颜色格式。
///
/// 有窗口时这两项来自 surface，无头渲染时由调用方直接给定；其余所有与分辨率
/// 绑定的资源（深度、离屏颜色、blit 绑定）只读这一份。
#[derive(Clone, Copy, Debug)]
struct TargetInfo {
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    /// 场景颜色目标的采样数；1 表示不做多重采样。
    samples: u32,
}

/// 平台无关的渲染器：持有设备上下文、管线与一帧的绘制计划，负责把画面呈现出去。
pub struct Renderer {
    /// 设备层：instance / adapter / device / queue 都从这里借。
    gpu: GpuContext,
    /// 有窗口时才有 surface。无头模式下画面只落在场景颜色目标上。
    surface: Option<wgpu::Surface<'static>>,
    config: Option<wgpu::SurfaceConfiguration>,
    target: TargetInfo,
    pipelines: PipelineCache,
    /// 本帧的 pass 计划：顺序与每步的管线、绘制范围都在这里。
    scene_passes: ScenePasses,
    /// 管线布局：group 0 每对象、group 1 材质；描边与深度预通道用它。
    pipeline_layout: wgpu::PipelineLayout,
    /// surface 类管线的布局：在上面两组之外再挂一组阴影（group 2）。
    surface_layout: wgpu::PipelineLayout,
    /// group 0 的布局：每对象 uniform + 骨骼矩阵。
    object_layout: wgpu::BindGroupLayout,
    /// group 1 的布局：材质 uniform 与贴图。
    material_layout: wgpu::BindGroupLayout,
    /// 着色后端注册表：决定有哪些 surface 管线与材质绑定。
    shading: ShadingRegistry,
    /// 场景里的方向光列表；第一盏决定 toon 色阶轴与高光方向，
    /// 其余灯只叠加颜色（逐光色阶留给后续的光照模型）。
    lights: Vec<Light>,
    /// 场景里的网格资源；实例按下标引用，同模多实例只上传一次几何。
    meshes: Vec<GpuMesh>,
    /// 场景里的实例；不透明分组按这个顺序画，透明分组另按距离排序。
    instances: Vec<Instance>,
    /// 变换层级：每个实例挂在一个节点上，世界变换由父链乘积决定。
    nodes: NodeTree,
    /// 与 `instances` 一一对应的节点下标。
    instance_nodes: Vec<NodeId>,
    /// 本帧通过视锥剔除的实例；与 `instances` 等长，四条 pass 都读它。
    visible: Vec<bool>,
    /// 主光的阴影图；一张固定 1024² 的深度图，每帧重画。
    shadow: ShadowMap,
    sampler: wgpu::Sampler,
    shading_sampler: wgpu::Sampler,
    depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
    /// HDR 中间目标（`Rgba16Float`）：场景的真实辐射值，不再被 0..1 截断。
    /// 与呈现目标同采样数，开 MSAA 时 pass 结束解析成单采样供 tonemap 采样。
    hdr_target: ColorTarget,
    /// 呈现目标（surface 格式、单采样）：tonemap 写这里，blit、回读与截图都看它。
    present_target: ColorTarget,
    /// 动画播放到结尾之后的行为：循环（默认）或停在末帧。
    animation_loop: LoopMode,
    /// 色调映射参数（曲线 + 曝光）与对应的 pass。
    tonemap: Tonemap,
    tonemap_pass: TonemapPass,
    blit_layout: wgpu::BindGroupLayout,
    blit_sampler: wgpu::Sampler,
    blit_pipeline: wgpu::RenderPipeline,
    blit_bind_group: wgpu::BindGroup,
    fps_overlay: Option<FpsOverlay>,
    /// 设备支持时间戳查询时才有值。
    gpu_timer: Option<GpuTimer>,
    camera: OrbitCamera,
    start: Instant,
}

impl Renderer {
    /// 使用内置三角形创建渲染器。
    pub async fn new(
        instance: wgpu::Instance,
        surface: wgpu::Surface<'static>,
        size: (u32, u32),
        backends: wgpu::Backends,
        shading: ShadingRegistry,
    ) -> Result<Self> {
        Self::new_with_mesh(instance, surface, size, backends, Mesh::triangle(), shading).await
    }

    /// 使用自定义网格创建渲染器（无贴图基目录）。
    pub async fn new_with_mesh(
        instance: wgpu::Instance,
        surface: wgpu::Surface<'static>,
        size: (u32, u32),
        backends: wgpu::Backends,
        mesh: Mesh,
        shading: ShadingRegistry,
    ) -> Result<Self> {
        Self::new_with_mesh_and_textures(
            instance,
            surface,
            size,
            backends,
            mesh,
            Path::new(""),
            shading,
        )
        .await
    }

    /// 使用自定义网格与贴图创建渲染器。
    pub async fn new_with_mesh_and_textures(
        instance: wgpu::Instance,
        surface: wgpu::Surface<'static>,
        size: (u32, u32),
        backends: wgpu::Backends,
        mesh: Mesh,
        texture_base_dir: &Path,
        shading: ShadingRegistry,
    ) -> Result<Self> {
        Self::build(
            instance,
            Some(surface),
            size,
            backends,
            mesh,
            texture_base_dir,
            shading,
        )
        .await
    }

    /// 无头渲染器：不创建 surface，画面只落在离屏颜色目标里。
    ///
    /// 截图、画面回归测试都走这里——它们不需要窗口，也不需要交换链。
    pub async fn new_headless(
        instance: wgpu::Instance,
        size: (u32, u32),
        backends: wgpu::Backends,
        mesh: Mesh,
        texture_base_dir: &Path,
        shading: ShadingRegistry,
    ) -> Result<Self> {
        Self::build(
            instance,
            None,
            size,
            backends,
            mesh,
            texture_base_dir,
            shading,
        )
        .await
    }

    async fn build(
        instance: wgpu::Instance,
        surface: Option<wgpu::Surface<'static>>,
        size: (u32, u32),
        backends: wgpu::Backends,
        mesh: Mesh,
        texture_base_dir: &Path,
        shading: ShadingRegistry,
    ) -> Result<Self> {
        validate_mesh(&mesh)?;

        let width = size.0.max(1);
        let height = size.1.max(1);

        // 时间戳查询不是所有适配器都有；有才要，没有就走"不支持"分支。
        // 在编码器里写时间戳需要额外 feature，拿不到就只申请基础的查询能力。
        let gpu = GpuContext::request(instance, backends, surface.as_ref(), |adapter| {
            let available = adapter.features();
            let mut features = wgpu::Features::empty();
            if available.contains(wgpu::Features::TIMESTAMP_QUERY) {
                features |= wgpu::Features::TIMESTAMP_QUERY;
                if available.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS) {
                    features |= wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
                }
            }
            // 贴图块压缩：有就申请，没有就走 RGBA8（加载时会再看设备实际特性）。
            if available.contains(wgpu::Features::TEXTURE_COMPRESSION_BC) {
                features |= wgpu::Features::TEXTURE_COMPRESSION_BC;
            }
            features
        })
        .await?;

        // build 里大量资源创建都要 device / queue / adapter，这里取成本地别名；
        // wgpu 的这些句柄内部是引用计数，clone 只是多一个句柄，不复制资源。
        let device = gpu.device().clone();
        let queue = gpu.queue().clone();
        let adapter = gpu.adapter().clone();

        let gpu_timer = if device.features().contains(
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS,
        ) {
            let byte_size = 2 * std::mem::size_of::<u64>() as u64;
            Some(GpuTimer {
                query_set: device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("frame timestamps"),
                    ty: wgpu::QueryType::Timestamp,
                    count: 2,
                }),
                resolve: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("timestamp resolve"),
                    size: byte_size,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                readback: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("timestamp readback"),
                    size: byte_size,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
            })
        } else {
            log::info!(
                "GPU frame timing unavailable: adapter lacks TIMESTAMP_QUERY or \
                 TIMESTAMP_QUERY_INSIDE_ENCODERS"
            );
            None
        };

        // 有 surface 时必须用它的格式（blit 要往它上面画）；无头时固定选 sRGB RGBA8，
        // 与桌面端 surface 的实际格式一致，截图才和窗口看到的一样。
        let (format, config) = match surface.as_ref() {
            Some(surface) => {
                let capabilities = surface.get_capabilities(&adapter);
                let format = capabilities
                    .formats
                    .iter()
                    .copied()
                    .find(|format| format.is_srgb())
                    .or_else(|| capabilities.formats.first().copied())
                    .ok_or_else(|| anyhow!("surface has no supported texture format"))?;
                let mut config = surface
                    .get_default_config(&adapter, width, height)
                    .ok_or_else(|| anyhow!("surface has no supported default configuration"))?;
                config.format = format;
                surface.configure(&device, &config);
                (format, Some(config))
            }
            None => (wgpu::TextureFormat::Rgba8UnormSrgb, None),
        };

        // 多重采样级别由场景目标的格式特性决定（现在是 HDR 的 f16，不是 surface
        // 格式）；深度附件必须同采样数，跟不上就整体关掉。
        let color_features = adapter.get_texture_format_features(HDR_FORMAT);
        let depth_features =
            adapter.get_texture_format_features(crate::renderer_helpers::DEPTH_FORMAT);
        let mut samples = crate::renderer_helpers::choose_sample_count(color_features.flags);
        if !depth_features.flags.sample_count_supported(samples) {
            samples = 1;
        }
        log::info!("scene target: {HDR_FORMAT:?}, {samples}x samples (present: {format:?})");

        // 绑定布局与采样器是全场景共用的；网格资源与实例各自持有自己的 GPU 数据。
        let object_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("object bind group layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("material sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        // 渐变 / 查找表类贴图不是可平铺纹理：必须 Clamp，
        // 否则采样到边缘附近会回卷到另一端。
        let shading_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shading sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let material_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("material bind group layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        // 第一份资源 + 它的第一个实例（单位变换）。
        // "同模多实例"与"多网格"都是在这之后往 `meshes` / `instances` 里追加。
        let first_mesh = GpuMesh::upload(
            &device,
            &queue,
            mesh,
            texture_base_dir,
            &material_layout,
            &sampler,
            &shading_sampler,
            &shading,
        )?;
        let required = PassSet::scene(first_mesh.has_outline());
        let first_instance = Instance::new(&device, &object_layout, 0, &first_mesh, Mat4::IDENTITY);
        // 第一个实例也挂节点：场景里所有实例的变换都走同一条路径。
        let mut nodes = NodeTree::new();
        let first_node = nodes.add_root(Mat4::IDENTITY);

        // 阴影图先建：surface 管线的布局要把它的绑定组占位算进去。
        let shadow = ShadowMap::new(&device, &object_layout);

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mesh pipeline layout"),
            bind_group_layouts: &[Some(&object_layout), Some(&material_layout)],
            ..Default::default()
        });
        let surface_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("surface pipeline layout"),
            bind_group_layouts: &[
                Some(&object_layout),
                Some(&material_layout),
                Some(shadow.layout()),
            ],
            ..Default::default()
        });

        let mut pipelines = PipelineCache::new(&device, &shading);
        // 场景管线的颜色格式是 HDR 中间目标，与 surface 格式无关：呈现格式由
        // tonemap 管道负责。两者混用会被 wgpu 判为 "pipeline targets 不兼容"。
        let scene_passes = ScenePasses::build(
            &mut pipelines,
            &device,
            PassLayouts {
                base: &pipeline_layout,
                surface: &surface_layout,
            },
            HDR_FORMAT,
            required,
            samples,
            &shading,
        );

        let depth_texture = create_depth_texture(&device, width, height, samples);
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // 颜色链：场景 → HDR 中间目标 → tonemap → 呈现目标 → blit 到 surface。
        // 无头模式这条链停在呈现目标上，回读与截图都从它取数据。
        //
        // 场景原来直接画在 surface 格式的 8 位 sRGB 目标上，值到 1 就截断；
        // 换成 Rgba16Float 之后着色结果按真实辐射值保留，只有 tonemap 这一步
        // 才换成显示值，所以默认的 `None` 曲线必须与旧画面等价。
        let hdr_target = ColorTarget::new(&device, width, height, HDR_FORMAT, samples);
        let present_target = ColorTarget::new(&device, width, height, format, 1);
        let tonemap = Tonemap::default();
        let tonemap_pass = TonemapPass::new(&device, hdr_target.view(), format);
        tonemap_pass.write(&queue, tonemap);

        let blit_layout = blit_bind_group_layout(&device);
        let blit_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("blit sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let blit_pipeline = create_blit_pipeline(&device, &blit_layout, format);
        let blit_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blit bind group"),
            layout: &blit_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(present_target.view()),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&blit_sampler),
                },
            ],
        });

        Ok(Self {
            gpu,
            surface,
            config,
            target: TargetInfo {
                width,
                height,
                format,
                samples,
            },
            pipelines,
            scene_passes,
            pipeline_layout,
            surface_layout,
            object_layout,
            material_layout,
            shading,
            lights: vec![Light::new(LEGACY_LIGHT_DIRECTION, Vec3::ONE)],
            meshes: vec![first_mesh],
            instances: vec![first_instance],
            shadow,
            nodes,
            instance_nodes: vec![first_node],
            visible: vec![true],
            sampler,
            shading_sampler,
            depth_texture,
            depth_view,
            hdr_target,
            present_target,
            animation_loop: LoopMode::default(),
            tonemap,
            tonemap_pass,
            blit_layout,
            blit_sampler,
            blit_pipeline,
            blit_bind_group,
            fps_overlay: None,
            gpu_timer,
            camera: {
                let mut camera = OrbitCamera::default();
                camera.set_viewport(width, height);
                camera
            },
            start: Instant::now(),
        })
    }

    /// 往场景里加一份网格资源，并为它建第一个实例。
    ///
    /// 返回新实例的编号。同一份资源可以再加实例（[`Self::add_instance`]），
    /// 几何只上传一次。
    ///
    /// 若新网格带描边而当前 pass 计划里没有深度预通道，会重建 pass 计划
    /// （管线都在缓存里，重建只是重新组装顺序，不会重复编译）。
    pub fn add_mesh(
        &mut self,
        mesh: Mesh,
        texture_base_dir: &Path,
        transform: Mat4,
    ) -> Result<usize> {
        validate_mesh(&mesh)?;
        let device = self.gpu.device();
        let queue = self.gpu.queue();
        let uploaded = GpuMesh::upload(
            device,
            queue,
            mesh,
            texture_base_dir,
            &self.material_layout,
            &self.sampler,
            &self.shading_sampler,
            &self.shading,
        )?;

        let mesh_index = self.meshes.len();
        let instance = Instance::new(
            device,
            &self.object_layout,
            mesh_index,
            &uploaded,
            transform,
        );
        let has_outline = uploaded.has_outline();
        self.meshes.push(uploaded);
        let node = self.nodes.add_root(transform);
        self.instance_nodes.push(node);
        self.instances.push(instance);
        if has_outline {
            self.ensure_scene_passes();
        }
        Ok(self.instances.len() - 1)
    }

    /// 复制一份已有的资源，挂上独立变换——同模多实例不重复上传几何。
    pub fn add_instance(&mut self, mesh: usize, transform: Mat4) -> Result<usize> {
        let node = self.nodes.add_root(transform);
        self.push_instance(mesh, node, transform)
    }

    /// 把新实例挂到已有节点下面：世界变换跟着父节点走。
    ///
    /// 这是节点树存在的意义——给角色手里挂道具、给灯挂到转动的部件上，
    /// 都只需要填一个父节点。
    pub fn add_instance_under(
        &mut self,
        mesh: usize,
        parent: NodeId,
        local: Mat4,
    ) -> Result<usize> {
        let Some(node) = self.nodes.add_child(parent, local) else {
            return Err(anyhow!("no node {}", parent.index()));
        };
        self.nodes.update_worlds();
        let world = self.nodes.world(node).unwrap_or(local);
        self.push_instance(mesh, node, world)
    }

    fn push_instance(&mut self, mesh: usize, node: NodeId, transform: Mat4) -> Result<usize> {
        let Some(resource) = self.meshes.get(mesh) else {
            return Err(anyhow!("no mesh with index {mesh}"));
        };
        let device = self.gpu.device();
        let instance = Instance::new(device, &self.object_layout, mesh, resource, transform);
        self.instances.push(instance);
        self.instance_nodes.push(node);
        Ok(self.instances.len() - 1)
    }

    /// 实例所在节点；实例下标不存在时返回 `None`。
    pub fn instance_node(&self, instance: usize) -> Option<NodeId> {
        self.instance_nodes.get(instance).copied()
    }

    /// 节点的世界变换（父链乘积）。
    pub fn node_world(&self, node: NodeId) -> Option<Mat4> {
        self.nodes.world(node)
    }

    /// 直接改节点的局部变换；挂在下游的实例与子节点会在下一帧跟上。
    pub fn set_node_local(&mut self, node: NodeId, local: Mat4) -> Result<()> {
        if !self.nodes.set_local(node, local) {
            return Err(anyhow!("no node {}", node.index()));
        }
        self.sync_instance_transforms();
        Ok(())
    }

    pub fn mesh_count(&self) -> usize {
        self.meshes.len()
    }

    pub fn instance_count(&self) -> usize {
        self.instances.len()
    }

    /// 设置单盏方向光（rgb × 强度，a 忽略）；下一帧生效。
    ///
    /// 旧接口，等价于 `set_lights` 只给一盏灯，方向沿用旧版默认。
    pub fn set_light(&mut self, light: [f32; 4]) {
        self.lights = vec![Light::new(
            LEGACY_LIGHT_DIRECTION,
            Vec3::new(light[0], light[1], light[2]),
        )];
    }

    /// 设置整份光源列表；超过 4 盏的部分会被丢掉。
    ///
    /// 第一盏是主光：它决定 toon 色阶轴与高光方向；其余灯只叠颜色。
    pub fn set_lights(&mut self, lights: Vec<Light>) {
        self.lights = lights;
    }

    /// 当前光源列表。
    pub fn lights(&self) -> &[Light] {
        &self.lights
    }

    /// 改一个实例的变换（写的是它所在节点的局部变换）；下一帧生效。
    ///
    /// 实例若挂在父节点下，这里改的是相对父节点的局部值。
    pub fn set_instance_transform(&mut self, instance: usize, transform: Mat4) -> Result<()> {
        let Some(node) = self.instance_nodes.get(instance).copied() else {
            return Err(anyhow!("no instance with index {instance}"));
        };
        self.set_node_local(node, transform)
    }

    /// 让实例的世界变换跟上节点树。
    ///
    /// 父节点动过、或者挂了新子节点之后调用；每帧 `prepare_frame` 里也会走一遍。
    fn sync_instance_transforms(&mut self) {
        self.nodes.update_worlds();
        for (instance, node) in self.instances.iter_mut().zip(&self.instance_nodes) {
            if let Some(world) = self.nodes.world(*node) {
                instance.set_transform(world);
            }
        }
    }

    /// 给单个实例挂动画（`None` 表示回到静止姿态）；同模的另一实例不受影响。
    pub fn set_instance_animation(
        &mut self,
        instance: usize,
        clip: Option<AnimationClip>,
    ) -> Result<()> {
        let Some(target) = self.instances.get_mut(instance) else {
            return Err(anyhow!("no instance with index {instance}"));
        };
        target.set_animation(clip);
        Ok(())
    }

    /// 有描边材质时必须存在深度预通道；场景内容变了就按新内容重建 pass 计划。
    fn ensure_scene_passes(&mut self) {
        let required = PassSet::scene(self.meshes.iter().any(GpuMesh::has_outline));
        if self.scene_passes.has_outline() == required.outline {
            return;
        }
        self.scene_passes = ScenePasses::build(
            &mut self.pipelines,
            self.gpu.device(),
            PassLayouts {
                base: &self.pipeline_layout,
                surface: &self.surface_layout,
            },
            HDR_FORMAT,
            required,
            self.target.samples,
            &self.shading,
        );
    }

    /// 尺寸变化时重建所有与分辨率绑定的目标：深度、离屏颜色、blit 绑定。
    fn recreate_targets(&mut self, width: u32, height: u32) {
        let samples = self.target.samples;
        let format = self.target.format;
        self.target = TargetInfo {
            width,
            height,
            format,
            samples,
        };
        self.depth_texture = create_depth_texture(self.gpu.device(), width, height, samples);
        self.depth_view = self
            .depth_texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.hdr_target = ColorTarget::new(self.gpu.device(), width, height, HDR_FORMAT, samples);
        self.present_target = ColorTarget::new(self.gpu.device(), width, height, format, 1);
        self.tonemap_pass
            .rebind(self.gpu.device(), self.hdr_target.view());
        self.blit_bind_group = self
            .gpu
            .device()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("blit bind group"),
                layout: &self.blit_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(self.present_target.view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.blit_sampler),
                    },
                ],
            });
    }

    pub fn resize(&mut self, size: (u32, u32)) {
        if size.0 == 0 || size.1 == 0 {
            return;
        }
        if self.target.width == size.0 && self.target.height == size.1 {
            return;
        }
        if let Some(config) = self.config.as_mut() {
            config.width = size.0;
            config.height = size.1;
        }
        if let (Some(surface), Some(config)) = (self.surface.as_ref(), self.config.as_ref()) {
            surface.configure(self.gpu.device(), config);
        }
        self.recreate_targets(size.0, size.1);
        self.camera.set_viewport(size.0, size.1);
        if let Some(overlay) = &mut self.fps_overlay {
            overlay.update(self.gpu.queue(), size, Instant::now());
        }
    }

    /// 刷新本帧的逐帧状态：FPS 文本、各实例的动画姿态与每对象 uniforms。
    ///
    /// 有窗口与无头两条渲染路径共用这一段，它们只差最后往哪里提交。
    fn prepare_frame(&mut self) {
        // 节点树的世界变换先落地，实例的世界矩阵从它取；父节点动过的话
        // 这一处就把子实例一起带上了。
        self.sync_instance_transforms();

        let now = Instant::now();
        // 色调映射参数每帧写一次：16 字节，换来"改曝光不用重建绑定"。
        self.tonemap_pass.write(self.gpu.queue(), self.tonemap);
        if let Some(overlay) = &mut self.fps_overlay {
            overlay.tick(now);
            overlay.update(
                self.gpu.queue(),
                (self.target.width, self.target.height),
                now,
            );
            if let Err(error) = overlay.prepare(self.gpu.device(), self.gpu.queue()) {
                log::warn!("{error:#}");
            }
        }

        let elapsed = self.start.elapsed().as_secs_f32();
        let eye = self.camera.eye();
        let view_projection = self.camera.view_projection();
        // 阴影图的取景只跟场景范围与主光方向有关，和相机无关：镜头外的物体
        // 只要影子落进画面里，也必须留在阴影图里。
        let bounds = self.scene_bounds();
        let light_view_projection = fit_light_projection(
            bounds,
            self.lights.first().map(|l| l.direction).unwrap_or_default(),
        );
        let frame = FrameUniforms {
            camera_position: [eye.x, eye.y, eye.z, 1.0],
            view_rotation: Mat4::from_mat3(Mat3::from_mat4(self.camera.view())).to_cols_array_2d(),
            lighting: Lighting::from_lights(&self.lights),
            light_view_projection: light_view_projection.to_cols_array_2d(),
        };

        let queue = self.gpu.queue();
        let loop_mode = self.animation_loop;
        let meshes = &self.meshes;
        for instance in &mut self.instances {
            let Some(resource) = meshes.get(instance.mesh()) else {
                continue;
            };
            // 只有绑定了动画的实例才重算骨骼；其余保持静止姿态，省掉一次全量变换。
            // 秒 → 帧的换算在 clip 里做（含 frame_rate 与结尾策略），这里只给秒数。
            let pose = instance
                .animation()
                .map(|clip| clip.sample_at(elapsed, loop_mode, resource.bones()));
            if let Some(pose) = pose {
                instance.apply_pose(queue, resource.bones(), &pose);
            }
            instance.write_uniforms(queue, &frame, view_projection);
        }

        // 视锥剔除：包围盒完全在视锥外的实例整份跳过，四条 pass 与透明排序共用这份结果。
        let frustum = Frustum::from_view_projection(view_projection);
        self.visible.clear();
        for instance in &self.instances {
            let visible = self
                .meshes
                .get(instance.mesh())
                .map(|mesh| {
                    mesh.bounds()
                        .transformed(instance.transform())
                        .intersects(&frustum)
                })
                .unwrap_or(false);
            self.visible.push(visible);
        }
    }

    /// 本帧这个实例是否通过视锥剔除；还没算过（第一帧之前）按可见处理。
    fn is_visible(&self, instance: usize) -> bool {
        self.visible.get(instance).copied().unwrap_or(true)
    }

    /// 场景在世界空间的包围盒：所有实例的局部盒按各自变换展开后取并集。
    fn scene_bounds(&self) -> (Vec3, Vec3) {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        let mut any = false;
        for instance in &self.instances {
            let Some(mesh) = self.meshes.get(instance.mesh()) else {
                continue;
            };
            let bounds = mesh.bounds().transformed(instance.transform());
            min = min.min(bounds.min_corner());
            max = max.max(bounds.max_corner());
            any = true;
        }
        if any {
            (min, max)
        } else {
            (Vec3::splat(-1.0), Vec3::splat(1.0))
        }
    }

    /// 本帧通过视锥剔除的实例数；上一帧的结果，供统计与调试用。
    pub fn visible_instance_count(&self) -> usize {
        self.visible.iter().filter(|visible| **visible).count()
    }

    /// 从主光方向把不透明几何画进阴影图。
    ///
    /// 这一步不看相机视锥：视锥外的东西也可能把影子投进画面。渲染顺序上它必须
    /// 排在场景 pass 之前，两者之间由 wgpu 自己插入深度写入 → 采样读的同步。
    fn encode_shadow(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("shadow pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: self.shadow.view(),
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(self.shadow.pipeline());
        for instance in &self.instances {
            let Some(mesh) = self.meshes.get(instance.mesh()) else {
                continue;
            };
            pass.set_bind_group(0, instance.bind_group(), &[]);
            mesh.bind(&mut pass);
            // 透明分组不投影：它们的轮廓本来就该被看穿。
            for (_, group) in mesh.opaque_groups() {
                pass.draw_indexed(
                    group.index_start as u32..(group.index_start + group.index_count) as u32,
                    0,
                    0..1,
                );
            }
        }
    }

    /// 把整帧场景画进给定的颜色目标（深度 prepass / 描边 / 不透明 / 透明 / FPS）。
    ///
    /// 目标由调用方决定：现在只有场景这一张，加了后处理之后，第二遍 pass
    /// 也走同一个入口，把数据画到另一张目标上。
    fn encode_scene(&self, encoder: &mut wgpu::CommandEncoder, target: &ColorTarget) {
        self.encode_shadow(encoder);

        // 透明分组跨实例统一排序：一个实例的近处透明面必须排在另一个实例的远处透明面之后。
        let transparent_draws =
            transparent_draw_order(&self.meshes, &self.instances, self.camera.eye());

        // 开 MSAA 时画进多重采样附件，同时指定解析目标：本 pass 结束时
        // 硬件把多个样本平均进单采样纹理，后面的 blit 与回读只看它。
        let color_view = target.attachment_view();
        let resolve_target = target.resolve_target();

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("mesh pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                depth_slice: None,
                resolve_target,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.02,
                        g: 0.02,
                        b: 0.06,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        for scene_pass in self.scene_passes.iter() {
            log::trace!("scene pass: {}", scene_pass.label);
            match scene_pass.draw {
                PassDraw::DepthPrepass => {
                    pass.set_pipeline(self.pipelines.get(scene_pass.pipeline));
                    for (index, instance) in self.instances.iter().enumerate() {
                        if !self.is_visible(index) {
                            continue;
                        }
                        let Some(mesh) = self.meshes.get(instance.mesh()) else {
                            continue;
                        };
                        pass.set_bind_group(0, instance.bind_group(), &[]);
                        mesh.bind(&mut pass);
                        for (_, group) in mesh.opaque_groups() {
                            mesh.draw_group(&mut pass, group);
                        }
                    }
                }
                PassDraw::OutlineGroups => {
                    pass.set_pipeline(self.pipelines.get(scene_pass.pipeline));
                    for (index, instance) in self.instances.iter().enumerate() {
                        if !self.is_visible(index) {
                            continue;
                        }
                        let Some(mesh) = self.meshes.get(instance.mesh()) else {
                            continue;
                        };
                        pass.set_bind_group(0, instance.bind_group(), &[]);
                        mesh.bind(&mut pass);
                        for (_, group) in mesh.outline_groups() {
                            mesh.draw_group(&mut pass, group);
                        }
                    }
                }
                PassDraw::OpaqueGroups => {
                    // surface 类 pass：管线按材质后端逐组选。
                    pass.set_bind_group(2, self.shadow.bind_group(), &[]);
                    for (index, instance) in self.instances.iter().enumerate() {
                        if !self.is_visible(index) {
                            continue;
                        }
                        let Some(mesh) = self.meshes.get(instance.mesh()) else {
                            continue;
                        };
                        pass.set_bind_group(0, instance.bind_group(), &[]);
                        mesh.bind(&mut pass);
                        for (_, group) in mesh.opaque_groups() {
                            pass.set_pipeline(self.pipelines.get(PipelineKey {
                                shading: ShadingModel::Surface(
                                    mesh.material_backend(group.material_index),
                                ),
                                cull: mesh.material_cull(group.material_index),
                                ..scene_pass.pipeline
                            }));
                            mesh.draw_group(&mut pass, group);
                        }
                    }
                }
                PassDraw::TransparentGroupsOrdered => {
                    // 顺序是全局的，所以按 (实例, 分组) 直接画，不按实例分组循环。
                    pass.set_bind_group(2, self.shadow.bind_group(), &[]);
                    for &(instance_index, group_index) in &transparent_draws {
                        if !self.is_visible(instance_index) {
                            continue;
                        }
                        let Some(instance) = self.instances.get(instance_index) else {
                            continue;
                        };
                        let Some(mesh) = self.meshes.get(instance.mesh()) else {
                            continue;
                        };
                        let Some(group) = mesh.group(group_index) else {
                            continue;
                        };
                        pass.set_bind_group(0, instance.bind_group(), &[]);
                        mesh.bind(&mut pass);
                        pass.set_pipeline(self.pipelines.get(PipelineKey {
                            shading: ShadingModel::Surface(
                                mesh.material_backend(group.material_index),
                            ),
                            cull: mesh.material_cull(group.material_index),
                            ..scene_pass.pipeline
                        }));
                        mesh.draw_group(&mut pass, group);
                    }
                }
            }
        }

        if let Some(overlay) = &self.fps_overlay {
            if let Err(error) = overlay.render(&mut pass) {
                log::warn!("{error:#}");
            }
        }
    }

    /// 把离屏结果搬到给定视图。这一步目前是纯搬运，但颜色目标已经独立，
    /// 后处理 / 截图 / 缩略图都可以挂在这条链上。
    fn encode_blit(&self, encoder: &mut wgpu::CommandEncoder, view: &wgpu::TextureView) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("blit pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.blit_pipeline);
        pass.set_bind_group(0, &self.blit_bind_group, &[]);
        pass.draw(0..3, 0..1);
    }

    /// 把 HDR 中间目标映射进呈现目标。这是颜色链上唯一的"换显示值"一步。
    fn encode_tonemap(&self, encoder: &mut wgpu::CommandEncoder) {
        self.tonemap_pass
            .encode(encoder, self.present_target.view());
    }

    /// 只渲染到离屏颜色目标，不碰 surface。
    ///
    /// 无头模式、截图与画面回归测试走这里；结果留在呈现目标里，
    /// 由回读接口取走。
    pub fn render_offscreen(&mut self) -> Result<()> {
        self.prepare_frame();
        let mut encoder =
            self.gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("offscreen frame encoder"),
                });
        self.encode_scene(&mut encoder, &self.hdr_target);
        self.encode_tonemap(&mut encoder);
        self.gpu.queue().submit(Some(encoder.finish()));
        Ok(())
    }

    pub fn render_frame(&mut self) -> Result<()> {
        self.render_frame_inner(None)
    }

    /// 在场景 blit 后编码应用层叠加，仍由本方法统一 submit 与 present。
    pub fn render_frame_with_overlay(&mut self, overlay: &mut dyn PresentOverlay) -> Result<()> {
        self.render_frame_inner(Some(overlay))
    }

    fn render_frame_inner(&mut self, overlay: Option<&mut dyn PresentOverlay>) -> Result<()> {
        // 无 surface 时退化为无头渲染，调用方不必区分两种模式。
        if self.surface.is_none() {
            return self.render_offscreen();
        }
        self.prepare_frame();

        let acquired = self
            .surface
            .as_ref()
            .expect("surface checked above")
            .get_current_texture();
        let frame = match acquired {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Outdated => {
                if let (Some(surface), Some(config)) = (self.surface.as_ref(), self.config.as_ref())
                {
                    surface.configure(self.gpu.device(), config);
                }
                let (width, height) = (self.target.width, self.target.height);
                self.recreate_targets(width, height);
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Lost => {
                return Err(anyhow!("Vulkan surface lost; recreate the window/surface"));
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                return Err(anyhow!("surface validation error"));
            }
        };

        let view_texture = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder =
            self.gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("frame encoder"),
                });
        self.encode_scene(&mut encoder, &self.hdr_target);
        self.encode_tonemap(&mut encoder);
        self.encode_blit(&mut encoder, &view_texture);
        if let Some(overlay) = overlay {
            overlay.encode(PresentFrame {
                device: self.gpu.device(),
                queue: self.gpu.queue(),
                encoder: &mut encoder,
                target: &view_texture,
                format: self.target.format,
                size: (self.target.width, self.target.height),
            })?;
        }

        self.gpu.queue().submit(Some(encoder.finish()));
        self.gpu.queue().present(frame);
        Ok(())
    }

    pub fn backend_label() -> &'static str {
        BACKEND_LABEL
    }

    /// 把离屏颜色目标读回 CPU，得到一帧 RGBA8 像素。
    ///
    /// 会阻塞等待 GPU 完成拷贝，只用于截图与测试，不要放进每帧循环。
    pub fn read_scene_rgba(&self) -> Result<FrameImage> {
        let width = self.target.width;
        let height = self.target.height;
        let unpadded_bytes_per_row = width * 4;
        // copy_texture_to_buffer 要求每行按 256 字节对齐，而画面宽度通常不是 64 的倍数，
        // 所以申请时按对齐后的行长算，读回后再把填充截掉。
        let padded_bytes_per_row = unpadded_bytes_per_row
            .div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;

        let readback = self.gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("scene readback"),
            size: (padded_bytes_per_row as u64) * (height as u64),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder =
            self.gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("scene readback encoder"),
                });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: self.present_target.texture(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.gpu.queue().submit(Some(encoder.finish()));

        let (sender, receiver) = std::sync::mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        self.gpu
            .device()
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| anyhow!("waiting for the scene readback failed: {error:?}"))?;
        receiver
            .recv()
            .map_err(|_| anyhow!("scene readback callback was dropped"))?
            .map_err(|error| anyhow!("scene readback mapping failed: {error:?}"))?;

        // surface 常见格式是 BGRA，纹理内存里也就是 BGRA；对外一律给 RGBA。
        let bgra = matches!(
            self.target.format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        let mut pixels = Vec::with_capacity((width as usize) * (height as usize) * 4);
        {
            let view = readback
                .slice(..)
                .get_mapped_range()
                .map_err(|error| anyhow!("failed to map the readback buffer: {error:?}"))?;
            for row in 0..height as usize {
                let start = row * padded_bytes_per_row as usize;
                let end = start + unpadded_bytes_per_row as usize;
                let source = &view[start..end];
                if bgra {
                    for pixel in source.as_chunks::<4>().0 {
                        pixels.extend_from_slice(&[pixel[2], pixel[1], pixel[0], pixel[3]]);
                    }
                } else {
                    pixels.extend_from_slice(source);
                }
            }
        }
        readback.unmap();

        Ok(FrameImage::new(width, height, pixels))
    }

    /// 回读 HDR 中间目标（行优先、RGBA 浮点）。
    ///
    /// 这是"进 tonemap 之前"的真实辐射值，`read_scene_rgba` 看到的是它映射之后的
    /// 8 位结果。两者一起用才能证明 HDR 中间目标确实保留了超过 1 的亮度。
    /// 会阻塞等 GPU，只给测试与调试用。
    pub fn read_hdr_rgba(&self) -> Result<Vec<[f32; 4]>> {
        let width = self.target.width;
        let height = self.target.height;
        let bytes_per_texel = 8;
        let unpadded_bytes_per_row = width * bytes_per_texel;
        let padded_bytes_per_row = unpadded_bytes_per_row
            .div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;

        let readback = self.gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("hdr readback"),
            size: (padded_bytes_per_row as u64) * (height as u64),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder =
            self.gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("hdr readback encoder"),
                });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: self.hdr_target.texture(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.gpu.queue().submit(Some(encoder.finish()));

        let (sender, receiver) = std::sync::mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        self.gpu
            .device()
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| anyhow!("waiting for the hdr readback failed: {error:?}"))?;
        receiver
            .recv()
            .map_err(|_| anyhow!("hdr readback callback was dropped"))?
            .map_err(|error| anyhow!("hdr readback mapping failed: {error:?}"))?;

        let mut pixels = Vec::with_capacity((width as usize) * (height as usize));
        {
            let view = readback
                .slice(..)
                .get_mapped_range()
                .map_err(|error| anyhow!("failed to map the hdr readback buffer: {error:?}"))?;
            for row in 0..height as usize {
                let start = row * padded_bytes_per_row as usize;
                let end = start + unpadded_bytes_per_row as usize;
                for texel in view[start..end].as_chunks::<8>().0 {
                    let mut channels = [0f32; 4];
                    for (index, channel) in channels.iter_mut().enumerate() {
                        let bits = u16::from_le_bytes([texel[index * 2], texel[index * 2 + 1]]);
                        *channel = half_to_f32(bits);
                    }
                    pixels.push(channels);
                }
            }
        }
        readback.unmap();

        Ok(pixels)
    }

    /// 回读阴影图的深度（0..1，行优先）。会阻塞等 GPU，只给测试与调试用。
    pub fn shadow_depth_pixels(&self) -> Result<Vec<f32>> {
        let size = SHADOW_MAP_SIZE;
        let bytes_per_row = size * 4;
        let readback = self.gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow readback"),
            size: (bytes_per_row * size) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder =
            self.gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("shadow readback encoder"),
                });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: self.shadow.texture(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(size),
                },
            },
            wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
        );
        self.gpu.queue().submit(Some(encoder.finish()));

        let (sender, receiver) = std::sync::mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        self.gpu
            .device()
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| anyhow!("waiting for the shadow readback failed: {error:?}"))?;
        receiver
            .recv()
            .map_err(|_| anyhow!("shadow readback callback was dropped"))?
            .map_err(|error| anyhow!("shadow readback mapping failed: {error:?}"))?;

        let mut depths = Vec::with_capacity((size * size) as usize);
        {
            let view = readback
                .slice(..)
                .get_mapped_range()
                .map_err(|error| anyhow!("failed to map the shadow readback: {error:?}"))?;
            for texel in view.as_chunks::<4>().0 {
                depths.push(f32::from_le_bytes([texel[0], texel[1], texel[2], texel[3]]));
            }
        }
        readback.unmap();

        Ok(depths)
    }

    /// 渲染一帧到离屏目标并写成 PNG。
    ///
    /// 走的是无头路径，不依赖窗口；输出与窗口里看到的一致（1:1 blit）。
    pub fn capture_png(&mut self, path: &Path) -> Result<()> {
        self.render_offscreen()?;
        let image = self.read_scene_rgba()?;
        image.save_png(path)
    }

    /// 测量一帧场景在 GPU 上的耗时。
    ///
    /// 现场渲染一帧并阻塞等待时间戳读回，属于按需测量，不要放进每帧循环。
    /// 返回 `Ok(None)` 表示这台设备的适配器不支持时间戳查询。
    pub fn measure_gpu_time(&mut self) -> Result<Option<std::time::Duration>> {
        if self.gpu_timer.is_none() {
            return Ok(None);
        }

        self.prepare_frame();
        let timer = self.gpu_timer.as_ref().expect("gpu timer checked above");
        let mut encoder =
            self.gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("gpu timer encoder"),
                });
        // 用编码器级时间戳把整段场景包起来：不依赖某个 render pass 的首尾，
        // 后面加 pass 或换帧结构都不用改这里。
        encoder.write_timestamp(&timer.query_set, 0);
        self.encode_scene(&mut encoder, &self.hdr_target);
        self.encode_tonemap(&mut encoder);
        encoder.write_timestamp(&timer.query_set, 1);
        encoder.resolve_query_set(&timer.query_set, 0..2, &timer.resolve, 0);
        encoder.copy_buffer_to_buffer(&timer.resolve, 0, &timer.readback, 0, 16);
        self.gpu.queue().submit(Some(encoder.finish()));

        let (sender, receiver) = std::sync::mpsc::channel();
        timer
            .readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        self.gpu
            .device()
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| anyhow!("waiting for the timestamps failed: {error:?}"))?;
        receiver
            .recv()
            .map_err(|_| anyhow!("timestamp readback callback was dropped"))?
            .map_err(|error| anyhow!("timestamp readback mapping failed: {error:?}"))?;

        let (begin, end) = {
            let view = timer
                .readback
                .slice(..)
                .get_mapped_range()
                .map_err(|error| anyhow!("failed to map the timestamp buffer: {error:?}"))?;
            let bytes: &[u8] = &view;
            let begin = u64::from_le_bytes(bytes[0..8].try_into().expect("8 bytes"));
            let end = u64::from_le_bytes(bytes[8..16].try_into().expect("8 bytes"));
            (begin, end)
        };
        timer.readback.unmap();

        // 有些驱动声称支持时间戳，实际写出来全是 0（本机的 RX 5700 XT 就是这样）。
        // 这种情况按"没有可用时钟"处理，绝不返回一个看起来正常的 0 ms。
        if begin == 0 && end == 0 {
            log::warn!("GPU timestamps read back as zero; the driver exposes no usable clock");
            return Ok(None);
        }

        // 时间戳是设备时钟的滴答数，乘上每滴答多少纳秒才是真实时间。
        let period_ns = f64::from(self.gpu.queue().get_timestamp_period());
        let elapsed_ns = end.saturating_sub(begin) as f64 * period_ns;
        Ok(Some(std::time::Duration::from_secs_f64(
            elapsed_ns / 1_000_000_000.0,
        )))
    }

    pub fn adapter_name(&self) -> &str {
        self.gpu.adapter_name()
    }

    /// 第一份网格资源名；多网格场景下用 [`Self::mesh_name`]。
    pub fn model_name(&self) -> &str {
        self.meshes
            .first()
            .map(GpuMesh::name)
            .unwrap_or("(no mesh)")
    }

    pub fn mesh_name(&self, mesh: usize) -> Option<&str> {
        self.meshes.get(mesh).map(GpuMesh::name)
    }

    /// 场景里所有网格资源的三角形总数。
    pub fn triangle_count(&self) -> u32 {
        self.meshes.iter().map(GpuMesh::triangle_count).sum()
    }

    /// 全部资源用到的不重复贴图数（同一张图被两份网格引用只算一次，
    /// 但这里按"每个资源各算一份"计——资源之间本来就不共享贴图表）。
    pub fn texture_count(&self) -> usize {
        self.meshes
            .iter()
            .map(|mesh| mesh.textures().diffuse().len())
            .sum()
    }

    /// 全部贴图占用的显存字节数（含 mip 链）。
    pub fn texture_memory_bytes(&self) -> u64 {
        self.meshes.iter().map(GpuMesh::texture_bytes).sum()
    }

    /// 其中有多少张贴图走了块压缩（BC1）。设备不支持 BC 时恒为 0。
    pub fn compressed_texture_count(&self) -> usize {
        self.meshes.iter().map(GpuMesh::compressed_textures).sum()
    }

    /// 第一份资源的骨骼数；骨骼是每个资源一份的。
    pub fn bone_count(&self) -> usize {
        self.meshes.first().map(GpuMesh::bone_count).unwrap_or(0)
    }

    /// 给第一个实例挂动画，兼容单模型场景的旧调用方式。
    pub fn set_animation(&mut self, clip: AnimationClip) {
        if let Some(instance) = self.instances.first_mut() {
            instance.set_animation(Some(clip));
        }
    }

    /// 结尾策略：`Loop`（默认）循环，`Once` 停在末帧。
    pub fn set_animation_loop(&mut self, loop_mode: LoopMode) {
        self.animation_loop = loop_mode;
    }

    pub fn animation_loop(&self) -> LoopMode {
        self.animation_loop
    }

    /// 开启左上角 FPS 叠加；`font_path` 可指定 OpenType 字体文件。
    /// 返回 false 表示没有可用字体，此时不绘制文字。
    pub fn enable_fps_overlay(&mut self, font_path: Option<&Path>) -> bool {
        let overlay = FpsOverlay::new(
            self.gpu.device(),
            self.gpu.queue(),
            self.target.format,
            (self.target.width, self.target.height),
            self.target.samples,
            font_path,
        );
        let enabled = overlay.enabled();
        self.fps_overlay = Some(overlay);
        enabled
    }

    pub fn fps(&self) -> Option<f32> {
        self.fps_overlay.as_ref().and_then(FpsOverlay::fps)
    }

    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.camera.orbit(dx, dy);
    }

    pub fn pan(&mut self, dx: f32, dy: f32) {
        self.camera.pan(dx, dy);
    }

    pub fn zoom(&mut self, notches: f32) {
        self.camera.zoom(notches);
    }

    pub fn reset_camera(&mut self) {
        self.camera.reset();
    }

    pub fn camera(&self) -> &OrbitCamera {
        &self.camera
    }

    /// 手动把一个姿态套到第一个实例上（动画之外的入口）。
    ///
    /// 想控制别的实例用 [`Self::set_instance_animation`] 或直接给该实例建动画。
    pub fn set_pose(&mut self, pose: &Pose) {
        let Some(instance) = self.instances.first() else {
            return;
        };
        let Some(resource) = self.meshes.get(instance.mesh()) else {
            return;
        };
        instance.apply_pose(self.gpu.queue(), resource.bones(), pose);
    }

    /// 应用层叠加器初始化时所需的只读设备上下文。
    pub fn gpu(&self) -> &GpuContext {
        &self.gpu
    }

    pub fn target_format(&self) -> wgpu::TextureFormat {
        self.target.format
    }

    pub fn target_size(&self) -> (u32, u32) {
        (self.target.width, self.target.height)
    }

    pub fn sample_count(&self) -> u32 {
        self.target.samples
    }

    pub fn gpu_timing_supported(&self) -> bool {
        self.gpu_timer.is_some()
    }

    pub fn instance(&self) -> &wgpu::Instance {
        self.gpu.instance()
    }

    /// 设置色调映射曲线与曝光。下一帧生效；不会重建管线。
    pub fn set_tonemap(&mut self, tonemap: Tonemap) {
        self.tonemap = tonemap;
        self.tonemap_pass.write(self.gpu.queue(), tonemap);
    }

    pub fn tonemap(&self) -> Tonemap {
        self.tonemap
    }
}

/// 半精度浮点（IEEE 754 binary16）→ f32。
///
/// `Rgba16Float` 回读拿到的就是这些 16 位值；wgpu 没有现成的解码，这里手算。
/// 场景里不会出现低于 f16 最小正规数的值，所以次正规只做近似处理。
fn half_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exponent = ((bits >> 10) & 0x1f) as i32;
    let mantissa = (bits & 0x03ff) as f32;
    let value = if exponent == 0 {
        // 次正规与非零：按 2^-24 的步长解释。
        mantissa * 2f32.powi(-24)
    } else if exponent == 0x1f {
        if mantissa == 0.0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15)
    };
    if sign != 0 {
        -value
    } else {
        value
    }
}
