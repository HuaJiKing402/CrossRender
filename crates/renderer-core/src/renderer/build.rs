use std::{path::Path, time::Instant};

use anyhow::{anyhow, Result};
use glam::{Mat4, Vec3};

use crate::{
    animation::LoopMode,
    camera::OrbitCamera,
    frame::ColorTarget,
    gpu::GpuContext,
    model::Mesh,
    node::NodeTree,
    pass::{PassLayouts, PassSet, ScenePasses},
    pipeline::PipelineCache,
    renderer_helpers::{
        blit_bind_group_layout, create_blit_pipeline, create_depth_texture, HDR_FORMAT,
    },
    scene::{validate_mesh, GpuMesh, Instance, Light, LEGACY_LIGHT_DIRECTION},
    shading::ShadingRegistry,
    shadow::ShadowMap,
    tonemap::{Tonemap, TonemapPass},
};

use super::{GpuTimer, Renderer, TargetInfo};

impl Renderer {
    pub(super) async fn build(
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
}
