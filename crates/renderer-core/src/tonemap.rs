//! 色调映射：把 HDR 场景压到 8 位显示范围。
//!
//! 场景画进 `Rgba16Float` 的中间目标，值不再被 0..1 截断；这一步是唯一把画面
//! 换成显示值的地方，也是后处理的第一个真实节点。曝光与曲线都只有一个
//! 16 字节的 uniform，改参数不需要重建管线。
//!
//! 曲线只有三条：`None`（曝光 + 截断，等价于旧路径）、`Reinhard`、`ACES`。

use wgpu::{
    AddressMode, BindGroup, BindGroupLayout, BindGroupLayoutEntry, BindingType, Buffer,
    BufferBindingType, Device, FilterMode, FragmentState, MultisampleState,
    PipelineLayoutDescriptor, PrimitiveState, Queue, RenderPassColorAttachment,
    RenderPassDescriptor, RenderPipeline, RenderPipelineDescriptor, Sampler, SamplerBindingType,
    SamplerDescriptor, ShaderModuleDescriptor, ShaderSource, ShaderStages, TextureFormat,
    TextureSampleType, TextureView, TextureViewDimension, VertexState,
};

const TONEMAP_SOURCE: &str = include_str!("shaders/tonemap.wgsl");

/// 色调映射曲线的选择。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TonemapMode {
    /// 只做曝光与截断。与"场景直接画到 8 位 sRGB 目标"的画面等价，是默认值，
    /// 换成 HDR 中间目标不会静默改变既有观感。
    #[default]
    None,
    /// 单参数 Reinhard：`x / (1 + x)`。
    Reinhard,
    /// ACES 拟合（Narkowicz 2015）。
    Aces,
}

impl TonemapMode {
    /// 传给 shader 的模式编号，与 `tonemap.wgsl` 里的分支一一对应。
    pub(crate) fn index(self) -> f32 {
        match self {
            Self::None => 0.0,
            Self::Reinhard => 1.0,
            Self::Aces => 2.0,
        }
    }

    /// 从配置字符串解析，供应用层读环境变量。
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "none" | "off" | "clamp" => Some(Self::None),
            "reinhard" => Some(Self::Reinhard),
            "aces" => Some(Self::Aces),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Reinhard => "reinhard",
            Self::Aces => "aces",
        }
    }
}

/// 色调映射参数：曲线 + 曝光。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tonemap {
    pub mode: TonemapMode,
    /// 曲线前的线性增益。1.0 表示不动。
    pub exposure: f32,
}

impl Default for Tonemap {
    fn default() -> Self {
        Self {
            mode: TonemapMode::None,
            exposure: 1.0,
        }
    }
}

/// tonemap pass 的全部 GPU 资源。
pub(crate) struct TonemapPass {
    layout: BindGroupLayout,
    pipeline: RenderPipeline,
    sampler: Sampler,
    uniform: Buffer,
    bind_group: BindGroup,
}

impl TonemapPass {
    /// `format` 是呈现目标的格式（有窗口时来自 surface），`source` 是 HDR 结果。
    pub(crate) fn new(device: &Device, source: &TextureView, format: TextureFormat) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tonemap bind group layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("tonemap sampler"),
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            address_mode_w: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });

        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tonemap uniform"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = Self::create_bind_group(device, &layout, source, &sampler, &uniform);

        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("tonemap.wgsl"),
            source: ShaderSource::Wgsl(TONEMAP_SOURCE.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("tonemap pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("tonemap pipeline"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        Self {
            layout,
            pipeline,
            sampler,
            uniform,
            bind_group,
        }
    }

    fn create_bind_group(
        device: &Device,
        layout: &BindGroupLayout,
        source: &TextureView,
        sampler: &Sampler,
        uniform: &Buffer,
    ) -> BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tonemap bind group"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(source),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform.as_entire_binding(),
                },
            ],
        })
    }

    /// 分辨率变化后 HDR 视图换了，绑定组必须跟着重建。
    pub(crate) fn rebind(&mut self, device: &Device, source: &TextureView) {
        self.bind_group =
            Self::create_bind_group(device, &self.layout, source, &self.sampler, &self.uniform);
    }

    /// 把参数写进 uniform；每帧一次，开销是一个 16 字节的写。
    pub(crate) fn write(&self, queue: &Queue, tonemap: Tonemap) {
        let params = [tonemap.exposure.max(0.0), tonemap.mode.index(), 0.0, 0.0];
        queue.write_buffer(&self.uniform, 0, bytemuck::cast_slice(&params));
    }

    /// 把 HDR 结果映射进呈现目标。
    pub(crate) fn encode(&self, encoder: &mut wgpu::CommandEncoder, target: &TextureView) {
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("tonemap pass"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: target,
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
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_names_round_trip() {
        for mode in [TonemapMode::None, TonemapMode::Reinhard, TonemapMode::Aces] {
            assert_eq!(TonemapMode::from_name(mode.name()), Some(mode));
        }
        assert_eq!(TonemapMode::from_name("ACES"), Some(TonemapMode::Aces));
        assert_eq!(TonemapMode::from_name("unknown"), None);
    }

    #[test]
    fn default_tonemap_is_a_passthrough() {
        let tonemap = Tonemap::default();
        assert_eq!(tonemap.mode, TonemapMode::None);
        assert_eq!(tonemap.exposure, 1.0);
    }
}
