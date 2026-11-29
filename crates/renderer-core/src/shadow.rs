//! 主光（第 0 盏灯）的单级阴影图。
//!
//! 做法是最朴素的一层：从光的方向正交投影整个场景包围盒，把深度画进一张
//! 1024² 的深度图；着色时把世界坐标投影回光源空间，比较一下就得到可见性。
//!
//! 只做硬阴影 + 管线上的常量/斜率深度偏移（画阴影图时把三角形往后推一点，
//! 压掉自阴影条纹），没有级联、没有 PCF 多采样、没有软阴影。

use glam::{Mat4, Vec3};
use wgpu::{
    AddressMode, BindGroup, BindGroupLayout, BindGroupLayoutEntry, BindingType, CompareFunction,
    DepthBiasState, DepthStencilState, Device, Extent3d, FilterMode, PrimitiveState,
    RenderPipeline, SamplerBindingType, SamplerDescriptor, ShaderModuleDescriptor, ShaderSource,
    ShaderStages, Texture, TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType,
    TextureUsages, TextureView, TextureViewDescriptor, TextureViewDimension,
};

const SHADOW_SOURCE: &str = include_str!("shaders/shadow.wgsl");

/// 阴影图边长。单级、固定分辨率，不随窗口大小变。
pub(crate) const SHADOW_MAP_SIZE: u32 = 1024;

/// 深度格式：32 位浮点，比较采样时语义最直接。
pub(crate) const SHADOW_FORMAT: TextureFormat = TextureFormat::Depth32Float;

/// 光方向接近竖直时换一个 up 向量，避免 `look_at` 退化。
const MIN_UP_DOT: f32 = 0.95;

pub(crate) struct ShadowMap {
    /// 深度纹理本身留存一份，测试里要回读它。
    texture: Texture,
    view: TextureView,
    layout: BindGroupLayout,
    bind_group: BindGroup,
    pipeline: RenderPipeline,
}

impl ShadowMap {
    pub(crate) fn new(device: &Device, object_layout: &BindGroupLayout) -> Self {
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("shadow map"),
            size: Extent3d {
                width: SHADOW_MAP_SIZE,
                height: SHADOW_MAP_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: SHADOW_FORMAT,
            usage: TextureUsages::RENDER_ATTACHMENT
                | TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&TextureViewDescriptor::default());

        // 比较采样器：采样时把"参考深度"和纹素里的深度直接比出 0/1，
        // 线性过滤等于在 2×2 个比较结果上做一次平均，边沿就已经不是锯齿状了。
        let sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("shadow sampler"),
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            address_mode_w: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            compare: Some(CompareFunction::LessEqual),
            ..Default::default()
        });

        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow bind group layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Depth,
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow bind group"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("shadow.wgsl"),
            source: ShaderSource::Wgsl(SHADOW_SOURCE.into()),
        });
        // 阴影 pass 只要 group 0（每对象 uniform + 骨骼矩阵），不碰材质。
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow pipeline layout"),
            bind_group_layouts: &[Some(object_layout)],
            ..Default::default()
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                buffers: &[Some(crate::renderer_helpers::vertex_layout())],
                compilation_options: Default::default(),
            },
            // 只要深度，没有颜色附件。
            fragment: None,
            primitive: PrimitiveState::default(),
            depth_stencil: Some(DepthStencilState {
                format: SHADOW_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::Less),
                // 常量 + 斜率偏移：斜着的面比正对光的面偏移更多，
                // 一张固定大小的偏移量压不住两种面。
                bias: DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
                stencil: Default::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        Self {
            texture,
            view,
            layout,
            bind_group,
            pipeline,
        }
    }

    pub(crate) fn view(&self) -> &TextureView {
        &self.view
    }

    pub(crate) fn bind_group(&self) -> &BindGroup {
        &self.bind_group
    }

    pub(crate) fn layout(&self) -> &BindGroupLayout {
        &self.layout
    }

    pub(crate) fn pipeline(&self) -> &RenderPipeline {
        &self.pipeline
    }

    /// 深度纹理，回读用。
    pub(crate) fn texture(&self) -> &Texture {
        &self.texture
    }
}

/// 把场景包围盒塞进平行光的正交投影：球心对准盒心，正交半宽取包围球半径。
///
/// 返回世界空间的光源视图投影（wgpu 约定，深度 0..1）。
pub(crate) fn fit_light_projection(bounds: (Vec3, Vec3), direction: Vec3) -> Mat4 {
    let center = (bounds.0 + bounds.1) * 0.5;
    let radius = ((bounds.1 - bounds.0) * 0.5).length().max(0.5);
    let light = if direction.length_squared() > f32::EPSILON {
        direction.normalize()
    } else {
        crate::scene::LEGACY_LIGHT_DIRECTION.normalize()
    };
    let up = if light.y.abs() > MIN_UP_DOT {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let view = Mat4::look_at_rh(center + light * (radius * 2.0), center, up);
    let projection = Mat4::orthographic_rh(-radius, radius, -radius, radius, 0.05, radius * 4.0);
    projection * view
}

#[cfg(test)]
mod tests {
    use super::*;

    fn corners(bounds: (Vec3, Vec3)) -> [Vec3; 8] {
        let mut points = [Vec3::ZERO; 8];
        for (index, point) in points.iter_mut().enumerate() {
            *point = Vec3::new(
                if index & 1 == 0 {
                    bounds.0.x
                } else {
                    bounds.1.x
                },
                if index & 2 == 0 {
                    bounds.0.y
                } else {
                    bounds.1.y
                },
                if index & 4 == 0 {
                    bounds.0.z
                } else {
                    bounds.1.z
                },
            );
        }
        points
    }

    fn assert_all_inside(bounds: (Vec3, Vec3), direction: Vec3) {
        let matrix = fit_light_projection(bounds, direction);
        for corner in corners(bounds) {
            let clip = matrix * corner.extend(1.0);
            let ndc = clip / clip.w;
            assert!(
                (-1.0..=1.0).contains(&ndc.x) && (-1.0..=1.0).contains(&ndc.y),
                "corner {corner:?} fell outside the light's x/y range: {ndc:?}"
            );
            assert!(
                (0.0..=1.0).contains(&ndc.z),
                "corner {corner:?} fell outside the light's depth range: {ndc:?}"
            );
        }
    }

    #[test]
    fn every_corner_lands_inside_for_a_tilted_light() {
        assert_all_inside(
            (Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, 1.0, 1.0)),
            Vec3::new(0.4, 0.8, 1.0),
        );
    }

    #[test]
    fn every_corner_lands_inside_for_a_vertical_light() {
        // 竖直光会让 up 向量退化，这里同时验证备用 up 的选择。
        assert_all_inside(
            (Vec3::new(-3.0, 0.0, -2.0), Vec3::new(3.0, 6.0, 2.0)),
            Vec3::Y,
        );
    }

    #[test]
    fn zero_direction_falls_back_to_the_legacy_light() {
        let fallback = fit_light_projection((Vec3::splat(-1.0), Vec3::splat(1.0)), Vec3::ZERO);
        let explicit = fit_light_projection(
            (Vec3::splat(-1.0), Vec3::splat(1.0)),
            crate::scene::LEGACY_LIGHT_DIRECTION,
        );
        assert_eq!(fallback, explicit);
    }
}
