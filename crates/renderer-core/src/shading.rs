//! 着色扩展点：内核只定义 trait 与注册表，具体着色模型由后端实现。
//!
//! [ShadingData] 是材质携带的着色参数（trait object），[ShadingBackend] 提供对应的
//! WGSL 源码、**自带的材质绑定布局**与绑定构建逻辑。内核不再定死统一的材质槽位：
//! 每个后端声明自己需要哪些 binding，内核只按后端名挑管线与布局。

use std::{collections::HashMap, path::Path};

use wgpu::{
    util::DeviceExt, BindGroup, BindGroupEntry, BindGroupLayout, BindGroupLayoutEntry,
    BindingResource, Buffer, Device, Queue, Sampler, ShaderStages, TextureView,
};

use crate::model::{texture::TextureTable, MaterialProfile, MaterialUniform};

// ShadingData / Unlit 是 GPU 无关词汇，已下沉到 cross-types；这里 re-export 保持路径稳定。
pub use cross_types::shading::{ShadingData, Unlit};

/// 按后端名索引的材质绑定布局表。每个后端自带一份，内核不再共用单一布局。
pub(crate) type MaterialLayouts = HashMap<&'static str, BindGroupLayout>;

/// 着色后端：一种着色模型对应的 WGSL、材质布局与绑定构建。
pub trait ShadingBackend: Send + Sync {
    fn name(&self) -> &'static str;

    /// 主体颜色 pass 的 WGSL 源码。
    fn shader(&self) -> &'static str;

    /// 本后端自带的 group 1 材质绑定布局。需要哪些 binding 由后端自己决定，
    /// 内核据此为它建管线布局，不再强加统一的槽位。
    fn material_layout(&self, device: &Device) -> BindGroupLayout;

    /// 为一个材质构建 group 1 的绑定组；`layout` 即本后端 [Self::material_layout] 的产物。
    #[allow(clippy::too_many_arguments)]
    fn material_bind_group(
        &self,
        device: &Device,
        queue: &Queue,
        layout: &BindGroupLayout,
        material: &MaterialProfile,
        shading: &dyn ShadingData,
        textures: &TextureTable,
        diffuse_sampler: &Sampler,
        shading_sampler: &Sampler,
        base_dir: &Path,
        transparent: bool,
    ) -> BindGroup;
}

/// 着色后端注册表：按名字找到后端。
pub struct ShadingRegistry {
    backends: HashMap<&'static str, Box<dyn ShadingBackend>>,
}

impl ShadingRegistry {
    /// 空注册表；用 [Self::register] 填入后端。
    pub fn new() -> Self {
        Self {
            backends: HashMap::new(),
        }
    }

    /// 内核自带的后端：无光照 + 受光（含阴影图）。
    pub fn with_builtin() -> Self {
        let mut registry = Self::new();
        registry.register(Box::new(UnlitBackend));
        registry.register(Box::new(crate::lit::LitBackend));
        registry
    }

    /// 注册一个着色后端。
    pub fn register(&mut self, backend: Box<dyn ShadingBackend>) {
        self.backends.insert(backend.name(), backend);
    }

    /// 按名字取后端。
    pub fn get(&self, name: &str) -> Option<&dyn ShadingBackend> {
        self.backends.get(name).map(|backend| backend.as_ref())
    }

    /// 遍历全部后端（构建管线缓存时用）。
    pub fn iter(&self) -> impl Iterator<Item = &dyn ShadingBackend> {
        self.backends.values().map(|backend| backend.as_ref())
    }

    /// 为每个后端建一份材质布局，按名索引。
    pub(crate) fn material_layouts(&self, device: &Device) -> MaterialLayouts {
        self.iter()
            .map(|backend| (backend.name(), backend.material_layout(device)))
            .collect()
    }
}

impl Default for ShadingRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// 无光照后端：只需要 uniform + 漫反射贴图 + 采样器三个 binding。
pub struct UnlitBackend;

impl ShadingBackend for UnlitBackend {
    fn name(&self) -> &'static str {
        "unlit"
    }

    fn shader(&self) -> &'static str {
        include_str!("shaders/unlit.wgsl")
    }

    fn material_layout(&self, device: &Device) -> BindGroupLayout {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("unlit material layout"),
            entries: &[uniform_entry(0), texture_entry(1), sampler_entry(2)],
        })
    }

    fn material_bind_group(
        &self,
        device: &Device,
        _queue: &Queue,
        layout: &BindGroupLayout,
        material: &MaterialProfile,
        _shading: &dyn ShadingData,
        textures: &TextureTable,
        diffuse_sampler: &Sampler,
        _shading_sampler: &Sampler,
        _base_dir: &Path,
        transparent: bool,
    ) -> BindGroup {
        let uniform = common_material_uniform(material, transparent);
        let buffer = material_uniform_buffer(device, &uniform);
        let diffuse_view = material
            .texture_index
            .and_then(|index| textures.diffuse_slot(index))
            .map(|slot| &slot.view)
            .unwrap_or_else(|| textures.white_view());
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("unlit material bind group"),
            layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(diffuse_view),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Sampler(diffuse_sampler),
                },
            ],
        })
    }
}

/// 描边壳的膨胀量占模型尺寸的比例。
const OUTLINE_WIDTH_RATIO: f32 = 0.012;

/// 填一个材质 uniform 里与着色模型无关的通用字段；
/// 着色专用字段由后端在 [ShadingBackend::material_bind_group] 里补。
pub fn common_material_uniform(material: &MaterialProfile, transparent: bool) -> MaterialUniform {
    let (edge_color, edge_scale) = material
        .outline
        .as_ref()
        .map(|outline| (outline.color, outline.scale * OUTLINE_WIDTH_RATIO))
        .unwrap_or(([0.0, 0.0, 0.0, 1.0], 0.0));
    MaterialUniform {
        diffuse: material.diffuse,
        edge_color,
        params: [edge_scale, 0.0, 0.0, if transparent { 0.01 } else { 0.5 }],
        ambient: [0.0; 4],
        specular: [0.0; 4],
    }
}

/// 材质 uniform 缓冲：后端组装绑定组时复用。
pub fn material_uniform_buffer(device: &Device, uniform: &MaterialUniform) -> Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("material uniform"),
        contents: bytemuck::bytes_of(uniform),
        usage: wgpu::BufferUsages::UNIFORM,
    })
}

/// 布局积木：uniform binding（顶点 + 片元可见）。后端按需组合，不是固定槽位。
pub fn uniform_entry(binding: u32) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// 布局积木：可过滤的 2D 浮点贴图 binding（片元可见）。
pub fn texture_entry(binding: u32) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

/// 布局积木：过滤采样器 binding（片元可见）。
pub fn sampler_entry(binding: u32) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

/// 把 TextureView 包成绑定资源，后端组装 entries 时少写一点样板。
pub fn view_resource(view: &TextureView) -> BindingResource<'_> {
    BindingResource::TextureView(view)
}
