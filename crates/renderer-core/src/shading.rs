//! 着色扩展点：内核只定义 trait 与注册表，具体着色模型由后端实现。
//!
//! [ShadingData] 是材质携带的着色参数（trait object），[ShadingBackend] 提供对应的
//! WGSL 源码与材质绑定构建逻辑。内核只认“这个材质用哪个后端”，不认识后端内部参数
//! 的含义；换一种着色模型就是新 crate 实现这两个 trait 并注册进来，内核零改动。

use std::{any::Any, collections::HashMap, path::Path};

use wgpu::{util::DeviceExt, BindGroup, BindGroupLayout, Device, Queue, Sampler, TextureView};

use crate::model::{
    texture::TextureTable, MaterialProfile, MaterialUniform, SphereMode, ToonParams,
};

/// 材质携带的着色参数。
///
/// 这是一个 trait object：插件把它的着色参数塞进材质，内核按 [Self::backend_name]
/// 找到对应后端，再把数据交回后端构建绑定。
pub trait ShadingData: std::fmt::Debug + Send + Sync {
    /// 着色后端名，内核据此挑选 WGSL 与材质绑定构建逻辑。
    fn backend_name(&self) -> &'static str;
    /// 供后端 downcast 回具体类型。
    fn as_any(&self) -> &dyn Any;
    /// 复制这份着色参数（trait object 的 Clone）。
    fn clone_box(&self) -> Box<dyn ShadingData>;
}

/// 着色后端：一种着色模型对应的 WGSL 与材质绑定构建。
pub trait ShadingBackend: Send + Sync {
    fn name(&self) -> &'static str;

    /// 主体颜色 pass 的 WGSL 源码。
    fn shader(&self) -> &'static str;

    /// 为一个材质构建 group 1 的绑定组。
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

    /// 内核自带的无光照后端。
    pub fn with_builtin() -> Self {
        let mut registry = Self::new();
        registry.register(Box::new(UnlitBackend));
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
}

impl Default for ShadingRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// 无光照着色：贴图 × 颜色 × 光强，不压明暗。
#[derive(Clone, Debug, Default)]
pub struct Unlit;

impl ShadingData for Unlit {
    fn backend_name(&self) -> &'static str {
        "unlit"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn clone_box(&self) -> Box<dyn ShadingData> {
        Box::new(self.clone())
    }
}

/// 无光照后端。
pub struct UnlitBackend;

impl ShadingBackend for UnlitBackend {
    fn name(&self) -> &'static str {
        "unlit"
    }

    fn shader(&self) -> &'static str {
        include_str!("shaders/unlit.wgsl")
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
        shading_sampler: &Sampler,
        _base_dir: &Path,
        transparent: bool,
    ) -> BindGroup {
        let uniform = common_material_uniform(material, transparent);
        let diffuse_view = material
            .texture_index
            .and_then(|index| textures.diffuse_slot(index))
            .map(|slot| &slot.view)
            .unwrap_or_else(|| textures.white_view());
        build_material_bind_group(
            device,
            layout,
            &uniform,
            diffuse_view,
            diffuse_sampler,
            textures.white_view(),
            textures.white_view(),
            shading_sampler,
        )
    }
}

/// 卡通着色后端：后续迁到 mmd crate，这里只是暂存。
pub struct ToonBackend;

impl ShadingBackend for ToonBackend {
    fn name(&self) -> &'static str {
        "toon"
    }

    fn shader(&self) -> &'static str {
        include_str!("shaders/toon.wgsl")
    }

    fn material_bind_group(
        &self,
        device: &Device,
        _queue: &Queue,
        layout: &BindGroupLayout,
        material: &MaterialProfile,
        shading: &dyn ShadingData,
        textures: &TextureTable,
        diffuse_sampler: &Sampler,
        shading_sampler: &Sampler,
        _base_dir: &Path,
        transparent: bool,
    ) -> BindGroup {
        let toon = shading
            .as_any()
            .downcast_ref::<ToonParams>()
            .expect("shading backend/data mismatch");
        let mut uniform = common_material_uniform(material, transparent);
        uniform.ambient = [
            material.ambient[0],
            material.ambient[1],
            material.ambient[2],
            0.0,
        ];
        uniform.specular = [
            material.specular[0],
            material.specular[1],
            material.specular[2],
            material.specular_strength,
        ];
        let diffuse_view = material
            .texture_index
            .and_then(|index| textures.diffuse_slot(index))
            .map(|slot| &slot.view)
            .unwrap_or_else(|| textures.white_view());

        let mut ramp_view = textures.white_view().clone();
        let mut sphere_view = textures.white_view().clone();
        if let Some(slot) = toon.ramp.and_then(|ramp| textures.ramp_slot(ramp)) {
            ramp_view = slot.view.clone();
            uniform.ambient[3] = slot.toon.code();
        }
        if let Some(sphere) = toon.sphere {
            if let Some(slot) = textures.diffuse_slot(sphere.index) {
                sphere_view = slot.view.clone();
                uniform.params[1] = match sphere.mode {
                    SphereMode::Multiply => 1.0,
                    SphereMode::Add => 2.0,
                };
                uniform.params[2] = 1.0;
            }
        }

        build_material_bind_group(
            device,
            layout,
            &uniform,
            diffuse_view,
            diffuse_sampler,
            &ramp_view,
            &sphere_view,
            shading_sampler,
        )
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

/// 用 6 个固定槽位（uniform / diffuse / sampler / extra0 / extra1 / shading sampler）
/// 构建 group 1 材质绑定组。这是内核定死的通用布局，所有后端共用。
#[allow(clippy::too_many_arguments)]
pub fn build_material_bind_group(
    device: &Device,
    layout: &BindGroupLayout,
    uniform: &MaterialUniform,
    diffuse_view: &TextureView,
    diffuse_sampler: &Sampler,
    extra0: &TextureView,
    extra1: &TextureView,
    shading_sampler: &Sampler,
) -> BindGroup {
    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("material uniform"),
        contents: bytemuck::bytes_of(uniform),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("material bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(diffuse_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(diffuse_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(extra0),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(extra1),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::Sampler(shading_sampler),
            },
        ],
    })
}
