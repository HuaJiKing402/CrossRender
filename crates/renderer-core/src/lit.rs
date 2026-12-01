//! 内置的受光着色后端：半兰伯特 + 阴影图。
//!
//! 它存在的理由是可自证：内核要验证 shadow map，就必须有一个**自己会采样阴影图**
//! 的着色模型。否则阴影的验收只能落在插件层（mmd 的 toon），内核测试就只能断言
//! "深度图里确实写进了东西"，断言不了"阴影真的落到画面上"。
//!
//! 这个后端故意做到最小：不读 toon 色阶、不读 extra 纹理、不做高光。环境光与
//! 方向光分开算，阴影只遮掉方向光那一半——这样"有阴影 / 没阴影"的画面差异可以
//! 直接拿来判 shadow map 是否生效。真实的 toon 观感仍然只在 mmd 里。

use std::path::Path;

use wgpu::{BindGroup, BindGroupEntry, BindGroupLayout, BindingResource, Device, Queue, Sampler};

use crate::{
    model::{texture::TextureTable, MaterialProfile},
    shading::{
        common_material_uniform, material_uniform_buffer, sampler_entry, texture_entry,
        uniform_entry, ShadingBackend, ShadingData,
    },
};

/// 受光着色参数。当前没有可调项，保留类型是为了和 [crate::shading::Unlit] 对齐。
#[derive(Clone, Debug, Default)]
pub struct Lit;

impl ShadingData for Lit {
    fn backend_name(&self) -> &'static str {
        "lit"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn clone_box(&self) -> Box<dyn ShadingData> {
        Box::new(self.clone())
    }
}

/// 受光后端。
pub struct LitBackend;

impl ShadingBackend for LitBackend {
    fn name(&self) -> &'static str {
        "lit"
    }

    fn shader(&self) -> &'static str {
        include_str!("shaders/lit.wgsl")
    }

    fn material_layout(&self, device: &Device) -> BindGroupLayout {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lit material layout"),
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
            label: Some("lit material bind group"),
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

/// 把整个网格的材质切到受光后端（内核测试用，插件自己装配材质时不走这里）。
pub fn apply_lit(mesh: &mut crate::model::Mesh) {
    for material in &mut mesh.materials {
        material.shading = Some(Box::new(Lit));
    }
}
