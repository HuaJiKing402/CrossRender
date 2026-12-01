use std::path::Path;

use crate::{
    model::{texture::TextureTable, Cull, MaterialProfile},
    pipeline::CullMode,
    shading::{MaterialLayouts, ShadingBackend, ShadingData, ShadingRegistry, Unlit},
};

/// 每个材质的 GPU 绑定与透明/描边/剔除分类结果。
pub(crate) struct MaterialState {
    pub bind_groups: Vec<wgpu::BindGroup>,
    pub transparent: Vec<bool>,
    pub outline: Vec<bool>,
    /// 每个材质用的着色后端名，供绘制时按组挑管线。
    pub backend: Vec<&'static str>,
    /// 每个材质的背面剔除方式，供绘制时按组挑管线变体。
    pub cull: Vec<CullMode>,
}

/// 材质整体半透明（或 alpha 通道整体偏低）时才使用 blend；
/// 普通局部镂空走 alpha cutoff，避免大材质失去深度写入。
fn is_transparent(material: &MaterialProfile, textures: &TextureTable) -> bool {
    let texture_alpha_max = material
        .texture_index
        .and_then(|index| textures.diffuse_slot(index))
        .map(|slot| slot.alpha_max)
        .unwrap_or(255);
    material.diffuse[3] < 0.999 || texture_alpha_max < 230
}

/// 为每个材质建一个 bind group，具体绑定交给着色后端。
#[allow(clippy::too_many_arguments)]
pub(crate) fn create_material_state(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    material_layouts: &MaterialLayouts,
    sampler: &wgpu::Sampler,
    shading_sampler: &wgpu::Sampler,
    textures: &TextureTable,
    materials: &[MaterialProfile],
    base_dir: &Path,
    shading: &ShadingRegistry,
) -> MaterialState {
    let transparent: Vec<bool> = materials
        .iter()
        .map(|material| is_transparent(material, textures))
        .collect();
    let outline: Vec<bool> = materials
        .iter()
        .map(|material| {
            // 描边壳靠"沿法线外扩 + 只留背面"成立，双面材质没有唯一的外侧，
            // 画出来是一层和内壁糊在一起的壳，所以直接不给它描边。
            material.outline.is_some() && material.cull == Cull::Back
        })
        .collect();
    let cull: Vec<CullMode> = materials
        .iter()
        .map(|material| match material.cull {
            Cull::None => CullMode::None,
            Cull::Back => CullMode::Back,
        })
        .collect();
    let backend: Vec<&'static str> = materials
        .iter()
        .map(|material| {
            material
                .shading
                .as_ref()
                .map(|shading| shading.backend_name())
                .unwrap_or("unlit")
        })
        .collect();
    let bind_groups = materials
        .iter()
        .enumerate()
        .map(|(index, material)| {
            let data: &dyn ShadingData = match &material.shading {
                Some(shading) => shading.as_ref(),
                None => &Unlit,
            };
            let shading_backend: &dyn ShadingBackend =
                shading.get(data.backend_name()).unwrap_or_else(|| {
                    panic!("no shading backend registered: {}", data.backend_name())
                });
            let layout = material_layouts
                .get(data.backend_name())
                .unwrap_or_else(|| {
                    panic!("no material layout for backend: {}", data.backend_name())
                });
            shading_backend.material_bind_group(
                device,
                queue,
                layout,
                material,
                data,
                textures,
                sampler,
                shading_sampler,
                base_dir,
                transparent[index],
            )
        })
        .collect();

    MaterialState {
        bind_groups,
        transparent,
        outline,
        backend,
        cull,
    }
}
