//! 场景：GPU 上的网格资源，以及引用它们的实例。
//!
//! 这一层把"资源"和"出现在画面里的东西"分开：`GpuMesh` 是一份上传一次、
//! 可以被多个实例共享的顶点/索引/材质数据；`Instance` 只是"用哪份资源、
//! 放在什么变换下、放哪个动画"，它自己那份 GPU 数据只有一块骨骼矩阵 buffer
//! 和一个每对象 uniform。
//!
//! 这与 Unity 的 `Mesh` + `MeshFilter`/`MeshRenderer`、UE 的 `UStaticMesh` +
//! `UStaticMeshComponent` 是同一种分工：同模多实例不重复上传几何。

use std::path::Path;

use anyhow::{anyhow, bail, Result};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;

use crate::{
    animation::AnimationClip,
    cull::Aabb,
    material::create_material_state,
    model::{texture::TextureTable, Bone, MaterialGroup, Mesh},
    pipeline::CullMode,
    renderer_helpers::group_centers,
    shading::ShadingRegistry,
    skinning::{compute_bone_matrices, Pose},
};

/// 一次绘制能带的最大光源数。uniform 里按定长数组上传，超出的灯直接丢掉。
pub const MAX_LIGHTS: usize = 4;

/// 场景里的一盏方向光。
///
/// 方向是"从表面指向光源"，世界空间；不用自己归一化，写 uniform 时统一处理。
/// 颜色已经把强度折进去了（`color * intensity` 的结果），与旧版的 `light.rgb` 同义。
#[derive(Clone, Copy, Debug)]
pub struct Light {
    pub direction: Vec3,
    pub color: Vec3,
}

/// 旧版单灯语义下的照亮方向，和 `toon.wgsl` 里写死的那个一致，
/// 单灯场景换成光源列表后画面不变。
pub(crate) const LEGACY_LIGHT_DIRECTION: Vec3 = Vec3::new(0.4, 0.8, 1.0);

impl Light {
    pub fn new(direction: Vec3, color: Vec3) -> Self {
        Self { direction, color }
    }

    /// 归一化后的方向；零向量退回旧版方向，免得 shader 里除以零。
    pub(crate) fn normalized_direction(self) -> Vec3 {
        if self.direction.length_squared() > f32::EPSILON {
            self.direction.normalize()
        } else {
            LEGACY_LIGHT_DIRECTION.normalize()
        }
    }
}

/// 传给 shader 的灯光数组：方向（xyz）、颜色（rgb）、盏数。
#[derive(Clone, Copy)]
pub(crate) struct Lighting {
    pub directions: [[f32; 4]; MAX_LIGHTS],
    pub colors: [[f32; 4]; MAX_LIGHTS],
    pub count: u32,
}

impl Default for Lighting {
    fn default() -> Self {
        Self::single(LEGACY_LIGHT_DIRECTION, Vec3::ONE)
    }
}

impl Lighting {
    /// 只有一盏灯时的打包结果。
    pub(crate) fn single(direction: Vec3, color: Vec3) -> Self {
        let mut lighting = Self {
            directions: [[0.0; 4]; MAX_LIGHTS],
            colors: [[0.0; 4]; MAX_LIGHTS],
            count: 0,
        };
        lighting.push(Light::new(direction, color));
        lighting
    }

    /// 往数组里塞一盏灯；满了就忽略。
    pub(crate) fn push(&mut self, light: Light) {
        let index = self.count as usize;
        if index >= MAX_LIGHTS {
            return;
        }
        let direction = light.normalized_direction();
        self.directions[index] = [direction.x, direction.y, direction.z, 0.0];
        self.colors[index] = [light.color.x, light.color.y, light.color.z, 1.0];
        self.count += 1;
    }

    /// 由一盏盏灯打包成 uniform 数组。
    pub(crate) fn from_lights(lights: &[Light]) -> Self {
        let mut lighting = Self {
            directions: [[0.0; 4]; MAX_LIGHTS],
            colors: [[0.0; 4]; MAX_LIGHTS],
            count: 0,
        };
        for light in lights {
            lighting.push(*light);
        }
        lighting
    }
}

/// 传给 shader 的全局 uniform（352 B），与各着色后端的 uniform 布局一一对应。
///
/// `mvp` 与 `model` 是每对象量，其余字段全帧共享；两者放在同一个 buffer 里，
/// 是因为第一版多实例先按对象各建一份 uniform，等对象数上来再拆成
/// "帧常量 + 对象索引"两张 buffer。
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    mvp: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
    camera_position: [f32; 4],
    /// 只有做环境反射的着色后端读取（球面贴图需要在相机空间算反射）。
    view_rotation: [[f32; 4]; 4],
    /// 主光的光源视图投影；阴影图渲染与着色时的投影都读它。
    light_view_projection: [[f32; 4]; 4],
    /// 每盏灯的方向（xyz），w 留空。
    light_directions: [[f32; 4]; MAX_LIGHTS],
    /// 每盏灯的颜色 × 强度（rgb），a 固定 1。
    light_colors: [[f32; 4]; MAX_LIGHTS],
    /// x 是实际有效的盏数；其余分量留空。
    light_count: [u32; 4],
}

/// 全帧共享的那部分帧状态：相机位置、视图旋转、光照、光源投影。
#[derive(Clone, Copy)]
pub(crate) struct FrameUniforms {
    pub camera_position: [f32; 4],
    pub view_rotation: [[f32; 4]; 4],
    pub lighting: Lighting,
    pub light_view_projection: [[f32; 4]; 4],
}

fn matrices_to_floats(matrices: &[Mat4]) -> Vec<f32> {
    matrices
        .iter()
        .flat_map(|matrix| matrix.to_cols_array())
        .collect()
}

/// 一份上传到 GPU 的网格资源。
pub(crate) struct GpuMesh {
    name: String,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    /// 静止姿态的骨骼层级；实例的动画按它求矩阵。
    bones: Vec<Bone>,
    groups: Vec<MaterialGroup>,
    /// 每个材质分组在**局部空间**的近似中心，实例排序时再乘变换。
    group_centers: Vec<Vec3>,
    /// 局部空间的包围盒，视锥剔除用它判断这份资源要不要画。
    bounds: Aabb,
    index_count: u32,
    material_bind_groups: Vec<wgpu::BindGroup>,
    material_transparent: Vec<bool>,
    material_outline: Vec<bool>,
    /// 每个材质用的着色后端名，供绘制时按组挑管线。
    material_backend: Vec<&'static str>,
    /// 每个材质的背面剔除方式，供绘制时按组挑管线变体。
    material_cull: Vec<CullMode>,
    /// 这份资源用到的全部贴图；同模多实例共享这一份。
    textures: TextureTable,
}

impl GpuMesh {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upload(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh: Mesh,
        texture_base_dir: &Path,
        material_layouts: &crate::shading::MaterialLayouts,
        sampler: &wgpu::Sampler,
        shading_sampler: &wgpu::Sampler,
        shading: &ShadingRegistry,
    ) -> Result<Self> {
        if !mesh.indices.len().is_multiple_of(3) {
            bail!("mesh index count must be a multiple of 3");
        }
        if mesh.indices.is_empty() {
            bail!("mesh has no indices");
        }

        let textures = TextureTable::load(device, queue, texture_base_dir, &mesh.texture_paths)?;
        let material_state = create_material_state(
            device,
            queue,
            material_layouts,
            sampler,
            shading_sampler,
            &textures,
            &mesh.materials,
            texture_base_dir,
            shading,
        );
        let group_centers = group_centers(&mesh.vertices, &mesh.indices, &mesh.groups);
        let bounds = Aabb::from_vertices(&mesh.vertices);
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh vertices"),
            contents: bytemuck::cast_slice(&mesh.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh indices"),
            contents: bytemuck::cast_slice(&mesh.indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        Ok(Self {
            name: mesh.name,
            vertex_buffer,
            index_buffer,
            bones: mesh.bones,
            groups: mesh.groups,
            group_centers,
            bounds,
            index_count: mesh.indices.len() as u32,
            material_bind_groups: material_state.bind_groups,
            material_transparent: material_state.transparent,
            material_outline: material_state.outline,
            material_backend: material_state.backend,
            material_cull: material_state.cull,
            textures,
        })
    }

    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    pub(crate) fn textures(&self) -> &TextureTable {
        &self.textures
    }

    /// 这份资源全部贴图占用的显存。
    pub(crate) fn texture_bytes(&self) -> u64 {
        self.textures.memory_bytes()
    }

    /// 其中有多少张贴图走了块压缩。
    pub(crate) fn compressed_textures(&self) -> usize {
        self.textures.compressed_count()
    }

    pub(crate) fn bones(&self) -> &[Bone] {
        &self.bones
    }

    pub(crate) fn bone_count(&self) -> usize {
        self.bones.len()
    }

    pub(crate) fn triangle_count(&self) -> u32 {
        self.index_count / 3
    }

    /// 这份资源里有没有材质开了描边；决定要不要建深度预通道。
    pub(crate) fn has_outline(&self) -> bool {
        self.material_outline.iter().any(|enabled| *enabled)
    }

    pub(crate) fn bind(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
    }

    /// 不透明分组（含组下标与组信息）。
    pub(crate) fn opaque_groups(&self) -> impl Iterator<Item = (usize, &MaterialGroup)> {
        self.groups
            .iter()
            .enumerate()
            .filter(|(_, group)| !self.skip_group(group) && !self.is_transparent(group))
    }

    /// 需要画描边壳的分组：有描边且整体不透明。
    ///
    /// 半透明材质如果也画描边，会在本体后面多出一层实色壳，看起来像脏边。
    pub(crate) fn outline_groups(&self) -> impl Iterator<Item = (usize, &MaterialGroup)> {
        self.groups.iter().enumerate().filter(|(_, group)| {
            !self.skip_group(group)
                && !self.is_transparent(group)
                && self
                    .material_outline
                    .get(group.material_index)
                    .copied()
                    .unwrap_or(false)
        })
    }

    /// 某个材质组用的着色后端名。
    pub(crate) fn material_backend(&self, material_index: usize) -> &'static str {
        self.material_backend
            .get(material_index)
            .copied()
            .unwrap_or("unlit")
    }

    /// 某个材质组的背面剔除方式。
    pub(crate) fn material_cull(&self, material_index: usize) -> CullMode {
        self.material_cull
            .get(material_index)
            .copied()
            .unwrap_or(CullMode::None)
    }

    /// 按组下标取分组。
    pub(crate) fn group(&self, index: usize) -> Option<&MaterialGroup> {
        self.groups.get(index)
    }

    /// 某个分组在实例世界空间下的近似中心，用于透明排序。
    pub(crate) fn group_center(&self, group_index: usize, transform: Mat4) -> Vec3 {
        self.group_centers
            .get(group_index)
            .map(|center| transform.transform_point3(*center))
            .unwrap_or(Vec3::ZERO)
    }

    /// 局部空间的包围盒。
    pub(crate) fn bounds(&self) -> Aabb {
        self.bounds
    }

    /// 透明分组的索引。
    pub(crate) fn transparent_groups(&self) -> impl Iterator<Item = usize> + '_ {
        self.groups
            .iter()
            .enumerate()
            .filter(|(_, group)| self.is_transparent(group) && !self.skip_group(group))
            .map(|(index, _)| index)
    }

    fn skip_group(&self, group: &MaterialGroup) -> bool {
        group.index_count == 0
    }

    fn is_transparent(&self, group: &MaterialGroup) -> bool {
        self.material_transparent
            .get(group.material_index)
            .copied()
            .unwrap_or(false)
    }

    /// 画一个材质分组；顶点/索引与 group 0 绑定由调用方先行绑好。
    pub(crate) fn draw_group(&self, pass: &mut wgpu::RenderPass<'_>, group: &MaterialGroup) {
        if let Some(bind_group) = self.material_bind_groups.get(group.material_index) {
            pass.set_bind_group(1, bind_group, &[]);
        }
        pass.draw_indexed(
            group.index_start as u32..(group.index_start + group.index_count) as u32,
            0,
            0..1,
        );
    }
}

/// 场景里的一个实例：引用一份资源，加自己的变换、动画和每对象 GPU 数据。
pub(crate) struct Instance {
    /// 指向 `Scene` 里第几份资源。
    mesh: usize,
    transform: Mat4,
    animation: Option<AnimationClip>,
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    /// 这个实例自己的骨骼矩阵；同模的两个实例可以摆不同姿势。
    bone_buffer: wgpu::Buffer,
}

impl Instance {
    pub(crate) fn new(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        mesh_index: usize,
        mesh: &GpuMesh,
        transform: Mat4,
    ) -> Self {
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("object uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bone_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bone matrices"),
            contents: bytemuck::cast_slice(&matrices_to_floats(&rest_matrices(mesh))),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("object bind group"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bone_buffer.as_entire_binding(),
                },
            ],
        });
        Self {
            mesh: mesh_index,
            transform,
            animation: None,
            uniform_buffer,
            bind_group,
            bone_buffer,
        }
    }

    pub(crate) fn mesh(&self) -> usize {
        self.mesh
    }

    pub(crate) fn transform(&self) -> Mat4 {
        self.transform
    }

    pub(crate) fn set_transform(&mut self, transform: Mat4) {
        self.transform = transform;
    }

    pub(crate) fn animation(&self) -> Option<&AnimationClip> {
        self.animation.as_ref()
    }

    pub(crate) fn set_animation(&mut self, clip: Option<AnimationClip>) {
        self.animation = clip;
    }

    pub(crate) fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    /// 按这个实例的变换写入每对象 uniform。
    pub(crate) fn write_uniforms(
        &self,
        queue: &wgpu::Queue,
        frame: &FrameUniforms,
        view_projection: Mat4,
    ) {
        let mvp = view_projection * self.transform;
        let uniforms = Uniforms {
            mvp: mvp.to_cols_array_2d(),
            model: self.transform.to_cols_array_2d(),
            camera_position: frame.camera_position,
            view_rotation: frame.view_rotation,
            light_view_projection: frame.light_view_projection,
            light_directions: frame.lighting.directions,
            light_colors: frame.lighting.colors,
            light_count: [frame.lighting.count, 0, 0, 0],
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
    }

    /// 应用一个姿态到这个实例的骨骼矩阵。
    pub(crate) fn apply_pose(&self, queue: &wgpu::Queue, bones: &[Bone], pose: &Pose) {
        let mut matrices = compute_bone_matrices(bones, pose);
        if matrices.is_empty() {
            matrices.push(Mat4::IDENTITY);
        }
        queue.write_buffer(
            &self.bone_buffer,
            0,
            bytemuck::cast_slice(&matrices_to_floats(&matrices)),
        );
    }
}

/// 静止姿态的骨骼矩阵；网格没有骨骼时用单位阵占位，
/// 否则 storage buffer 尺寸为 0，绑定时会报错。
fn rest_matrices(mesh: &GpuMesh) -> Vec<Mat4> {
    let mut matrices = compute_bone_matrices(&mesh.bones, &Pose::default());
    if matrices.is_empty() {
        matrices.push(Mat4::IDENTITY);
    }
    matrices
}

/// 按到相机的距离从远到近排序透明分组；跨实例统一排，而不是每个实例各排一遍。
///
/// 只排序透明分组——不透明分组有深度测试兜底，顺序不影响结果。
pub(crate) fn transparent_draw_order(
    meshes: &[GpuMesh],
    instances: &[Instance],
    eye: Vec3,
) -> Vec<(usize, usize)> {
    let mut draws = Vec::new();
    for (instance_index, instance) in instances.iter().enumerate() {
        let Some(mesh) = meshes.get(instance.mesh()) else {
            continue;
        };
        for group_index in mesh.transparent_groups() {
            let distance =
                (mesh.group_center(group_index, instance.transform()) - eye).length_squared();
            draws.push((instance_index, group_index, distance));
        }
    }
    draws.sort_by(|a, b| b.2.total_cmp(&a.2));
    draws
        .into_iter()
        .map(|(instance, group, _)| (instance, group))
        .collect()
}

/// 校验一个网格能不能上传，返回失败原因。
pub(crate) fn validate_mesh(mesh: &Mesh) -> Result<()> {
    if !mesh.indices.len().is_multiple_of(3) {
        return Err(anyhow!("mesh index count must be a multiple of 3"));
    }
    if mesh.indices.is_empty() {
        return Err(anyhow!("mesh has no indices"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_light_matches_legacy_packing() {
        let lighting = Lighting::single(LEGACY_LIGHT_DIRECTION, Vec3::new(0.6, 0.6, 0.6));
        assert_eq!(lighting.count, 1);
        assert_eq!(lighting.colors[0], [0.6, 0.6, 0.6, 1.0]);
        let expected = LEGACY_LIGHT_DIRECTION.normalize();
        assert_eq!(
            lighting.directions[0],
            [expected.x, expected.y, expected.z, 0.0]
        );
    }

    #[test]
    fn lights_cap_at_four() {
        let lights: Vec<Light> = (0..6)
            .map(|index| Light::new(Vec3::Z, Vec3::splat(index as f32)))
            .collect();
        let lighting = Lighting::from_lights(&lights);
        assert_eq!(lighting.count, MAX_LIGHTS as u32);
        assert_eq!(lighting.colors[3], [3.0, 3.0, 3.0, 1.0]);
    }

    #[test]
    fn zero_direction_falls_back_to_legacy() {
        let light = Light::new(Vec3::ZERO, Vec3::ONE);
        assert_eq!(
            light.normalized_direction(),
            LEGACY_LIGHT_DIRECTION.normalize()
        );
    }
}
