//! 通用网格与材质数据（无 GPU）。
//!
//! 格式装载器（OBJ/glTF/PMX）产出这里的 [Mesh]；GPU 侧的缓冲与贴图资源
//! 由 renderer-core 消费。材质 IR 见 [crate::material_ir]。

use crate::material_ir::{MaterialCompiler, MaterialIr, UnlitDecoder};
use crate::shading::ShadingData;

/// 引擎统一顶点格式：位置、法线、颜色。
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MeshVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 3],
    pub uv: [f32; 2],
    pub bone_indices: [u32; 4],
    pub bone_weights: [f32; 4],
}

/// 骨骼：蒙皮只需要"相对父骨骼的偏移"这一件事。
///
/// MMD 的骨骼还带刚度层号、绘制标志位、IK 链等一大套约定，那些由装载器自己解释，
/// 用完即弃，不进这里——共享词汇不认识 MMD。
#[derive(Clone, Debug)]
pub struct Bone {
    pub name: String,
    pub parent: Option<usize>,
    pub position: [f32; 3],
}

/// 描边设置：只认"要不要描边 + 颜色 + 宽度"，怎么画由管线决定。
#[derive(Clone, Debug)]
pub struct OutlineStyle {
    pub color: [f32; 4],
    pub scale: f32,
}

impl Default for OutlineStyle {
    fn default() -> Self {
        Self {
            color: [0.0, 0.0, 0.0, 1.0],
            scale: 0.012,
        }
    }
}

/// 传给 shader 的材质 uniform（与 group 1 的 binding 0 一一对应）。
///
/// 字段名是通用的：`ambient` / `specular` 是通用材质项，`params` 与 `ambient.w`
/// 的后端专用位由着色后端填写，共享词汇不解释它们的语义。
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MaterialUniform {
    pub diffuse: [f32; 4],
    pub edge_color: [f32; 4],
    pub params: [f32; 4],
    pub ambient: [f32; 4],
    pub specular: [f32; 4],
}

/// 背面剔除方式。
///
/// 这是"材质变体"的第一维：闭合网格应该剔除背面，薄片/纸片（PMX 的双面标记、
/// 头发卡、裙摆）必须双面。默认保持 `None`——历史上所有管线都不剔除，改默认值
/// 会静默改变既有画面；需要剔除的材质自己声明。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Cull {
    /// 双面：背面也画。薄片材质的正确选择。
    #[default]
    None,
    /// 剔除背面：闭合网格。
    Back,
}

/// 通用材质：与模型格式无关的字段 + 一个着色模型扩展槽。
#[derive(Debug)]
pub struct MaterialProfile {
    pub name: String,
    pub diffuse: [f32; 4],
    pub ambient: [f32; 3],
    pub specular: [f32; 3],
    pub specular_strength: f32,
    pub texture_index: Option<usize>,
    pub outline: Option<OutlineStyle>,
    /// 背面剔除方式；见 [`Cull`]。
    pub cull: Cull,
    /// 着色参数（trait object）；`None` 等价于无光照。
    pub shading: Option<Box<dyn ShadingData>>,
}

impl Clone for MaterialProfile {
    fn clone(&self) -> Self {
        Self {
            name: self.name.clone(),
            diffuse: self.diffuse,
            ambient: self.ambient,
            specular: self.specular,
            specular_strength: self.specular_strength,
            texture_index: self.texture_index,
            outline: self.outline.clone(),
            cull: self.cull,
            shading: self.shading.as_ref().map(|shading| shading.clone_box()),
        }
    }
}

impl MaterialProfile {
    /// 没有材质信息的格式（OBJ / glTF / 内置图形）使用的默认形态。
    ///
    /// 走材质 IR 编译：默认材质也是一份"unlit IR"，与格式前端同一条编译路径。
    pub fn opaque() -> Self {
        let mut compiler = MaterialCompiler::new();
        compiler.register(Box::new(UnlitDecoder));
        compiler
            .compile(&MaterialIr::new("default", "unlit"))
            .expect("builtin unlit material must compile")
    }
}

/// 材质对应的索引区间。
#[derive(Clone, Debug)]
pub struct MaterialGroup {
    pub material_index: usize,
    pub index_start: usize,
    pub index_count: usize,
}

/// 索引化的三角网格。
#[derive(Clone, Debug)]
pub struct Mesh {
    pub name: String,
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
    pub materials: Vec<MaterialProfile>,
    pub groups: Vec<MaterialGroup>,
    pub texture_paths: Vec<String>,
    pub bones: Vec<Bone>,
}

impl Mesh {
    /// 内置回退三角形（无需外部模型文件）。
    pub fn triangle() -> Self {
        let normal = [0.0, 0.0, 1.0];
        Self {
            name: "builtin-triangle".into(),
            vertices: vec![
                MeshVertex {
                    position: [0.0, 0.6, 0.0],
                    normal,
                    color: [0.98, 0.44, 0.52],
                    uv: [0.5, 0.0],
                    bone_indices: [0; 4],
                    bone_weights: [1.0, 0.0, 0.0, 0.0],
                },
                MeshVertex {
                    position: [-0.6, -0.5, 0.0],
                    normal,
                    color: [0.30, 0.70, 1.00],
                    uv: [0.0, 1.0],
                    bone_indices: [0; 4],
                    bone_weights: [1.0, 0.0, 0.0, 0.0],
                },
                MeshVertex {
                    position: [0.6, -0.5, 0.0],
                    normal,
                    color: [1.00, 0.86, 0.35],
                    uv: [1.0, 1.0],
                    bone_indices: [0; 4],
                    bone_weights: [1.0, 0.0, 0.0, 0.0],
                },
            ],
            indices: vec![0, 1, 2],
            materials: vec![MaterialProfile::opaque()],
            groups: vec![MaterialGroup {
                material_index: 0,
                index_start: 0,
                index_count: 3,
            }],
            texture_paths: Vec::new(),
            bones: Vec::new(),
        }
    }

    /// 为没有材质信息的格式补一个覆盖全部索引的默认材质。
    pub fn ensure_default_materials(&mut self) -> &mut Self {
        if self.materials.is_empty() {
            self.materials.push(MaterialProfile::opaque());
        }
        if self.groups.is_empty() {
            self.groups.push(MaterialGroup {
                material_index: 0,
                index_start: 0,
                index_count: self.indices.len(),
            });
        }
        self
    }

    /// 把模型居中并缩放到单位尺寸，方便任意自定义模型直接显示。
    pub fn normalize(&mut self) -> &mut Self {
        if self.vertices.is_empty() {
            return self;
        }
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for vertex in &self.vertices {
            for axis in 0..3 {
                min[axis] = min[axis].min(vertex.position[axis]);
                max[axis] = max[axis].max(vertex.position[axis]);
            }
        }
        let center = [0usize, 1, 2].map(|i| (min[i] + max[i]) * 0.5);
        let extent = [0usize, 1, 2]
            .map(|i| max[i] - min[i])
            .into_iter()
            .fold(0.0_f32, f32::max)
            .max(f32::EPSILON);
        let scale = 1.4 / extent;
        for vertex in &mut self.vertices {
            for (axis, center_value) in center.iter().enumerate() {
                vertex.position[axis] = (vertex.position[axis] - *center_value) * scale;
            }
        }
        for bone in &mut self.bones {
            for (axis, center_value) in center.iter().enumerate() {
                bone.position[axis] = (bone.position[axis] - *center_value) * scale;
            }
        }
        self
    }

    /// 已有法线的模型：补默认材质并归一化，不改法线。
    pub fn finish(mut self) -> Self {
        self.ensure_default_materials();
        self.normalize();
        self
    }

    /// OBJ/glTF 等可能缺法线的模型：先补法线，再补默认材质并归一化。
    pub fn finish_with_normals(mut self) -> Self {
        self.ensure_normals();
        self.finish()
    }

    /// 若模型没有法线，按面法线补齐。
    pub fn ensure_normals(&mut self) {
        if self.vertices.iter().all(|v| v.normal != [0.0; 3]) {
            return;
        }
        for triangle in self.indices.as_chunks::<3>().0 {
            let (a, b, c) = (triangle[0], triangle[1], triangle[2]);
            let Some((p0, p1, p2)) = (|| {
                Some((
                    self.vertices.get(a as usize)?.position,
                    self.vertices.get(b as usize)?.position,
                    self.vertices.get(c as usize)?.position,
                ))
            })() else {
                continue;
            };
            let u = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let v = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let n = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
                .sqrt()
                .max(f32::EPSILON);
            let n = [n[0] / len, n[1] / len, n[2] / len];
            for index in triangle {
                if let Some(vertex) = self.vertices.get_mut(*index as usize) {
                    vertex.normal = n;
                    vertex.color = [0.5 + 0.5 * n[0], 0.5 + 0.5 * n[1], 0.75];
                }
            }
        }
    }

    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

pub fn color_from_normal(normal: [f32; 3]) -> [f32; 3] {
    [
        0.45 + 0.35 * normal[0].abs(),
        0.55 + 0.30 * normal[1].abs(),
        0.75 + 0.20 * normal[2].abs(),
    ]
}
