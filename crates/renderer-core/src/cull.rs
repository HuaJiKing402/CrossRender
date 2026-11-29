//! 视锥剔除：把整帧都在相机外面的实例整份跳过。
//!
//! 只用包围盒做保守判断——盒子在视锥外才丢，盒子与视锥相交就照画，
//! 所以剔除只会减少绘制，绝不少画一个像素。
//!
//! 视锥的六个平面直接从视图投影矩阵的行里取，不额外维护相机参数；
//! wgpu 的裁剪空间是 `0 <= z <= w`，近平面和远平面因此各差一个 `row(3)`。

use glam::{Mat4, Vec3, Vec4};

use crate::model::MeshVertex;

/// 轴对齐包围盒，局部空间。
#[derive(Clone, Copy, Debug)]
pub(crate) struct Aabb {
    min: Vec3,
    max: Vec3,
}

impl Aabb {
    /// 从顶点算包围盒；空网格返回退化盒（后续一定被剔掉之外还会被跳过绘制）。
    pub(crate) fn from_vertices(vertices: &[MeshVertex]) -> Self {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for vertex in vertices {
            let position = Vec3::from_array(vertex.position);
            min = min.min(position);
            max = max.max(position);
        }
        if min.is_finite() && max.is_finite() {
            Self { min, max }
        } else {
            Self {
                min: Vec3::ZERO,
                max: Vec3::ZERO,
            }
        }
    }

    /// 变换到世界空间：中心跟着走，半长按矩阵的绝对值放大，结果仍然是保守盒。
    pub(crate) fn transformed(self, transform: Mat4) -> Self {
        let center = (self.min + self.max) * 0.5;
        let half = (self.max - self.min) * 0.5;
        let world_center = transform.transform_point3(center);
        let matrix = glam::Mat3::from_mat4(transform).to_cols_array_2d();
        let world_half = Vec3::new(
            matrix[0][0].abs() * half.x + matrix[1][0].abs() * half.y + matrix[2][0].abs() * half.z,
            matrix[0][1].abs() * half.x + matrix[1][1].abs() * half.y + matrix[2][1].abs() * half.z,
            matrix[0][2].abs() * half.x + matrix[1][2].abs() * half.y + matrix[2][2].abs() * half.z,
        );
        Self {
            min: world_center - world_half,
            max: world_center + world_half,
        }
    }

    /// 盒子的两个端点；取并集时用。
    pub(crate) fn min_corner(self) -> Vec3 {
        self.min
    }

    pub(crate) fn max_corner(self) -> Vec3 {
        self.max
    }

    /// 盒子和视锥有没有交集（保守：相交就返回 `true`）。
    ///
    /// 对每个平面取"最靠前"的那个角点；只要有角点在某个平面外侧，整盒就在视锥外。
    pub(crate) fn intersects(self, frustum: &Frustum) -> bool {
        let center = (self.min + self.max) * 0.5;
        let half = (self.max - self.min) * 0.5;
        for plane in frustum.planes.iter() {
            let normal = plane.truncate();
            let positive = center
                + Vec3::new(
                    if normal.x >= 0.0 { half.x } else { -half.x },
                    if normal.y >= 0.0 { half.y } else { -half.y },
                    if normal.z >= 0.0 { half.z } else { -half.z },
                );
            if normal.dot(positive) + plane.w < 0.0 {
                return false;
            }
        }
        true
    }
}

/// 视图投影矩阵对应的六个裁剪平面，法线指向视锥内侧并已归一化。
#[derive(Clone, Copy, Debug)]
pub(crate) struct Frustum {
    planes: [Vec4; 6],
}

impl Frustum {
    pub(crate) fn from_view_projection(view_projection: Mat4) -> Self {
        let columns = view_projection.to_cols_array_2d();
        let row = |index: usize| {
            Vec4::new(
                columns[0][index],
                columns[1][index],
                columns[2][index],
                columns[3][index],
            )
        };
        let left = row(3) + row(0);
        let right = row(3) - row(0);
        let bottom = row(3) + row(1);
        let top = row(3) - row(1);
        let near = row(2);
        let far = row(3) - row(2);
        Self {
            planes: [left, right, bottom, top, near, far].map(normalize_plane),
        }
    }
}

/// 平面按法线长度归一化，`d` 同比缩放，判断符号时不受影响。
fn normalize_plane(plane: Vec4) -> Vec4 {
    let length = plane.truncate().length();
    if length > f32::EPSILON {
        plane / length
    } else {
        Vec4::new(0.0, 0.0, 1.0, 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn camera_frustum() -> Frustum {
        let view = Mat4::look_at_rh(Vec3::ZERO, Vec3::new(0.0, 0.0, -1.0), Vec3::Y);
        let projection = Mat4::perspective_rh(45f32.to_radians(), 1.0, 0.1, 100.0);
        Frustum::from_view_projection(projection * view)
    }

    fn unit_box(center: Vec3) -> Aabb {
        Aabb {
            min: center - Vec3::splat(0.5),
            max: center + Vec3::splat(0.5),
        }
    }

    #[test]
    fn box_in_front_is_visible() {
        let frustum = camera_frustum();
        assert!(unit_box(Vec3::new(0.0, 0.0, -5.0)).intersects(&frustum));
    }

    #[test]
    fn box_behind_camera_is_culled() {
        let frustum = camera_frustum();
        assert!(!unit_box(Vec3::new(0.0, 0.0, 5.0)).intersects(&frustum));
    }

    #[test]
    fn box_far_off_axis_is_culled() {
        let frustum = camera_frustum();
        assert!(!unit_box(Vec3::new(50.0, 0.0, -5.0)).intersects(&frustum));
    }

    #[test]
    fn box_beyond_far_plane_is_culled() {
        let frustum = camera_frustum();
        assert!(!unit_box(Vec3::new(0.0, 0.0, -500.0)).intersects(&frustum));
    }

    #[test]
    fn transformed_box_follows_translation() {
        let box_at_origin = unit_box(Vec3::ZERO);
        let moved = box_at_origin.transformed(Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0)));
        assert_eq!(moved.min, Vec3::new(9.5, -0.5, -0.5));
        assert_eq!(moved.max, Vec3::new(10.5, 0.5, 0.5));
    }
}
