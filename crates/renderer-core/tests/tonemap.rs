//! HDR 中间目标与色调映射的数值验收。
//!
//! 黄金图只能证明"默认配置下画面没变"；这里证明的是三件更具体的事：
//! 1. 中间目标里真的存着超过 1 的辐射值（不是先截断再提亮）；
//! 2. 三条曲线对同一个超白像素给出可预测的降序结果；
//! 3. 曝光作用在曲线之前，且不改动中间目标。

use std::path::{Path, PathBuf};

use renderer_core::{
    backend,
    model::{Cull, MaterialGroup, MaterialProfile, Mesh, MeshVertex},
    Renderer, ShadingRegistry, Tonemap, TonemapMode,
};

const WIDTH: u32 = 320;
const HEIGHT: u32 = 240;

fn models_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models")
}

/// 一块正面朝相机的四边形，顶点色为白、材质漫反射取 `radiance`。
fn white_quad(radiance: f32) -> Mesh {
    let normal = [0.0, 0.0, 1.0];
    let corner = |x: f32, y: f32, u: f32, v: f32| MeshVertex {
        position: [x, y, 0.0],
        normal,
        color: [1.0, 1.0, 1.0],
        uv: [u, v],
        bone_indices: [0; 4],
        bone_weights: [1.0, 0.0, 0.0, 0.0],
    };
    let mut material = MaterialProfile::opaque();
    material.diffuse = [radiance, radiance, radiance, 1.0];
    material.cull = Cull::Back;
    Mesh {
        name: "white-quad".into(),
        vertices: vec![
            corner(-0.9, -0.9, 0.0, 1.0),
            corner(0.9, -0.9, 1.0, 1.0),
            corner(0.9, 0.9, 1.0, 0.0),
            corner(-0.9, 0.9, 0.0, 0.0),
        ],
        indices: vec![0, 1, 2, 0, 2, 3],
        materials: vec![material],
        groups: vec![MaterialGroup {
            material_index: 0,
            index_start: 0,
            index_count: 6,
        }],
        texture_paths: Vec::new(),
        bones: Vec::new(),
    }
}

fn headless(radiance: f32) -> Renderer {
    let models = models_dir();
    pollster::block_on(Renderer::new_headless(
        backend::create_instance(),
        (WIDTH, HEIGHT),
        backend::BACKENDS,
        white_quad(radiance),
        &models,
        ShadingRegistry::with_builtin(),
    ))
    .unwrap_or_else(|error| panic!("failed to create the headless renderer: {error:#}"))
}

/// 线性值 → sRGB 编码后的 0..255，用于对照数值。
fn srgb(value: f32) -> u8 {
    if value <= 0.0 {
        return 0;
    }
    if value >= 1.0 {
        return 255;
    }
    let encoded = 1.055 * value.powf(1.0 / 2.4) - 0.055;
    (encoded * 255.0).round().clamp(0.0, 255.0) as u8
}

/// 取画面中心像素（四边形覆盖它）。
fn center(renderer: &Renderer) -> [u8; 4] {
    renderer
        .read_scene_rgba()
        .expect("readback failed")
        .pixel(WIDTH / 2, HEIGHT / 2)
        .expect("the center pixel should exist")
}

fn center_hdr(renderer: &Renderer) -> [f32; 4] {
    renderer
        .read_hdr_rgba()
        .expect("hdr readback failed")
        .get((HEIGHT / 2) as usize * WIDTH as usize + (WIDTH / 2) as usize)
        .copied()
        .expect("the center texel should exist")
}

#[test]
fn hdr_target_keeps_radiance_above_one() {
    let mut renderer = headless(4.0);
    renderer
        .render_offscreen()
        .unwrap_or_else(|error| panic!("headless render failed: {error:#}"));

    let hdr = center_hdr(&renderer);
    // 中间目标是 16 位浮点：4.0 必须原样留着，而不是被截到 1.0。
    assert!(
        (hdr[0] - 4.0).abs() < 0.02,
        "HDR target should hold 4.0, got {hdr:?}"
    );
    assert!((hdr[1] - hdr[0]).abs() < 0.02 && (hdr[2] - hdr[0]).abs() < 0.02);

    // 默认曲线只做截断，所以显示值是纯白。
    let shown = center(&renderer);
    assert_eq!(
        shown[0], 255,
        "passthrough should clip to white, got {shown:?}"
    );
}

#[test]
fn curves_compress_the_same_hdr_pixel_differently() {
    let mut renderer = headless(4.0);

    renderer.set_tonemap(Tonemap {
        mode: TonemapMode::None,
        exposure: 1.0,
    });
    renderer.render_offscreen().expect("render");
    let clipped = center(&renderer)[0];

    renderer.set_tonemap(Tonemap {
        mode: TonemapMode::Aces,
        exposure: 1.0,
    });
    renderer.render_offscreen().expect("render");
    let aces = center(&renderer)[0];

    renderer.set_tonemap(Tonemap {
        mode: TonemapMode::Reinhard,
        exposure: 1.0,
    });
    renderer.render_offscreen().expect("render");
    let reinhard = center(&renderer)[0];

    // 三条曲线在 x = 4 上的理论值：截断 255、ACES ≈ 0.9736、Reinhard 0.8。
    assert_eq!(clipped, 255, "None should clip the 4.0 radiance");
    assert!(
        aces.abs_diff(srgb(0.9736)) <= 2,
        "ACES should land near {}, got {aces}",
        srgb(0.9736)
    );
    assert!(
        reinhard.abs_diff(srgb(0.8)) <= 2,
        "Reinhard should land near {}, got {reinhard}",
        srgb(0.8)
    );
    assert!(
        clipped >= aces && aces > reinhard,
        "curves must be monotone: None {clipped} >= ACES {aces} > Reinhard {reinhard}"
    );
}

#[test]
fn exposure_applies_before_the_curve_and_leaves_the_hdr_target_alone() {
    let mut renderer = headless(1.0);
    renderer.set_tonemap(Tonemap {
        mode: TonemapMode::None,
        exposure: 0.5,
    });
    renderer
        .render_offscreen()
        .unwrap_or_else(|error| panic!("headless render failed: {error:#}"));

    let hdr = center_hdr(&renderer);
    assert!(
        (hdr[0] - 1.0).abs() < 0.02,
        "exposure must not change the HDR target, got {hdr:?}"
    );
    assert!(
        center(&renderer)[0].abs_diff(srgb(0.5)) <= 2,
        "exposure 0.5 on radiance 1.0 should show {}, got {}",
        srgb(0.5),
        center(&renderer)[0]
    );
}
