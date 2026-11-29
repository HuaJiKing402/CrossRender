//! 阴影的画面级验证：内核自己的受光后端（`lit`）必须能把影子投到接收面上。
//!
//! 为什么不用 mmd：内核测试不允许依赖插件 crate。所以这里用内核自带的 `lit`
//! 后端（半兰伯特 + 阴影图）搭一个最小场景——一面墙 + 一个立方体——按像素判定
//! "墙上确实有一块比环境光更暗的区域，而且那块区域不是立方体自己"。
//!
//! 三帧对比：
//! - A = 墙 + 立方体（被测画面）
//! - B = 只有墙（拿到墙的原始亮度，同时充当墙体遮罩）
//! - C = 只有立方体（拿到立方体剪影，用来把它的像素从阴影判定里剔掉）

use std::path::{Path, PathBuf};

use glam::Mat4;
use renderer_core::{
    apply_lit, backend,
    capture::FrameImage,
    import,
    model::{MaterialGroup, MaterialProfile, Mesh, MeshVertex},
    Renderer, ShadingRegistry,
};

const WIDTH: u32 = 320;
const HEIGHT: u32 = 240;
const ORBIT_YAW_PIXELS: f32 = 140.0;
const ORBIT_PITCH_PIXELS: f32 = 70.0;

/// 比背景亮/暗多少算"画了东西"。
const VISIBLE_DELTA: u8 = 8;
/// 比单独一块墙暗多少算"落进阴影"。
const SHADOW_DELTA: u8 = 20;
/// 至少要有这么多像素落进阴影，少于这个数说明阴影没投出来。
const MIN_SHADOW_PIXELS: usize = 150;

fn models_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models")
}

/// 一面朝向相机的墙：平面 + 均匀法线，方便用"亮度是否一致"判阴影。
fn wall_mesh(half: f32, z: f32) -> Mesh {
    let normal = [0.0, 0.0, 1.0];
    let color = [0.55, 0.55, 0.62];
    let corner = |x: f32, y: f32, u: f32, v: f32| MeshVertex {
        position: [x, y, z],
        normal,
        color,
        uv: [u, v],
        bone_indices: [0; 4],
        bone_weights: [1.0, 0.0, 0.0, 0.0],
    };
    Mesh {
        name: "test-wall".into(),
        vertices: vec![
            corner(-half, -half, 0.0, 1.0),
            corner(half, -half, 1.0, 1.0),
            corner(half, half, 1.0, 0.0),
            corner(-half, half, 0.0, 0.0),
        ],
        indices: vec![0, 1, 2, 0, 2, 3],
        materials: vec![MaterialProfile::opaque()],
        groups: vec![MaterialGroup {
            material_index: 0,
            index_start: 0,
            index_count: 6,
        }],
        texture_paths: Vec::new(),
        bones: Vec::new(),
    }
}

fn lit_cube() -> Mesh {
    let models = models_dir();
    let mut mesh = import::ImportRegistry::with_builtin()
        .load(models.join("test_cube.obj"))
        .expect("test_cube.obj should load");
    apply_lit(&mut mesh);
    mesh
}

fn headless(mesh: Mesh) -> Renderer {
    let models = models_dir();
    let mut renderer = pollster::block_on(Renderer::new_headless(
        backend::create_instance(),
        (WIDTH, HEIGHT),
        backend::BACKENDS,
        mesh,
        &models,
        ShadingRegistry::with_builtin(),
    ))
    .expect("the headless renderer should be created");
    renderer.orbit(ORBIT_YAW_PIXELS, ORBIT_PITCH_PIXELS);
    renderer
}

fn render(renderer: &mut Renderer) -> FrameImage {
    renderer.render_offscreen().expect("headless render failed");
    renderer.read_scene_rgba().expect("readback failed")
}

fn delta(frame: &FrameImage, x: u32, y: u32, reference: &[u8; 4]) -> u8 {
    frame
        .pixel(x, y)
        .expect("the pixel should exist")
        .iter()
        .zip(reference.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0)
}

#[test]
fn the_lit_backend_projects_a_shadow_onto_a_wall() {
    // A：墙 + 立方体。
    let mut wall = wall_mesh(2.5, -2.0);
    apply_lit(&mut wall);
    let mut with_shadow = headless(wall.clone());
    let models = models_dir();
    with_shadow
        .add_mesh(lit_cube(), &models, Mat4::IDENTITY)
        .expect("adding the cube should work");
    let frame_with_shadow = render(&mut with_shadow);

    // B：只有墙。
    let mut wall_only = headless(wall);
    let frame_wall = render(&mut wall_only);

    // C：只有立方体，用来拿到它的剪影。
    let mut cube_only = headless(lit_cube());
    let frame_cube = render(&mut cube_only);

    let background = frame_cube.pixel(0, 0).expect("corner pixel exists");

    let mut wall_pixels = 0;
    let mut shadow_pixels = 0;
    let mut darkest = 0u8;
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            if delta(&frame_wall, x, y, &background) <= VISIBLE_DELTA {
                continue; // 不是墙
            }
            wall_pixels += 1;
            if delta(&frame_cube, x, y, &background) > VISIBLE_DELTA {
                continue; // 立方体自己占的像素
            }
            let drop = delta(&frame_wall, x, y, &frame_with_shadow.pixel(x, y).unwrap());
            if drop >= SHADOW_DELTA {
                shadow_pixels += 1;
                darkest = darkest.max(drop);
            }
        }
    }

    println!("wall pixels {wall_pixels}, shadow pixels {shadow_pixels}, darkest drop {darkest}");
    assert!(
        wall_pixels > 400,
        "the wall should cover a good part of the frame: {wall_pixels}"
    );
    assert!(
        shadow_pixels >= MIN_SHADOW_PIXELS,
        "the cube should cast a shadow on the wall, only {shadow_pixels} pixels darkened"
    );
}

/// 画面基线：受光后端 + 阴影的观感回归。
#[test]
fn the_lit_shadow_scene_matches_golden() {
    let mut wall = wall_mesh(2.5, -2.0);
    apply_lit(&mut wall);
    let mut renderer = headless(wall);
    let models = models_dir();
    renderer
        .add_mesh(lit_cube(), &models, Mat4::IDENTITY)
        .expect("adding the cube should work");
    let frame = render(&mut renderer);

    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/test_wall_shadow.png");
    if std::env::var("UPDATE_GOLDEN").is_ok() {
        frame
            .save_png(&path)
            .expect("writing the baseline should work");
        println!("baseline updated: {}", path.display());
        return;
    }

    let baseline = FrameImage::load_png(&path).unwrap_or_else(|error| {
        panic!(
            "{error:#}\nno baseline yet: run with UPDATE_GOLDEN=1 to create {}",
            path.display()
        )
    });
    let mean = frame
        .channel_difference(&baseline)
        .expect("baseline size differs from the rendered frame");
    let ratio = frame
        .differing_ratio(&baseline, 8)
        .expect("baseline size differs from the rendered frame");
    println!(
        "test_wall_shadow: mean {mean:.2}, {:.2}% pixels off",
        ratio * 100.0
    );
    assert!(
        mean <= 3.0,
        "mean channel difference {mean:.2} is too large"
    );
    assert!(ratio <= 0.01, "{:.2}% of pixels are off", ratio * 100.0);
}
