//! 多网格与多实例的行为验证。
//!
//! 黄金图只能证明"单实例画面没变"；这里补的是"多加一份资源/实例后，
//! 画面里确实多画了一块"，以及资源与实例确实是分离的两层。

use std::path::{Path, PathBuf};

use glam::{Mat4, Vec3};
use renderer_core::{
    backend,
    capture::FrameImage,
    import,
    model::{Cull, MaterialGroup, MaterialProfile, Mesh, MeshVertex},
    Renderer, ShadingRegistry,
};

const WIDTH: u32 = 320;
const HEIGHT: u32 = 240;
const ORBIT_YAW_PIXELS: f32 = 140.0;
const ORBIT_PITCH_PIXELS: f32 = 70.0;
/// 与背景色差超过这个值就算"画了东西"的像素。
const VISIBLE_DELTA: u8 = 12;

fn models_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models")
}

fn headless(model_file: &str) -> Renderer {
    let models = models_dir();
    let mesh = import::ImportRegistry::with_builtin()
        .load(models.join(model_file))
        .unwrap_or_else(|error| panic!("failed to load {model_file}: {error:#}"));
    headless_mesh(mesh)
}

fn headless_mesh(mesh: Mesh) -> Renderer {
    let models = models_dir();
    let mut renderer = pollster::block_on(Renderer::new_headless(
        backend::create_instance(),
        (WIDTH, HEIGHT),
        backend::BACKENDS,
        mesh,
        &models,
        ShadingRegistry::with_builtin(),
    ))
    .unwrap_or_else(|error| panic!("failed to create the headless renderer: {error:#}"));
    renderer.orbit(ORBIT_YAW_PIXELS, ORBIT_PITCH_PIXELS);
    renderer
}

fn render(renderer: &mut Renderer) -> FrameImage {
    renderer
        .render_offscreen()
        .unwrap_or_else(|error| panic!("headless render failed: {error:#}"));
    renderer
        .read_scene_rgba()
        .unwrap_or_else(|error| panic!("readback failed: {error:#}"))
}

/// 数一数画面上有多少像素不是背景色。
fn visible_pixels(frame: &FrameImage) -> usize {
    let background = frame.pixel(0, 0).expect("the corner pixel should exist");
    let mut count = 0;
    for y in 0..frame.height() {
        for x in 0..frame.width() {
            let Some(pixel) = frame.pixel(x, y) else {
                continue;
            };
            let delta = pixel
                .iter()
                .zip(background.iter())
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap_or(0);
            if delta > VISIBLE_DELTA {
                count += 1;
            }
        }
    }
    count
}

/// 同一个网格再挂一个实例：几何只上传一次，但画面上多出一份。
#[test]
fn a_second_instance_reuses_the_mesh_and_draws_more() {
    let mut renderer = headless("test_cube.obj");
    let single = visible_pixels(&render(&mut renderer));

    let instance = renderer
        .add_instance(0, Mat4::from_translation(Vec3::new(1.4, 0.0, 0.0)))
        .expect("adding an instance of mesh 0 should work");
    assert_eq!(instance, 1);

    // 资源还是那一份，实例多了一个。
    assert_eq!(renderer.mesh_count(), 1);
    assert_eq!(renderer.instance_count(), 2);

    let doubled = visible_pixels(&render(&mut renderer));
    assert!(
        doubled > single,
        "a second instance should add pixels: {single} -> {doubled}"
    );
    assert!(
        doubled < single * 3,
        "a second instance should not explode the coverage: {single} -> {doubled}"
    );
}

/// 加一份独立网格资源：实例数与资源数都增加，画面同样多出内容。
#[test]
fn a_second_mesh_is_a_separate_resource() {
    let mut renderer = headless("test_cube.obj");
    let single = visible_pixels(&render(&mut renderer));

    let models = models_dir();
    let stack = import::ImportRegistry::with_builtin()
        .load(models.join("test_cube_stack.obj"))
        .expect("test_cube_stack.obj should load");
    renderer
        .add_mesh(
            stack,
            &models,
            Mat4::from_translation(Vec3::new(1.6, 0.0, 0.0)),
        )
        .expect("adding a second mesh should work");

    assert_eq!(renderer.mesh_count(), 2);
    assert_eq!(renderer.instance_count(), 2);
    assert_eq!(renderer.mesh_name(1), Some("test_cube_stack"));

    let doubled = visible_pixels(&render(&mut renderer));
    assert!(
        doubled > single,
        "a second mesh should add pixels: {single} -> {doubled}"
    );
}

/// 实例的变换真的参与渲染，而不是只写进 uniform 就完事。
#[test]
fn moving_an_instance_moves_its_pixels() {
    let mut renderer = headless("test_cube.obj");
    let _second = renderer
        .add_instance(0, Mat4::from_translation(Vec3::new(1.4, 0.0, 0.0)))
        .expect("adding an instance should work");
    let before = render(&mut renderer);

    renderer
        .set_instance_transform(1, Mat4::from_translation(Vec3::new(-1.4, 0.0, 0.0)))
        .expect("moving the instance should work");
    let after = render(&mut renderer);

    let mean = before
        .channel_difference(&after)
        .expect("frames should have the same size");
    assert!(
        mean > 1.0,
        "moving an instance should change the picture, mean delta was {mean:.2}"
    );
}

/// 不存在的资源/实例下标要报错，而不是悄悄画错。
#[test]
fn unknown_indices_are_rejected() {
    let mut renderer = headless("test_cube.obj");
    assert!(renderer.add_instance(7, Mat4::IDENTITY).is_err());
    assert!(renderer.set_instance_transform(9, Mat4::IDENTITY).is_err());
}

/// 挂在父节点下的实例：跟着父节点走，父节点一动它就动。
#[test]
fn a_child_instance_follows_its_parent_node() {
    let mut renderer = headless("test_cube.obj");
    let single = visible_pixels(&render(&mut renderer));
    let parent = renderer.instance_node(0).expect("instance 0 has a node");

    renderer
        .add_instance_under(0, parent, Mat4::from_translation(Vec3::new(1.4, 0.0, 0.0)))
        .expect("adding a child instance should work");
    let paired = visible_pixels(&render(&mut renderer));
    assert!(
        paired > single,
        "the child instance should add pixels: {single} -> {paired}"
    );

    // 父节点平移，两个实例一起挪：子实例的世界变换是父链乘积，不是自己那份局部值。
    let before = render(&mut renderer);
    renderer
        .set_node_local(parent, Mat4::from_translation(Vec3::new(-1.4, 0.0, 0.0)))
        .expect("moving the parent node should work");
    let after = render(&mut renderer);
    let mean = before
        .channel_difference(&after)
        .expect("frames should have the same size");
    assert!(
        mean > 1.0,
        "moving the parent node should move both instances, mean delta was {mean:.2}"
    );
    assert_eq!(
        renderer.instance_count(),
        2,
        "no instance should be dropped by the move"
    );
}

/// 完全在视锥外的实例整份跳过：画面与只有可见实例时逐像素一致。
#[test]
fn an_offscreen_instance_is_culled() {
    let mut renderer = headless("test_cube.obj");
    let alone = render(&mut renderer);
    assert_eq!(renderer.visible_instance_count(), 1);

    renderer
        .add_instance(0, Mat4::from_translation(Vec3::splat(400.0)))
        .expect("adding a far instance should work");
    let with_far = render(&mut renderer);

    assert_eq!(
        renderer.instance_count(),
        2,
        "the far instance stays in the scene"
    );
    assert_eq!(
        renderer.visible_instance_count(),
        1,
        "the far instance should be culled"
    );
    let mean = alone
        .channel_difference(&with_far)
        .expect("frames should have the same size");
    assert!(
        mean == 0.0,
        "a culled instance must not change a single pixel, mean delta was {mean:.4}"
    );
}

/// 阴影 pass 真的往阴影图里写了东西，而且没把整张图铺满。
#[test]
fn the_light_pass_fills_the_shadow_map() {
    const SHADOW_SIZE: usize = 1024;

    let mut renderer = headless("test_cube.obj");
    render(&mut renderer);

    let depths = renderer
        .shadow_depth_pixels()
        .expect("reading the shadow map should work");
    assert_eq!(depths.len(), SHADOW_SIZE * SHADOW_SIZE);

    // 清屏值是 1.0；被几何覆盖的纹素一定小于它。
    let written = depths.iter().filter(|depth| **depth < 0.999).count();
    assert!(
        written > 0,
        "the shadow pass drew nothing: every texel is still cleared"
    );
    assert!(
        written < depths.len(),
        "the shadow pass covered the whole map; the light projection is likely wrong"
    );
}

/// 一张朝向 +Z 的四边形：从 +Z 看是正面，绕 Y 轴转 180° 之后看到的就是背面。
fn quad_mesh(cull: Cull) -> Mesh {
    let normal = [0.0, 0.0, 1.0];
    let color = [0.9, 0.35, 0.30];
    let corner = |x: f32, y: f32, u: f32, v: f32| MeshVertex {
        position: [x, y, 0.0],
        normal,
        color,
        uv: [u, v],
        bone_indices: [0; 4],
        bone_weights: [1.0, 0.0, 0.0, 0.0],
    };
    let mut material = MaterialProfile::opaque();
    material.cull = cull;
    Mesh {
        name: "quad".into(),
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

/// 材质变体的第一维：背面剔除必须真的按材质分流，而不是全场景一刀切。
#[test]
fn a_material_chooses_whether_its_back_faces_are_drawn() {
    // 绕 Y 转 180°：相机看到的是背面。
    let flipped = Mat4::from_rotation_y(std::f32::consts::PI);

    let mut culled = headless_mesh(quad_mesh(Cull::Back));
    culled
        .set_instance_transform(0, flipped)
        .expect("rotating the quad should work");
    let culled_pixels = visible_pixels(&render(&mut culled));

    let mut double_sided = headless_mesh(quad_mesh(Cull::None));
    double_sided
        .set_instance_transform(0, flipped)
        .expect("rotating the quad should work");
    let double_sided_pixels = visible_pixels(&render(&mut double_sided));

    println!("culled {culled_pixels} px, double-sided {double_sided_pixels} px");
    assert!(
        culled_pixels < 20,
        "back-face culling should hide the flipped quad, {culled_pixels} pixels survived"
    );
    assert!(
        double_sided_pixels > 2000,
        "a two-sided material must draw its back face, only {double_sided_pixels} pixels"
    );
}
