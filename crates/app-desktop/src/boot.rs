//! 启动期的一切：环境变量、路径解析、模型装载、tonemap 参数，以及
//! 「从一份配置走到可渲染的现场」的那段装配。
//!
//! 这里不碰事件循环，也不决定什么时候退出——那些在 `app.rs`。

use std::{
    env,
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::Result;
use mmd::vmd;
use renderer_core::{backend, import, model, Renderer, ShadingRegistry, Tonemap, TonemapMode};
use winit::{event_loop::ActiveEventLoop, window::Window};

use crate::ui::{AnimationPanelData, DiagnosticsCollector, EguiOverlay, Lang, ModelPanelData};

/// 进程级配置：从环境变量与命令行参数拼出来，之后只读。
#[derive(Default)]
pub(crate) struct AppConfig {
    pub model_path: Option<String>,
    pub vmd_path: Option<String>,
    pub max_frames: Option<u32>,
    /// `CROSS_RENDER_CAPTURE`：最后一帧渲染完写一张 PNG 到该路径。
    pub capture_path: Option<String>,
    /// `CROSS_RENDER_GPU_TIME`：跑完打印一次 GPU 帧时间。
    pub report_gpu_time: bool,
    /// `CROSS_RENDER_GUI=0` 关掉 egui 诊断面板。
    pub gui_enabled: bool,
}

impl AppConfig {
    pub fn from_env() -> Self {
        Self {
            model_path: env::args().nth(1).or_else(|| env::var("MODEL_PATH").ok()),
            vmd_path: env::args().nth(2).or_else(|| env::var("VMD_PATH").ok()),
            // MAX_FRAMES 是历史名字，TRIANGLE_MAX_FRAMES 是更早的；两个都认。
            max_frames: env::var("MAX_FRAMES")
                .or_else(|_| env::var("TRIANGLE_MAX_FRAMES"))
                .ok()
                .and_then(|value| value.parse().ok()),
            capture_path: env::var("CROSS_RENDER_CAPTURE").ok(),
            report_gpu_time: env::var("CROSS_RENDER_GPU_TIME").is_ok(),
            gui_enabled: env::var("CROSS_RENDER_GUI").ok().as_deref() != Some("0"),
        }
    }
}

/// 装配好的一帧现场：窗口、渲染器，以及可选的诊断 UI。
pub(crate) struct Scene {
    pub window: Arc<Window>,
    pub renderer: Renderer,
    pub ui: Option<EguiOverlay>,
    pub diagnostics: Option<DiagnosticsCollector>,
}

/// 建窗口 → 建 surface → 装模型与贴图 → 配 tonemap → 装动画 → 建 UI。
///
/// 用 `String` 报错而不是 `anyhow`：事件循环那边只做「打印 + 退出」，
/// 不关心错误链，消息本身已经带上下文。
pub(crate) fn create_scene(
    event_loop: &ActiveEventLoop,
    config: &AppConfig,
) -> std::result::Result<Scene, String> {
    let window = event_loop
        .create_window(
            Window::default_attributes()
                .with_title("CrossRender")
                .with_inner_size(winit::dpi::PhysicalSize::new(800, 600)),
        )
        .map(Arc::new)
        .map_err(|error| format!("failed to create window: {error}"))?;

    let instance = backend::create_instance();
    let surface = instance
        .create_surface(window.clone())
        .map_err(|error| format!("failed to create Vulkan surface: {error}"))?;
    let size = window.inner_size();

    let mesh = match &config.model_path {
        Some(path) => {
            load_model(path).map_err(|error| format!("failed to load model {path}: {error:#}"))?
        }
        None => model::Mesh::triangle(),
    };
    let model_panel = Some(ModelPanelData::from_mesh(
        &mesh,
        config.model_path.as_deref(),
    ));
    println!(
        "Model: {} ({} vertices, {} triangles, {} materials, {} textures, {} bones)",
        mesh.name,
        mesh.vertex_count(),
        mesh.triangle_count(),
        mesh.materials.len(),
        mesh.texture_paths.len(),
        mesh.bones.len()
    );
    let texture_base_dir = config
        .model_path
        .as_deref()
        .and_then(|path| Path::new(path).parent())
        .unwrap_or_else(|| Path::new(""))
        .to_path_buf();
    // 内核只内置无光照后端；toon 着色后端由 MMD 插件注册。
    let mut shading = ShadingRegistry::with_builtin();
    mmd::toon::register(&mut shading);
    let mut renderer = pollster::block_on(Renderer::new_with_mesh_and_textures(
        instance,
        surface,
        (size.width, size.height),
        backend::BACKENDS,
        mesh,
        &texture_base_dir,
        shading,
    ))
    .map_err(|error| format!("renderer initialization failed: {error:#}"))?;

    // MMD 的方向光约定：diffuse 先乘 0.6 再与 ambient 相加，避免亮面被 clamp。
    renderer.set_light([0.6, 0.6, 0.6, 1.0]);

    let tonemap = tonemap_from_env();
    renderer.set_tonemap(tonemap);
    if tonemap != Tonemap::default() {
        println!(
            "Tonemap: {} exposure {:.2}",
            tonemap.mode.name(),
            tonemap.exposure
        );
    }

    // 贴图显存占用：压缩了多少张、总共占多少 MB。
    println!(
        "Textures: {} compressed of {}, {:.1} MiB",
        renderer.compressed_texture_count(),
        renderer.texture_count(),
        renderer.texture_memory_bytes() as f64 / (1024.0 * 1024.0)
    );

    let mut animation_panel = None;
    if let Some(path) = &config.vmd_path {
        let bytes =
            std::fs::read(path).map_err(|error| format!("failed to read VMD {path}: {error}"))?;
        let clip = vmd::parse_vmd(&bytes)
            .map_err(|error| format!("failed to parse VMD {path}: {error:#}"))?;
        println!(
            "Animation: {} ({} bone tracks)",
            clip.name,
            clip.bone_tracks.len()
        );
        animation_panel = Some(AnimationPanelData::from_clip(&clip, Some(path)));
        renderer.set_animation(clip);
    }

    let font_path = font_path_from_env();
    let (ui, diagnostics) = if config.gui_enabled {
        let ui = EguiOverlay::new(
            &window,
            renderer.gpu(),
            renderer.target_format(),
            font_path.as_deref(),
            Lang::from_env(),
        );
        let diagnostics =
            DiagnosticsCollector::new(&renderer, &window, model_panel, animation_panel);
        println!(
            "Overlay: egui diagnostics (language={}, F1 toggle, F8 GPU timing)",
            ui.lang().tag()
        );
        (Some(ui), Some(diagnostics))
    } else {
        if env::var("CROSS_RENDER_FPS").ok().as_deref() != Some("0") {
            let enabled = renderer.enable_fps_overlay(font_path.as_deref());
            if enabled {
                println!("Overlay: FPS");
            } else {
                println!("Overlay: FPS disabled (no usable font)");
            }
        }
        (None, None)
    };

    println!("Backend: {}", backend::BACKEND_LABEL);
    println!("Adapter: {}", renderer.adapter_name());
    println!("Window: {}x{}", size.width, size.height);

    Ok(Scene {
        window,
        renderer,
        ui,
        diagnostics,
    })
}

/// 所有模型都走导入器注册表：内核内置 OBJ/glTF，MMD 插件注册 PMX。
fn load_model(path: &str) -> Result<model::Mesh> {
    let mut registry = import::ImportRegistry::with_builtin();
    registry.register(Box::new(mmd::pmx::PmxImporter));
    registry.load(path)
}

/// 色调映射参数：默认 `None`（只截断，与旧画面一致）。
///
/// `CROSS_RENDER_TONEMAP=none|reinhard|aces` 选曲线，`CROSS_RENDER_EXPOSURE`
/// 给曝光；曲线名写错时打一行提示并退回 `None`。
fn tonemap_from_env() -> Tonemap {
    let mode = match env::var("CROSS_RENDER_TONEMAP")
        .ok()
        .and_then(|name| TonemapMode::from_name(&name))
    {
        Some(mode) => mode,
        None => {
            if let Ok(name) = env::var("CROSS_RENDER_TONEMAP") {
                eprintln!("unknown CROSS_RENDER_TONEMAP={name}, using none");
            }
            TonemapMode::None
        }
    };
    let exposure = env::var("CROSS_RENDER_EXPOSURE")
        .ok()
        .and_then(|value| value.parse::<f32>().ok())
        .unwrap_or(1.0);
    Tonemap { mode, exposure }
}

/// `FONT_PATH`：FPS 浮层与 egui 用的字体文件。
fn font_path_from_env() -> Option<PathBuf> {
    env::var("FONT_PATH").ok().map(PathBuf::from)
}
