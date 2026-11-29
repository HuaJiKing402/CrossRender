mod ui;

use std::{
    env,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{Context, Result};
use mmd::vmd;
use renderer_core::{backend, import, model, Renderer, ShadingRegistry, Tonemap, TonemapMode};
use ui::{
    AnimationPanelData, DiagnosticsCollector, EguiOverlay, InputRouter, Lang, ModelPanelData,
    UiAction,
};
use winit::{
    application::ApplicationHandler,
    event::{ElementState, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{Key, KeyCode, NamedKey, PhysicalKey},
    window::{Window, WindowId},
};

const INTERACTIVE_FRAME_INTERVAL: Duration = Duration::from_micros(16_667);

fn max_frames_from_env() -> Option<u32> {
    env::var("MAX_FRAMES")
        .or_else(|_| env::var("TRIANGLE_MAX_FRAMES"))
        .ok()
        .and_then(|value| value.parse().ok())
}

fn model_path_from_args_or_env() -> Option<String> {
    env::args().nth(1).or_else(|| env::var("MODEL_PATH").ok())
}

fn vmd_path_from_args_or_env() -> Option<String> {
    env::args().nth(2).or_else(|| env::var("VMD_PATH").ok())
}

/// 所有模型都走导入器注册表：内核内置 OBJ/glTF，MMD 插件注册 PMX。
fn load_model(path: &str) -> Result<model::Mesh> {
    let mut registry = import::ImportRegistry::with_builtin();
    registry.register(Box::new(mmd::pmx::PmxImporter));
    registry.load(path)
}

#[derive(Default)]
struct App {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    model_path: Option<String>,
    vmd_path: Option<String>,
    max_frames: Option<u32>,
    /// 设置 `CROSS_RENDER_CAPTURE` 时，最后一帧渲染完写一张 PNG 到该路径。
    capture_path: Option<String>,
    /// 设置 `CROSS_RENDER_GPU_TIME` 时，跑完打印一次 GPU 帧时间。
    report_gpu_time: bool,
    frame_count: u32,
    last_frame: Option<Instant>,
    gui_enabled: bool,
    ui_visible: bool,
    ui: Option<EguiOverlay>,
    diagnostics: Option<DiagnosticsCollector>,
    input: InputRouter,
    pending_actions: Vec<UiAction>,
    error: Option<String>,
}

impl App {
    fn apply_ui_action(&mut self, action: UiAction) -> Result<()> {
        match action {
            UiAction::ResetCamera => {
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer.reset_camera();
                }
            }
            UiAction::MeasureGpuTime => {
                let elapsed = self
                    .renderer
                    .as_mut()
                    .context("renderer is not initialized")?
                    .measure_gpu_time()?;
                if let Some(diagnostics) = self.diagnostics.as_mut() {
                    diagnostics.record_gpu_measurement(elapsed);
                }
            }
            UiAction::SetVisible(visible) => self.ui_visible = visible,
            // 语言切换由 EguiOverlay 自己处理，不会出现在这里的待办队列。
            UiAction::SetLanguage(_) => {}
        }
        Ok(())
    }

    fn redraw(&mut self, event_loop: &ActiveEventLoop) {
        let now = Instant::now();
        let Some(window) = self.window.clone() else {
            return;
        };
        if let Some(diagnostics) = self.diagnostics.as_mut() {
            diagnostics.begin_frame(now);
            if let Some(renderer) = self.renderer.as_ref() {
                diagnostics.refresh(renderer, &window, now);
            }
        }
        if let Some(ui) = self.ui.as_mut() {
            let actions = {
                let diagnostics = self
                    .diagnostics
                    .as_ref()
                    .expect("GUI and diagnostics are initialized together");
                ui.prepare_frame(&window, diagnostics.snapshot(), self.ui_visible)
            };
            self.pending_actions.extend(actions);
        }
        for action in std::mem::take(&mut self.pending_actions) {
            if let Err(error) = self.apply_ui_action(action) {
                self.fail(event_loop, format!("GUI action failed: {error:#}"));
                return;
            }
        }

        let submit_start = Instant::now();
        let result = match (self.renderer.as_mut(), self.ui.as_mut()) {
            (Some(renderer), Some(ui)) => renderer.render_frame_with_overlay(ui),
            (Some(renderer), None) => renderer.render_frame(),
            _ => return,
        };
        if let Some(ui) = self.ui.as_mut() {
            ui.finish_frame();
        }
        if let Some(diagnostics) = self.diagnostics.as_mut() {
            diagnostics.record_submit(submit_start.elapsed());
        }
        if let Err(error) = result {
            self.fail(event_loop, format!("render error: {error:#}"));
            return;
        }

        self.frame_count += 1;
        if let Some(limit) = self.max_frames {
            if self.frame_count >= limit {
                let Some(renderer) = self.renderer.as_mut() else {
                    return;
                };
                if let Some(path) = self.capture_path.clone() {
                    match renderer.capture_png(Path::new(&path)) {
                        Ok(()) => println!("captured {path}"),
                        Err(error) => {
                            self.fail(event_loop, format!("capture failed: {error:#}"));
                            return;
                        }
                    }
                }
                if self.report_gpu_time {
                    match renderer.measure_gpu_time() {
                        Ok(Some(duration)) => {
                            println!("GPU frame time: {:.3} ms", duration.as_secs_f64() * 1000.0)
                        }
                        Ok(None) => {
                            println!("GPU frame time: unavailable (no usable clock on this driver)")
                        }
                        Err(error) => {
                            self.fail(event_loop, format!("gpu timing failed: {error:#}"));
                            return;
                        }
                    }
                }
                println!("rendered {} frames", self.frame_count);
                event_loop.exit();
            }
        }
        self.last_frame = Some(Instant::now());
    }

    fn fail(&mut self, event_loop: &ActiveEventLoop, message: String) {
        eprintln!("{message}");
        self.error = Some(message);
        event_loop.exit();
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() || self.error.is_some() {
            return;
        }

        let window = match event_loop.create_window(
            Window::default_attributes()
                .with_title("CrossRender")
                .with_inner_size(winit::dpi::PhysicalSize::new(800, 600)),
        ) {
            Ok(window) => Arc::new(window),
            Err(error) => {
                self.fail(event_loop, format!("failed to create window: {error}"));
                return;
            }
        };

        let instance = backend::create_instance();
        let surface = match instance.create_surface(window.clone()) {
            Ok(surface) => surface,
            Err(error) => {
                self.fail(
                    event_loop,
                    format!("failed to create Vulkan surface: {error}"),
                );
                return;
            }
        };
        let size = window.inner_size();

        let mesh = match &self.model_path {
            Some(path) => match load_model(path) {
                Ok(mesh) => mesh,
                Err(error) => {
                    self.fail(
                        event_loop,
                        format!("failed to load model {path}: {error:#}"),
                    );
                    return;
                }
            },
            None => model::Mesh::triangle(),
        };
        let model_panel = Some(ModelPanelData::from_mesh(&mesh, self.model_path.as_deref()));
        println!(
            "Model: {} ({} vertices, {} triangles, {} materials, {} textures, {} bones)",
            mesh.name,
            mesh.vertex_count(),
            mesh.triangle_count(),
            mesh.materials.len(),
            mesh.texture_paths.len(),
            mesh.bones.len()
        );
        let texture_base_dir = self
            .model_path
            .as_deref()
            .and_then(|path| Path::new(path).parent())
            .unwrap_or_else(|| Path::new(""))
            .to_path_buf();
        // 内核只内置无光照后端；toon 着色后端由 MMD 插件注册。
        let mut shading = ShadingRegistry::with_builtin();
        mmd::toon::register(&mut shading);
        let mut renderer = match pollster::block_on(Renderer::new_with_mesh_and_textures(
            instance,
            surface,
            (size.width, size.height),
            backend::BACKENDS,
            mesh,
            &texture_base_dir,
            shading,
        )) {
            Ok(renderer) => renderer,
            Err(error) => {
                self.fail(
                    event_loop,
                    format!("renderer initialization failed: {error:#}"),
                );
                return;
            }
        };

        // MMD 的方向光约定：diffuse 先乘 0.6 再与 ambient 相加，避免亮面被 clamp。
        renderer.set_light([0.6, 0.6, 0.6, 1.0]);

        // 色调映射：默认是 `None`（只截断），与旧画面一致；要比较曲线就设
        // CROSS_RENDER_TONEMAP=none|reinhard|aces，配上 CROSS_RENDER_EXPOSURE。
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
        let tonemap = Tonemap { mode, exposure };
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
        if let Some(path) = &self.vmd_path {
            let bytes = match std::fs::read(path) {
                Ok(bytes) => bytes,
                Err(error) => {
                    self.fail(event_loop, format!("failed to read VMD {path}: {error}"));
                    return;
                }
            };
            let clip = match vmd::parse_vmd(&bytes) {
                Ok(clip) => clip,
                Err(error) => {
                    self.fail(event_loop, format!("failed to parse VMD {path}: {error:#}"));
                    return;
                }
            };
            println!(
                "Animation: {} ({} bone tracks)",
                clip.name,
                clip.bone_tracks.len()
            );
            animation_panel = Some(AnimationPanelData::from_clip(&clip, Some(path)));
            renderer.set_animation(clip);
        }

        let font_path = env::var("FONT_PATH").ok().map(PathBuf::from);
        let (ui, diagnostics) = if self.gui_enabled {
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

        self.window = Some(window);
        self.renderer = Some(renderer);
        self.ui = ui;
        self.diagnostics = diagnostics;
        self.last_frame = Some(Instant::now());
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        // 全局快捷键先于 GUI 消费；其余事件先交给 egui，再决定是否进入场景。
        match &event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
                return;
            }
            WindowEvent::KeyboardInput { event: key, .. }
                if key.state == ElementState::Pressed && !key.repeat =>
            {
                if key.logical_key == Key::Named(NamedKey::Escape) {
                    event_loop.exit();
                    return;
                }
                if self.gui_enabled && key.physical_key == PhysicalKey::Code(KeyCode::F1) {
                    self.ui_visible = !self.ui_visible;
                    return;
                }
                if self.gui_enabled && key.physical_key == PhysicalKey::Code(KeyCode::F8) {
                    self.pending_actions.push(UiAction::MeasureGpuTime);
                    return;
                }
            }
            _ => {}
        }

        let gui_consumed = match (self.ui.as_mut(), self.window.as_ref()) {
            (Some(ui), Some(window)) => ui.on_window_event(window, &event, self.ui_visible),
            _ => false,
        };
        if gui_consumed {
            self.input.gui_consumed();
        }

        if let WindowEvent::Resized(size) = &event {
            if let Some(renderer) = self.renderer.as_mut() {
                renderer.resize((size.width, size.height));
            }
        }
        if gui_consumed && !matches!(event, WindowEvent::RedrawRequested) {
            return;
        }

        match &event {
            WindowEvent::RedrawRequested => self.redraw(event_loop),
            WindowEvent::KeyboardInput { event: key, .. }
                if key.state == ElementState::Pressed
                    && !key.repeat
                    && key.physical_key == PhysicalKey::Code(KeyCode::KeyR) =>
            {
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer.reset_camera();
                }
            }
            _ => {
                if let Some(renderer) = self.renderer.as_mut() {
                    self.input.on_window_event(&event, renderer);
                }
            }
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.max_frames.is_some() || self.error.is_some() {
            if let Some(window) = &self.window {
                window.request_redraw();
            }
            return;
        }

        let deadline = self.last_frame.unwrap_or_else(Instant::now) + INTERACTIVE_FRAME_INTERVAL;
        if Instant::now() >= deadline {
            self.last_frame = Some(Instant::now());
            if let Some(window) = &self.window {
                window.request_redraw();
            }
        } else {
            event_loop.set_control_flow(ControlFlow::WaitUntil(deadline));
        }
    }
}

fn main() -> Result<()> {
    env_logger::init();
    let event_loop = EventLoop::new().context("failed to create event loop")?;
    let mut app = App {
        model_path: model_path_from_args_or_env(),
        vmd_path: vmd_path_from_args_or_env(),
        max_frames: max_frames_from_env(),
        capture_path: env::var("CROSS_RENDER_CAPTURE").ok(),
        report_gpu_time: env::var("CROSS_RENDER_GPU_TIME").is_ok(),
        gui_enabled: env::var("CROSS_RENDER_GUI").ok().as_deref() != Some("0"),
        ui_visible: true,
        ..Default::default()
    };
    event_loop.run_app(&mut app)?;

    if let Some(error) = app.error {
        return Err(anyhow::anyhow!(error));
    }
    Ok(())
}
