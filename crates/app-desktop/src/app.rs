//! 窗口与事件循环：把 `Renderer` 的一帧挂到 winit 的回调上。
//!
//! 场景怎么来的（窗口、模型、贴图、tonemap、UI）归 `boot.rs`；这里只负责事件顺序：
//! 全局快捷键 → egui → 场景输入 → 重绘，以及"跑够帧数就截图退出"的无头模式。

use std::{
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{Context, Result};
use renderer_core::Renderer;
use winit::{
    application::ApplicationHandler,
    event::{ElementState, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{Key, KeyCode, NamedKey, PhysicalKey},
    window::{Window, WindowId},
};

use crate::{
    boot::{self, AppConfig},
    ui::{DiagnosticsCollector, EguiOverlay, InputRouter, UiAction},
};

const INTERACTIVE_FRAME_INTERVAL: Duration = Duration::from_micros(16_667);

#[derive(Default)]
pub(crate) struct App {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    config: AppConfig,
    frame_count: u32,
    /// 下一帧的目标时刻。按「上一目标 + 间隔」推进，抖动不会累积成掉帧。
    next_deadline: Option<Instant>,
    prev_redraw: Option<Instant>,
    ui_visible: bool,
    ui: Option<EguiOverlay>,
    diagnostics: Option<DiagnosticsCollector>,
    input: InputRouter,
    pending_actions: Vec<UiAction>,
    error: Option<String>,
}

impl App {
    pub(crate) fn new(config: AppConfig) -> Self {
        Self {
            ui_visible: true,
            config,
            ..Default::default()
        }
    }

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
        // 节奏按「上一目标时刻 + 间隔」推进；用帧结束时刻推下一帧会把渲染耗时
        // 和等待叠在一起，60 的目标只能跑到 40 出头。
        let now = Instant::now();
        if let Some(prev) = self.prev_redraw {
            log::debug!(
                "frame interval {:.2} ms",
                now.duration_since(prev).as_secs_f64() * 1000.0
            );
        }
        self.prev_redraw = Some(now);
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
        if let Some(limit) = self.config.max_frames {
            if self.frame_count >= limit {
                self.finish_run(event_loop);
            }
        }
    }

    /// 跑够 `MAX_FRAMES` 之后：按需截图、报 GPU 时间，然后退出。
    fn finish_run(&mut self, event_loop: &ActiveEventLoop) {
        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };
        if let Some(path) = self.config.capture_path.clone() {
            match renderer.capture_png(Path::new(&path)) {
                Ok(()) => println!("captured {path}"),
                Err(error) => {
                    self.fail(event_loop, format!("capture failed: {error:#}"));
                    return;
                }
            }
        }
        if self.config.report_gpu_time {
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

        match boot::create_scene(event_loop, &self.config) {
            Ok(scene) => {
                self.window = Some(scene.window);
                self.renderer = Some(scene.renderer);
                self.ui = scene.ui;
                self.diagnostics = scene.diagnostics;
                let now = Instant::now();
                self.prev_redraw = Some(now);
                self.next_deadline = Some(now + INTERACTIVE_FRAME_INTERVAL);
            }
            Err(message) => self.fail(event_loop, message),
        }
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
                if self.config.gui_enabled && key.physical_key == PhysicalKey::Code(KeyCode::F1) {
                    self.ui_visible = !self.ui_visible;
                    return;
                }
                if self.config.gui_enabled && key.physical_key == PhysicalKey::Code(KeyCode::F8) {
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
        if self.config.max_frames.is_some() || self.error.is_some() {
            if let Some(window) = &self.window {
                window.request_redraw();
            }
            return;
        }

        let Some(window) = self.window.clone() else {
            return;
        };
        let deadline = self.next_deadline.unwrap_or_else(Instant::now);
        let now = Instant::now();
        if now >= deadline {
            // 落后超过一帧就别追赶了，直接以当前时刻重新排；否则连排两帧、越排越挤。
            let next = if now.duration_since(deadline) > INTERACTIVE_FRAME_INTERVAL {
                now + INTERACTIVE_FRAME_INTERVAL
            } else {
                deadline + INTERACTIVE_FRAME_INTERVAL
            };
            self.next_deadline = Some(next);
            window.request_redraw();
            return;
        }
        event_loop.set_control_flow(ControlFlow::WaitUntil(deadline));
    }
}

/// 跑起来：建事件循环、把配置塞进 `App`、结束后把错误翻译成退出码。
pub(crate) fn run(config: AppConfig) -> Result<()> {
    let event_loop = EventLoop::new().context("failed to create event loop")?;
    let mut app = App::new(config);
    event_loop.run_app(&mut app)?;

    if let Some(error) = app.error {
        return Err(anyhow::anyhow!(error));
    }
    Ok(())
}
