use std::{path::Path, sync::Arc};

use anyhow::{anyhow, Result};
use renderer_core::{GpuContext, PresentFrame, PresentOverlay};
use winit::{event::WindowEvent, window::Window};

use super::{
    diagnostics::DiagnosticsSnapshot,
    panel::{self, UiAction},
};

pub struct EguiOverlay {
    context: egui::Context,
    state: egui_winit::State,
    renderer: egui_wgpu::Renderer,
    prepared: Option<PreparedFrame>,
    chinese: bool,
}

struct PreparedFrame {
    paint_jobs: Vec<egui::ClippedPrimitive>,
    textures_delta: egui::TexturesDelta,
    screen: egui_wgpu::ScreenDescriptor,
}

impl EguiOverlay {
    pub fn new(
        window: &Window,
        gpu: &GpuContext,
        format: wgpu::TextureFormat,
        font_path: Option<&Path>,
    ) -> Self {
        let context = egui::Context::default();
        context.set_visuals(egui::Visuals::dark());
        context.style_mut_of(egui::Theme::Dark, |style| {
            style.spacing.item_spacing = egui::vec2(8.0, 8.0);
            style.spacing.button_padding = egui::vec2(12.0, 6.0);
        });
        let chinese = install_custom_font(&context, font_path);
        let state = egui_winit::State::new(
            context.clone(),
            egui::ViewportId::ROOT,
            window,
            Some(window.scale_factor() as f32),
            Some(winit::window::Theme::Dark),
            Some(gpu.device().limits().max_texture_dimension_2d as usize),
        );
        let renderer = egui_wgpu::Renderer::new(
            gpu.device(),
            format,
            egui_wgpu::RendererOptions {
                msaa_samples: 1,
                depth_stencil_format: None,
                ..Default::default()
            },
        );
        Self {
            context,
            state,
            renderer,
            prepared: None,
            chinese,
        }
    }

    /// 返回 true 表示事件属于可见 GUI，不再路由给场景相机。
    pub fn on_window_event(&mut self, window: &Window, event: &WindowEvent, visible: bool) -> bool {
        let response = self.state.on_window_event(window, event);
        visible && response.consumed
    }

    pub fn prepare_frame(
        &mut self,
        window: &Window,
        snapshot: &DiagnosticsSnapshot,
        visible: bool,
    ) -> Vec<UiAction> {
        self.finish_frame();
        let input = self.state.take_egui_input(window);
        let mut actions = Vec::new();
        let output = self.context.run_ui(input, |root| {
            actions = panel::show(root, snapshot, visible, self.chinese);
        });
        self.state
            .handle_platform_output(window, output.platform_output);
        let paint_jobs = self
            .context
            .tessellate(output.shapes, output.pixels_per_point);
        let size = window.inner_size();
        self.prepared = Some(PreparedFrame {
            paint_jobs,
            textures_delta: output.textures_delta,
            screen: egui_wgpu::ScreenDescriptor {
                size_in_pixels: [size.width.max(1), size.height.max(1)],
                pixels_per_point: output.pixels_per_point,
            },
        });
        actions
    }

    /// Surface 被跳过或绘制失败时也要释放本帧待删除的 GUI 贴图。
    pub fn finish_frame(&mut self) {
        if let Some(mut prepared) = self.prepared.take() {
            for id in &prepared.textures_delta.free {
                self.renderer.free_texture(id);
            }
            prepared.textures_delta.clear();
        }
    }
}

impl PresentOverlay for EguiOverlay {
    fn encode(&mut self, frame: PresentFrame<'_>) -> Result<()> {
        let Some(prepared) = self.prepared.take() else {
            return Ok(());
        };
        let PreparedFrame {
            paint_jobs,
            mut textures_delta,
            screen,
        } = prepared;

        for (id, deltas) in &textures_delta.set {
            for delta in deltas {
                self.renderer
                    .update_texture(frame.device, frame.queue, *id, delta);
            }
        }
        let callback_buffers = self.renderer.update_buffers(
            frame.device,
            frame.queue,
            frame.encoder,
            &paint_jobs,
            &screen,
        );
        if !callback_buffers.is_empty() {
            for id in &textures_delta.free {
                self.renderer.free_texture(id);
            }
            textures_delta.clear();
            return Err(anyhow!(
                "egui callback command buffers require an explicit submission extension"
            ));
        }

        if !paint_jobs.is_empty() {
            let pass = frame
                .encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("egui present overlay"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: frame.target,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
            // egui-wgpu 0.37 要求 'static pass；这里严格限定在 pass 作用域内，
            // drop 后才会由 Renderer 统一 finish encoder。
            let mut pass = pass.forget_lifetime();
            self.renderer.render(&mut pass, &paint_jobs, &screen);
            drop(pass);
        }
        for id in &textures_delta.free {
            self.renderer.free_texture(id);
        }
        textures_delta.clear();
        Ok(())
    }
}

fn install_custom_font(context: &egui::Context, path: Option<&Path>) -> bool {
    let Some(path) = path else {
        return false;
    };
    let supported = path
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            extension.eq_ignore_ascii_case("ttf") || extension.eq_ignore_ascii_case("otf")
        });
    if !supported {
        log::warn!("egui font must be TTF/OTF: {}", path.display());
        return false;
    }
    match std::fs::read(path) {
        Ok(bytes) => {
            let mut fonts = egui::FontDefinitions::default();
            fonts.font_data.insert(
                "cross-render-ui".to_owned(),
                Arc::new(egui::FontData::from_owned(bytes)),
            );
            for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
                fonts
                    .families
                    .entry(family)
                    .or_default()
                    .insert(0, "cross-render-ui".to_owned());
            }
            context.set_fonts(fonts);
            log::info!("loaded egui font {}", path.display());
            true
        }
        Err(error) => {
            log::warn!("failed to read egui font {}: {error}", path.display());
            false
        }
    }
}
