use std::{path::Path, path::PathBuf};

use anyhow::{anyhow, Result};
use renderer_core::{GpuContext, PresentFrame, PresentOverlay};
use winit::{event::WindowEvent, window::Window};

use super::{
    diagnostics::DiagnosticsSnapshot,
    i18n::Lang,
    panel::{self, UiAction},
};

pub struct EguiOverlay {
    context: egui::Context,
    state: egui_winit::State,
    renderer: egui_wgpu::Renderer,
    prepared: Option<PreparedFrame>,
    lang: Lang,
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
        lang: Lang,
    ) -> Self {
        let context = egui::Context::default();
        context.set_visuals(egui::Visuals::dark());
        context.style_mut_of(egui::Theme::Dark, |style| {
            style.spacing.item_spacing = egui::vec2(8.0, 8.0);
            style.spacing.button_padding = egui::vec2(12.0, 6.0);
        });
        // 中文界面需要真实字形；找不到中文字体就退回英文，避免显示方框。
        let cjk_font = install_ui_font(&context, font_path);
        let lang = if lang == Lang::Zh && !cjk_font {
            log::warn!("no CJK font available; falling back to the English UI");
            Lang::En
        } else {
            lang
        };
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
            lang,
        }
    }

    pub fn lang(&self) -> Lang {
        self.lang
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
            actions = panel::show(root, snapshot, self.lang, visible);
        });
        // 语言切换由 GUI 自己消化：下一帧按新语言重排，不需要重建上下文。
        actions.retain(|action| match action {
            UiAction::SetLanguage(lang) => {
                if *lang != self.lang {
                    self.lang = *lang;
                    self.context.request_repaint();
                }
                false
            }
            _ => true,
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

/// 优先使用显式配置的字体，其次按平台探测系统中文字体。
/// 返回 true 表示已装入一个可显示中文的字形集。
fn install_ui_font(context: &egui::Context, configured: Option<&Path>) -> bool {
    if let Some(path) = configured {
        match load_font_bytes(path) {
            Some(bytes) => {
                install_font(context, bytes);
                log::info!("loaded UI font {}", path.display());
                return true;
            }
            None => log::warn!(
                "FONT_PATH is not a readable TTF/OTF/TTC font: {}; probing system fonts",
                path.display()
            ),
        }
    }

    for candidate in system_cjk_fonts() {
        if let Some(bytes) = load_font_bytes(&candidate) {
            install_font(context, bytes);
            log::info!("loaded system UI font {}", candidate.display());
            return true;
        }
    }
    false
}

fn install_font(context: &egui::Context, bytes: Vec<u8>) {
    // 作为回退字体接入：拉丁字符仍用 egui 自带字体，缺字时才落到中文字体。
    context.add_font(egui::FontInsert::new(
        "cross-render-ui",
        egui::FontData::from_owned(bytes),
        vec![
            egui::InsertFontFamily {
                family: egui::FontFamily::Proportional,
                priority: egui::FontPriority::Lowest,
            },
            egui::InsertFontFamily {
                family: egui::FontFamily::Monospace,
                priority: egui::FontPriority::Lowest,
            },
        ],
    ));
}

/// 读取并做一次头部校验，避免把非字体文件交给 epaint 触发解析失败。
fn load_font_bytes(path: &Path) -> Option<Vec<u8>> {
    let supported = path
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            extension.eq_ignore_ascii_case("ttf")
                || extension.eq_ignore_ascii_case("otf")
                || extension.eq_ignore_ascii_case("ttc")
        });
    if !supported {
        return None;
    }
    let bytes = std::fs::read(path).ok()?;
    looks_like_font(&bytes).then_some(bytes)
}

fn looks_like_font(bytes: &[u8]) -> bool {
    matches!(
        bytes.get(0..4),
        Some(b"ttcf" | b"OTTO" | b"true" | b"typ1" | [0x00, 0x01, 0x00, 0x00])
    )
}

fn system_cjk_fonts() -> Vec<PathBuf> {
    let mut candidates = Vec::new();

    #[cfg(target_os = "windows")]
    {
        let fonts_dir = std::env::var_os("WINDIR")
            .map_or_else(|| PathBuf::from(r"C:\Windows"), PathBuf::from)
            .join("Fonts");
        for name in [
            "msyh.ttc",
            "msyh.ttf",
            "simhei.ttf",
            "simsun.ttc",
            "Deng.ttf",
            "NotoSansCJKsc-Regular.otf",
        ] {
            candidates.push(fonts_dir.join(name));
        }
    }

    #[cfg(target_os = "macos")]
    {
        candidates.push(PathBuf::from("/System/Library/Fonts/PingFang.ttc"));
        candidates.push(PathBuf::from("/System/Library/Fonts/Hiragino Sans GB.ttc"));
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        for path in [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
            "/usr/share/fonts/truetype/arphic/uming.ttc",
        ] {
            candidates.push(PathBuf::from(path));
        }
    }

    candidates
}

#[cfg(test)]
mod tests {
    use super::looks_like_font;

    #[test]
    fn accepts_true_type_and_collection_headers() {
        assert!(looks_like_font(b"ttcf\x00\x01"));
        assert!(looks_like_font(&[0x00, 0x01, 0x00, 0x00, 0x00]));
        assert!(looks_like_font(b"OTTO\x00\x00"));
        assert!(looks_like_font(b"true\x00\x00"));
    }

    #[test]
    fn rejects_non_font_data() {
        assert!(!looks_like_font(b"<html>"));
        assert!(!looks_like_font(&[0xFF; 8]));
        assert!(!looks_like_font(b""));
    }
}
