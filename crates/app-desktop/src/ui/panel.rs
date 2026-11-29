use egui::{Align, Layout, RichText, Ui};

use super::{
    diagnostics::{DiagnosticsSnapshot, ModelPanelData},
    i18n::{Key, Lang},
};

#[derive(Clone, Copy)]
pub enum UiAction {
    ResetCamera,
    MeasureGpuTime,
    SetLanguage(Lang),
    SetVisible(bool),
}

pub fn show(
    root: &mut Ui,
    snapshot: &DiagnosticsSnapshot,
    lang: Lang,
    visible: bool,
) -> Vec<UiAction> {
    let mut actions = Vec::new();
    if !visible {
        return actions;
    }

    egui::Panel::left("diagnostics-panel")
        .default_size(328.0)
        .min_size(280.0)
        .max_size(480.0)
        .resizable(true)
        .show(root, |ui| {
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 8.0);
            header(ui, lang, &mut actions);

            // 固定表头之后，剩余内容整体滚动，长列表不会撑破面板。
            egui::ScrollArea::vertical()
                .id_salt("diagnostics-scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    body(ui, snapshot, lang, &mut actions);
                });
        });
    actions
}

fn header(ui: &mut Ui, lang: Lang, actions: &mut Vec<UiAction>) {
    ui.horizontal(|ui| {
        ui.heading(RichText::new(Key::Title.text(lang)).size(22.0).strong());
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            for option in Lang::ALL.into_iter().rev() {
                if ui
                    .selectable_label(lang == option, option.label())
                    .on_hover_text(Key::Language.text(lang))
                    .clicked()
                {
                    actions.push(UiAction::SetLanguage(option));
                }
            }
        });
    });
    ui.label(Key::Subtitle.text(lang));
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        if ui.button(Key::Hide.text(lang)).clicked() {
            actions.push(UiAction::SetVisible(false));
        }
        if ui.button(Key::ResetCamera.text(lang)).clicked() {
            actions.push(UiAction::ResetCamera);
        }
    });
}

fn body(ui: &mut Ui, snapshot: &DiagnosticsSnapshot, lang: Lang, actions: &mut Vec<UiAction>) {
    section(ui, Key::Performance.text(lang), |ui| {
        metric(
            ui,
            "FPS",
            snapshot
                .fps
                .map_or_else(|| "—".into(), |value| format!("{value:.1}")),
        );
        metric(
            ui,
            Key::CpuFrame.text(lang),
            milliseconds(snapshot.cpu_frame_ms),
        );
        metric(
            ui,
            Key::CpuSubmit.text(lang),
            milliseconds(snapshot.cpu_submit_ms),
        );
        metric(
            ui,
            Key::GpuScene.text(lang),
            gpu_milliseconds(snapshot, lang),
        );
        if ui.button(Key::MeasureGpu.text(lang)).clicked() {
            actions.push(UiAction::MeasureGpuTime);
        }
        ui.small(Key::GpuTimingNote.text(lang));
    });

    section(ui, Key::DeviceOutput.text(lang), |ui| {
        metric(ui, Key::Backend.text(lang), snapshot.backend.clone());
        metric(ui, Key::Gpu.text(lang), snapshot.adapter.clone());
        metric(
            ui,
            Key::Resolution.text(lang),
            format!("{} × {}", snapshot.resolution.0, snapshot.resolution.1),
        );
        metric(
            ui,
            Key::Dpi.text(lang),
            format!("{:.2}", snapshot.scale_factor),
        );
        metric(ui, Key::Msaa.text(lang), msaa_text(snapshot.samples, lang));
    });

    section(ui, Key::Scene.text(lang), |ui| {
        metric(ui, Key::Meshes.text(lang), snapshot.mesh_count.to_string());
        metric(
            ui,
            Key::Instances.text(lang),
            snapshot.instance_count.to_string(),
        );
        metric(
            ui,
            Key::Visible.text(lang),
            snapshot.visible_instance_count.to_string(),
        );
        if let Some(model) = &snapshot.model {
            model_section(ui, model, lang);
        }
    });

    section(ui, Key::Animation.text(lang), |ui| {
        if let Some(animation) = &snapshot.animation {
            metric(ui, Key::Clip.text(lang), animation.name.clone());
            metric(
                ui,
                Key::BoneTracks.text(lang),
                animation.bone_tracks.to_string(),
            );
            metric(
                ui,
                Key::MorphTracks.text(lang),
                animation.morph_tracks.to_string(),
            );
            if let Some(path) = &animation.path {
                ui.small(path);
            }
        } else {
            ui.label(Key::NoAnimation.text(lang));
        }
    });
}

fn model_section(ui: &mut Ui, model: &ModelPanelData, lang: Lang) {
    ui.separator();
    metric(ui, Key::Model.text(lang), model.name.clone());
    metric(ui, Key::Vertices.text(lang), model.vertices.to_string());
    metric(ui, Key::Triangles.text(lang), model.triangles.to_string());
    metric(ui, Key::Materials.text(lang), model.materials.to_string());
    metric(ui, Key::Textures.text(lang), model.textures.to_string());
    metric(ui, Key::Bones.text(lang), model.bones.to_string());
    if let Some(path) = &model.path {
        ui.small(path);
    }
}

fn section(ui: &mut Ui, title: &str, add_contents: impl FnOnce(&mut Ui)) {
    ui.add_space(4.0);
    egui::CollapsingHeader::new(RichText::new(title).strong())
        .default_open(true)
        .show(ui, add_contents);
}

fn metric(ui: &mut Ui, label: &str, value: String) {
    ui.with_layout(Layout::top_down(Align::LEFT), |ui| {
        ui.small(label);
        ui.monospace(value);
    });
    ui.add_space(2.0);
}

fn milliseconds(value: Option<f32>) -> String {
    value.map_or_else(|| "—".into(), |value| format!("{value:.2} ms"))
}

fn gpu_milliseconds(snapshot: &DiagnosticsSnapshot, lang: Lang) -> String {
    if !snapshot.gpu_timing_supported {
        return Key::Unsupported.text(lang).to_owned();
    }
    milliseconds(snapshot.gpu_frame_ms)
}

fn msaa_text(samples: u32, lang: Lang) -> String {
    match lang {
        Lang::Zh => format!("{samples}×"),
        Lang::En => format!("{samples}x"),
    }
}

#[cfg(test)]
mod tests {
    use super::{milliseconds, msaa_text};
    use crate::ui::i18n::Lang;

    #[test]
    fn formats_missing_values_and_units() {
        assert_eq!(milliseconds(None), "—");
        assert_eq!(milliseconds(Some(2.5)), "2.50 ms");
        assert_eq!(msaa_text(4, Lang::Zh), "4×");
        assert_eq!(msaa_text(4, Lang::En), "4x");
    }
}
