use egui::{Align, Layout, RichText, Ui};

use super::diagnostics::{DiagnosticsSnapshot, ModelPanelData};

#[derive(Clone, Copy)]
pub enum UiAction {
    ResetCamera,
    MeasureGpuTime,
    SetVisible(bool),
}

pub fn show(
    root: &mut Ui,
    snapshot: &DiagnosticsSnapshot,
    visible: bool,
    chinese: bool,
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
            ui.heading(RichText::new("CrossRender").size(22.0).strong());
            ui.label(pick(chinese, "Diagnostics", "诊断面板"));
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui.button(pick(chinese, "Hide (F1)", "隐藏 (F1)")).clicked() {
                    actions.push(UiAction::SetVisible(false));
                }
                if ui
                    .button(pick(chinese, "Reset camera", "重置相机"))
                    .clicked()
                {
                    actions.push(UiAction::ResetCamera);
                }
            });

            section(ui, pick(chinese, "Performance", "性能"), |ui| {
                metric(
                    ui,
                    "FPS",
                    snapshot
                        .fps
                        .map_or_else(|| "—".into(), |v| format!("{v:.1}")),
                );
                metric(
                    ui,
                    pick(chinese, "CPU frame", "CPU 帧间隔"),
                    milliseconds(snapshot.cpu_frame_ms),
                );
                metric(
                    ui,
                    pick(chinese, "CPU submit", "CPU 提交"),
                    milliseconds(snapshot.cpu_submit_ms),
                );
                metric(
                    ui,
                    pick(chinese, "GPU scene", "GPU 场景"),
                    gpu_milliseconds(snapshot),
                );
                if ui
                    .button(pick(chinese, "Measure GPU once (F8)", "测量一次 GPU (F8)"))
                    .clicked()
                {
                    actions.push(UiAction::MeasureGpuTime);
                }
                ui.small(pick(
                    chinese,
                    "GPU timing is synchronous and runs only on demand.",
                    "GPU 计时为同步操作，仅在手动触发时执行。",
                ));
            });

            section(
                ui,
                pick(chinese, "Device & output", "设备与输出"),
                |ui| {
                    metric(
                        ui,
                        pick(chinese, "Backend", "后端"),
                        snapshot.backend.clone(),
                    );
                    metric(ui, "GPU", snapshot.adapter.clone());
                    metric(
                        ui,
                        pick(chinese, "Resolution", "分辨率"),
                        format!("{} × {}", snapshot.resolution.0, snapshot.resolution.1),
                    );
                    metric(ui, "DPI", format!("{:.2}", snapshot.scale_factor));
                    metric(ui, "MSAA", format!("{}x", snapshot.samples));
                },
            );

            section(ui, pick(chinese, "Scene", "场景"), |ui| {
                metric(ui, "Meshes", snapshot.mesh_count.to_string());
                metric(ui, "Instances", snapshot.instance_count.to_string());
                metric(
                    ui,
                    pick(chinese, "Visible", "可见实例"),
                    snapshot.visible_instance_count.to_string(),
                );
                if let Some(model) = &snapshot.model {
                    model_section(ui, model, chinese);
                }
            });

            section(ui, pick(chinese, "Animation", "动画"), |ui| {
                if let Some(animation) = &snapshot.animation {
                    metric(ui, pick(chinese, "Clip", "动作"), animation.name.clone());
                    metric(
                        ui,
                        pick(chinese, "Bone tracks", "骨骼轨道"),
                        animation.bone_tracks.to_string(),
                    );
                    metric(
                        ui,
                        pick(chinese, "Morph tracks", "表情轨道"),
                        animation.morph_tracks.to_string(),
                    );
                    if let Some(path) = &animation.path {
                        ui.small(path);
                    }
                } else {
                    ui.label(pick(chinese, "No animation", "未加载动作"));
                }
            });
        });
    actions
}

fn model_section(ui: &mut Ui, model: &ModelPanelData, chinese: bool) {
    ui.separator();
    metric(ui, pick(chinese, "Model", "模型"), model.name.clone());
    metric(
        ui,
        pick(chinese, "Vertices", "顶点"),
        model.vertices.to_string(),
    );
    metric(
        ui,
        pick(chinese, "Triangles", "三角形"),
        model.triangles.to_string(),
    );
    metric(
        ui,
        pick(chinese, "Materials", "材质"),
        model.materials.to_string(),
    );
    metric(
        ui,
        pick(chinese, "Textures", "贴图"),
        model.textures.to_string(),
    );
    metric(ui, pick(chinese, "Bones", "骨骼"), model.bones.to_string());
    if let Some(path) = &model.path {
        ui.small(path);
    }
}

fn section(ui: &mut Ui, title: &str, add_contents: impl FnOnce(&mut Ui)) {
    ui.add_space(4.0);
    egui::CollapsingHeader::new(RichText::new(title).strong())
        .default_open(true)
        .show(ui, |ui| add_contents(ui));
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

fn gpu_milliseconds(snapshot: &DiagnosticsSnapshot) -> String {
    if !snapshot.gpu_timing_supported {
        return "Unsupported".into();
    }
    milliseconds(snapshot.gpu_frame_ms)
}

fn pick<'a>(chinese: bool, english: &'a str, chinese_text: &'a str) -> &'a str {
    if chinese {
        chinese_text
    } else {
        english
    }
}

#[cfg(test)]
mod tests {
    use super::{milliseconds, pick};

    #[test]
    fn formats_missing_values_and_language_fallback() {
        assert_eq!(milliseconds(None), "—");
        assert_eq!(milliseconds(Some(2.5)), "2.50 ms");
        assert_eq!(pick(false, "Performance", "性能"), "Performance");
        assert_eq!(pick(true, "Performance", "性能"), "性能");
    }
}
