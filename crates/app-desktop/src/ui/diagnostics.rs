use std::time::{Duration, Instant};

use renderer_core::{animation::AnimationClip, model::Mesh, Renderer};
use winit::window::Window;

const REFRESH_INTERVAL: Duration = Duration::from_millis(200);

#[derive(Clone, Default)]
pub struct ModelPanelData {
    pub name: String,
    pub path: Option<String>,
    pub vertices: usize,
    pub triangles: usize,
    pub materials: usize,
    pub textures: usize,
    pub bones: usize,
}

impl ModelPanelData {
    pub fn from_mesh(mesh: &Mesh, path: Option<&str>) -> Self {
        Self {
            name: mesh.name.clone(),
            path: path.map(str::to_owned),
            vertices: mesh.vertex_count(),
            triangles: mesh.triangle_count(),
            materials: mesh.materials.len(),
            textures: mesh.texture_paths.len(),
            bones: mesh.bones.len(),
        }
    }
}

#[derive(Clone, Default)]
pub struct AnimationPanelData {
    pub name: String,
    pub path: Option<String>,
    pub bone_tracks: usize,
    pub morph_tracks: usize,
}

impl AnimationPanelData {
    pub fn from_clip(clip: &AnimationClip, path: Option<&str>) -> Self {
        Self {
            name: clip.name.clone(),
            path: path.map(str::to_owned),
            bone_tracks: clip.bone_tracks.len(),
            morph_tracks: clip.morph_tracks.len(),
        }
    }
}

/// UI 唯一读取的数据结构；不包含 GPU 句柄或 Renderer 可变引用。
#[derive(Clone, Default)]
pub struct DiagnosticsSnapshot {
    pub fps: Option<f32>,
    pub cpu_frame_ms: Option<f32>,
    pub cpu_submit_ms: Option<f32>,
    pub gpu_frame_ms: Option<f32>,
    pub gpu_timing_supported: bool,
    pub backend: String,
    pub adapter: String,
    pub resolution: (u32, u32),
    pub scale_factor: f32,
    pub samples: u32,
    pub mesh_count: usize,
    pub instance_count: usize,
    pub visible_instance_count: usize,
    pub model: Option<ModelPanelData>,
    pub animation: Option<AnimationPanelData>,
}

pub struct DiagnosticsCollector {
    snapshot: DiagnosticsSnapshot,
    last_frame: Option<Instant>,
    smoothed_frame_ms: Option<f32>,
    smoothed_submit_ms: Option<f32>,
    next_refresh: Instant,
}

impl DiagnosticsCollector {
    pub fn new(
        renderer: &Renderer,
        window: &Window,
        model: Option<ModelPanelData>,
        animation: Option<AnimationPanelData>,
    ) -> Self {
        let size = window.inner_size();
        Self {
            snapshot: DiagnosticsSnapshot {
                backend: Renderer::backend_label().to_owned(),
                adapter: renderer.adapter_name().to_owned(),
                resolution: (size.width, size.height),
                scale_factor: window.scale_factor() as f32,
                samples: renderer.sample_count(),
                gpu_timing_supported: renderer.gpu_timing_supported(),
                mesh_count: renderer.mesh_count(),
                instance_count: renderer.instance_count(),
                model,
                animation,
                ..Default::default()
            },
            last_frame: None,
            smoothed_frame_ms: None,
            smoothed_submit_ms: None,
            next_refresh: Instant::now(),
        }
    }

    pub fn begin_frame(&mut self, now: Instant) {
        if let Some(previous) = self.last_frame.replace(now) {
            let milliseconds = now.duration_since(previous).as_secs_f32() * 1000.0;
            self.smoothed_frame_ms = Some(smooth(self.smoothed_frame_ms, milliseconds));
        }
    }

    /// 只更新低频快照；即时模式 UI 仍可按场景帧率绘制。
    pub fn refresh(&mut self, renderer: &Renderer, window: &Window, now: Instant) {
        if now < self.next_refresh {
            return;
        }
        let size = window.inner_size();
        self.snapshot.fps = self
            .smoothed_frame_ms
            .filter(|value| *value > 0.0)
            .map(|value| 1000.0 / value);
        self.snapshot.cpu_frame_ms = self.smoothed_frame_ms;
        self.snapshot.cpu_submit_ms = self.smoothed_submit_ms;
        self.snapshot.resolution = (size.width, size.height);
        self.snapshot.scale_factor = window.scale_factor() as f32;
        self.snapshot.samples = renderer.sample_count();
        self.snapshot.mesh_count = renderer.mesh_count();
        self.snapshot.instance_count = renderer.instance_count();
        self.snapshot.visible_instance_count = renderer.visible_instance_count();
        self.next_refresh = now + REFRESH_INTERVAL;
    }

    pub fn record_submit(&mut self, elapsed: Duration) {
        let milliseconds = elapsed.as_secs_f32() * 1000.0;
        self.smoothed_submit_ms = Some(smooth(self.smoothed_submit_ms, milliseconds));
    }

    pub fn record_gpu_measurement(&mut self, elapsed: Option<Duration>) {
        self.snapshot.gpu_frame_ms = elapsed.map(|value| value.as_secs_f32() * 1000.0);
        self.next_refresh = Instant::now();
    }

    pub fn snapshot(&self) -> &DiagnosticsSnapshot {
        &self.snapshot
    }
}

fn smooth(previous: Option<f32>, value: f32) -> f32 {
    previous.map_or(value, |previous| previous * 0.9 + value * 0.1)
}

#[cfg(test)]
mod tests {
    use super::smooth;

    #[test]
    fn smoothing_starts_at_sample_then_eases() {
        let first = smooth(None, 20.0);
        assert_eq!(first, 20.0);
        assert!((smooth(Some(first), 10.0) - 19.0).abs() < 0.001);
    }
}
