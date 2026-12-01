//! 与格式无关的动画数据：按骨骼名组织的轨道 + 采样。
//!
//! 具体文件格式的字节解析放在对应的资源 crate 里，
//! 内核只消费这里的 `AnimationClip`，因此换动作格式不需要改渲染层。

use std::collections::HashMap;

use glam::{Quat, Vec3};

use crate::{model::Bone, skinning::Pose};

/// 单个通道的三次贝塞尔缓动。控制点使用 0..1 归一化坐标，
/// 起点固定为 (0, 0)，终点固定为 (1, 1)。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BezierCurve {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

impl Default for BezierCurve {
    fn default() -> Self {
        // 默认取骨骼动画常见的 20,20,107,107（归一化后）。
        Self {
            x1: 20.0 / 127.0,
            y1: 20.0 / 127.0,
            x2: 107.0 / 127.0,
            y2: 107.0 / 127.0,
        }
    }
}

impl BezierCurve {
    pub fn new(x1: f32, y1: f32, x2: f32, y2: f32) -> Self {
        Self {
            x1: x1.clamp(0.0, 1.0),
            y1: y1.clamp(0.0, 1.0),
            x2: x2.clamp(0.0, 1.0),
            y2: y2.clamp(0.0, 1.0),
        }
    }

    /// 输入时间 t，返回缓动后的值。
    pub fn ease(self, t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        if t <= 0.0 {
            return 0.0;
        }
        if t >= 1.0 {
            return 1.0;
        }

        // 先解 x(s) = t，再用同一个 s 求 y(s)。Newton 足够，
        // 最后用 clamp 保证极端控制点也稳定。
        let mut s = t;
        for _ in 0..8 {
            let x = cubic(0.0, self.x1, self.x2, 1.0, s);
            let dx = cubic_derivative(0.0, self.x1, self.x2, 1.0, s);
            if dx.abs() < 1.0e-5 {
                break;
            }
            s = (s - (x - t) / dx).clamp(0.0, 1.0);
        }
        cubic(0.0, self.y1, self.y2, 1.0, s).clamp(0.0, 1.0)
    }
}

/// 一个骨骼关键帧的四通道插值曲线（每通道一段三次贝塞尔）。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BoneInterpolation {
    pub x: BezierCurve,
    pub y: BezierCurve,
    pub z: BezierCurve,
    pub rotation: BezierCurve,
}

fn cubic(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    let mt = 1.0 - t;
    mt * mt * mt * p0 + 3.0 * mt * mt * t * p1 + 3.0 * mt * t * t * p2 + t * t * t * p3
}

fn cubic_derivative(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    let mt = 1.0 - t;
    3.0 * mt * mt * (p1 - p0) + 6.0 * mt * t * (p2 - p1) + 3.0 * t * t * (p3 - p2)
}

#[derive(Clone, Debug)]
pub struct BoneKeyframe {
    pub frame: u32,
    pub position: Vec3,
    pub rotation: Quat,
    pub interpolation: BoneInterpolation,
}

#[derive(Clone, Debug)]
pub struct MorphKeyframe {
    pub frame: u32,
    pub weight: f32,
}

/// 播放到结尾之后的行为。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LoopMode {
    /// 到结尾回到第 0 帧继续播。动作文件的末帧通常就是首帧姿态，接缝看不出来。
    #[default]
    Loop,
    /// 停在末帧不动。
    Once,
}

/// 一段动作：骨骼轨道与表情轨道，按骨骼/表情名索引。
#[derive(Clone, Debug)]
pub struct AnimationClip {
    pub bone_tracks: HashMap<String, Vec<BoneKeyframe>>,
    pub morph_tracks: HashMap<String, Vec<MorphKeyframe>>,
    pub name: String,
    /// 关键帧的时间基准。VMD 是 30 fps；换别的来源时由装载器填。
    pub frame_rate: f32,
}

impl Default for AnimationClip {
    fn default() -> Self {
        Self {
            bone_tracks: HashMap::new(),
            morph_tracks: HashMap::new(),
            name: String::new(),
            // 30 是动作文件最常见的基准，也是 VMD 的定义。
            frame_rate: 30.0,
        }
    }
}

impl AnimationClip {
    /// 按帧号采样骨骼姿态。轨道里的 position 是相对 rest 的局部增量，
    /// 直接写入 Pose，不再减去骨骼位置。
    pub fn sample(&self, frame: f32, bones: &[Bone]) -> Pose {
        let mut pose = Pose::default();
        for (index, bone) in bones.iter().enumerate() {
            let Some(track) = self.bone_tracks.get(&bone.name) else {
                continue;
            };
            if track.is_empty() {
                continue;
            }
            let sampled = sample_track(track, frame);
            pose.set_rotation(index, sampled.rotation);
            pose.set_translation(index, sampled.position);
        }
        pose
    }

    /// 动作的末帧号：所有轨道里最大的那一帧。空动作按 0 处理。
    pub fn last_frame(&self) -> u32 {
        let bone = self
            .bone_tracks
            .values()
            .filter_map(|track| track.last().map(|key| key.frame))
            .max();
        let morph = self
            .morph_tracks
            .values()
            .filter_map(|track| track.last().map(|key| key.frame))
            .max();
        bone.into_iter().chain(morph).max().unwrap_or(0)
    }

    /// 动作时长（秒）。末帧号按 `frame_rate` 换算，不做取整。
    pub fn duration(&self) -> f32 {
        self.last_frame() as f32 / self.frame_rate.max(1.0)
    }

    /// 按"已经播放了多少秒"采样。
    ///
    /// 这一层负责把秒换成帧号，并处理结尾：`Loop` 用末帧号取模回到起点，
    /// `Once` 停在末帧。调用方只需要给经过的秒数。
    pub fn sample_at(&self, seconds: f32, loop_mode: LoopMode, bones: &[Bone]) -> Pose {
        self.sample(self.frame_at(seconds, loop_mode), bones)
    }

    /// 秒 → 帧号的换算，单独暴露出来是为了能直接断言时间轴。
    pub fn frame_at(&self, seconds: f32, loop_mode: LoopMode) -> f32 {
        let frame = seconds.max(0.0) * self.frame_rate.max(1.0);
        let last = self.last_frame() as f32;
        if last <= 0.0 {
            return 0.0;
        }
        match loop_mode {
            // 末帧姿态等于首帧时，接缝看不出来；取模恰好落在 last 上就回到 0。
            LoopMode::Loop => {
                let period = last;
                if frame >= period {
                    frame % period
                } else {
                    frame
                }
            }
            LoopMode::Once => frame.min(last),
        }
    }
}

fn sample_track(track: &[BoneKeyframe], frame: f32) -> BoneKeyframe {
    if track.len() == 1 || frame <= track[0].frame as f32 {
        return track[0].clone();
    }
    let last = track.last().expect("non-empty track");
    if frame >= last.frame as f32 {
        return last.clone();
    }

    for pair in track.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        let start = a.frame as f32;
        let end = b.frame as f32;
        if frame >= start && frame <= end {
            let t = ((frame - start) / (end - start).max(f32::EPSILON)).clamp(0.0, 1.0);
            // 插值曲线属于目的关键帧，即描述 a -> b 这一段。
            let x = b.interpolation.x.ease(t);
            let y = b.interpolation.y.ease(t);
            let z = b.interpolation.z.ease(t);
            let rotation_t = b.interpolation.rotation.ease(t);
            return BoneKeyframe {
                frame: frame as u32,
                position: Vec3::new(
                    a.position.x + (b.position.x - a.position.x) * x,
                    a.position.y + (b.position.y - a.position.y) * y,
                    a.position.z + (b.position.z - a.position.z) * z,
                ),
                rotation: Quat::slerp(a.rotation, b.rotation, rotation_t),
                interpolation: b.interpolation,
            };
        }
    }
    last.clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_bezier_is_linear() {
        let curve = BezierCurve::default();
        for t in [0.0, 0.25, 0.5, 0.75, 1.0] {
            assert!((curve.ease(t) - t).abs() < 1.0e-3, "t={t}");
        }
    }

    #[test]
    fn bezier_supports_ease_in_and_out() {
        let ease_in = BezierCurve::new(0.8, 0.0, 0.8, 0.0);
        let ease_out = BezierCurve::new(0.0, 0.8, 0.0, 0.8);
        assert!(ease_in.ease(0.5) < 0.5);
        assert!(ease_out.ease(0.5) > 0.5);
    }

    #[test]
    fn destination_keyframe_owns_the_segment_curve() {
        let key = |frame, position| BoneKeyframe {
            frame,
            position,
            rotation: Quat::IDENTITY,
            interpolation: BoneInterpolation::default(),
        };
        let a = key(0, Vec3::ZERO);
        let mut b = key(10, Vec3::new(10.0, 0.0, 0.0));
        b.interpolation.x = BezierCurve::new(0.8, 0.0, 0.8, 0.0);

        let sampled = sample_track(&[a, b], 5.0);
        assert!(sampled.position.x < 5.0);
    }

    fn two_key_clip() -> AnimationClip {
        let mut clip = AnimationClip {
            name: "test".into(),
            ..Default::default()
        };
        let key = |frame: u32, x: f32| BoneKeyframe {
            frame,
            position: Vec3::new(x, 0.0, 0.0),
            rotation: Quat::IDENTITY,
            interpolation: BoneInterpolation::default(),
        };
        clip.bone_tracks
            .insert("root".into(), vec![key(0, 0.0), key(30, 30.0)]);
        clip
    }

    #[test]
    fn clips_default_to_thirty_frames_per_second() {
        assert_eq!(AnimationClip::default().frame_rate, 30.0);
    }

    #[test]
    fn seconds_become_frames_and_duration_follows_the_last_keyframe() {
        let clip = two_key_clip();
        assert_eq!(clip.last_frame(), 30);
        assert!((clip.duration() - 1.0).abs() < 1.0e-6);
        // 半秒 = 第 15 帧；这是"2 倍速"回归的判据。
        assert!((clip.frame_at(0.5, LoopMode::Loop) - 15.0).abs() < 1.0e-5);
        assert!((clip.frame_at(0.25, LoopMode::Once) - 7.5).abs() < 1.0e-5);
    }

    #[test]
    fn loop_wraps_at_the_last_frame_while_once_holds_it() {
        let clip = two_key_clip();
        // 一整秒正好走到末帧：循环回到 0，单次停在末帧。
        assert!((clip.frame_at(1.0, LoopMode::Loop) - 0.0).abs() < 1.0e-5);
        assert!((clip.frame_at(1.0, LoopMode::Once) - 30.0).abs() < 1.0e-5);
        // 越过末帧之后继续按周期绕。
        assert!((clip.frame_at(1.5, LoopMode::Loop) - 15.0).abs() < 1.0e-5);
        assert!((clip.frame_at(9.0, LoopMode::Once) - 30.0).abs() < 1.0e-5);
    }

    #[test]
    fn sampling_by_seconds_matches_sampling_by_frame() {
        let clip = two_key_clip();
        let bones = [Bone {
            name: "root".into(),
            parent: None,
            position: [0.0; 3],
        }];
        let by_seconds = clip.sample_at(0.5, LoopMode::Loop, &bones);
        let by_frame = clip.sample(15.0, &bones);
        assert_eq!(
            by_seconds
                .translations
                .get(&0)
                .copied()
                .unwrap_or(Vec3::ZERO),
            by_frame.translations.get(&0).copied().unwrap_or(Vec3::ZERO)
        );
    }
}
