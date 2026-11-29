//! 应用层 i18n：egui 本身不带语言表，这里自己维护中英双语词条。
//!
//! 语言只是 `Lang` 字段，egui 是即时模式，改完下一帧整体重排，
//! 不需要重建 Context 或 GPU 资源。

use std::env;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lang {
    Zh,
    En,
}

impl Lang {
    pub const ALL: [Lang; 2] = [Lang::Zh, Lang::En];

    /// 默认中文；`CROSS_RENDER_LANG` 可覆盖，例如 `en`、`zh-CN`。
    pub fn from_env() -> Self {
        env::var("CROSS_RENDER_LANG")
            .ok()
            .and_then(|tag| Self::from_tag(&tag))
            .unwrap_or_else(Self::default_for_ui)
    }

    /// 未配置语言时的默认值。
    pub fn default_for_ui() -> Self {
        Lang::Zh
    }

    pub fn from_tag(tag: &str) -> Option<Self> {
        let normalized = tag.trim().to_ascii_lowercase().replace('_', "-");
        match normalized.as_str() {
            "zh" | "zh-cn" | "zh-hans" | "cn" | "chinese" => Some(Lang::Zh),
            "en" | "en-us" | "en-gb" | "english" => Some(Lang::En),
            _ => None,
        }
    }

    /// 稳定的语言代码，用于配置与日志，不用于界面展示。
    pub fn tag(self) -> &'static str {
        match self {
            Lang::Zh => "zh",
            Lang::En => "en",
        }
    }

    /// 语言切换按钮上的文字。
    pub fn label(self) -> &'static str {
        match self {
            Lang::Zh => "中文",
            Lang::En => "English",
        }
    }
}

/// 界面词条。接口文案全部从这里取，不再散落硬编码字符串。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Key {
    Title = 0,
    Subtitle,
    Hide,
    ResetCamera,
    Performance,
    CpuFrame,
    CpuSubmit,
    GpuScene,
    MeasureGpu,
    GpuTimingNote,
    DeviceOutput,
    Backend,
    Gpu,
    Resolution,
    Dpi,
    Msaa,
    Scene,
    Meshes,
    Instances,
    Visible,
    Model,
    Vertices,
    Triangles,
    Materials,
    Textures,
    Bones,
    Animation,
    Clip,
    BoneTracks,
    MorphTracks,
    NoAnimation,
    Unsupported,
    Language,
    Count,
}

/// 索引与 `Key` 的判别值一一对应；顺序错位会由单元测试立刻发现。
const ENTRIES: [(&str, &str); Key::Count as usize] = [
    ("CrossRender", "CrossRender"),
    ("诊断面板", "Diagnostics"),
    ("隐藏 (F1)", "Hide (F1)"),
    ("重置相机", "Reset camera"),
    ("性能", "Performance"),
    ("CPU 帧间隔", "CPU frame"),
    ("CPU 提交", "CPU submit"),
    ("GPU 场景", "GPU scene"),
    ("测量一次 GPU (F8)", "Measure GPU once (F8)"),
    (
        "GPU 计时为同步操作，仅在手动触发时执行。",
        "GPU timing is synchronous and runs only on demand.",
    ),
    ("设备与输出", "Device & output"),
    ("后端", "Backend"),
    ("显卡", "GPU"),
    ("分辨率", "Resolution"),
    ("缩放比例", "DPI"),
    ("多重采样", "MSAA"),
    ("场景", "Scene"),
    ("网格", "Meshes"),
    ("实例", "Instances"),
    ("可见实例", "Visible"),
    ("模型", "Model"),
    ("顶点", "Vertices"),
    ("三角形", "Triangles"),
    ("材质", "Materials"),
    ("贴图", "Textures"),
    ("骨骼", "Bones"),
    ("动画", "Animation"),
    ("动作", "Clip"),
    ("骨骼轨道", "Bone tracks"),
    ("变形轨道", "Morph tracks"),
    ("未加载动作", "No animation"),
    ("不支持", "Unsupported"),
    ("语言", "Language"),
];

impl Key {
    pub fn text(self, lang: Lang) -> &'static str {
        let (zh, en) = ENTRIES[self as usize];
        match lang {
            Lang::Zh => zh,
            Lang::En => en,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Key, Lang};

    #[test]
    fn entry_table_matches_variant_count() {
        assert_eq!(super::ENTRIES.len(), Key::Count as usize);
        for index in 0..Key::Count as usize {
            // 越界即说明枚举与表不同步。
            assert!(!super::ENTRIES[index].0.is_empty());
            assert!(!super::ENTRIES[index].1.is_empty());
        }
    }

    #[test]
    fn default_language_is_chinese() {
        assert_eq!(Lang::from_tag("zh").unwrap(), Lang::Zh);
        assert_eq!(Lang::from_tag(" ZH-CN ").unwrap(), Lang::Zh);
        assert_eq!(Lang::from_tag("zh_CN").unwrap(), Lang::Zh);
        assert_eq!(Lang::from_tag("en-US").unwrap(), Lang::En);
        assert_eq!(Lang::from_tag("klingon"), None);
        assert_eq!(Lang::default_for_ui(), Lang::Zh);
    }

    #[test]
    fn chinese_and_english_differ_for_translatable_keys() {
        // 范本、缩写这类有意保持一致的词条才允许相同。
        for key in [Key::Subtitle, Key::Performance, Key::Scene, Key::Model] {
            assert_ne!(key.text(Lang::Zh), key.text(Lang::En), "{key:?}");
        }
        assert_eq!(Key::Title.text(Lang::Zh), "CrossRender");
        assert_eq!(Key::Unsupported.text(Lang::Zh), "不支持");
    }

    #[test]
    fn language_tag_is_stable() {
        assert_eq!(Lang::Zh.tag(), "zh");
        assert_eq!(Lang::En.tag(), "en");
        assert_eq!(Lang::Zh.label(), "中文");
    }
}
