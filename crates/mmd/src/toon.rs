//! MMD 卡通着色参数（纯数据，无 GPU）。
//!
//! 这里只描述"用哪张 ramp、哪张环境球、怎么混合"。具体的 GPU 后端
//! （ramp 加载、WGSL、绑定构建）在 `renderer-core` 的 `mmd` feature 模块里，
//! 依赖方向是 core → mmd，而不是反过来。

use std::any::Any;

use cross_types::shading::ShadingData;

/// 内置 ramp 表的张数（MMD 的 toon01–toon10）。
pub const BUILTIN_RAMP_COUNT: usize = 10;

/// 卡通着色参数。
///
/// 只说"用哪张 ramp、哪张环境球、怎么混合"，不说"这些索引是从模型的哪个字段
/// 读出来的"——MMD 的 `toon_reference` 这类约定由装载方翻译成这里的字段。
#[derive(Clone, Debug, Default)]
pub struct ToonParams {
    /// ramp 查找表；`None` 表示不压明暗（采样白色，乘上去等于不变）。
    pub ramp: Option<RampSlot>,
    /// 环境球贴图及其混合方式。
    pub sphere: Option<SphereMap>,
}

/// ramp 贴图在贴图表里的位置。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RampSlot {
    /// 模型自带贴图表里的第 n 张——有些模型直接拿漫反射图当 ramp。
    Diffuse(usize),
    /// 内置 ramp 表里的第 n 张。
    Builtin(usize),
}

/// 环境球贴图。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SphereMap {
    /// 模型自带贴图表里的索引。
    pub index: usize,
    pub mode: SphereMode,
}

/// 环境球混合方式。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SphereMode {
    /// 与当前颜色相乘。
    Multiply,
    /// 加到当前颜色上。
    Add,
}

impl SphereMode {
    /// 传给 shader 的编码：1 乘算、2 加算（与 wgsl 里的分支一致）。
    pub fn code(self) -> f32 {
        match self {
            SphereMode::Multiply => 1.0,
            SphereMode::Add => 2.0,
        }
    }
}

impl ShadingData for ToonParams {
    fn backend_name(&self) -> &'static str {
        "toon"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn clone_box(&self) -> Box<dyn ShadingData> {
        Box::new(self.clone())
    }
}
