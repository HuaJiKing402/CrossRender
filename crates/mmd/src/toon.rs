//! MMD 卡通着色参数（纯数据，无 GPU）+ IR 解码器。
//!
//! 这里只描述"用哪张 ramp、哪张环境球、怎么混合"。具体的 GPU 后端
//! （ramp 加载、WGSL、绑定构建）在 `renderer-core` 的 `mmd` feature 模块里，
//! 依赖方向是 core → mmd，而不是反过来。
//!
//! PMX 解析先把 toon/sphere 字段翻译成命名空间参数（`mmd.*`），再由 [ToonDecoder]
//! 从材质 IR 还原成 [ToonParams]——解析与着色之间只隔着 IR，不直接耦合。

use std::any::Any;

use anyhow::Result;
use cross_types::material_ir::{
    MaterialCompiler, MaterialIr, MaterialSchema, ParamDesc, ParamKind, ParamTable, ParamValue,
    ShadingDecoder, UnlitDecoder,
};
use cross_types::shading::ShadingData;

/// 内置 ramp 表的张数（MMD 的 toon01–toon10）。
pub const BUILTIN_RAMP_COUNT: usize = 10;

/// ramp 种类：`"diffuse"`（模型贴图表）或 `"builtin"`（内置 toon 表）。
pub const MMD_RAMP_KIND: &str = "mmd.ramp.kind";
/// ramp 在对应表里的下标。
pub const MMD_RAMP_INDEX: &str = "mmd.ramp.index";
/// 环境球贴图在模型贴图表里的下标。
pub const MMD_SPHERE_INDEX: &str = "mmd.sphere.index";
/// 环境球混合方式：`"multiply"` 或 `"add"`。
pub const MMD_SPHERE_MODE: &str = "mmd.sphere.mode";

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

/// 把 PMX 的 toon / sphere 字段翻译成 `mmd.*` 命名空间参数。
///
/// 这些是 MMD 自己的约定，所以放在装载器里而不是内核里：
/// - `toon_index < 0` 表示该材质根本没有 toon，回落成白色乘数（不压暗）。
/// - `toon_reference == 0` 时索引指向模型贴图表，有些模型直接拿漫反射图当 ramp。
/// - `toon_reference == 1` 时指向内置 toon01–10，越界时退到第一张。
/// - sphere 索引为负表示没有环境球；混合方式 1 乘算、2 加算，其余视为关闭。
pub fn params_from_pmx(
    toon_reference: u8,
    toon_index: i32,
    environment_index: i64,
    sphere_mode: u8,
) -> ParamTable {
    let mut params = ParamTable::new();
    if toon_index >= 0 {
        if toon_reference == 0 {
            params.insert(MMD_RAMP_KIND, ParamValue::Tag("diffuse".into()));
            params.insert(MMD_RAMP_INDEX, ParamValue::Int(toon_index));
        } else {
            let index = (toon_index as usize).min(BUILTIN_RAMP_COUNT.saturating_sub(1));
            params.insert(MMD_RAMP_KIND, ParamValue::Tag("builtin".into()));
            params.insert(MMD_RAMP_INDEX, ParamValue::Int(index as i32));
        }
    }
    if let Ok(index) = usize::try_from(environment_index) {
        let mode = match sphere_mode {
            1 => Some("multiply"),
            2 => Some("add"),
            _ => None,
        };
        if let Some(mode) = mode {
            params.insert(MMD_SPHERE_INDEX, ParamValue::Int(index as i32));
            params.insert(MMD_SPHERE_MODE, ParamValue::Tag(mode.into()));
        }
    }
    params
}

/// 从 `mmd.*` 参数还原 [ToonParams]。
pub fn decode_params(params: &ParamTable) -> ToonParams {
    let ramp_index = match params.get(MMD_RAMP_INDEX) {
        Some(ParamValue::Int(index)) if *index >= 0 => *index as usize,
        _ => 0,
    };
    let ramp = match params.get(MMD_RAMP_KIND) {
        Some(ParamValue::Tag(kind)) if kind == "diffuse" => Some(RampSlot::Diffuse(ramp_index)),
        Some(ParamValue::Tag(kind)) if kind == "builtin" => Some(RampSlot::Builtin(ramp_index)),
        _ => None,
    };
    let sphere = match (params.get(MMD_SPHERE_INDEX), params.get(MMD_SPHERE_MODE)) {
        (Some(ParamValue::Int(index)), Some(ParamValue::Tag(mode))) if *index >= 0 => {
            let mode = match mode.as_str() {
                "multiply" => Some(SphereMode::Multiply),
                "add" => Some(SphereMode::Add),
                _ => None,
            };
            mode.map(|mode| SphereMap {
                index: *index as usize,
                mode,
            })
        }
        _ => None,
    };
    ToonParams { ramp, sphere }
}

/// toon 着色解码器：声明 `mmd.*` schema，并从材质 IR 还原 [ToonParams]。
pub struct ToonDecoder;

impl ShadingDecoder for ToonDecoder {
    fn shading_name(&self) -> &'static str {
        "toon"
    }

    fn schema(&self) -> MaterialSchema {
        MaterialSchema {
            params: vec![
                ParamDesc {
                    key: MMD_RAMP_KIND.into(),
                    kind: ParamKind::Tag,
                    default: ParamValue::Tag("builtin".into()),
                    range: None,
                    required: false,
                },
                ParamDesc {
                    key: MMD_RAMP_INDEX.into(),
                    kind: ParamKind::Int,
                    default: ParamValue::Int(0),
                    range: None,
                    required: false,
                },
                ParamDesc {
                    key: MMD_SPHERE_INDEX.into(),
                    kind: ParamKind::Int,
                    default: ParamValue::Int(0),
                    range: None,
                    required: false,
                },
                ParamDesc {
                    key: MMD_SPHERE_MODE.into(),
                    kind: ParamKind::Tag,
                    default: ParamValue::Tag("multiply".into()),
                    range: None,
                    required: false,
                },
            ],
            textures: Vec::new(),
        }
    }

    fn decode(&self, ir: &MaterialIr) -> Result<Box<dyn ShadingData>> {
        Ok(Box::new(decode_params(&ir.params)))
    }
}

/// MMD 材质编译器：注册内核 unlit 与 MMD toon 两个解码器。
///
/// PMX 解析产出材质 IR 后交给它编译成运行时材质，解析前端因此不碰 GPU。
pub fn compiler() -> MaterialCompiler {
    let mut compiler = MaterialCompiler::new();
    compiler.register(Box::new(UnlitDecoder));
    compiler.register(Box::new(ToonDecoder));
    compiler
}
