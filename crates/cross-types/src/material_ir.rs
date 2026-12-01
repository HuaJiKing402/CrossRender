//! 材质 IR：格式无关的材质中间表示。
//!
//! 格式前端（OBJ/glTF/PMX）产出 [MaterialIr]，后端按 [MaterialSchema] 校验并编译成
//! GPU 材质。IR 只描述"是什么材质"，不含任何 wgpu 对象，也不生成 WGSL。
//!
//! 参数键用命名空间区分归属：`core.*` 是内核通用项，`mmd.*` 是 MMD 扩展项。
//! 内核不认识 `mmd.*` 的语义，只负责搬运与校验。

use std::{collections::HashMap, fmt};

use anyhow::{bail, Result};

use crate::model::{Cull, MaterialProfile, OutlineStyle};
use crate::shading::{ShadingData, Unlit};

/// 混合模式。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BlendMode {
    #[default]
    Opaque,
    AlphaBlend,
}

/// 渲染状态：与着色模型无关的管线状态。
#[derive(Clone, Debug)]
pub struct RenderStateIr {
    pub cull: Cull,
    pub blend: BlendMode,
    /// alpha test 阈值；`None` 表示不做 alpha test。
    pub alpha_test: Option<f32>,
    pub depth_write: bool,
    pub outline: Option<OutlineStyle>,
}

impl Default for RenderStateIr {
    fn default() -> Self {
        Self {
            cull: Cull::None,
            blend: BlendMode::Opaque,
            alpha_test: None,
            depth_write: true,
            outline: None,
        }
    }
}

/// 贴图来源。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TextureSourceIr {
    /// 引用网格贴图表里的下标。
    TableIndex(usize),
    /// 相对模型目录的文件路径。
    File(String),
    /// 扩展自带资产（如内置 toon ramp），由 scheme + id 定位。
    Plugin { scheme: String, id: String },
}

/// 寻址模式。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AddressModeIr {
    #[default]
    ClampToEdge,
    Repeat,
    MirrorRepeat,
}

/// 过滤模式。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FilterModeIr {
    Nearest,
    #[default]
    Linear,
}

/// 采样器描述。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplerIr {
    pub address: AddressModeIr,
    pub filter: FilterModeIr,
    pub anisotropy: u16,
}

impl Default for SamplerIr {
    fn default() -> Self {
        Self {
            address: AddressModeIr::ClampToEdge,
            filter: FilterModeIr::Linear,
            anisotropy: 1,
        }
    }
}

/// 一个贴图绑定：角色名 + 来源 + 采样器。
#[derive(Clone, Debug)]
pub struct TextureBindingIr {
    pub role: String,
    pub source: TextureSourceIr,
    pub sampler: SamplerIr,
}

/// 参数值。
#[derive(Clone, Debug, PartialEq)]
pub enum ParamValue {
    F32(f32),
    Vec3([f32; 3]),
    Vec4([f32; 4]),
    Bool(bool),
    Int(i32),
    Tag(String),
}

impl ParamValue {
    pub fn kind(&self) -> ParamKind {
        match self {
            ParamValue::F32(_) => ParamKind::F32,
            ParamValue::Vec3(_) => ParamKind::Vec3,
            ParamValue::Vec4(_) => ParamKind::Vec4,
            ParamValue::Bool(_) => ParamKind::Bool,
            ParamValue::Int(_) => ParamKind::Int,
            ParamValue::Tag(_) => ParamKind::Tag,
        }
    }
}

/// 参数类型。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamKind {
    F32,
    Vec3,
    Vec4,
    Bool,
    Int,
    Tag,
}

impl fmt::Display for ParamKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            ParamKind::F32 => "f32",
            ParamKind::Vec3 => "vec3",
            ParamKind::Vec4 => "vec4",
            ParamKind::Bool => "bool",
            ParamKind::Int => "int",
            ParamKind::Tag => "tag",
        };
        f.write_str(name)
    }
}

/// 有序参数表：保留插入顺序，按键查找。
#[derive(Clone, Debug, Default)]
pub struct ParamTable {
    entries: Vec<(String, ParamValue)>,
}

impl ParamTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// 插入或覆盖一个参数，保留首次插入的位置。
    pub fn insert(&mut self, key: impl Into<String>, value: ParamValue) {
        let key = key.into();
        if let Some(slot) = self.entries.iter_mut().find(|(k, _)| *k == key) {
            slot.1 = value;
        } else {
            self.entries.push((key, value));
        }
    }

    pub fn get(&self, key: &str) -> Option<&ParamValue> {
        self.entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &ParamValue)> {
        self.entries.iter().map(|(k, v)| (k.as_str(), v))
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// 一个参数的声明：键、类型、默认值、可选范围、是否必填。
#[derive(Clone, Debug)]
pub struct ParamDesc {
    pub key: String,
    pub kind: ParamKind,
    pub default: ParamValue,
    pub range: Option<(f32, f32)>,
    pub required: bool,
}

/// 一个贴图角色的声明。
#[derive(Clone, Debug)]
pub struct TextureRoleDesc {
    pub role: String,
    pub required: bool,
}

/// 材质 schema：某个着色后端接受哪些参数与贴图角色。
#[derive(Clone, Debug, Default)]
pub struct MaterialSchema {
    pub params: Vec<ParamDesc>,
    pub textures: Vec<TextureRoleDesc>,
}

/// 材质 IR：一个材质的完整、格式无关描述。
#[derive(Clone, Debug)]
pub struct MaterialIr {
    pub name: String,
    /// 着色后端名（如 "unlit" / "lit" / "toon"）。
    pub shading: String,
    pub state: RenderStateIr,
    pub textures: Vec<TextureBindingIr>,
    pub params: ParamTable,
}

impl MaterialIr {
    pub fn new(name: impl Into<String>, shading: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            shading: shading.into(),
            state: RenderStateIr::default(),
            textures: Vec::new(),
            params: ParamTable::new(),
        }
    }

    /// 按 schema 校验：必填参数齐全、类型匹配、数值在范围内、必填贴图角色齐全。
    /// 未声明的键不报错（扩展可以携带后端私有参数），但声明了的必须合法。
    pub fn validate(&self, schema: &MaterialSchema) -> Result<()> {
        for desc in &schema.params {
            match self.params.get(&desc.key) {
                None if desc.required => {
                    bail!("材质 '{}' 缺少必填参数 '{}'", self.name, desc.key);
                }
                None => {}
                Some(value) => {
                    if value.kind() != desc.kind {
                        bail!(
                            "材质 '{}' 参数 '{}' 类型应为 {}，实际为 {}",
                            self.name,
                            desc.key,
                            desc.kind,
                            value.kind()
                        );
                    }
                    if let Some((lo, hi)) = desc.range {
                        let numeric = match value {
                            ParamValue::F32(v) => Some(*v),
                            ParamValue::Int(v) => Some(*v as f32),
                            _ => None,
                        };
                        if let Some(v) = numeric {
                            if v < lo || v > hi {
                                bail!(
                                    "材质 '{}' 参数 '{}' 值 {} 超出范围 [{}, {}]",
                                    self.name,
                                    desc.key,
                                    v,
                                    lo,
                                    hi
                                );
                            }
                        }
                    }
                }
            }
        }
        for role in &schema.textures {
            if role.required && !self.textures.iter().any(|t| t.role == role.role) {
                bail!("材质 '{}' 缺少必填贴图角色 '{}'", self.name, role.role);
            }
        }
        Ok(())
    }
}

/// 内核通用参数的命名空间键。格式前端把通用材质字段填进这些键，
/// 编译器据此还原 [crate::model::MaterialProfile] 的通用部分。
pub const CORE_DIFFUSE: &str = "core.diffuse";
pub const CORE_AMBIENT: &str = "core.ambient";
pub const CORE_SPECULAR: &str = "core.specular";
pub const CORE_SPECULAR_STRENGTH: &str = "core.specular_strength";
pub const CORE_TEXTURE_INDEX: &str = "core.texture_index";

/// 着色解码器：把材质 IR 里属于某个着色后端的参数还原成 [ShadingData]。
///
/// 这是 GPU 无关的纯数据扩展点：后端声明自己的 [MaterialSchema]，并负责把
/// 命名空间参数（如 `mmd.*`）翻译回具体的着色参数类型。内核不认识这些键的语义。
pub trait ShadingDecoder: Send + Sync {
    /// 对应的着色后端名（与 [ShadingData::backend_name] 一致）。
    fn shading_name(&self) -> &'static str;
    /// 本后端接受的参数与贴图角色声明，用于编译期校验。
    fn schema(&self) -> MaterialSchema {
        MaterialSchema::default()
    }
    /// 从 IR 还原着色参数。
    fn decode(&self, ir: &MaterialIr) -> Result<Box<dyn ShadingData>>;
}

/// 无光照解码器：没有可调参数，直接产出 [Unlit]。
pub struct UnlitDecoder;

impl ShadingDecoder for UnlitDecoder {
    fn shading_name(&self) -> &'static str {
        "unlit"
    }

    fn decode(&self, _ir: &MaterialIr) -> Result<Box<dyn ShadingData>> {
        Ok(Box::new(Unlit))
    }
}

/// 材质编译器：按着色名找到解码器，校验 schema，把 IR 编译成运行时材质。
///
/// 通用字段（`core.*` + 渲染状态）由内核统一还原；着色专用字段交给注册的解码器。
/// 这样格式前端只产出 IR，内核与扩展各自解释自己那部分参数。
#[derive(Default)]
pub struct MaterialCompiler {
    decoders: HashMap<String, Box<dyn ShadingDecoder>>,
}

impl MaterialCompiler {
    pub fn new() -> Self {
        Self::default()
    }

    /// 注册一个着色解码器。
    pub fn register(&mut self, decoder: Box<dyn ShadingDecoder>) {
        self.decoders
            .insert(decoder.shading_name().to_string(), decoder);
    }

    /// 把材质 IR 编译成 [MaterialProfile]。
    pub fn compile(&self, ir: &MaterialIr) -> Result<MaterialProfile> {
        let decoder = self
            .decoders
            .get(&ir.shading)
            .ok_or_else(|| anyhow::anyhow!("没有注册着色解码器: {}", ir.shading))?;
        ir.validate(&decoder.schema())?;
        let shading = decoder.decode(ir)?;

        let texture_index = match ir.params.get(CORE_TEXTURE_INDEX) {
            Some(ParamValue::Int(index)) if *index >= 0 => Some(*index as usize),
            _ => None,
        };
        Ok(MaterialProfile {
            name: ir.name.clone(),
            diffuse: param_vec4(&ir.params, CORE_DIFFUSE, [1.0, 1.0, 1.0, 1.0]),
            ambient: param_vec3(&ir.params, CORE_AMBIENT, [0.0, 0.0, 0.0]),
            specular: param_vec3(&ir.params, CORE_SPECULAR, [0.0, 0.0, 0.0]),
            specular_strength: param_f32(&ir.params, CORE_SPECULAR_STRENGTH, 0.0),
            texture_index,
            outline: ir.state.outline.clone(),
            cull: ir.state.cull,
            shading: Some(shading),
        })
    }
}

fn param_vec4(params: &ParamTable, key: &str, default: [f32; 4]) -> [f32; 4] {
    match params.get(key) {
        Some(ParamValue::Vec4(value)) => *value,
        _ => default,
    }
}

fn param_vec3(params: &ParamTable, key: &str, default: [f32; 3]) -> [f32; 3] {
    match params.get(key) {
        Some(ParamValue::Vec3(value)) => *value,
        _ => default,
    }
}

fn param_f32(params: &ParamTable, key: &str, default: f32) -> f32 {
    match params.get(key) {
        Some(ParamValue::F32(value)) => *value,
        _ => default,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn schema() -> MaterialSchema {
        MaterialSchema {
            params: vec![ParamDesc {
                key: "mmd.ramp.gradient".into(),
                kind: ParamKind::Int,
                default: ParamValue::Int(0),
                range: Some((0.0, 3.0)),
                required: true,
            }],
            textures: vec![TextureRoleDesc {
                role: "diffuse".into(),
                required: true,
            }],
        }
    }

    fn material() -> MaterialIr {
        let mut ir = MaterialIr::new("body", "toon");
        ir.params.insert("mmd.ramp.gradient", ParamValue::Int(2));
        ir.textures.push(TextureBindingIr {
            role: "diffuse".into(),
            source: TextureSourceIr::TableIndex(0),
            sampler: SamplerIr::default(),
        });
        ir
    }

    #[test]
    fn param_table_preserves_order_and_overwrites() {
        let mut table = ParamTable::new();
        table.insert("a", ParamValue::F32(1.0));
        table.insert("b", ParamValue::F32(2.0));
        table.insert("a", ParamValue::F32(3.0));
        let keys: Vec<_> = table.iter().map(|(k, _)| k).collect();
        assert_eq!(keys, ["a", "b"]);
        assert_eq!(table.get("a"), Some(&ParamValue::F32(3.0)));
        assert_eq!(table.len(), 2);
    }

    #[test]
    fn validate_accepts_complete_material() {
        assert!(material().validate(&schema()).is_ok());
    }

    #[test]
    fn validate_rejects_missing_required_param() {
        let mut ir = material();
        ir.params = ParamTable::new();
        assert!(ir.validate(&schema()).is_err());
    }

    #[test]
    fn validate_rejects_wrong_kind() {
        let mut ir = material();
        ir.params.insert("mmd.ramp.gradient", ParamValue::F32(2.0));
        assert!(ir.validate(&schema()).is_err());
    }

    #[test]
    fn validate_rejects_out_of_range() {
        let mut ir = material();
        ir.params.insert("mmd.ramp.gradient", ParamValue::Int(9));
        assert!(ir.validate(&schema()).is_err());
    }

    #[test]
    fn validate_rejects_missing_texture_role() {
        let mut ir = material();
        ir.textures.clear();
        assert!(ir.validate(&schema()).is_err());
    }

    #[test]
    fn compile_default_unlit_matches_opaque() {
        let mut compiler = MaterialCompiler::new();
        compiler.register(Box::new(UnlitDecoder));
        let compiled = compiler
            .compile(&MaterialIr::new("default", "unlit"))
            .expect("unlit should compile");
        let opaque = MaterialProfile::opaque();
        assert_eq!(compiled.name, opaque.name);
        assert_eq!(compiled.diffuse, opaque.diffuse);
        assert_eq!(compiled.ambient, opaque.ambient);
        assert_eq!(compiled.specular, opaque.specular);
        assert_eq!(compiled.specular_strength, opaque.specular_strength);
        assert_eq!(compiled.texture_index, opaque.texture_index);
        assert_eq!(compiled.cull, opaque.cull);
        assert!(compiled.outline.is_none());
        assert_eq!(
            compiled.shading.as_ref().unwrap().backend_name(),
            opaque.shading.as_ref().unwrap().backend_name()
        );
    }

    #[test]
    fn compile_maps_core_fields() {
        let mut compiler = MaterialCompiler::new();
        compiler.register(Box::new(UnlitDecoder));
        let mut ir = MaterialIr::new("body", "unlit");
        ir.params
            .insert(CORE_DIFFUSE, ParamValue::Vec4([0.2, 0.4, 0.6, 0.8]));
        ir.params
            .insert(CORE_AMBIENT, ParamValue::Vec3([0.1, 0.2, 0.3]));
        ir.params
            .insert(CORE_SPECULAR, ParamValue::Vec3([0.5, 0.5, 0.5]));
        ir.params
            .insert(CORE_SPECULAR_STRENGTH, ParamValue::F32(7.0));
        ir.params.insert(CORE_TEXTURE_INDEX, ParamValue::Int(3));
        ir.state.cull = Cull::Back;
        let compiled = compiler.compile(&ir).unwrap();
        assert_eq!(compiled.diffuse, [0.2, 0.4, 0.6, 0.8]);
        assert_eq!(compiled.ambient, [0.1, 0.2, 0.3]);
        assert_eq!(compiled.specular, [0.5, 0.5, 0.5]);
        assert_eq!(compiled.specular_strength, 7.0);
        assert_eq!(compiled.texture_index, Some(3));
        assert_eq!(compiled.cull, Cull::Back);
    }

    #[test]
    fn compile_rejects_unknown_shading() {
        let compiler = MaterialCompiler::new();
        assert!(compiler.compile(&MaterialIr::new("x", "nope")).is_err());
    }
}
