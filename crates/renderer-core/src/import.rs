//! 模型格式导入器与注册表。
//!
//! 内核只定义 [ModelImporter] 这个扩展点并按扩展名分发，不硬编码任何具体
//! 格式。OBJ / glTF 是内核自带的最朴素的通用格式；MMD 等外部格式由各自的
//! 插件 crate 实现 [ModelImporter] 后注册进来，内核不认识这些格式的具体后缀。

use std::path::Path;

use anyhow::{anyhow, Result};

use crate::model::{gltf, obj, Mesh};

// ModelImporter 是 GPU 无关扩展点，已下沉到 cross-types；这里 re-export 保持路径稳定。
pub use cross_types::import::ModelImporter;

/// 模型格式注册表：按扩展名把路径分发到对应的导入器。
pub struct ImportRegistry {
    importers: Vec<Box<dyn ModelImporter>>,
}

impl ImportRegistry {
    /// 空注册表；用 [Self::register] 填入导入器。
    pub fn new() -> Self {
        Self {
            importers: Vec::new(),
        }
    }

    /// 内核自带通用格式（OBJ / glTF / GLB）的注册表。
    pub fn with_builtin() -> Self {
        let mut registry = Self::new();
        registry.register(Box::new(ObjImporter));
        registry.register(Box::new(GltfImporter));
        registry
    }

    /// 注册一个导入器。
    pub fn register(&mut self, importer: Box<dyn ModelImporter>) {
        self.importers.push(importer);
    }

    /// 这个扩展名有没有对应的导入器。
    pub fn can_load(&self, path: &Path) -> bool {
        let Some(extension) = extension_of(path) else {
            return false;
        };
        self.importers
            .iter()
            .any(|importer| importer.extensions().contains(&extension.as_str()))
    }

    /// 按扩展名加载模型；不认识扩展名时返回清晰的错误。
    pub fn load(&self, path: impl AsRef<Path>) -> Result<Mesh> {
        let path = path.as_ref();
        let extension = extension_of(path)
            .ok_or_else(|| anyhow!("model path has no extension: {}", path.display()))?;
        let importer = self
            .importers
            .iter()
            .find(|importer| importer.extensions().contains(&extension.as_str()))
            .ok_or_else(|| anyhow!("unsupported model format: .{extension}"))?;
        importer.load(path)
    }
}

impl Default for ImportRegistry {
    fn default() -> Self {
        Self::new()
    }
}

fn extension_of(path: &Path) -> Option<String> {
    path.extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
}

struct ObjImporter;

impl ModelImporter for ObjImporter {
    fn name(&self) -> &'static str {
        "obj"
    }

    fn extensions(&self) -> &'static [&'static str] {
        &["obj"]
    }

    fn load(&self, path: &Path) -> Result<Mesh> {
        obj::load_from_path(path)
    }
}

struct GltfImporter;

impl ModelImporter for GltfImporter {
    fn name(&self) -> &'static str {
        "gltf"
    }

    fn extensions(&self) -> &'static [&'static str] {
        &["gltf", "glb"]
    }

    fn load(&self, path: &Path) -> Result<Mesh> {
        gltf::load_from_path(path)
    }
}
