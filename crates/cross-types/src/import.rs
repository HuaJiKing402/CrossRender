//! 模型格式导入器扩展点（无 GPU 部分）。
//!
//! [ModelImporter] 把一种模型格式解析成通用 [crate::model::Mesh]，不碰 wgpu。
//! 按扩展名分发的注册表与 OBJ/glTF 的具体实现留在 renderer-core。

use std::path::Path;

use anyhow::Result;

use crate::model::Mesh;

/// 模型文件导入器：把一种模型格式解析成内核的通用 [Mesh]。
pub trait ModelImporter: Send + Sync {
    /// 导入器名字，用于日志与错误信息。
    fn name(&self) -> &'static str;
    /// 这个导入器认识的扩展名（不含点，小写）。
    fn extensions(&self) -> &'static [&'static str];
    /// 从磁盘加载一个模型。
    fn load(&self, path: &Path) -> Result<Mesh>;
}
