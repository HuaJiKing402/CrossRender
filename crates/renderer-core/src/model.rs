//! 通用网格：格式无关；格式装载器只负责产出 Mesh。
//!
//! 数据类型已下沉到 `cross-types`（GPU 无关），这里 re-export 保持
//! `renderer_core::model::*` 路径稳定；OBJ/glTF/BC1/贴图等 GPU 侧装载器留在本模块。

pub mod bc1;
pub mod gltf;
pub mod obj;
pub mod texture;

pub use cross_types::model::*;
pub use obj::load_obj;
