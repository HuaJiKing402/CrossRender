//! MMD 资源层：PMX 模型与 VMD 动作的解析（纯数据前端）。
//!
//! 依赖方向：`mmd` 只依赖 `cross-types`（GPU 无关词汇），不依赖 renderer-core。
//! 内核通过可选 feature `mmd` 反向引用本 crate 取解析结果，并把 toon 后端收编进
//! `renderer_core::mmd`。因此换模型格式只需在这里加模块，内核渲染与管线代码不动。

pub mod pmx;
pub mod toon;
pub mod vmd;

pub use pmx::{load_pmx, load_pmx_from_path, PmxImporter};
pub use vmd::parse_vmd;
