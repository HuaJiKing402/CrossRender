//! MMD 扩展（feature = "mmd" 门控）。
//!
//! 这不是外部注册插件，而是随核心一起编译的内置扩展：解析前端在 `mmd` crate
//! （纯数据，依赖 cross-types），GPU 后端收编在这里。开启 feature 后，核心直接
//! 提供 toon 着色后端，PMX 解析产出的材质参数可直插内核渲染。

pub mod toon;

pub use toon::{register, ToonBackend};
