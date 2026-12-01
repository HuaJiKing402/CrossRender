//! CrossRender 的共享类型词汇：纯数据 + 无 GPU 的扩展点 trait。
//!
//! 这个 crate 不依赖 wgpu。`renderer-core`（GPU 实现）与 `mmd`（格式解析前端）
//! 共同依赖它，依赖方向因此无环：
//!
//! ```text
//!            cross-types
//!             ▲       ▲
//!   renderer-core     mmd
//!        │
//!        └── feature mmd = ["dep:mmd"]
//! ```
//!
//! 这里只放"词汇"：网格/材质/动画数据、着色参数 trait、导入器 trait，
//! 以及材质 IR 与 RenderGraph 的声明/编译类型。一切需要 Device/Queue/BindGroup
//! 的实现都留在 renderer-core。

pub mod animation;
pub mod import;
pub mod material_ir;
pub mod model;
pub mod render_graph;
pub mod shading;
pub mod skinning;
