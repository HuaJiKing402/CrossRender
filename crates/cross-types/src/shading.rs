//! 着色参数词汇（无 GPU 部分）。
//!
//! [ShadingData] 是材质携带的着色参数 trait object，GPU 无关；
//! 具体的 [ShadingBackend]（WGSL + 绑定构建）需要 wgpu，留在 renderer-core。

use std::any::Any;

/// 材质携带的着色参数。
///
/// 这是一个 trait object：插件把它的着色参数塞进材质，内核按 [Self::backend_name]
/// 找到对应后端，再把数据交回后端构建绑定。
pub trait ShadingData: std::fmt::Debug + Send + Sync {
    /// 着色后端名，内核据此挑选 WGSL 与材质绑定构建逻辑。
    fn backend_name(&self) -> &'static str;
    /// 供后端 downcast 回具体类型。
    fn as_any(&self) -> &dyn Any;
    /// 复制这份着色参数（trait object 的 Clone）。
    fn clone_box(&self) -> Box<dyn ShadingData>;
}

/// 无光照着色：贴图 × 颜色 × 光强，不压明暗。
#[derive(Clone, Debug, Default)]
pub struct Unlit;

impl ShadingData for Unlit {
    fn backend_name(&self) -> &'static str {
        "unlit"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn clone_box(&self) -> Box<dyn ShadingData> {
        Box::new(self.clone())
    }
}
