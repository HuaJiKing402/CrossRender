//! 最终呈现目标上的应用层叠加接口。
//!
//! 场景仍先画进离屏目标并 blit 到 surface；叠加层随后在同一命令编码器里
//! 以单采样、无深度的方式绘制。内核不认识任何具体 GUI 框架。

use anyhow::Result;

/// 一次 surface 呈现所需的 GPU 上下文。
///
/// 这些引用只在本次编码调用里有效；实现者不能把它们保存到下一帧。
pub struct PresentFrame<'a> {
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub encoder: &'a mut wgpu::CommandEncoder,
    pub target: &'a wgpu::TextureView,
    pub format: wgpu::TextureFormat,
    pub size: (u32, u32),
}

/// 应用层画面叠加：在场景 blit 后、统一 submit 前执行。
///
/// 离屏渲染、截图和 GPU 计时不会调用该接口，因此诊断 UI 不会改变黄金图。
pub trait PresentOverlay {
    fn encode(&mut self, frame: PresentFrame<'_>) -> Result<()>;
}
