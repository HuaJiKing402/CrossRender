//! 帧图：一帧里「画到哪张纹理」的显式描述。
//!
//! 场景的渲染目标原来写死在 [`Renderer`] 的字段上，谁要加一条后处理就得
//! 改绘制代码。这里把颜色目标收成一个可以传参的 [`ColorTarget`]：以后加
//! tonemap 或 AA，只是多一张 target、多一条 pass，绘制逻辑不用动。
//!
//! 不引入依赖图与自动排序：pass 之间的同步 wgpu 自己处理，pass 数量在
//! 个位数时手写的顺序表比声明式图更易读。

use wgpu::{Device, Texture, TextureFormat, TextureView, TextureViewDescriptor};

use crate::renderer_helpers::{create_resolve_target, create_scene_color};

/// 一张可以渲染进去、也能被采样和回读的颜色目标。
///
/// 开 MSAA 时内部有两张纹理：`msaa` 是多重采样附件，`texture` 是 pass 结束
/// 时解析出来的单采样结果；单采样时只有 `texture`，两者指向同一张。
pub(crate) struct ColorTarget {
    texture: Texture,
    view: TextureView,
    /// MSAA 附件只通过视图使用；wgpu 的 `TextureView` 自带纹理引用，不必再留一份。
    msaa_view: Option<TextureView>,
    samples: u32,
}

impl ColorTarget {
    pub(crate) fn new(
        device: &Device,
        width: u32,
        height: u32,
        format: TextureFormat,
        samples: u32,
    ) -> Self {
        let (texture, msaa_view) = if samples > 1 {
            let msaa = create_scene_color(device, width, height, format, samples);
            let msaa_view = msaa.create_view(&TextureViewDescriptor::default());
            let resolve = create_resolve_target(device, width, height, format);
            (resolve, Some(msaa_view))
        } else {
            (create_scene_color(device, width, height, format, 1), None)
        };
        let view = texture.create_view(&TextureViewDescriptor::default());
        Self {
            texture,
            view,
            msaa_view,
            samples,
        }
    }

    /// 解析后的单采样纹理：采样、blit 与回读都用它。
    pub(crate) fn texture(&self) -> &Texture {
        &self.texture
    }

    /// 解析后的单采样视图。
    pub(crate) fn view(&self) -> &TextureView {
        &self.view
    }

    /// 本 pass 真正渲染进去的视图；开 MSAA 时是多重采样附件。
    pub(crate) fn attachment_view(&self) -> &TextureView {
        self.msaa_view.as_ref().unwrap_or(&self.view)
    }

    /// 多重采样在 pass 结束时解析到这里；单采样时为 `None`。
    pub(crate) fn resolve_target(&self) -> Option<&TextureView> {
        if self.samples > 1 {
            Some(&self.view)
        } else {
            None
        }
    }
}
