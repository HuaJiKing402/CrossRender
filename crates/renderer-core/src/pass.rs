//! 帧内 pass 的顺序与职责。
//!
//! 每个 pass 由三件事描述：用哪条管线、画哪批材质分组、叫什么名字。
//! 这样加一个 pass（阴影、后处理、SSAO）只是往计划里插一条，不用改
//! `Renderer::render_frame` 里的字面代码。
//!
//! 深度依赖是这套顺序的硬约束：
//! - 有描边时，prepass 先用 `Less` 写深度（不写颜色），描边壳才能靠它做遮挡，
//!   之后的表面 pass 只测不写（`LessEqual`）。
//! - 没有描边时不需要 prepass，`opaque` pass 自己写深度（`Less`），
//!   省掉一整遍全量顶点蒙皮。
//!
//! pass 计划由 [`PassSet`] 决定，而不是把"有无描边"这个布尔写死在 `build` 里：
//! `plan_passes` 是纯函数，把声明集合翻译成有序计划，可以单测；`build` 只负责
//! 把计划里的每条管线 key 逐个 materialize 成真正可用的管线。

use std::collections::HashMap;

use wgpu::{PipelineLayout, TextureFormat};

use crate::pipeline::{BlendMode, CullMode, DepthMode, PipelineCache, PipelineKey, ShadingModel};
use crate::shading::ShadingRegistry;

/// 一个 pass 负责画哪批分组。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PassDraw {
    /// 深度预通道：画不透明分组，固定 Depth 管线。
    DepthPrepass,
    /// 描边壳分组：固定 Outline 管线。
    OutlineGroups,
    /// 不透明材质分组：按组挑 surface 管线。
    OpaqueGroups,
    /// 按显式顺序绘制透明分组：按组挑 surface 管线。
    TransparentGroupsOrdered,
}

/// 一帧需要哪些 pass，由场景里的材质声明汇总而来。
///
/// 深度预通道不是独立声明项：只要任一材质要描边，就必须先写一遍深度，
/// 所以它由 `outline` 推导。不透明 / 透明主体 pass 始终存在。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PassSet {
    /// 不透明主体 pass。
    pub opaque: bool,
    /// 透明主体 pass（按远到近排序）。
    pub transparent: bool,
    /// 描边 pass（需要它时也隐含深度预通道）。
    pub outline: bool,
}

impl PassSet {
    /// 主体颜色 pass（不透明 + 透明）始终存在，外加可选描边；
    /// 描边也隐含深度预通道。
    pub fn scene(outline: bool) -> Self {
        Self {
            opaque: true,
            transparent: true,
            outline,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ScenePass {
    pub label: &'static str,
    pub pipeline: PipelineKey,
    pub draw: PassDraw,
}

/// 一帧的 pass 计划，按绘制顺序排列。
#[derive(Clone, Debug)]
pub(crate) struct ScenePasses {
    passes: Vec<ScenePass>,
}

/// 建管线要用的两套布局，按后端名索引。
///
/// 深度预通道与描边只要 group 0 / group 1；surface 类还要在 group 2 上读阴影图，
/// 所以不能共用一套布局。材质布局如今由后端自带，因此每个后端各有一套 base/surface。
#[derive(Clone, Copy)]
pub(crate) struct PassLayouts<'a> {
    pub base: &'a HashMap<&'static str, PipelineLayout>,
    pub surface: &'a HashMap<&'static str, PipelineLayout>,
}

impl ScenePasses {
    /// 根据场景需要的 pass 构建计划，同时保证对应管线存在。
    ///
    /// `samples` 是场景颜色目标的采样数：管线必须与附件一致，否则创建时就报错。
    /// surface 类 pass 的管线按后端名逐组选，这里为注册表里每个后端各确保一条。
    pub fn build(
        cache: &mut PipelineCache,
        device: &wgpu::Device,
        layouts: PassLayouts<'_>,
        format: TextureFormat,
        required: PassSet,
        samples: u32,
        registry: &ShadingRegistry,
    ) -> Self {
        let passes = plan_passes(required)
            .into_iter()
            .flat_map(|pass| match pass.draw {
                PassDraw::DepthPrepass | PassDraw::OutlineGroups => {
                    // 描边 / 深度预通道也按后端各备一条：它们绑定的 group 1 材质布局
                    // 随后端不同，绘制时按材质后端逐组选管线。
                    for backend in registry.iter() {
                        let name = backend.name();
                        let shading = match pass.pipeline.shading {
                            ShadingModel::Depth(_) => ShadingModel::Depth(name),
                            ShadingModel::Outline(_) => ShadingModel::Outline(name),
                            ShadingModel::Surface(_) => unreachable!("base pass uses surface key"),
                        };
                        let key = PipelineKey {
                            shading,
                            ..pass.pipeline
                        };
                        let layout = layouts
                            .base
                            .get(name)
                            .unwrap_or_else(|| panic!("base layout missing: {name}"));
                        cache.ensure(device, layout, format, samples, key);
                    }
                    vec![ScenePass {
                        label: pass.label,
                        pipeline: pass.pipeline,
                        draw: pass.draw,
                    }]
                }
                PassDraw::OpaqueGroups | PassDraw::TransparentGroupsOrdered => {
                    // surface 类 pass 的 `pipeline` 只存 blend/depth/color_write 模板，
                    // shading 与 cull 两个维度由绘制时按材质替换；这里把"每个后端 ×
                    // 每种剔除方式"的管线都备好——材质变体的代价就是组合数翻倍。
                    for backend in registry.iter() {
                        let name = backend.name();
                        let layout = layouts
                            .surface
                            .get(name)
                            .unwrap_or_else(|| panic!("surface layout missing: {name}"));
                        for cull in [CullMode::None, CullMode::Back] {
                            let key = PipelineKey {
                                shading: ShadingModel::Surface(name),
                                cull,
                                ..pass.pipeline
                            };
                            cache.ensure(device, layout, format, samples, key);
                        }
                    }
                    vec![ScenePass {
                        label: pass.label,
                        pipeline: pass.pipeline,
                        draw: pass.draw,
                    }]
                }
            })
            .collect();
        Self { passes }
    }

    /// 当前计划里有没有描边 pass（等价于有没有深度预通道）。
    pub(crate) fn has_outline(&self) -> bool {
        self.passes
            .iter()
            .any(|pass| pass.draw == PassDraw::OutlineGroups)
    }

    pub fn iter(&self) -> impl Iterator<Item = &ScenePass> {
        self.passes.iter()
    }
}

/// 由 [`PassSet`] 生成纯顺序计划。不碰 GPU，便于单测；`build` 只负责
/// 把计划里的 key 逐个 materialize 成管线。
fn plan_passes(required: PassSet) -> Vec<ScenePass> {
    let mut passes = Vec::with_capacity(4);
    let has_prepass = required.outline;

    if required.outline {
        passes.push(ScenePass {
            label: "depth-prepass",
            pipeline: PipelineKey {
                shading: ShadingModel::Depth("unlit"),
                blend: BlendMode::Opaque,
                depth: DepthMode::WriteLess,
                cull: CullMode::None,
                color_write: false,
            },
            draw: PassDraw::DepthPrepass,
        });
        passes.push(ScenePass {
            label: "outline",
            pipeline: PipelineKey {
                shading: ShadingModel::Outline("unlit"),
                blend: BlendMode::Opaque,
                depth: DepthMode::TestLessEqual,
                cull: CullMode::Front,
                color_write: true,
            },
            draw: PassDraw::OutlineGroups,
        });
    }

    if required.opaque {
        // 没有 prepass 时，opaque 必须自己写深度，否则不透明面之间没有遮挡。
        let depth = if has_prepass {
            DepthMode::TestLessEqual
        } else {
            DepthMode::WriteLess
        };
        passes.push(ScenePass {
            label: "opaque",
            pipeline: PipelineKey {
                // surface 类 pass 的 shading 字段只是占位，绘制时按材质后端替换。
                shading: ShadingModel::Surface("unlit"),
                blend: BlendMode::Opaque,
                depth,
                cull: CullMode::None,
                color_write: true,
            },
            draw: PassDraw::OpaqueGroups,
        });
    }

    if required.transparent {
        passes.push(ScenePass {
            label: "transparent",
            pipeline: PipelineKey {
                shading: ShadingModel::Surface("unlit"),
                blend: BlendMode::AlphaBlend,
                depth: DepthMode::TestLessEqual,
                cull: CullMode::None,
                color_write: true,
            },
            draw: PassDraw::TransparentGroupsOrdered,
        });
    }

    passes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn labels(passes: &[ScenePass]) -> Vec<&'static str> {
        passes.iter().map(|pass| pass.label).collect()
    }

    #[test]
    fn main_passes_only_when_no_outline() {
        let passes = plan_passes(PassSet::scene(false));
        assert_eq!(labels(&passes), ["opaque", "transparent"]);
        // 没有预通道，不透明 pass 自己写深度。
        assert_eq!(passes[0].pipeline.depth, DepthMode::WriteLess);
    }

    #[test]
    fn outline_adds_prepass_and_switches_opaque_depth() {
        let passes = plan_passes(PassSet::scene(true));
        assert_eq!(
            labels(&passes),
            ["depth-prepass", "outline", "opaque", "transparent"]
        );
        // 预通道不写颜色。
        assert!(!passes[0].pipeline.color_write);
        // 深度已由预通道写好，不透明 pass 改为只测不写。
        assert_eq!(passes[2].pipeline.depth, DepthMode::TestLessEqual);
    }

    #[test]
    fn scene_constructor_flags_outline() {
        assert!(!PassSet::scene(false).outline);
        assert!(PassSet::scene(true).outline);
    }
}
