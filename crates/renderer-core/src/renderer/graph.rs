//! 帧图执行器：把一帧表达成 cross-types 的声明式 RenderGraph，编译后按存活顺序
//! 录制 wgpu 命令。场景四阶段各为独立节点，附件 load/store/resolve 由编译期推导
//! （首写 Clear、末写 resolve、中间 Load），shadow/tonemap/blit/gui 复用既有编码方法。
//!
//! Cut5b：资源仍由既有目标 backing（hdr/depth/present/shadow），池按每资源一槽，
//! 不启用别名复用（Cut6 再开）。行为与旧手写顺序等价，黄金图零 diff。

use anyhow::Result;
use cross_types::render_graph::{
    ClearValue, CompiledGraph, DrawStage, LoadOp, PassNode, RenderGraph, Resolve, ResolvedLoad,
    ResourceDesc, ResourceFormat, StoreOp,
};

use crate::{
    pass::{PassDraw, ScenePass},
    present::{PresentFrame, PresentOverlay},
    renderer_helpers::HDR_FORMAT,
    scene::transparent_draw_order,
    shadow::SHADOW_MAP_SIZE,
};

use super::Renderer;

/// 帧图节点对应的执行内容。场景节点携带既有 ScenePass 模板（管线 key + 绘制范围），
/// 绘制逻辑逐字复用，图只决定顺序与附件语义。
pub(super) enum FrameNode {
    Shadow,
    Scene(ScenePass),
    Tonemap,
    Blit,
    Gui,
}

/// 一帧的编译结果 + 节点执行表。资源 Cut5b 仍由既有目标 backing，
/// 句柄到视图的映射（GraphIds）留待 Cut6 池化时引入。
pub(super) struct FrameGraph {
    pub nodes: Vec<FrameNode>,
    pub compiled: CompiledGraph,
}

/// wgpu 格式 → GPU-free 资源格式（仅用于别名兼容判定，执行用真实视图）。
fn map_format(format: wgpu::TextureFormat) -> ResourceFormat {
    match format {
        wgpu::TextureFormat::Rgba16Float => ResourceFormat::Rgba16Float,
        wgpu::TextureFormat::Rgba8UnormSrgb => ResourceFormat::Rgba8UnormSrgb,
        wgpu::TextureFormat::Bgra8UnormSrgb => ResourceFormat::Bgra8UnormSrgb,
        wgpu::TextureFormat::Rgba8Unorm => ResourceFormat::Rgba8Unorm,
        wgpu::TextureFormat::Depth32Float => ResourceFormat::Depth32Float,
        _ => ResourceFormat::Rgba8Unorm,
    }
}

fn color_load(load: ResolvedLoad) -> wgpu::LoadOp<wgpu::Color> {
    match load {
        ResolvedLoad::Clear(ClearValue::Color(rgba)) => wgpu::LoadOp::Clear(wgpu::Color {
            r: rgba[0] as f64,
            g: rgba[1] as f64,
            b: rgba[2] as f64,
            a: rgba[3] as f64,
        }),
        ResolvedLoad::Load => wgpu::LoadOp::Load,
        _ => wgpu::LoadOp::Load,
    }
}

fn depth_load(load: ResolvedLoad) -> wgpu::LoadOp<f32> {
    match load {
        ResolvedLoad::Clear(ClearValue::Depth(v)) => wgpu::LoadOp::Clear(v),
        ResolvedLoad::Load => wgpu::LoadOp::Load,
        _ => wgpu::LoadOp::Load,
    }
}

impl Renderer {
    /// 构建标准帧图。`to_surface` 为真时挂 blit/gui 并以 surface 为输出（窗口路径），
    /// 否则以 present 为输出（离屏路径，blit/gui 不存在）。
    pub(super) fn build_frame_graph(&self, to_surface: bool) -> Result<FrameGraph> {
        let mut g = RenderGraph::new();
        let shadow = g.add_resource(
            ResourceDesc::fixed_depth("shadow", SHADOW_MAP_SIZE, SHADOW_MAP_SIZE).persistent(),
        );
        let depth = g.add_resource(
            ResourceDesc::window_depth("scene_depth", 1.0).samples(self.target.samples),
        );
        let hdr = g.add_resource(
            ResourceDesc::window_color("hdr", map_format(HDR_FORMAT), 1.0)
                .samples(self.target.samples)
                .clear_color([0.02, 0.02, 0.06, 1.0]),
        );
        let present = g.add_resource(ResourceDesc::window_color(
            "present",
            map_format(self.target.format),
            1.0,
        ));

        let mut nodes = vec![FrameNode::Shadow];
        g.add_pass(
            PassNode::raster("shadow_cast")
                .writes([shadow])
                .depth_attachment(shadow, LoadOp::Auto, StoreOp::Store)
                .stage(DrawStage::ShadowCast),
        );

        // 场景节点镜像既有 ScenePasses：管线模板（含 has_prepass 决定的 opaque 深度模式）
        // 逐字复用，图只负责顺序与附件语义。
        for sp in self.scene_passes.iter() {
            let node = match sp.draw {
                PassDraw::DepthPrepass => PassNode::raster(sp.label)
                    .writes([depth])
                    .depth_attachment(depth, LoadOp::Auto, StoreOp::Store)
                    .stage(DrawStage::SceneDepthPrepass),
                PassDraw::OutlineGroups => PassNode::raster(sp.label)
                    .writes([hdr, depth])
                    .color_attachment(hdr, LoadOp::Auto, StoreOp::Store, Resolve::Auto)
                    .depth_attachment(depth, LoadOp::Auto, StoreOp::Store)
                    .stage(DrawStage::SceneOutline),
                PassDraw::OpaqueGroups => PassNode::raster(sp.label)
                    .reads([shadow])
                    .writes([hdr, depth])
                    .color_attachment(hdr, LoadOp::Auto, StoreOp::Store, Resolve::Auto)
                    .depth_attachment(depth, LoadOp::Auto, StoreOp::Store)
                    .stage(DrawStage::SceneOpaque),
                PassDraw::TransparentGroupsOrdered => PassNode::raster(sp.label)
                    .reads([shadow])
                    .writes([hdr, depth])
                    .color_attachment(hdr, LoadOp::Auto, StoreOp::Store, Resolve::Auto)
                    .depth_attachment(depth, LoadOp::Auto, StoreOp::Store)
                    .stage(DrawStage::SceneTransparent),
            };
            g.add_pass(node);
            nodes.push(FrameNode::Scene(*sp));
        }

        g.add_pass(
            PassNode::raster("tonemap")
                .reads([hdr])
                .writes([present])
                .color_attachment(
                    present,
                    LoadOp::Clear(ClearValue::Color([0.0; 4])),
                    StoreOp::Store,
                    Resolve::Never,
                )
                .stage(DrawStage::FullscreenTriangle),
        );
        nodes.push(FrameNode::Tonemap);

        if to_surface {
            let s = g.import_resource(ResourceDesc::window_color(
                "surface",
                map_format(self.target.format),
                1.0,
            ));
            g.add_pass(
                PassNode::raster("blit")
                    .reads([present])
                    .writes([s])
                    .color_attachment(
                        s,
                        LoadOp::Clear(ClearValue::Color([0.0; 4])),
                        StoreOp::Store,
                        Resolve::Never,
                    )
                    .stage(DrawStage::FullscreenTriangle),
            );
            nodes.push(FrameNode::Blit);
            g.add_pass(PassNode::external("gui").reads([s]).writes([s]));
            nodes.push(FrameNode::Gui);
            g.outputs = vec![s];
        } else {
            g.outputs = vec![present];
        }

        let compiled = g.compile()?;
        Ok(FrameGraph { nodes, compiled })
    }

    /// 按编译后的存活顺序录制一帧。场景节点用推导出的附件语义各开一个 render pass；
    /// shadow/tonemap/blit 复用既有方法（各自开 pass，清屏值与推导一致）。
    pub(super) fn execute_frame_graph(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        fg: &FrameGraph,
        surface_view: Option<&wgpu::TextureView>,
        overlay: &mut Option<&mut dyn PresentOverlay>,
    ) -> Result<()> {
        let transparent_draws =
            transparent_draw_order(&self.meshes, &self.instances, self.camera.eye());
        let hdr_attach = self.hdr_target.attachment_view();
        let hdr_resolve = self.hdr_target.resolve_target();
        let depth_view = &self.depth_view;

        for (pos, &idx) in fg.compiled.order.iter().enumerate() {
            let ops = &fg.compiled.resolved_ops[pos];
            match &fg.nodes[idx] {
                FrameNode::Shadow => self.encode_shadow(encoder),
                FrameNode::Scene(sp) => {
                    let color: Vec<_> = ops
                        .color
                        .iter()
                        .map(|c| {
                            Some(wgpu::RenderPassColorAttachment {
                                view: hdr_attach,
                                depth_slice: None,
                                resolve_target: if c.resolve { hdr_resolve } else { None },
                                ops: wgpu::Operations {
                                    load: color_load(c.load),
                                    store: wgpu::StoreOp::Store,
                                },
                            })
                        })
                        .collect();
                    let depth =
                        ops.depth
                            .as_ref()
                            .map(|d| wgpu::RenderPassDepthStencilAttachment {
                                view: depth_view,
                                depth_ops: Some(wgpu::Operations {
                                    load: depth_load(d.load),
                                    store: wgpu::StoreOp::Store,
                                }),
                                stencil_ops: None,
                            });
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some(sp.label),
                        color_attachments: &color,
                        depth_stencil_attachment: depth,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    match sp.draw {
                        PassDraw::DepthPrepass => self.record_depth_prepass(&mut pass, sp.pipeline),
                        PassDraw::OutlineGroups => self.record_outline(&mut pass, sp.pipeline),
                        PassDraw::OpaqueGroups => self.record_opaque(&mut pass, sp.pipeline),
                        PassDraw::TransparentGroupsOrdered => {
                            self.record_transparent(&mut pass, sp.pipeline, &transparent_draws)
                        }
                    }
                }
                FrameNode::Tonemap => self.encode_tonemap(encoder),
                FrameNode::Blit => {
                    self.encode_blit(encoder, surface_view.expect("blit 需要 surface 视图"));
                }
                FrameNode::Gui => {
                    if let Some(o) = overlay.take() {
                        o.encode(PresentFrame {
                            device: self.gpu.device(),
                            queue: self.gpu.queue(),
                            encoder,
                            target: surface_view.expect("gui 需要 surface 视图"),
                            format: self.target.format,
                            size: (self.target.width, self.target.height),
                        })?;
                    }
                }
            }
        }
        Ok(())
    }
}
