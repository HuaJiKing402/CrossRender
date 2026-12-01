use crate::{
    frame::ColorTarget,
    pass::PassDraw,
    pipeline::{PipelineKey, ShadingModel},
    scene::transparent_draw_order,
};

use super::Renderer;

impl Renderer {
    /// 从主光方向把不透明几何画进阴影图。
    ///
    /// 这一步不看相机视锥：视锥外的东西也可能把影子投进画面。渲染顺序上它必须
    /// 排在场景 pass 之前，两者之间由 wgpu 自己插入深度写入 → 采样读的同步。
    pub(super) fn encode_shadow(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("shadow pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: self.shadow.view(),
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(self.shadow.pipeline());
        for instance in &self.instances {
            let Some(mesh) = self.meshes.get(instance.mesh()) else {
                continue;
            };
            pass.set_bind_group(0, instance.bind_group(), &[]);
            mesh.bind(&mut pass);
            // 透明分组不投影：它们的轮廓本来就该被看穿。
            for (_, group) in mesh.opaque_groups() {
                pass.draw_indexed(
                    group.index_start as u32..(group.index_start + group.index_count) as u32,
                    0,
                    0..1,
                );
            }
        }
    }

    /// 把整帧场景画进给定的颜色目标（深度 prepass / 描边 / 不透明 / 透明 / FPS）。
    ///
    /// 目标由调用方决定：现在只有场景这一张，加了后处理之后，第二遍 pass
    /// 也走同一个入口，把数据画到另一张目标上。
    pub(super) fn encode_scene(&self, encoder: &mut wgpu::CommandEncoder, target: &ColorTarget) {
        self.encode_shadow(encoder);

        // 透明分组跨实例统一排序：一个实例的近处透明面必须排在另一个实例的远处透明面之后。
        let transparent_draws =
            transparent_draw_order(&self.meshes, &self.instances, self.camera.eye());

        // 开 MSAA 时画进多重采样附件，同时指定解析目标：本 pass 结束时
        // 硬件把多个样本平均进单采样纹理，后面的 blit 与回读只看它。
        let color_view = target.attachment_view();
        let resolve_target = target.resolve_target();

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("mesh pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                depth_slice: None,
                resolve_target,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.02,
                        g: 0.02,
                        b: 0.06,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        for scene_pass in self.scene_passes.iter() {
            log::trace!("scene pass: {}", scene_pass.label);
            match scene_pass.draw {
                PassDraw::DepthPrepass => {
                    for (index, instance) in self.instances.iter().enumerate() {
                        if !self.is_visible(index) {
                            continue;
                        }
                        let Some(mesh) = self.meshes.get(instance.mesh()) else {
                            continue;
                        };
                        pass.set_bind_group(0, instance.bind_group(), &[]);
                        mesh.bind(&mut pass);
                        for (_, group) in mesh.opaque_groups() {
                            pass.set_pipeline(self.pipelines.get(PipelineKey {
                                shading: ShadingModel::Depth(
                                    mesh.material_backend(group.material_index),
                                ),
                                ..scene_pass.pipeline
                            }));
                            mesh.draw_group(&mut pass, group);
                        }
                    }
                }
                PassDraw::OutlineGroups => {
                    for (index, instance) in self.instances.iter().enumerate() {
                        if !self.is_visible(index) {
                            continue;
                        }
                        let Some(mesh) = self.meshes.get(instance.mesh()) else {
                            continue;
                        };
                        pass.set_bind_group(0, instance.bind_group(), &[]);
                        mesh.bind(&mut pass);
                        for (_, group) in mesh.outline_groups() {
                            pass.set_pipeline(self.pipelines.get(PipelineKey {
                                shading: ShadingModel::Outline(
                                    mesh.material_backend(group.material_index),
                                ),
                                ..scene_pass.pipeline
                            }));
                            mesh.draw_group(&mut pass, group);
                        }
                    }
                }
                PassDraw::OpaqueGroups => {
                    // surface 类 pass：管线按材质后端逐组选。
                    pass.set_bind_group(2, self.shadow.bind_group(), &[]);
                    for (index, instance) in self.instances.iter().enumerate() {
                        if !self.is_visible(index) {
                            continue;
                        }
                        let Some(mesh) = self.meshes.get(instance.mesh()) else {
                            continue;
                        };
                        pass.set_bind_group(0, instance.bind_group(), &[]);
                        mesh.bind(&mut pass);
                        for (_, group) in mesh.opaque_groups() {
                            pass.set_pipeline(self.pipelines.get(PipelineKey {
                                shading: ShadingModel::Surface(
                                    mesh.material_backend(group.material_index),
                                ),
                                cull: mesh.material_cull(group.material_index),
                                ..scene_pass.pipeline
                            }));
                            mesh.draw_group(&mut pass, group);
                        }
                    }
                }
                PassDraw::TransparentGroupsOrdered => {
                    // 顺序是全局的，所以按 (实例, 分组) 直接画，不按实例分组循环。
                    pass.set_bind_group(2, self.shadow.bind_group(), &[]);
                    for &(instance_index, group_index) in &transparent_draws {
                        if !self.is_visible(instance_index) {
                            continue;
                        }
                        let Some(instance) = self.instances.get(instance_index) else {
                            continue;
                        };
                        let Some(mesh) = self.meshes.get(instance.mesh()) else {
                            continue;
                        };
                        let Some(group) = mesh.group(group_index) else {
                            continue;
                        };
                        pass.set_bind_group(0, instance.bind_group(), &[]);
                        mesh.bind(&mut pass);
                        pass.set_pipeline(self.pipelines.get(PipelineKey {
                            shading: ShadingModel::Surface(
                                mesh.material_backend(group.material_index),
                            ),
                            cull: mesh.material_cull(group.material_index),
                            ..scene_pass.pipeline
                        }));
                        mesh.draw_group(&mut pass, group);
                    }
                }
            }
        }

        if let Some(overlay) = &self.fps_overlay {
            if let Err(error) = overlay.render(&mut pass) {
                log::warn!("{error:#}");
            }
        }
    }

    /// 把离屏结果搬到给定视图。这一步目前是纯搬运，但颜色目标已经独立，
    /// 后处理 / 截图 / 缩略图都可以挂在这条链上。
    pub(super) fn encode_blit(&self, encoder: &mut wgpu::CommandEncoder, view: &wgpu::TextureView) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("blit pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.blit_pipeline);
        pass.set_bind_group(0, &self.blit_bind_group, &[]);
        pass.draw(0..3, 0..1);
    }

    /// 把 HDR 中间目标映射进呈现目标。这是颜色链上唯一的"换显示值"一步。
    pub(super) fn encode_tonemap(&self, encoder: &mut wgpu::CommandEncoder) {
        self.tonemap_pass
            .encode(encoder, self.present_target.view());
    }
}
