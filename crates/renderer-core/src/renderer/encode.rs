use crate::pipeline::{PipelineKey, ShadingModel};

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

    /// 深度预通道：不透明几何只写深度（per-backend Depth 管线）。
    ///
    /// 录制进执行器已开好的 render pass；附件 load/store 由帧图编译推导。
    pub(super) fn record_depth_prepass(&self, pass: &mut wgpu::RenderPass, template: PipelineKey) {
        for (index, instance) in self.instances.iter().enumerate() {
            if !self.is_visible(index) {
                continue;
            }
            let Some(mesh) = self.meshes.get(instance.mesh()) else {
                continue;
            };
            pass.set_bind_group(0, instance.bind_group(), &[]);
            mesh.bind(pass);
            for (_, group) in mesh.opaque_groups() {
                pass.set_pipeline(self.pipelines.get(PipelineKey {
                    shading: ShadingModel::Depth(mesh.material_backend(group.material_index)),
                    ..template
                }));
                mesh.draw_group(pass, group);
            }
        }
    }

    /// 描边壳：per-backend Outline 管线，cull Front，靠预通道深度做遮挡。
    pub(super) fn record_outline(&self, pass: &mut wgpu::RenderPass, template: PipelineKey) {
        for (index, instance) in self.instances.iter().enumerate() {
            if !self.is_visible(index) {
                continue;
            }
            let Some(mesh) = self.meshes.get(instance.mesh()) else {
                continue;
            };
            pass.set_bind_group(0, instance.bind_group(), &[]);
            mesh.bind(pass);
            for (_, group) in mesh.outline_groups() {
                pass.set_pipeline(self.pipelines.get(PipelineKey {
                    shading: ShadingModel::Outline(mesh.material_backend(group.material_index)),
                    ..template
                }));
                mesh.draw_group(pass, group);
            }
        }
    }

    /// 不透明表面：绑阴影 group2，按材质后端 + 剔除方式逐组选 surface 管线。
    pub(super) fn record_opaque(&self, pass: &mut wgpu::RenderPass, template: PipelineKey) {
        pass.set_bind_group(2, self.shadow.bind_group(), &[]);
        for (index, instance) in self.instances.iter().enumerate() {
            if !self.is_visible(index) {
                continue;
            }
            let Some(mesh) = self.meshes.get(instance.mesh()) else {
                continue;
            };
            pass.set_bind_group(0, instance.bind_group(), &[]);
            mesh.bind(pass);
            for (_, group) in mesh.opaque_groups() {
                pass.set_pipeline(self.pipelines.get(PipelineKey {
                    shading: ShadingModel::Surface(mesh.material_backend(group.material_index)),
                    cull: mesh.material_cull(group.material_index),
                    ..template
                }));
                mesh.draw_group(pass, group);
            }
        }
    }

    /// 透明表面：全局远到近排序逐组画，末尾叠 FPS（仍在 MSAA 解析前）。
    pub(super) fn record_transparent(
        &self,
        pass: &mut wgpu::RenderPass,
        template: PipelineKey,
        transparent_draws: &[(usize, usize)],
    ) {
        pass.set_bind_group(2, self.shadow.bind_group(), &[]);
        for &(instance_index, group_index) in transparent_draws {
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
            mesh.bind(pass);
            pass.set_pipeline(self.pipelines.get(PipelineKey {
                shading: ShadingModel::Surface(mesh.material_backend(group.material_index)),
                cull: mesh.material_cull(group.material_index),
                ..template
            }));
            mesh.draw_group(pass, group);
        }

        if let Some(overlay) = &self.fps_overlay {
            if let Err(error) = overlay.render(pass) {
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
