use std::{path::Path, time::Instant};

mod build;
mod encode;
mod readback;

use anyhow::{anyhow, Result};
use glam::{Mat3, Mat4, Vec3};

use crate::{
    animation::{AnimationClip, LoopMode},
    backend::BACKEND_LABEL,
    camera::OrbitCamera,
    cull::Frustum,
    frame::ColorTarget,
    gpu::GpuContext,
    model::Mesh,
    node::{NodeId, NodeTree},
    overlay::FpsOverlay,
    pass::{PassLayouts, PassSet, ScenePasses},
    pipeline::PipelineCache,
    present::{PresentFrame, PresentOverlay},
    renderer_helpers::{create_depth_texture, HDR_FORMAT},
    scene::{
        validate_mesh, FrameUniforms, GpuMesh, Instance, Light, Lighting, LEGACY_LIGHT_DIRECTION,
    },
    shading::ShadingRegistry,
    shadow::{fit_light_projection, ShadowMap},
    skinning::Pose,
    tonemap::{Tonemap, TonemapPass},
};

/// 时间戳查询需要的缓冲区：一个接时间戳解析结果，一个给 CPU 映射读回。
///
/// 两者必须分开——`MAP_READ` 不能和 `COPY_DST` 混在同一个 buffer 上。
///
/// 只在适配器支持 `TIMESTAMP_QUERY` 时创建；不支持的设备上整条链路为 `None`，
/// 计时接口直接返回"不支持"，而不是给一个假数字。
struct GpuTimer {
    query_set: wgpu::QuerySet,
    /// 解析查询结果的目标，只给 GPU 用。
    resolve: wgpu::Buffer,
    /// 拷过来再映射，避免整个 resolve buffer 变成 CPU 可读。
    readback: wgpu::Buffer,
}

/// 渲染目标的尺寸与颜色格式。
///
/// 有窗口时这两项来自 surface，无头渲染时由调用方直接给定；其余所有与分辨率
/// 绑定的资源（深度、离屏颜色、blit 绑定）只读这一份。
#[derive(Clone, Copy, Debug)]
struct TargetInfo {
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    /// 场景颜色目标的采样数；1 表示不做多重采样。
    samples: u32,
}

/// 平台无关的渲染器：持有设备上下文、管线与一帧的绘制计划，负责把画面呈现出去。
pub struct Renderer {
    /// 设备层：instance / adapter / device / queue 都从这里借。
    gpu: GpuContext,
    /// 有窗口时才有 surface。无头模式下画面只落在场景颜色目标上。
    surface: Option<wgpu::Surface<'static>>,
    config: Option<wgpu::SurfaceConfiguration>,
    target: TargetInfo,
    pipelines: PipelineCache,
    /// 本帧的 pass 计划：顺序与每步的管线、绘制范围都在这里。
    scene_passes: ScenePasses,
    /// 管线布局：group 0 每对象、group 1 材质；描边与深度预通道用它。
    pipeline_layout: wgpu::PipelineLayout,
    /// surface 类管线的布局：在上面两组之外再挂一组阴影（group 2）。
    surface_layout: wgpu::PipelineLayout,
    /// group 0 的布局：每对象 uniform + 骨骼矩阵。
    object_layout: wgpu::BindGroupLayout,
    /// group 1 的布局：材质 uniform 与贴图。
    material_layout: wgpu::BindGroupLayout,
    /// 着色后端注册表：决定有哪些 surface 管线与材质绑定。
    shading: ShadingRegistry,
    /// 场景里的方向光列表；第一盏决定 toon 色阶轴与高光方向，
    /// 其余灯只叠加颜色（逐光色阶留给后续的光照模型）。
    lights: Vec<Light>,
    /// 场景里的网格资源；实例按下标引用，同模多实例只上传一次几何。
    meshes: Vec<GpuMesh>,
    /// 场景里的实例；不透明分组按这个顺序画，透明分组另按距离排序。
    instances: Vec<Instance>,
    /// 变换层级：每个实例挂在一个节点上，世界变换由父链乘积决定。
    nodes: NodeTree,
    /// 与 `instances` 一一对应的节点下标。
    instance_nodes: Vec<NodeId>,
    /// 本帧通过视锥剔除的实例；与 `instances` 等长，四条 pass 都读它。
    visible: Vec<bool>,
    /// 主光的阴影图；一张固定 1024² 的深度图，每帧重画。
    shadow: ShadowMap,
    sampler: wgpu::Sampler,
    shading_sampler: wgpu::Sampler,
    depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
    /// HDR 中间目标（`Rgba16Float`）：场景的真实辐射值，不再被 0..1 截断。
    /// 与呈现目标同采样数，开 MSAA 时 pass 结束解析成单采样供 tonemap 采样。
    hdr_target: ColorTarget,
    /// 呈现目标（surface 格式、单采样）：tonemap 写这里，blit、回读与截图都看它。
    present_target: ColorTarget,
    /// 动画播放到结尾之后的行为：循环（默认）或停在末帧。
    animation_loop: LoopMode,
    /// 色调映射参数（曲线 + 曝光）与对应的 pass。
    tonemap: Tonemap,
    tonemap_pass: TonemapPass,
    blit_layout: wgpu::BindGroupLayout,
    blit_sampler: wgpu::Sampler,
    blit_pipeline: wgpu::RenderPipeline,
    blit_bind_group: wgpu::BindGroup,
    fps_overlay: Option<FpsOverlay>,
    /// 设备支持时间戳查询时才有值。
    gpu_timer: Option<GpuTimer>,
    camera: OrbitCamera,
    start: Instant,
}

impl Renderer {
    /// 使用内置三角形创建渲染器。
    pub async fn new(
        instance: wgpu::Instance,
        surface: wgpu::Surface<'static>,
        size: (u32, u32),
        backends: wgpu::Backends,
        shading: ShadingRegistry,
    ) -> Result<Self> {
        Self::new_with_mesh(instance, surface, size, backends, Mesh::triangle(), shading).await
    }

    /// 使用自定义网格创建渲染器（无贴图基目录）。
    pub async fn new_with_mesh(
        instance: wgpu::Instance,
        surface: wgpu::Surface<'static>,
        size: (u32, u32),
        backends: wgpu::Backends,
        mesh: Mesh,
        shading: ShadingRegistry,
    ) -> Result<Self> {
        Self::new_with_mesh_and_textures(
            instance,
            surface,
            size,
            backends,
            mesh,
            Path::new(""),
            shading,
        )
        .await
    }

    /// 使用自定义网格与贴图创建渲染器。
    pub async fn new_with_mesh_and_textures(
        instance: wgpu::Instance,
        surface: wgpu::Surface<'static>,
        size: (u32, u32),
        backends: wgpu::Backends,
        mesh: Mesh,
        texture_base_dir: &Path,
        shading: ShadingRegistry,
    ) -> Result<Self> {
        Self::build(
            instance,
            Some(surface),
            size,
            backends,
            mesh,
            texture_base_dir,
            shading,
        )
        .await
    }

    /// 无头渲染器：不创建 surface，画面只落在离屏颜色目标里。
    ///
    /// 截图、画面回归测试都走这里——它们不需要窗口，也不需要交换链。
    pub async fn new_headless(
        instance: wgpu::Instance,
        size: (u32, u32),
        backends: wgpu::Backends,
        mesh: Mesh,
        texture_base_dir: &Path,
        shading: ShadingRegistry,
    ) -> Result<Self> {
        Self::build(
            instance,
            None,
            size,
            backends,
            mesh,
            texture_base_dir,
            shading,
        )
        .await
    }

    /// 往场景里加一份网格资源，并为它建第一个实例。
    ///
    /// 返回新实例的编号。同一份资源可以再加实例（[`Self::add_instance`]），
    /// 几何只上传一次。
    ///
    /// 若新网格带描边而当前 pass 计划里没有深度预通道，会重建 pass 计划
    /// （管线都在缓存里，重建只是重新组装顺序，不会重复编译）。
    pub fn add_mesh(
        &mut self,
        mesh: Mesh,
        texture_base_dir: &Path,
        transform: Mat4,
    ) -> Result<usize> {
        validate_mesh(&mesh)?;
        let device = self.gpu.device();
        let queue = self.gpu.queue();
        let uploaded = GpuMesh::upload(
            device,
            queue,
            mesh,
            texture_base_dir,
            &self.material_layout,
            &self.sampler,
            &self.shading_sampler,
            &self.shading,
        )?;

        let mesh_index = self.meshes.len();
        let instance = Instance::new(
            device,
            &self.object_layout,
            mesh_index,
            &uploaded,
            transform,
        );
        let has_outline = uploaded.has_outline();
        self.meshes.push(uploaded);
        let node = self.nodes.add_root(transform);
        self.instance_nodes.push(node);
        self.instances.push(instance);
        if has_outline {
            self.ensure_scene_passes();
        }
        Ok(self.instances.len() - 1)
    }

    /// 复制一份已有的资源，挂上独立变换——同模多实例不重复上传几何。
    pub fn add_instance(&mut self, mesh: usize, transform: Mat4) -> Result<usize> {
        let node = self.nodes.add_root(transform);
        self.push_instance(mesh, node, transform)
    }

    /// 把新实例挂到已有节点下面：世界变换跟着父节点走。
    ///
    /// 这是节点树存在的意义——给角色手里挂道具、给灯挂到转动的部件上，
    /// 都只需要填一个父节点。
    pub fn add_instance_under(
        &mut self,
        mesh: usize,
        parent: NodeId,
        local: Mat4,
    ) -> Result<usize> {
        let Some(node) = self.nodes.add_child(parent, local) else {
            return Err(anyhow!("no node {}", parent.index()));
        };
        self.nodes.update_worlds();
        let world = self.nodes.world(node).unwrap_or(local);
        self.push_instance(mesh, node, world)
    }

    fn push_instance(&mut self, mesh: usize, node: NodeId, transform: Mat4) -> Result<usize> {
        let Some(resource) = self.meshes.get(mesh) else {
            return Err(anyhow!("no mesh with index {mesh}"));
        };
        let device = self.gpu.device();
        let instance = Instance::new(device, &self.object_layout, mesh, resource, transform);
        self.instances.push(instance);
        self.instance_nodes.push(node);
        Ok(self.instances.len() - 1)
    }

    /// 实例所在节点；实例下标不存在时返回 `None`。
    pub fn instance_node(&self, instance: usize) -> Option<NodeId> {
        self.instance_nodes.get(instance).copied()
    }

    /// 节点的世界变换（父链乘积）。
    pub fn node_world(&self, node: NodeId) -> Option<Mat4> {
        self.nodes.world(node)
    }

    /// 直接改节点的局部变换；挂在下游的实例与子节点会在下一帧跟上。
    pub fn set_node_local(&mut self, node: NodeId, local: Mat4) -> Result<()> {
        if !self.nodes.set_local(node, local) {
            return Err(anyhow!("no node {}", node.index()));
        }
        self.sync_instance_transforms();
        Ok(())
    }

    pub fn mesh_count(&self) -> usize {
        self.meshes.len()
    }

    pub fn instance_count(&self) -> usize {
        self.instances.len()
    }

    /// 设置单盏方向光（rgb × 强度，a 忽略）；下一帧生效。
    ///
    /// 旧接口，等价于 `set_lights` 只给一盏灯，方向沿用旧版默认。
    pub fn set_light(&mut self, light: [f32; 4]) {
        self.lights = vec![Light::new(
            LEGACY_LIGHT_DIRECTION,
            Vec3::new(light[0], light[1], light[2]),
        )];
    }

    /// 设置整份光源列表；超过 4 盏的部分会被丢掉。
    ///
    /// 第一盏是主光：它决定 toon 色阶轴与高光方向；其余灯只叠颜色。
    pub fn set_lights(&mut self, lights: Vec<Light>) {
        self.lights = lights;
    }

    /// 当前光源列表。
    pub fn lights(&self) -> &[Light] {
        &self.lights
    }

    /// 改一个实例的变换（写的是它所在节点的局部变换）；下一帧生效。
    ///
    /// 实例若挂在父节点下，这里改的是相对父节点的局部值。
    pub fn set_instance_transform(&mut self, instance: usize, transform: Mat4) -> Result<()> {
        let Some(node) = self.instance_nodes.get(instance).copied() else {
            return Err(anyhow!("no instance with index {instance}"));
        };
        self.set_node_local(node, transform)
    }

    /// 让实例的世界变换跟上节点树。
    ///
    /// 父节点动过、或者挂了新子节点之后调用；每帧 `prepare_frame` 里也会走一遍。
    fn sync_instance_transforms(&mut self) {
        self.nodes.update_worlds();
        for (instance, node) in self.instances.iter_mut().zip(&self.instance_nodes) {
            if let Some(world) = self.nodes.world(*node) {
                instance.set_transform(world);
            }
        }
    }

    /// 给单个实例挂动画（`None` 表示回到静止姿态）；同模的另一实例不受影响。
    pub fn set_instance_animation(
        &mut self,
        instance: usize,
        clip: Option<AnimationClip>,
    ) -> Result<()> {
        let Some(target) = self.instances.get_mut(instance) else {
            return Err(anyhow!("no instance with index {instance}"));
        };
        target.set_animation(clip);
        Ok(())
    }

    /// 有描边材质时必须存在深度预通道；场景内容变了就按新内容重建 pass 计划。
    fn ensure_scene_passes(&mut self) {
        let required = PassSet::scene(self.meshes.iter().any(GpuMesh::has_outline));
        if self.scene_passes.has_outline() == required.outline {
            return;
        }
        self.scene_passes = ScenePasses::build(
            &mut self.pipelines,
            self.gpu.device(),
            PassLayouts {
                base: &self.pipeline_layout,
                surface: &self.surface_layout,
            },
            HDR_FORMAT,
            required,
            self.target.samples,
            &self.shading,
        );
    }

    /// 尺寸变化时重建所有与分辨率绑定的目标：深度、离屏颜色、blit 绑定。
    fn recreate_targets(&mut self, width: u32, height: u32) {
        let samples = self.target.samples;
        let format = self.target.format;
        self.target = TargetInfo {
            width,
            height,
            format,
            samples,
        };
        self.depth_texture = create_depth_texture(self.gpu.device(), width, height, samples);
        self.depth_view = self
            .depth_texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.hdr_target = ColorTarget::new(self.gpu.device(), width, height, HDR_FORMAT, samples);
        self.present_target = ColorTarget::new(self.gpu.device(), width, height, format, 1);
        self.tonemap_pass
            .rebind(self.gpu.device(), self.hdr_target.view());
        self.blit_bind_group = self
            .gpu
            .device()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("blit bind group"),
                layout: &self.blit_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(self.present_target.view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.blit_sampler),
                    },
                ],
            });
    }

    pub fn resize(&mut self, size: (u32, u32)) {
        if size.0 == 0 || size.1 == 0 {
            return;
        }
        if self.target.width == size.0 && self.target.height == size.1 {
            return;
        }
        if let Some(config) = self.config.as_mut() {
            config.width = size.0;
            config.height = size.1;
        }
        if let (Some(surface), Some(config)) = (self.surface.as_ref(), self.config.as_ref()) {
            surface.configure(self.gpu.device(), config);
        }
        self.recreate_targets(size.0, size.1);
        self.camera.set_viewport(size.0, size.1);
        if let Some(overlay) = &mut self.fps_overlay {
            overlay.update(self.gpu.queue(), size, Instant::now());
        }
    }

    /// 刷新本帧的逐帧状态：FPS 文本、各实例的动画姿态与每对象 uniforms。
    ///
    /// 有窗口与无头两条渲染路径共用这一段，它们只差最后往哪里提交。
    fn prepare_frame(&mut self) {
        // 节点树的世界变换先落地，实例的世界矩阵从它取；父节点动过的话
        // 这一处就把子实例一起带上了。
        self.sync_instance_transforms();

        let now = Instant::now();
        // 色调映射参数每帧写一次：16 字节，换来"改曝光不用重建绑定"。
        self.tonemap_pass.write(self.gpu.queue(), self.tonemap);
        if let Some(overlay) = &mut self.fps_overlay {
            overlay.tick(now);
            overlay.update(
                self.gpu.queue(),
                (self.target.width, self.target.height),
                now,
            );
            if let Err(error) = overlay.prepare(self.gpu.device(), self.gpu.queue()) {
                log::warn!("{error:#}");
            }
        }

        let elapsed = self.start.elapsed().as_secs_f32();
        let eye = self.camera.eye();
        let view_projection = self.camera.view_projection();
        // 阴影图的取景只跟场景范围与主光方向有关，和相机无关：镜头外的物体
        // 只要影子落进画面里，也必须留在阴影图里。
        let bounds = self.scene_bounds();
        let light_view_projection = fit_light_projection(
            bounds,
            self.lights.first().map(|l| l.direction).unwrap_or_default(),
        );
        let frame = FrameUniforms {
            camera_position: [eye.x, eye.y, eye.z, 1.0],
            view_rotation: Mat4::from_mat3(Mat3::from_mat4(self.camera.view())).to_cols_array_2d(),
            lighting: Lighting::from_lights(&self.lights),
            light_view_projection: light_view_projection.to_cols_array_2d(),
        };

        let queue = self.gpu.queue();
        let loop_mode = self.animation_loop;
        let meshes = &self.meshes;
        for instance in &mut self.instances {
            let Some(resource) = meshes.get(instance.mesh()) else {
                continue;
            };
            // 只有绑定了动画的实例才重算骨骼；其余保持静止姿态，省掉一次全量变换。
            // 秒 → 帧的换算在 clip 里做（含 frame_rate 与结尾策略），这里只给秒数。
            let pose = instance
                .animation()
                .map(|clip| clip.sample_at(elapsed, loop_mode, resource.bones()));
            if let Some(pose) = pose {
                instance.apply_pose(queue, resource.bones(), &pose);
            }
            instance.write_uniforms(queue, &frame, view_projection);
        }

        // 视锥剔除：包围盒完全在视锥外的实例整份跳过，四条 pass 与透明排序共用这份结果。
        let frustum = Frustum::from_view_projection(view_projection);
        self.visible.clear();
        for instance in &self.instances {
            let visible = self
                .meshes
                .get(instance.mesh())
                .map(|mesh| {
                    mesh.bounds()
                        .transformed(instance.transform())
                        .intersects(&frustum)
                })
                .unwrap_or(false);
            self.visible.push(visible);
        }
    }

    /// 本帧这个实例是否通过视锥剔除；还没算过（第一帧之前）按可见处理。
    fn is_visible(&self, instance: usize) -> bool {
        self.visible.get(instance).copied().unwrap_or(true)
    }

    /// 场景在世界空间的包围盒：所有实例的局部盒按各自变换展开后取并集。
    fn scene_bounds(&self) -> (Vec3, Vec3) {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        let mut any = false;
        for instance in &self.instances {
            let Some(mesh) = self.meshes.get(instance.mesh()) else {
                continue;
            };
            let bounds = mesh.bounds().transformed(instance.transform());
            min = min.min(bounds.min_corner());
            max = max.max(bounds.max_corner());
            any = true;
        }
        if any {
            (min, max)
        } else {
            (Vec3::splat(-1.0), Vec3::splat(1.0))
        }
    }

    /// 本帧通过视锥剔除的实例数；上一帧的结果，供统计与调试用。
    pub fn visible_instance_count(&self) -> usize {
        self.visible.iter().filter(|visible| **visible).count()
    }

    /// 只渲染到离屏颜色目标，不碰 surface。
    ///
    /// 无头模式、截图与画面回归测试走这里；结果留在呈现目标里，
    /// 由回读接口取走。
    pub fn render_offscreen(&mut self) -> Result<()> {
        self.prepare_frame();
        let mut encoder =
            self.gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("offscreen frame encoder"),
                });
        self.encode_scene(&mut encoder, &self.hdr_target);
        self.encode_tonemap(&mut encoder);
        self.gpu.queue().submit(Some(encoder.finish()));
        Ok(())
    }

    pub fn render_frame(&mut self) -> Result<()> {
        self.render_frame_inner(None)
    }

    /// 在场景 blit 后编码应用层叠加，仍由本方法统一 submit 与 present。
    pub fn render_frame_with_overlay(&mut self, overlay: &mut dyn PresentOverlay) -> Result<()> {
        self.render_frame_inner(Some(overlay))
    }

    fn render_frame_inner(&mut self, overlay: Option<&mut dyn PresentOverlay>) -> Result<()> {
        // 无 surface 时退化为无头渲染，调用方不必区分两种模式。
        if self.surface.is_none() {
            return self.render_offscreen();
        }
        self.prepare_frame();

        let acquired = self
            .surface
            .as_ref()
            .expect("surface checked above")
            .get_current_texture();
        let frame = match acquired {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Outdated => {
                if let (Some(surface), Some(config)) = (self.surface.as_ref(), self.config.as_ref())
                {
                    surface.configure(self.gpu.device(), config);
                }
                let (width, height) = (self.target.width, self.target.height);
                self.recreate_targets(width, height);
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Lost => {
                return Err(anyhow!("Vulkan surface lost; recreate the window/surface"));
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                return Err(anyhow!("surface validation error"));
            }
        };

        let view_texture = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder =
            self.gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("frame encoder"),
                });
        self.encode_scene(&mut encoder, &self.hdr_target);
        self.encode_tonemap(&mut encoder);
        self.encode_blit(&mut encoder, &view_texture);
        if let Some(overlay) = overlay {
            overlay.encode(PresentFrame {
                device: self.gpu.device(),
                queue: self.gpu.queue(),
                encoder: &mut encoder,
                target: &view_texture,
                format: self.target.format,
                size: (self.target.width, self.target.height),
            })?;
        }

        self.gpu.queue().submit(Some(encoder.finish()));
        self.gpu.queue().present(frame);
        Ok(())
    }

    pub fn backend_label() -> &'static str {
        BACKEND_LABEL
    }

    pub fn adapter_name(&self) -> &str {
        self.gpu.adapter_name()
    }

    /// 第一份网格资源名；多网格场景下用 [`Self::mesh_name`]。
    pub fn model_name(&self) -> &str {
        self.meshes
            .first()
            .map(GpuMesh::name)
            .unwrap_or("(no mesh)")
    }

    pub fn mesh_name(&self, mesh: usize) -> Option<&str> {
        self.meshes.get(mesh).map(GpuMesh::name)
    }

    /// 场景里所有网格资源的三角形总数。
    pub fn triangle_count(&self) -> u32 {
        self.meshes.iter().map(GpuMesh::triangle_count).sum()
    }

    /// 全部资源用到的不重复贴图数（同一张图被两份网格引用只算一次，
    /// 但这里按"每个资源各算一份"计——资源之间本来就不共享贴图表）。
    pub fn texture_count(&self) -> usize {
        self.meshes
            .iter()
            .map(|mesh| mesh.textures().diffuse().len())
            .sum()
    }

    /// 全部贴图占用的显存字节数（含 mip 链）。
    pub fn texture_memory_bytes(&self) -> u64 {
        self.meshes.iter().map(GpuMesh::texture_bytes).sum()
    }

    /// 其中有多少张贴图走了块压缩（BC1）。设备不支持 BC 时恒为 0。
    pub fn compressed_texture_count(&self) -> usize {
        self.meshes.iter().map(GpuMesh::compressed_textures).sum()
    }

    /// 第一份资源的骨骼数；骨骼是每个资源一份的。
    pub fn bone_count(&self) -> usize {
        self.meshes.first().map(GpuMesh::bone_count).unwrap_or(0)
    }

    /// 给第一个实例挂动画，兼容单模型场景的旧调用方式。
    pub fn set_animation(&mut self, clip: AnimationClip) {
        if let Some(instance) = self.instances.first_mut() {
            instance.set_animation(Some(clip));
        }
    }

    /// 结尾策略：`Loop`（默认）循环，`Once` 停在末帧。
    pub fn set_animation_loop(&mut self, loop_mode: LoopMode) {
        self.animation_loop = loop_mode;
    }

    pub fn animation_loop(&self) -> LoopMode {
        self.animation_loop
    }

    /// 开启左上角 FPS 叠加；`font_path` 可指定 OpenType 字体文件。
    /// 返回 false 表示没有可用字体，此时不绘制文字。
    pub fn enable_fps_overlay(&mut self, font_path: Option<&Path>) -> bool {
        let overlay = FpsOverlay::new(
            self.gpu.device(),
            self.gpu.queue(),
            self.target.format,
            (self.target.width, self.target.height),
            self.target.samples,
            font_path,
        );
        let enabled = overlay.enabled();
        self.fps_overlay = Some(overlay);
        enabled
    }

    pub fn fps(&self) -> Option<f32> {
        self.fps_overlay.as_ref().and_then(FpsOverlay::fps)
    }

    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.camera.orbit(dx, dy);
    }

    pub fn pan(&mut self, dx: f32, dy: f32) {
        self.camera.pan(dx, dy);
    }

    pub fn zoom(&mut self, notches: f32) {
        self.camera.zoom(notches);
    }

    pub fn reset_camera(&mut self) {
        self.camera.reset();
    }

    pub fn camera(&self) -> &OrbitCamera {
        &self.camera
    }

    /// 手动把一个姿态套到第一个实例上（动画之外的入口）。
    ///
    /// 想控制别的实例用 [`Self::set_instance_animation`] 或直接给该实例建动画。
    pub fn set_pose(&mut self, pose: &Pose) {
        let Some(instance) = self.instances.first() else {
            return;
        };
        let Some(resource) = self.meshes.get(instance.mesh()) else {
            return;
        };
        instance.apply_pose(self.gpu.queue(), resource.bones(), pose);
    }

    /// 应用层叠加器初始化时所需的只读设备上下文。
    pub fn gpu(&self) -> &GpuContext {
        &self.gpu
    }

    pub fn target_format(&self) -> wgpu::TextureFormat {
        self.target.format
    }

    pub fn target_size(&self) -> (u32, u32) {
        (self.target.width, self.target.height)
    }

    pub fn sample_count(&self) -> u32 {
        self.target.samples
    }

    pub fn gpu_timing_supported(&self) -> bool {
        self.gpu_timer.is_some()
    }

    pub fn instance(&self) -> &wgpu::Instance {
        self.gpu.instance()
    }

    /// 设置色调映射曲线与曝光。下一帧生效；不会重建管线。
    pub fn set_tonemap(&mut self, tonemap: Tonemap) {
        self.tonemap = tonemap;
        self.tonemap_pass.write(self.gpu.queue(), tonemap);
    }

    pub fn tonemap(&self) -> Tonemap {
        self.tonemap
    }
}
