use std::{borrow::Cow, collections::HashMap};

use wgpu::{
    BlendState, ColorWrites, CompareFunction, Face, PipelineLayout, RenderPipeline, ShaderModule,
    TextureFormat,
};

use crate::renderer_helpers::{depth_state, depth_state_with, vertex_layout};

const OUTLINE_SOURCE: &str = include_str!("shaders/outline.wgsl");
const DEPTH_SOURCE: &str = include_str!("shaders/depth.wgsl");

/// 着色器种类。主体颜色由着色后端按名提供；outline / depth 是内核固定的两条管线，
/// 但它们绑定的 group 1 材质布局随后端不同，所以也按后端名各建一条。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ShadingModel {
    /// 主体颜色：按着色后端名挑 WGSL。
    Surface(&'static str),
    /// 描边壳：内核 WGSL，材质布局用该后端的。
    Outline(&'static str),
    /// 深度预通道：内核 WGSL，材质布局用该后端的。
    Depth(&'static str),
}

impl ShadingModel {
    fn label(self) -> &'static str {
        match self {
            ShadingModel::Surface(name) => name,
            ShadingModel::Outline(_) => "outline",
            ShadingModel::Depth(_) => "depth",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum BlendMode {
    Opaque,
    AlphaBlend,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum DepthMode {
    /// 写深度，`Less`：深度预通道。
    WriteLess,
    /// 只测不写，`LessEqual`：几何深度已经由预通道写好。
    TestLessEqual,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum CullMode {
    None,
    Back,
    Front,
}

/// 一条管线的最小描述：所有固定功能状态都由它决定，因此可以按 key 缓存复用。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PipelineKey {
    pub shading: ShadingModel,
    pub blend: BlendMode,
    pub depth: DepthMode,
    pub cull: CullMode,
    pub color_write: bool,
}

impl PipelineKey {
    fn label(self) -> String {
        format!(
            "{}-{:?}-{:?}-{:?}{}",
            self.shading.label(),
            self.blend,
            self.depth,
            self.cull,
            if self.color_write { "" } else { "-nocolor" }
        )
    }
}

/// 管线缓存：着色器模块在这里持有，管线按 key 惰性构建且只构建一次。
pub(crate) struct PipelineCache {
    outline: ShaderModule,
    depth: ShaderModule,
    /// 主体着色模块按后端名索引，全部来自注册表。
    surface_modules: HashMap<&'static str, ShaderModule>,
    entries: HashMap<PipelineKey, RenderPipeline>,
}

impl PipelineCache {
    pub fn new(device: &wgpu::Device, registry: &crate::shading::ShadingRegistry) -> Self {
        let module = |label: &str, source: &'static str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
            })
        };
        let surface_modules = registry
            .iter()
            .map(|backend| (backend.name(), module(backend.name(), backend.shader())))
            .collect();
        Self {
            outline: module("outline.wgsl", OUTLINE_SOURCE),
            depth: module("depth.wgsl", DEPTH_SOURCE),
            surface_modules,
            entries: HashMap::new(),
        }
    }

    /// 保证某个 key 对应的管线存在，返回同一个 key 便于取用。
    /// 具体要哪些管线由 `pass::ScenePasses` 决定。
    pub fn ensure(
        &mut self,
        device: &wgpu::Device,
        layout: &PipelineLayout,
        format: TextureFormat,
        samples: u32,
        key: PipelineKey,
    ) -> PipelineKey {
        if !self.entries.contains_key(&key) {
            let pipeline = self.build(device, layout, format, samples, key);
            self.entries.insert(key, pipeline);
        }
        key
    }

    pub fn get(&self, key: PipelineKey) -> &RenderPipeline {
        self.entries
            .get(&key)
            .expect("pipeline must be ensured before use")
    }

    fn build(
        &self,
        device: &wgpu::Device,
        layout: &PipelineLayout,
        format: TextureFormat,
        samples: u32,
        key: PipelineKey,
    ) -> RenderPipeline {
        let module = match key.shading {
            ShadingModel::Surface(name) => self
                .surface_modules
                .get(name)
                .unwrap_or_else(|| panic!("surface shader module missing: {name}")),
            ShadingModel::Outline(_) => &self.outline,
            ShadingModel::Depth(_) => &self.depth,
        };
        let blend = match key.blend {
            BlendMode::Opaque => None,
            BlendMode::AlphaBlend => Some(BlendState::ALPHA_BLENDING),
        };
        // nocolor（深度预通道）是真·无颜色目标：帧图里它是纯深度节点，pass 不挂
        // 颜色附件，管线也不能声明颜色目标，否则 wgpu 校验附件格式不匹配。
        let targets: Vec<Option<wgpu::ColorTargetState>> = if key.color_write {
            vec![Some(wgpu::ColorTargetState {
                format,
                blend,
                write_mask: ColorWrites::ALL,
            })]
        } else {
            Vec::new()
        };
        let cull_mode = match key.cull {
            CullMode::None => None,
            CullMode::Back => Some(Face::Back),
            CullMode::Front => Some(Face::Front),
        };
        let depth_stencil = match key.depth {
            DepthMode::WriteLess => depth_state(true),
            DepthMode::TestLessEqual => depth_state_with(false, CompareFunction::LessEqual),
        };

        let label = format!("{} pipeline", key.label());
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label.as_str()),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some("vs_main"),
                buffers: &[Some(vertex_layout())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some("fs_main"),
                targets: &targets,
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode,
                ..Default::default()
            },
            depth_stencil: Some(depth_stencil),
            multisample: wgpu::MultisampleState {
                count: samples.max(1),
                ..Default::default()
            },
            multiview_mask: None,
            cache: None,
        })
    }
}
