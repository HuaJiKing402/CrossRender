//! MMD 的卡通着色后端与参数。
//!
//! 内核只提供着色扩展点；ramp / sphere / 内置 toon 图这些 MMD 约定都在这里，
//! 由 [ToonBackend] 实现 [ShadingBackend]，再经 [register] 挂进内核注册表。

use std::{
    any::Any,
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Mutex,
};

use renderer_core::model::{
    texture::{
        create_texture_from_rgba, detect_gradient, GradientSampling, TextureSlot, TextureTable,
    },
    MaterialProfile,
};
use renderer_core::shading::{
    build_material_bind_group, common_material_uniform, ShadingBackend, ShadingData,
    ShadingRegistry,
};
use wgpu::{BindGroup, BindGroupLayout, Device, Queue, Sampler};

/// 卡通着色参数。
///
/// 只说"用哪张 ramp、哪张环境球、怎么混合"，不说"这些索引是从模型的哪个字段
/// 读出来的"——MMD 的 `toon_reference` 这类约定由装载方翻译成这里的字段。
#[derive(Clone, Debug, Default)]
pub struct ToonParams {
    /// ramp 查找表；`None` 表示不压明暗（采样白色，乘上去等于不变）。
    pub ramp: Option<RampSlot>,
    /// 环境球贴图及其混合方式。
    pub sphere: Option<SphereMap>,
}

/// ramp 贴图在贴图表里的位置。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RampSlot {
    /// 模型自带贴图表里的第 n 张——有些模型直接拿漫反射图当 ramp。
    Diffuse(usize),
    /// 内置 ramp 表里的第 n 张。
    Builtin(usize),
}

/// 环境球贴图。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SphereMap {
    /// 模型自带贴图表里的索引。
    pub index: usize,
    pub mode: SphereMode,
}

/// 环境球混合方式。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SphereMode {
    /// 与当前颜色相乘。
    Multiply,
    /// 加到当前颜色上。
    Add,
}

impl SphereMode {
    /// 传给 shader 的编码：1 乘算、2 加算（与 wgsl 里的分支一致）。
    pub fn code(self) -> f32 {
        match self {
            SphereMode::Multiply => 1.0,
            SphereMode::Add => 2.0,
        }
    }
}

impl ShadingData for ToonParams {
    fn backend_name(&self) -> &'static str {
        "toon"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn clone_box(&self) -> Box<dyn ShadingData> {
        Box::new(self.clone())
    }
}

/// MMD 官方内置 toon01-toon10（32×32、24 位 BMP，取自 MMD 安装目录）。
///
/// 打包进二进制，避免运行时依赖 MMD 安装路径：官方 toon 不随模型分发，
/// 模型目录里通常找不到，之前正是因此回退到程序生成的假渐变。
const BUILTIN_TOON: [&[u8]; 10] = [
    include_bytes!("../assets/toon/toon01.bmp"),
    include_bytes!("../assets/toon/toon02.bmp"),
    include_bytes!("../assets/toon/toon03.bmp"),
    include_bytes!("../assets/toon/toon04.bmp"),
    include_bytes!("../assets/toon/toon05.bmp"),
    include_bytes!("../assets/toon/toon06.bmp"),
    include_bytes!("../assets/toon/toon07.bmp"),
    include_bytes!("../assets/toon/toon08.bmp"),
    include_bytes!("../assets/toon/toon09.bmp"),
    include_bytes!("../assets/toon/toon10.bmp"),
];

/// 内置 ramp 表的张数（MMD 的 toon01–toon10）。
pub const BUILTIN_RAMP_COUNT: usize = BUILTIN_TOON.len();

/// 官方 toon 的采样排布：纵向渐变、白色在上半（图像 y=0），暗端在下半。
///
/// 固定为 `vertical + flip`（编码 2），不做内容检测——官方图的轴和朝向是确定的，
/// 靠梯度猜反而会被 toon05/06 这类带横向变化的图带偏。
fn builtin_toon_sampling() -> GradientSampling {
    GradientSampling {
        vertical: true,
        flip: true,
    }
}

fn decode_builtin_toon(index: usize) -> Option<image::RgbaImage> {
    let bytes = BUILTIN_TOON.get(index)?;
    image::load_from_memory(bytes)
        .ok()
        .map(|image| image.to_rgba8())
}

fn builtin_toon_slot(device: &Device, queue: &Queue, index: usize) -> TextureSlot {
    // 解码失败时退到官方 toon01 的影色，至少不会再把阴影压成纯黑。
    let (width, height, rgba) = match decode_builtin_toon(index) {
        Some(image) => (image.width(), image.height(), image.into_raw()),
        None => (1, 1, vec![205u8, 205, 205, 255]),
    };
    let texture = create_texture_from_rgba(
        device,
        queue,
        &format!("builtin-toon-{}", index + 1),
        width,
        height,
        &rgba,
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    TextureSlot {
        label: format!("toon{:02}.bmp", index + 1),
        texture,
        view,
        alpha_max: 255,
        gradient: builtin_toon_sampling(),
    }
}

/// 扫描单个目录，按文件名归类 toon 候选；同名的多种扩展名取 rank 最小者。
fn scan_toon_dir(dir: &Path) -> HashMap<String, (u8, PathBuf)> {
    let mut candidates = HashMap::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(extension) = path
                .extension()
                .and_then(|value| value.to_str())
                .map(|value| value.to_ascii_lowercase())
            else {
                continue;
            };
            let rank = match extension.as_str() {
                "bmp" => 0,
                "png" => 1,
                "tga" => 2,
                "jpg" | "jpeg" => 3,
                _ => continue,
            };
            let Some(stem) = path
                .file_stem()
                .and_then(|value| value.to_str())
                .map(|value| value.to_ascii_lowercase())
            else {
                continue;
            };
            candidates
                .entry(stem)
                .and_modify(|(current, stored_path)| {
                    if rank < *current {
                        *current = rank;
                        *stored_path = path.clone();
                    }
                })
                .or_insert((rank, path));
        }
    }
    candidates
}

/// toon 贴图的搜索目录，按优先级排列：
/// 1. 环境变量 `MMD_TOON_DIR`（可直接指向 MMD 安装目录，最贴近原生）
/// 2. 模型所在目录
fn toon_search_dirs(base_dir: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(dir) = std::env::var_os("MMD_TOON_DIR") {
        if !dir.is_empty() {
            dirs.push(PathBuf::from(dir));
        }
    }
    dirs.push(base_dir.to_path_buf());
    dirs
}

/// 加载 toon01-toon10：外部文件优先，全部缺失时回退到打包的官方原图。
fn load_ramp_textures(device: &Device, queue: &Queue, base_dir: &Path) -> Vec<TextureSlot> {
    // 每个目录只扫一次，避免对每个候选名做 open 探测。
    let scans: Vec<HashMap<String, (u8, PathBuf)>> = toon_search_dirs(base_dir)
        .iter()
        .map(|dir| scan_toon_dir(dir))
        .collect();

    (0..10)
        .map(|index| {
            for candidates in &scans {
                for stem in [
                    format!("toon{:02}", index + 1),
                    format!("toon{}", index + 1),
                ] {
                    let Some((_, path)) = candidates.get(&stem) else {
                        continue;
                    };
                    let Ok(image) = image::open(path) else {
                        continue;
                    };
                    let rgba = image.to_rgba8();
                    let alpha_max = rgba.pixels().map(|pixel| pixel[3]).max().unwrap_or(255);
                    let gradient = detect_gradient(rgba.width(), rgba.height(), rgba.as_raw());
                    let texture = create_texture_from_rgba(
                        device,
                        queue,
                        &format!("toon-texture-{}", index + 1),
                        rgba.width(),
                        rgba.height(),
                        rgba.as_raw(),
                    );
                    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                    return TextureSlot {
                        label: format!("toon{:02}", index + 1),
                        texture,
                        view,
                        alpha_max,
                        gradient,
                    };
                }
            }
            builtin_toon_slot(device, queue, index)
        })
        .collect()
}

/// 卡通着色后端：懒加载内置 ramp，按材质构建 toon 绑定。
pub struct ToonBackend {
    ramps: Mutex<Option<Vec<TextureSlot>>>,
}

impl ToonBackend {
    pub fn new() -> Self {
        Self {
            ramps: Mutex::new(None),
        }
    }
}

impl Default for ToonBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl ShadingBackend for ToonBackend {
    fn name(&self) -> &'static str {
        "toon"
    }

    fn shader(&self) -> &'static str {
        include_str!("toon.wgsl")
    }

    fn material_bind_group(
        &self,
        device: &Device,
        queue: &Queue,
        layout: &BindGroupLayout,
        material: &MaterialProfile,
        shading: &dyn ShadingData,
        textures: &TextureTable,
        diffuse_sampler: &Sampler,
        shading_sampler: &Sampler,
        base_dir: &Path,
        transparent: bool,
    ) -> BindGroup {
        let toon = shading
            .as_any()
            .downcast_ref::<ToonParams>()
            .expect("shading backend/data mismatch");
        let mut uniform = common_material_uniform(material, transparent);
        uniform.ambient = [
            material.ambient[0],
            material.ambient[1],
            material.ambient[2],
            0.0,
        ];
        uniform.specular = [
            material.specular[0],
            material.specular[1],
            material.specular[2],
            material.specular_strength,
        ];
        let diffuse_view = material
            .texture_index
            .and_then(|index| textures.diffuse_slot(index))
            .map(|slot| &slot.view)
            .unwrap_or_else(|| textures.white_view());

        // 内置 ramp 表只在第一次需要时加载，之后整份复用。
        let mut cache = self.ramps.lock().expect("toon ramp cache poisoned");
        if cache.is_none() {
            *cache = Some(load_ramp_textures(device, queue, base_dir));
        }
        let ramps = cache.as_ref().expect("toon ramps initialized");

        let mut ramp_view = textures.white_view().clone();
        let mut sphere_view = textures.white_view().clone();
        if let Some(ramp) = toon.ramp {
            match ramp {
                RampSlot::Diffuse(index) => {
                    if let Some(slot) = textures.diffuse_slot(index) {
                        ramp_view = slot.view.clone();
                        uniform.ambient[3] = slot.gradient.code();
                    }
                }
                RampSlot::Builtin(index) => {
                    if let Some(slot) = ramps.get(index).or_else(|| ramps.first()) {
                        ramp_view = slot.view.clone();
                        uniform.ambient[3] = slot.gradient.code();
                    }
                }
            }
        }
        if let Some(sphere) = toon.sphere {
            if let Some(slot) = textures.diffuse_slot(sphere.index) {
                sphere_view = slot.view.clone();
                uniform.params[1] = sphere.mode.code();
                uniform.params[2] = 1.0;
            }
        }

        build_material_bind_group(
            device,
            layout,
            &uniform,
            diffuse_view,
            diffuse_sampler,
            &ramp_view,
            &sphere_view,
            shading_sampler,
        )
    }
}

/// 把 toon 着色后端挂进内核注册表。
pub fn register(registry: &mut ShadingRegistry) {
    registry.register(Box::new(ToonBackend::new()));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_toon_decodes_official_images() {
        // 官方 toon01：32×32，影色 205 灰，顶部白色。
        let toon01 = decode_builtin_toon(0).expect("toon01 should decode");
        assert_eq!((toon01.width(), toon01.height()), (32, 32));
        let shadow = toon01.get_pixel(0, 31);
        assert_eq!([shadow[0], shadow[1], shadow[2]], [205, 205, 205]);
        let lit = toon01.get_pixel(0, 0);
        assert_eq!([lit[0], lit[1], lit[2]], [255, 255, 255]);

        // 官方 toon02 的影色是暖调的浅粉灰，不能是纯灰。
        let toon02 = decode_builtin_toon(1).expect("toon02 should decode");
        let shadow = toon02.get_pixel(0, 31);
        assert_eq!([shadow[0], shadow[1], shadow[2]], [245, 225, 225]);
        assert!(shadow[0] > shadow[2], "toon02 shadow should be warm-tinted");

        // 官方 toon07–10 几乎全白，等于无阴影。
        for index in 6..10 {
            let toon = decode_builtin_toon(index).expect("toon07..10 should decode");
            let min = toon.pixels().map(|pixel| pixel[0]).min().unwrap_or(0);
            assert_eq!(min, 255, "toon{:02} should be all white", index + 1);
        }
    }

    #[test]
    fn builtin_toon_uses_fixed_vertical_sampling() {
        let sampling = builtin_toon_sampling();
        assert!(sampling.vertical);
        assert!(sampling.flip);
        assert_eq!(sampling.code(), 2.0);
    }
}
