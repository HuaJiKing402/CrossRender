use std::path::{Path, PathBuf};

use anyhow::Result;
use wgpu::{Device, Queue, Texture, TextureView};

/// 已上传到 GPU 的材质贴图。
pub struct TextureSlot {
    pub label: String,
    pub texture: Texture,
    pub view: TextureView,
    /// 贴图 alpha 通道的最大值；用于区分“整体半透明”和“局部镂空”。
    pub alpha_max: u8,
    /// 渐变排布；被后端当渐变查找表用时决定采样轴与方向。
    pub gradient: GradientSampling,
}

/// 渐变图的排布。
///
/// 有些渐变图横向、有些纵向，亮端可能在首端也可能在末端。
/// 采样轴和方向必须按图像实际内容决定，不能一概用 `(shade, 0.5)`。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GradientSampling {
    /// true = 渐变沿 Y（纵向排布），false = 沿 X。
    pub vertical: bool,
    /// true = 坐标 0 那头是亮端，采样时需要反向（用 `1 - shade`）。
    pub flip: bool,
}

impl GradientSampling {
    /// 打包成给 shader 的编码：0 横向、1 纵向、2 纵向+反向、3 横向+反向。
    pub fn code(self) -> f32 {
        match (self.vertical, self.flip) {
            (false, false) => 0.0,
            (true, false) => 1.0,
            (true, true) => 2.0,
            (false, true) => 3.0,
        }
    }
}

fn luminance(pixel: &[u8]) -> f32 {
    0.299 * pixel[0] as f32 + 0.587 * pixel[1] as f32 + 0.114 * pixel[2] as f32
}

/// 用 16×16 降采样网格比较两个方向的梯度强度，判断渐变轴与亮端位置。
pub fn detect_gradient(width: u32, height: u32, rgba: &[u8]) -> GradientSampling {
    const GRID: u32 = 16;
    if width < 2 || height < 2 {
        return GradientSampling::default();
    }
    let cols = GRID.min(width);
    let rows = GRID.min(height);
    let mut grid = vec![0.0f32; (cols * rows) as usize];
    for gy in 0..rows {
        for gx in 0..cols {
            let x = (gx * width / cols).min(width - 1);
            let y = (gy * height / rows).min(height - 1);
            let offset = ((y * width + x) * 4) as usize;
            if let Some(pixel) = rgba.get(offset..offset + 4) {
                grid[(gy * cols + gx) as usize] = luminance(pixel);
            }
        }
    }

    let mut gradient_x = 0.0f32;
    let mut gradient_y = 0.0f32;
    for gy in 0..rows {
        for gx in 0..cols {
            let here = grid[(gy * cols + gx) as usize];
            if gx + 1 < cols {
                gradient_x += (grid[(gy * cols + gx + 1) as usize] - here).abs();
            }
            if gy + 1 < rows {
                gradient_y += (grid[((gy + 1) * cols + gx) as usize] - here).abs();
            }
        }
    }
    if gradient_x + gradient_y <= 0.0 {
        return GradientSampling::default();
    }

    let vertical = gradient_y > gradient_x;
    let head = if vertical {
        let row = &grid[0..cols as usize];
        row.iter().sum::<f32>() / cols as f32
    } else {
        (0..rows).map(|gy| grid[(gy * cols) as usize]).sum::<f32>() / rows as f32
    };
    let tail = if vertical {
        let start = ((rows - 1) * cols) as usize;
        grid[start..start + cols as usize].iter().sum::<f32>() / cols as f32
    } else {
        (0..rows)
            .map(|gy| grid[(gy * cols + cols - 1) as usize])
            .sum::<f32>()
            / rows as f32
    };

    GradientSampling {
        vertical,
        // 首端更亮说明 `shade = 1` 应该落在坐标 0，采样时反向。
        flip: head > tail,
    }
}

/// 设备是否启用了 BC 块压缩。特性必须由 `GpuContext` 显式申请过，
/// 所以这里看的是 `device.features()`，不是适配器能力。
pub fn bc1_available(device: &Device) -> bool {
    device
        .features()
        .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
}

/// 把 RGBA 的 mip 链编码成 BC1 块；尺寸不合块要求时返回 `None`。
///
/// mip 链在 BC 下只能缩到"还是 4 的整数倍"的那一层，再往下就不建了——
/// 块压缩纹理的尺寸必须是块尺寸的整数倍，补边会改变 UV 取到的像素。
fn encode_bc1_chain(width: u32, height: u32, rgba: &[u8]) -> Option<Vec<super::bc1::Bc1Image>> {
    let levels = super::bc1::bc1_mip_level_count(width, height) as usize;
    if levels == 0 {
        return None;
    }
    let chain = generate_mip_chain(width, height, rgba);
    let mut blocks = Vec::with_capacity(levels);
    for mip in chain.iter().take(levels) {
        blocks.push(super::bc1::encode_bc1(mip.width, mip.height, &mip.rgba)?);
    }
    Some(blocks)
}

fn upload_bc1_chain(
    device: &Device,
    queue: &Queue,
    label: &str,
    width: u32,
    height: u32,
    blocks: &[super::bc1::Bc1Image],
) -> Texture {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: blocks.len() as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Bc1RgbaUnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (level, image) in blocks.iter().enumerate() {
        let row_bytes = image.blocks_x * super::bc1::BC1_BLOCK_BYTES as u32;
        let padded_row = row_bytes.div_ceil(256) * 256;
        let mut padded = vec![0u8; (padded_row * image.blocks_y) as usize];
        for block_row in 0..image.blocks_y {
            let source = (block_row * row_bytes) as usize;
            let destination = (block_row * padded_row) as usize;
            padded[destination..destination + row_bytes as usize]
                .copy_from_slice(&image.data[source..source + row_bytes as usize]);
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: level as u32,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &padded,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row),
                rows_per_image: Some(image.blocks_y),
            },
            wgpu::Extent3d {
                width: image.width,
                height: image.height,
                depth_or_array_layers: 1,
            },
        );
    }
    texture
}

/// 用 BC1 上传带 mip 链的贴图；尺寸不合块要求或压缩失败时返回 `None`。
pub fn create_compressed_texture_with_mips(
    device: &Device,
    queue: &Queue,
    label: &str,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Option<Texture> {
    let blocks = encode_bc1_chain(width, height, rgba)?;
    Some(upload_bc1_chain(
        device, queue, label, width, height, &blocks,
    ))
}

/// 这张贴图实际占用的显存字节数（含所有 mip 层，按块压缩规则算）。
pub(crate) fn texture_bytes(texture: &Texture) -> u64 {
    let format = texture.format();
    let block = format.block_copy_size(None).unwrap_or(4) as u64;
    let mut total = 0u64;
    let mut width = texture.width();
    let mut height = texture.height();
    for _ in 0..texture.mip_level_count() {
        let texels = if format.is_compressed() {
            (width.div_ceil(4) as u64) * (height.div_ceil(4) as u64) * block
        } else {
            width as u64 * height as u64 * block
        };
        total += texels;
        width = (width / 2).max(1);
        height = (height / 2).max(1);
    }
    total
}

fn padded_rgba(width: u32, height: u32, rgba: &[u8]) -> (Vec<u8>, u32) {
    let unpadded_row = width * 4;
    let row = (unpadded_row + 255) & !255;
    if row == unpadded_row {
        return (rgba.to_vec(), row);
    }
    let mut padded = vec![0u8; (row * height) as usize];
    for y in 0..height as usize {
        let src = y * unpadded_row as usize;
        let dst = y * row as usize;
        padded[dst..dst + unpadded_row as usize]
            .copy_from_slice(&rgba[src..src + unpadded_row as usize]);
    }
    (padded, row)
}

/// 把 RGBA 字节上传为一张 2D 贴图；供后端把自己的查找表/贴图装进 GPU。
pub fn create_texture_from_rgba(
    device: &Device,
    queue: &Queue,
    label: &str,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Texture {
    let (padded, bytes_per_row) = padded_rgba(width, height, rgba);
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &padded,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(bytes_per_row),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    texture
}

fn white_texture(device: &Device, queue: &Queue, label: &str) -> Texture {
    create_texture_from_rgba(device, queue, label, 1, 1, &[255, 255, 255, 255])
}

/// 一层 mip 的图像数据（RGBA8，行优先）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MipLevel {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// 一条完整的 mip 链包含多少层：从原图一直缩到 1×1。
pub fn mip_level_count(width: u32, height: u32) -> u32 {
    let longest = width.max(height).max(1);
    32 - longest.leading_zeros()
}

/// 生成 mip 链（第 0 层是原图）。
///
/// 缩采样在**线性空间**做：先把 sRGB 编码的通道解回线性、取 2×2 平均、
/// 再编码回去。直接在编码空间平均会让高对比边缘的 mip 偏暗（黑边发灰、
/// 亮边发黑），而这个引擎的贴图大多是 sRGB 的，所以值得多花这一步。
/// 奇数尺寸取到边缘像素为止，不越界回卷。
pub fn generate_mip_chain(width: u32, height: u32, rgba: &[u8]) -> Vec<MipLevel> {
    let levels = mip_level_count(width, height) as usize;
    let mut chain = Vec::with_capacity(levels);
    chain.push(MipLevel {
        width,
        height,
        rgba: rgba.to_vec(),
    });

    let decode = srgb_decode_lut();
    while chain.len() < levels {
        let previous = chain.last().expect("chain has the base level");
        if previous.width == 1 && previous.height == 1 {
            break;
        }
        let next_width = (previous.width / 2).max(1);
        let next_height = (previous.height / 2).max(1);
        let mut next = vec![0u8; (next_width * next_height * 4) as usize];
        for y in 0..next_height {
            for x in 0..next_width {
                let mut accum = [0.0f32; 4];
                for (dy, dx) in [(0u32, 0u32), (0, 1), (1, 0), (1, 1)] {
                    let sx = (x * 2 + dx).min(previous.width - 1);
                    let sy = (y * 2 + dy).min(previous.height - 1);
                    let offset = ((sy * previous.width + sx) * 4) as usize;
                    accum[0] += decode[previous.rgba[offset] as usize];
                    accum[1] += decode[previous.rgba[offset + 1] as usize];
                    accum[2] += decode[previous.rgba[offset + 2] as usize];
                    // alpha 本来就是线性的，不做 sRGB 往返。
                    accum[3] += previous.rgba[offset + 3] as f32 / 255.0;
                }
                let linear = [accum[0] / 4.0, accum[1] / 4.0, accum[2] / 4.0];
                let destination = ((y * next_width + x) * 4) as usize;
                for channel in 0..3 {
                    next[destination + channel] = srgb_encode(linear[channel]);
                }
                next[destination + 3] = ((accum[3] / 4.0) * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
        chain.push(MipLevel {
            width: next_width,
            height: next_height,
            rgba: next,
        });
    }
    chain
}

fn srgb_decode_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    for (value, slot) in lut.iter_mut().enumerate() {
        let v = value as f32 / 255.0;
        *slot = if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        };
    }
    lut
}

fn srgb_encode(value: f32) -> u8 {
    // 线性 → sRGB 的编码是每条通道一次 powf，逐像素算会吃掉整个启动时间
    // （本机 41.8M 像素在 debug 下要 3 秒）。这里用一张 64K 项的表，误差上限
    // 约半级编码值，代价是一次 64 KiB 的常驻内存。
    static TABLE: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut table = vec![0u8; 65536];
        for (index, slot) in table.iter_mut().enumerate() {
            let v = index as f32 / 65535.0;
            let encoded = if v <= 0.003_130 {
                v * 12.92
            } else {
                1.055 * v.powf(1.0 / 2.4) - 0.055
            };
            *slot = (encoded * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        table
    });
    let index = ((value.clamp(0.0, 1.0) * 65535.0).round() as usize).min(65535);
    table[index]
}

/// 带 mip 链的贴图上传。漫反射这类需要按距离缩小的贴图走这里；
/// 渐变查找表必须用 [`create_texture_from_rgba`]（mip 会污染采样值）。
pub fn create_texture_with_mips(
    device: &Device,
    queue: &Queue,
    label: &str,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Texture {
    let chain = generate_mip_chain(width, height, rgba);
    upload_rgba_chain(device, queue, label, width, height, &chain)
}

fn upload_rgba_chain(
    device: &Device,
    queue: &Queue,
    label: &str,
    width: u32,
    height: u32,
    chain: &[MipLevel],
) -> Texture {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: chain.len() as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (level, mip) in chain.iter().enumerate() {
        let (padded, bytes_per_row) = padded_rgba(mip.width, mip.height, &mip.rgba);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: level as u32,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &padded,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(mip.height),
            },
            wgpu::Extent3d {
                width: mip.width,
                height: mip.height,
                depth_or_array_layers: 1,
            },
        );
    }
    texture
}

/// 一张贴图在 CPU 侧准备好的全部数据：跨线程可携带，只有 [`upload_prepared`] 碰 GPU。
pub(crate) struct PreparedTexture {
    label: String,
    width: u32,
    height: u32,
    alpha_max: u8,
    gradient: GradientSampling,
    mips: PreparedMips,
}

enum PreparedMips {
    Rgba(Vec<MipLevel>),
    Bc1(Vec<super::bc1::Bc1Image>),
}

impl PreparedTexture {
    /// 每层 mip 的宽高，只给测试与日志用。
    fn level_sizes(&self) -> Vec<(u32, u32)> {
        match &self.mips {
            PreparedMips::Rgba(chain) => chain.iter().map(|mip| (mip.width, mip.height)).collect(),
            PreparedMips::Bc1(blocks) => blocks
                .iter()
                .map(|block| (block.width, block.height))
                .collect(),
        }
    }
}

/// 解码 + 生成 mip + （条件满足时）BC1 编码。只读文件，不碰 GPU，
/// 所以可以整段丢给后台线程；`upload_prepared` 才回主线程做上传。
fn prepare_texture(label: String, full_path: &Path, use_bc: bool) -> Result<PreparedTexture> {
    let image = image::open(full_path)?;
    let rgba = image.to_rgba8();
    let (width, height) = (rgba.width(), rgba.height());
    let alpha_max = rgba.pixels().map(|pixel| pixel[3]).max().unwrap_or(255);
    let gradient = detect_gradient(width, height, rgba.as_raw());
    let raw = rgba.as_raw();
    let mips = if use_bc && alpha_max == 255 {
        match encode_bc1_chain(width, height, raw) {
            Some(blocks) => PreparedMips::Bc1(blocks),
            None => PreparedMips::Rgba(generate_mip_chain(width, height, raw)),
        }
    } else {
        PreparedMips::Rgba(generate_mip_chain(width, height, raw))
    };
    Ok(PreparedTexture {
        label,
        width,
        height,
        alpha_max,
        gradient,
        mips,
    })
}

fn upload_prepared(device: &Device, queue: &Queue, prepared: &PreparedTexture) -> Texture {
    match &prepared.mips {
        PreparedMips::Rgba(chain) => upload_rgba_chain(
            device,
            queue,
            &prepared.label,
            prepared.width,
            prepared.height,
            chain,
        ),
        PreparedMips::Bc1(blocks) => upload_bc1_chain(
            device,
            queue,
            &prepared.label,
            prepared.width,
            prepared.height,
            blocks,
        ),
    }
}

/// 路径相对模型所在目录；带 `\` 的写法统一成 `/` 再拼。
fn resolve_texture_path(base_dir: &Path, path: &str) -> PathBuf {
    let normalized = path.replace('\\', "/");
    let candidate = PathBuf::from(&normalized);
    if candidate.is_absolute() {
        candidate
    } else {
        base_dir.join(candidate)
    }
}

/// 按纹理表加载贴图；路径相对模型所在目录。
///
/// 解码、mip 生成、BC1 编码全是 CPU 活，按贴图并行丢给后台线程；主线程
/// 只做 `queue.write_texture`，算完一张传一张，不把整份贴图集攒在内存里。
/// 缺失或解码失败时回退为 1×1 白色贴图，不中断模型加载。
fn load_textures(
    device: &Device,
    queue: &Queue,
    base_dir: &Path,
    paths: &[String],
) -> Result<Vec<TextureSlot>> {
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    let use_bc = bc1_available(device);
    let workers = std::thread::available_parallelism()
        .map(|value| value.get())
        .unwrap_or(1)
        .min(paths.len())
        .max(1);
    log::debug!(
        "{workers} worker thread(s) preparing {} texture(s), BC1 {}",
        paths.len(),
        if use_bc { "on" } else { "off" }
    );

    let started = std::time::Instant::now();
    let mut slots: Vec<Option<TextureSlot>> = paths.iter().map(|_| None).collect();

    use std::sync::atomic::{AtomicUsize, Ordering};
    let next = AtomicUsize::new(0);
    let next = &next;
    std::thread::scope(|scope| {
        // 容量给到 2×线程数：算完的结果等着被上传，不会无限占内存。
        let channel = std::sync::mpsc::sync_channel::<(
            usize,
            PathBuf,
            std::time::Duration,
            anyhow::Result<PreparedTexture>,
        )>(workers * 2);
        let (sender, receiver) = channel;

        for _ in 0..workers {
            let sender = sender.clone();
            scope.spawn(move || loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                let Some(path) = paths.get(index) else { break };
                let full_path = resolve_texture_path(base_dir, path);
                let began = std::time::Instant::now();
                let prepared = prepare_texture(format!("texture-{index}"), &full_path, use_bc);
                let spent = began.elapsed();
                if sender.send((index, full_path, spent, prepared)).is_err() {
                    break;
                }
            });
        }
        drop(sender);

        while let Ok((index, full_path, spent, prepared)) = receiver.recv() {
            let (texture, alpha_max, gradient) = match prepared {
                Ok(prepared) => {
                    log::debug!(
                        "texture {} prepared in {:.0}ms ({} mip levels)",
                        full_path.display(),
                        spent.as_secs_f32() * 1000.0,
                        prepared.level_sizes().len()
                    );
                    let alpha_max = prepared.alpha_max;
                    let gradient = prepared.gradient;
                    (
                        upload_prepared(device, queue, &prepared),
                        alpha_max,
                        gradient,
                    )
                }
                Err(error) => {
                    log::warn!(
                        "texture {} not usable ({error:#}), using white fallback",
                        full_path.display()
                    );
                    (
                        white_texture(device, queue, &format!("texture-{index}-fallback")),
                        255,
                        GradientSampling::default(),
                    )
                }
            };
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            log::debug!(
                "texture {}: {:?} mips={} ({}×{}, alpha_max {})",
                paths[index],
                texture.format(),
                texture.mip_level_count(),
                texture.width(),
                texture.height(),
                alpha_max
            );
            slots[index] = Some(TextureSlot {
                label: paths[index].clone(),
                texture,
                view,
                alpha_max,
                gradient,
            });
        }
    });

    let loaded = slots.iter().flatten().count();
    log::info!(
        "{} texture(s) ready in {:.0}ms",
        loaded,
        started.elapsed().as_secs_f32() * 1000.0
    );
    Ok(slots.into_iter().flatten().collect())
}

/// 一个模型装载后留在 GPU 上的全部贴图。
///
/// 漫反射贴图是内核关心的通用数据；着色模型专用的查找表（渐变 / 球面之类）
/// 由各自后端在 `material_bind_group` 里自行准备，内核不替它们存放。
pub struct TextureTable {
    diffuse: Vec<TextureSlot>,
    white: TextureSlot,
}

impl TextureTable {
    /// 装载模型贴图与白色兜底。
    pub fn load(device: &Device, queue: &Queue, base_dir: &Path, paths: &[String]) -> Result<Self> {
        let diffuse = load_textures(device, queue, base_dir, paths)?;
        let white = slot_from_texture(
            "white-fallback".into(),
            white_texture(device, queue, "white-fallback"),
            255,
            GradientSampling::default(),
        );
        Ok(Self { diffuse, white })
    }

    /// 模型自带的贴图表。
    pub fn diffuse(&self) -> &[TextureSlot] {
        &self.diffuse
    }

    pub fn diffuse_slot(&self, index: usize) -> Option<&TextureSlot> {
        self.diffuse.get(index)
    }

    /// 白色 1×1 贴图：采样得 1.0，用来表示"这一路不需要贴图"。
    pub fn white_view(&self) -> &TextureView {
        &self.white.view
    }

    /// 全部贴图占用的显存字节数（含 mip 层；块压缩按块大小算）。
    pub fn memory_bytes(&self) -> u64 {
        self.diffuse
            .iter()
            .chain(std::iter::once(&self.white))
            .map(|slot| texture_bytes(&slot.texture))
            .sum()
    }

    /// 其中有多少张走了块压缩。
    pub fn compressed_count(&self) -> usize {
        self.diffuse
            .iter()
            .filter(|slot| slot.texture.format().is_compressed())
            .count()
    }
}

fn slot_from_texture(
    label: String,
    texture: Texture,
    alpha_max: u8,
    gradient: GradientSampling,
) -> TextureSlot {
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    TextureSlot {
        label,
        texture,
        view,
        alpha_max,
        gradient,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 生成一张灰度渐变，用来验证轴与方向的检测。
    fn gradient(width: u32, height: u32, vertical: bool, bright_at_start: bool) -> Vec<u8> {
        let mut rgba = Vec::new();
        for y in 0..height {
            for x in 0..width {
                let t = if vertical {
                    y as f32 / (height - 1).max(1) as f32
                } else {
                    x as f32 / (width - 1).max(1) as f32
                };
                let value = if bright_at_start { 1.0 - t } else { t };
                let value = (value * 255.0) as u8;
                rgba.extend_from_slice(&[value, value, value, 255]);
            }
        }
        rgba
    }

    #[test]
    fn detects_vertical_gradient_with_bright_head() {
        // 纵向、顶部发白。
        let sampling = detect_gradient(16, 16, &gradient(16, 16, true, true));
        assert!(sampling.vertical);
        assert!(sampling.flip);
        assert_eq!(sampling.code(), 2.0);
    }

    #[test]
    fn detects_horizontal_gradient_with_dark_head() {
        // 横向、暗端在左的图应判为横向不反向（code 0）。
        let sampling = detect_gradient(16, 4, &gradient(16, 4, false, false));
        assert!(!sampling.vertical);
        assert!(!sampling.flip);
        assert_eq!(sampling.code(), 0.0);
    }

    #[test]
    fn flat_texture_keeps_default_sampling() {
        let flat = vec![255u8; 8 * 8 * 4];
        let sampling = detect_gradient(8, 8, &flat);
        assert_eq!(sampling, GradientSampling::default());
    }

    #[test]
    fn mip_level_count_follows_the_longest_side() {
        assert_eq!(mip_level_count(1, 1), 1);
        assert_eq!(mip_level_count(4, 4), 3);
        assert_eq!(mip_level_count(800, 800), 10);
        // 非正方形按长边走，短边到 1 之后不再缩。
        assert_eq!(mip_level_count(8, 2), 4);
    }

    #[test]
    fn mip_chain_walks_down_to_one_by_one() {
        let chain = generate_mip_chain(8, 4, &[128u8; 8 * 4 * 4]);
        assert_eq!(chain.len(), 4);
        assert_eq!(
            chain
                .iter()
                .map(|mip| (mip.width, mip.height))
                .collect::<Vec<_>>(),
            vec![(8, 4), (4, 2), (2, 1), (1, 1)]
        );
        for mip in &chain {
            assert_eq!(mip.rgba.len(), (mip.width * mip.height * 4) as usize);
        }
    }

    #[test]
    fn mip_averages_in_linear_space_not_encoded_space() {
        // 2×2：两黑两白。编码空间平均会得到 128（中灰），线性空间平均
        // 得到 0.5 的线性亮度，编码回 sRGB 是 188——这是 mip 不偏暗的判据。
        let rgba = vec![
            0, 0, 0, 255, 255, 255, 255, 255, 0, 0, 0, 255, 255, 255, 255, 255,
        ];
        let chain = generate_mip_chain(2, 2, &rgba);
        assert_eq!(chain.len(), 2);
        let mip = &chain[1];
        assert_eq!((mip.width, mip.height), (1, 1));
        assert!(
            (mip.rgba[0] as i32 - 188).abs() <= 1,
            "expected 188 (sRGB of 0.5 linear), got {}",
            mip.rgba[0]
        );
        assert_eq!(mip.rgba[3], 255);
    }
}
