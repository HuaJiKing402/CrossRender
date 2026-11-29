//! 从文件到显存：解码结果的上传、BC1 压缩、并行装载与显存账。

use std::path::{Path, PathBuf};

use anyhow::Result;

use wgpu::{Device, Queue, Texture};

use crate::model::bc1;

use super::{
    detect_gradient,
    mips::{generate_mip_chain, MipLevel},
    padded_rgba, white_texture, GradientSampling, TextureSlot,
};

pub fn bc1_available(device: &Device) -> bool {
    device
        .features()
        .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
}

/// 把 RGBA 的 mip 链编码成 BC1 块；尺寸不合块要求时返回 `None`。
///
/// mip 链在 BC 下只能缩到"还是 4 的整数倍"的那一层，再往下就不建了——
/// 块压缩纹理的尺寸必须是块尺寸的整数倍，补边会改变 UV 取到的像素。
fn encode_bc1_chain(width: u32, height: u32, rgba: &[u8]) -> Option<Vec<bc1::Bc1Image>> {
    let levels = bc1::bc1_mip_level_count(width, height) as usize;
    if levels == 0 {
        return None;
    }
    let chain = generate_mip_chain(width, height, rgba);
    let mut blocks = Vec::with_capacity(levels);
    for mip in chain.iter().take(levels) {
        blocks.push(bc1::encode_bc1(mip.width, mip.height, &mip.rgba)?);
    }
    Some(blocks)
}

fn upload_bc1_chain(
    device: &Device,
    queue: &Queue,
    label: &str,
    width: u32,
    height: u32,
    blocks: &[bc1::Bc1Image],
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
        let row_bytes = image.blocks_x * bc1::BC1_BLOCK_BYTES as u32;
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
    Bc1(Vec<bc1::Bc1Image>),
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
pub(super) fn load_textures(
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
