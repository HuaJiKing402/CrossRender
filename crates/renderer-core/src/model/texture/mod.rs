use std::path::Path;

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
mod mips;
mod upload;

pub use mips::{generate_mip_chain, mip_level_count, MipLevel};
pub use upload::{bc1_available, create_compressed_texture_with_mips, create_texture_with_mips};
use upload::{load_textures, texture_bytes};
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
}
