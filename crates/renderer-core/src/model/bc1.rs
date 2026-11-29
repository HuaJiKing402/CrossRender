//! BC1（DXT1）编码器与解码器。
//!
//! 只做一件事：把 4×4 的 RGB 块压成 8 字节——两个 RGB565 端点 + 16 个 2 位下标。
//! 端点取块内每通道的 min/max（"range fit"），广泛使用、实现简单，代价是
//! 渐变上会有可见的分段；对 toon 这种大面积平涂的贴图影响很小。
//!
//! 解码器只给测试与误差统计用：GPU 那边由硬件解码，我们不需要它画图。

/// 一个 4×4 块的字节数。
pub const BC1_BLOCK_BYTES: usize = 8;
/// 块边长。
pub const BC1_BLOCK: u32 = 4;

/// 压缩结果：按 `blocks_x * blocks_y * 8` 字节排布（行优先，逐块）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bc1Image {
    pub width: u32,
    pub height: u32,
    pub blocks_x: u32,
    pub blocks_y: u32,
    pub data: Vec<u8>,
}

/// 尺寸能否用 BC1 表示：两个方向都必须是 4 的整数倍（且非零）。
///
/// WebGPU 要求块压缩纹理的尺寸是块尺寸的整数倍，所以非 4 倍数的贴图
/// （例如 800 缩到 25）会在 mip 链中途停下，不做补边。
pub fn bc1_supports(width: u32, height: u32) -> bool {
    width >= BC1_BLOCK
        && height >= BC1_BLOCK
        && width.is_multiple_of(BC1_BLOCK)
        && height.is_multiple_of(BC1_BLOCK)
}

/// 一段 mip 链里能用 BC1 表达的层数：从第 0 层开始逐层缩小，
/// 遇到不是 4 的整数倍或小于一个块就停。
pub fn bc1_mip_level_count(width: u32, height: u32) -> u32 {
    let mut levels = 0;
    let (mut width, mut height) = (width, height);
    while bc1_supports(width, height) {
        levels += 1;
        if width == BC1_BLOCK && height == BC1_BLOCK {
            break;
        }
        width = (width / 2).max(1);
        height = (height / 2).max(1);
    }
    levels
}

pub fn encode_bc1(width: u32, height: u32, rgba: &[u8]) -> Option<Bc1Image> {
    if !bc1_supports(width, height) || rgba.len() < (width * height * 4) as usize {
        return None;
    }
    let blocks_x = width / BC1_BLOCK;
    let blocks_y = height / BC1_BLOCK;
    let mut data = Vec::with_capacity((blocks_x * blocks_y) as usize * BC1_BLOCK_BYTES);

    for block_y in 0..blocks_y {
        for block_x in 0..blocks_x {
            let mut min = [255u8; 3];
            let mut max = [0u8; 3];
            let mut pixels = [[0u8; 3]; 16];
            for row in 0..BC1_BLOCK {
                for column in 0..BC1_BLOCK {
                    let x = block_x * BC1_BLOCK + column;
                    let y = block_y * BC1_BLOCK + row;
                    let offset = ((y * width + x) * 4) as usize;
                    let pixel = [rgba[offset], rgba[offset + 1], rgba[offset + 2]];
                    pixels[(row * BC1_BLOCK + column) as usize] = pixel;
                    for channel in 0..3 {
                        min[channel] = min[channel].min(pixel[channel]);
                        max[channel] = max[channel].max(pixel[channel]);
                    }
                }
            }

            let low = to_565(min);
            let high = to_565(max);
            // 四色模式下要求 c0 > c1；块内颜色完全相同时退化成三色模式也无所谓，
            // 因为所有下标都会指向同一个颜色。
            let (c0, c1) = if high > low { (high, low) } else { (low, high) };
            let palette = palette_of(c0, c1);

            let mut indices = 0u32;
            for (index, pixel) in pixels.iter().enumerate() {
                let choice = nearest(palette, pixel);
                indices |= (choice as u32) << (index * 2);
            }

            data.extend_from_slice(&c0.to_le_bytes());
            data.extend_from_slice(&c1.to_le_bytes());
            data.extend_from_slice(&indices.to_le_bytes());
        }
    }

    Some(Bc1Image {
        width,
        height,
        blocks_x,
        blocks_y,
        data,
    })
}

/// 解码回 RGBA（alpha 恒为 255）。只给测试与误差统计用。
pub fn decode_bc1(image: &Bc1Image) -> Vec<u8> {
    let mut rgba = vec![255u8; (image.width * image.height * 4) as usize];
    for block_y in 0..image.blocks_y {
        for block_x in 0..image.blocks_x {
            let offset = ((block_y * image.blocks_x + block_x) as usize) * BC1_BLOCK_BYTES;
            let c0 = u16::from_le_bytes([image.data[offset], image.data[offset + 1]]);
            let c1 = u16::from_le_bytes([image.data[offset + 2], image.data[offset + 3]]);
            let palette = palette_of(c0, c1);
            let indices = u32::from_le_bytes([
                image.data[offset + 4],
                image.data[offset + 5],
                image.data[offset + 6],
                image.data[offset + 7],
            ]);
            for row in 0..BC1_BLOCK {
                for column in 0..BC1_BLOCK {
                    let index = ((row * BC1_BLOCK + column) as usize).min(15);
                    let choice = ((indices >> (index * 2)) & 0b11) as usize;
                    let color = palette[choice];
                    let x = block_x * BC1_BLOCK + column;
                    let y = block_y * BC1_BLOCK + row;
                    let destination = ((y * image.width + x) * 4) as usize;
                    rgba[destination..destination + 3].copy_from_slice(&color);
                }
            }
        }
    }
    rgba
}

fn to_565(color: [u8; 3]) -> u16 {
    let r = (color[0] as u16 * 31 + 127) / 255;
    let g = (color[1] as u16 * 63 + 127) / 255;
    let b = (color[2] as u16 * 31 + 127) / 255;
    (r << 11) | (g << 5) | b
}

fn from_565(value: u16) -> [u8; 3] {
    let r = ((value >> 11) & 0x1f) as u32;
    let g = ((value >> 5) & 0x3f) as u32;
    let b = (value & 0x1f) as u32;
    [
        ((r * 255 + 15) / 31) as u8,
        ((g * 255 + 31) / 63) as u8,
        ((b * 255 + 15) / 31) as u8,
    ]
}

fn palette_of(c0: u16, c1: u16) -> [[u8; 3]; 4] {
    let a = from_565(c0);
    let b = from_565(c1);
    [a, b, blend(a, b, 1, 3), blend(a, b, 2, 3)]
}

fn blend(a: [u8; 3], b: [u8; 3], num: u32, den: u32) -> [u8; 3] {
    let mut out = [0u8; 3];
    for channel in 0..3 {
        out[channel] =
            (((a[channel] as u32) * (den - num) + (b[channel] as u32) * num) / den) as u8;
    }
    out
}

fn nearest(palette: [[u8; 3]; 4], pixel: &[u8; 3]) -> usize {
    let mut best = 0usize;
    let mut best_distance = u32::MAX;
    for (index, candidate) in palette.iter().enumerate() {
        let mut distance = 0u32;
        for channel in 0..3 {
            let delta = candidate[channel] as i32 - pixel[channel] as i32;
            distance += (delta * delta) as u32;
        }
        if distance < best_distance {
            best_distance = distance;
            best = index;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_blocks_of_four_are_expressible() {
        assert!(bc1_supports(4, 4));
        assert!(bc1_supports(512, 256));
        assert!(!bc1_supports(3, 4));
        assert!(!bc1_supports(25, 4));
    }

    #[test]
    fn mip_count_stops_before_a_partial_block() {
        // 800 → 400 → 200 → 100 → 50（50 不是 4 的倍数）→ 停在第 4 层。
        assert_eq!(bc1_mip_level_count(800, 800), 4);
        assert_eq!(
            bc1_mip_level_count(2048, 2048),
            1 + bc1_mip_level_count(1024, 1024)
        );
        assert_eq!(bc1_mip_level_count(8, 8), 2);
        assert_eq!(bc1_mip_level_count(1, 1), 0);
    }

    #[test]
    fn solid_block_survives_the_round_trip_exactly() {
        let rgba = [200u8, 40, 90, 255].repeat(16);
        let image = encode_bc1(4, 4, &rgba).expect("4x4 encodes");
        assert_eq!(image.data.len(), BC1_BLOCK_BYTES);
        let decoded = decode_bc1(&image);
        for pixel in decoded.as_chunks::<4>().0 {
            // 565 量化：200/255 落在 25/31，回读可能差 1~4 级。
            assert!(pixel[0].abs_diff(200) <= 4, "red drifted to {}", pixel[0]);
            assert!(pixel[1].abs_diff(40) <= 4);
            assert!(pixel[2].abs_diff(90) <= 4);
        }
    }

    #[test]
    fn block_count_and_size_match_the_layout() {
        let rgba = vec![128u8; 8 * 8 * 4];
        let image = encode_bc1(8, 8, &rgba).expect("8x8 encodes");
        assert_eq!((image.blocks_x, image.blocks_y), (2, 2));
        assert_eq!(image.data.len(), 4 * BC1_BLOCK_BYTES);
    }

    #[test]
    fn gradient_round_trip_stays_within_sixteen_levels() {
        // 4×4 横向渐变：这是 BC1 最不舒服的内容（只有两个端点可用）。
        let mut rgba = Vec::new();
        for _y in 0..4 {
            for x in 0..4 {
                let value = (x * 255 / 3) as u8;
                rgba.extend_from_slice(&[value, value, value, 255]);
            }
        }
        let image = encode_bc1(4, 4, &rgba).expect("encodes");
        let decoded = decode_bc1(&image);
        let mut worst = 0u8;
        for (index, pixel) in decoded.as_chunks::<4>().0.iter().enumerate() {
            worst = worst.max(pixel[0].abs_diff(rgba[index * 4]));
        }
        assert!(worst <= 16, "worst channel error {worst} exceeds 16");
    }
}
