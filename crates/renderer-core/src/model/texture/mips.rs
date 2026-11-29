//! mip 链：从第 0 层一路缩到 1×1，降采样在线性空间做。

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

#[cfg(test)]
mod tests {
    use super::*;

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
