use std::path::Path;

use anyhow::{anyhow, Result};

use crate::{capture::FrameImage, renderer::Renderer, shadow::SHADOW_MAP_SIZE};

impl Renderer {
    /// 把离屏颜色目标读回 CPU，得到一帧 RGBA8 像素。
    ///
    /// 会阻塞等待 GPU 完成拷贝，只用于截图与测试，不要放进每帧循环。
    pub fn read_scene_rgba(&self) -> Result<FrameImage> {
        let width = self.target.width;
        let height = self.target.height;
        let unpadded_bytes_per_row = width * 4;
        // copy_texture_to_buffer 要求每行按 256 字节对齐，而画面宽度通常不是 64 的倍数，
        // 所以申请时按对齐后的行长算，读回后再把填充截掉。
        let padded_bytes_per_row = unpadded_bytes_per_row
            .div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;

        let readback = self.gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("scene readback"),
            size: (padded_bytes_per_row as u64) * (height as u64),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder =
            self.gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("scene readback encoder"),
                });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: self.present_target.texture(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.gpu.queue().submit(Some(encoder.finish()));

        let (sender, receiver) = std::sync::mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        self.gpu
            .device()
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| anyhow!("waiting for the scene readback failed: {error:?}"))?;
        receiver
            .recv()
            .map_err(|_| anyhow!("scene readback callback was dropped"))?
            .map_err(|error| anyhow!("scene readback mapping failed: {error:?}"))?;

        // surface 常见格式是 BGRA，纹理内存里也就是 BGRA；对外一律给 RGBA。
        let bgra = matches!(
            self.target.format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        let mut pixels = Vec::with_capacity((width as usize) * (height as usize) * 4);
        {
            let view = readback
                .slice(..)
                .get_mapped_range()
                .map_err(|error| anyhow!("failed to map the readback buffer: {error:?}"))?;
            for row in 0..height as usize {
                let start = row * padded_bytes_per_row as usize;
                let end = start + unpadded_bytes_per_row as usize;
                let source = &view[start..end];
                if bgra {
                    for pixel in source.as_chunks::<4>().0 {
                        pixels.extend_from_slice(&[pixel[2], pixel[1], pixel[0], pixel[3]]);
                    }
                } else {
                    pixels.extend_from_slice(source);
                }
            }
        }
        readback.unmap();

        Ok(FrameImage::new(width, height, pixels))
    }

    /// 回读 HDR 中间目标（行优先、RGBA 浮点）。
    ///
    /// 这是"进 tonemap 之前"的真实辐射值，`read_scene_rgba` 看到的是它映射之后的
    /// 8 位结果。两者一起用才能证明 HDR 中间目标确实保留了超过 1 的亮度。
    /// 会阻塞等 GPU，只给测试与调试用。
    pub fn read_hdr_rgba(&self) -> Result<Vec<[f32; 4]>> {
        let width = self.target.width;
        let height = self.target.height;
        let bytes_per_texel = 8;
        let unpadded_bytes_per_row = width * bytes_per_texel;
        let padded_bytes_per_row = unpadded_bytes_per_row
            .div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;

        let readback = self.gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("hdr readback"),
            size: (padded_bytes_per_row as u64) * (height as u64),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder =
            self.gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("hdr readback encoder"),
                });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: self.hdr_target.texture(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.gpu.queue().submit(Some(encoder.finish()));

        let (sender, receiver) = std::sync::mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        self.gpu
            .device()
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| anyhow!("waiting for the hdr readback failed: {error:?}"))?;
        receiver
            .recv()
            .map_err(|_| anyhow!("hdr readback callback was dropped"))?
            .map_err(|error| anyhow!("hdr readback mapping failed: {error:?}"))?;

        let mut pixels = Vec::with_capacity((width as usize) * (height as usize));
        {
            let view = readback
                .slice(..)
                .get_mapped_range()
                .map_err(|error| anyhow!("failed to map the hdr readback buffer: {error:?}"))?;
            for row in 0..height as usize {
                let start = row * padded_bytes_per_row as usize;
                let end = start + unpadded_bytes_per_row as usize;
                for texel in view[start..end].as_chunks::<8>().0 {
                    let mut channels = [0f32; 4];
                    for (index, channel) in channels.iter_mut().enumerate() {
                        let bits = u16::from_le_bytes([texel[index * 2], texel[index * 2 + 1]]);
                        *channel = half_to_f32(bits);
                    }
                    pixels.push(channels);
                }
            }
        }
        readback.unmap();

        Ok(pixels)
    }

    /// 回读阴影图的深度（0..1，行优先）。会阻塞等 GPU，只给测试与调试用。
    pub fn shadow_depth_pixels(&self) -> Result<Vec<f32>> {
        let size = SHADOW_MAP_SIZE;
        let bytes_per_row = size * 4;
        let readback = self.gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow readback"),
            size: (bytes_per_row * size) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder =
            self.gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("shadow readback encoder"),
                });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: self.shadow.texture(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(size),
                },
            },
            wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
        );
        self.gpu.queue().submit(Some(encoder.finish()));

        let (sender, receiver) = std::sync::mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        self.gpu
            .device()
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| anyhow!("waiting for the shadow readback failed: {error:?}"))?;
        receiver
            .recv()
            .map_err(|_| anyhow!("shadow readback callback was dropped"))?
            .map_err(|error| anyhow!("shadow readback mapping failed: {error:?}"))?;

        let mut depths = Vec::with_capacity((size * size) as usize);
        {
            let view = readback
                .slice(..)
                .get_mapped_range()
                .map_err(|error| anyhow!("failed to map the shadow readback: {error:?}"))?;
            for texel in view.as_chunks::<4>().0 {
                depths.push(f32::from_le_bytes([texel[0], texel[1], texel[2], texel[3]]));
            }
        }
        readback.unmap();

        Ok(depths)
    }

    /// 渲染一帧到离屏目标并写成 PNG。
    ///
    /// 走的是无头路径，不依赖窗口；输出与窗口里看到的一致（1:1 blit）。
    pub fn capture_png(&mut self, path: &Path) -> Result<()> {
        self.render_offscreen()?;
        let image = self.read_scene_rgba()?;
        image.save_png(path)
    }

    /// 测量一帧场景在 GPU 上的耗时。
    ///
    /// 现场渲染一帧并阻塞等待时间戳读回，属于按需测量，不要放进每帧循环。
    /// 返回 `Ok(None)` 表示这台设备的适配器不支持时间戳查询。
    pub fn measure_gpu_time(&mut self) -> Result<Option<std::time::Duration>> {
        if self.gpu_timer.is_none() {
            return Ok(None);
        }

        self.prepare_frame();
        let timer = self.gpu_timer.as_ref().expect("gpu timer checked above");
        let mut encoder =
            self.gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("gpu timer encoder"),
                });
        // 用编码器级时间戳把整段场景包起来：不依赖某个 render pass 的首尾，
        // 后面加 pass 或换帧结构都不用改这里。
        encoder.write_timestamp(&timer.query_set, 0);
        let fg = self.build_frame_graph(false)?;
        self.execute_frame_graph(&mut encoder, &fg, None, &mut None)?;
        encoder.write_timestamp(&timer.query_set, 1);
        encoder.resolve_query_set(&timer.query_set, 0..2, &timer.resolve, 0);
        encoder.copy_buffer_to_buffer(&timer.resolve, 0, &timer.readback, 0, 16);
        self.gpu.queue().submit(Some(encoder.finish()));

        let (sender, receiver) = std::sync::mpsc::channel();
        timer
            .readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        self.gpu
            .device()
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| anyhow!("waiting for the timestamps failed: {error:?}"))?;
        receiver
            .recv()
            .map_err(|_| anyhow!("timestamp readback callback was dropped"))?
            .map_err(|error| anyhow!("timestamp readback mapping failed: {error:?}"))?;

        let (begin, end) = {
            let view = timer
                .readback
                .slice(..)
                .get_mapped_range()
                .map_err(|error| anyhow!("failed to map the timestamp buffer: {error:?}"))?;
            let bytes: &[u8] = &view;
            let begin = u64::from_le_bytes(bytes[0..8].try_into().expect("8 bytes"));
            let end = u64::from_le_bytes(bytes[8..16].try_into().expect("8 bytes"));
            (begin, end)
        };
        timer.readback.unmap();

        // 有些驱动声称支持时间戳，实际写出来全是 0（本机的 RX 5700 XT 就是这样）。
        // 这种情况按"没有可用时钟"处理，绝不返回一个看起来正常的 0 ms。
        if begin == 0 && end == 0 {
            log::warn!("GPU timestamps read back as zero; the driver exposes no usable clock");
            return Ok(None);
        }

        // 时间戳是设备时钟的滴答数，乘上每滴答多少纳秒才是真实时间。
        let period_ns = f64::from(self.gpu.queue().get_timestamp_period());
        let elapsed_ns = end.saturating_sub(begin) as f64 * period_ns;
        Ok(Some(std::time::Duration::from_secs_f64(
            elapsed_ns / 1_000_000_000.0,
        )))
    }
}

/// 半精度浮点（IEEE 754 binary16）→ f32。
///
/// `Rgba16Float` 回读拿到的就是这些 16 位值；wgpu 没有现成的解码，这里手算。
/// 场景里不会出现低于 f16 最小正规数的值，所以次正规只做近似处理。
fn half_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exponent = ((bits >> 10) & 0x1f) as i32;
    let mantissa = (bits & 0x03ff) as f32;
    let value = if exponent == 0 {
        // 次正规与非零：按 2^-24 的步长解释。
        mantissa * 2f32.powi(-24)
    } else if exponent == 0x1f {
        if mantissa == 0.0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15)
    };
    if sign != 0 {
        -value
    } else {
        value
    }
}
