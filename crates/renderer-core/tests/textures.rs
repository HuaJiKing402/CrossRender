//! 贴图装载的内核自验收：mip 链层数、BC1 压缩与否、失败兜底、显存账。
//!
//! 这里看的是"上传到 GPU 上的那张纹理长什么样"，不是 CPU 侧中间数据：
//! `TextureTable::load` 会把解码/mip/BC1 编码并行丢给后台线程，主线程只上传，
//! 所以断言落在 `TextureSlot::texture` 的格式、尺寸与 mip 层数上。

use std::path::{Path, PathBuf};

use renderer_core::{
    backend,
    model::{texture::TextureTable, Mesh},
    Renderer, ShadingRegistry,
};

fn scratch_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("cross-render-{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

/// 写一张测试贴图：横向灰度渐变（`alpha` 为 None 时全不透明）。
fn write_png(dir: &Path, name: &str, width: u32, height: u32, alpha: Option<u8>) {
    let mut image = image::RgbaImage::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let value = (x * 255 / width.max(1)) as u8;
            image.put_pixel(
                x,
                y,
                image::Rgba([value, value, value, alpha.unwrap_or(255)]),
            );
        }
    }
    image
        .save(dir.join(name))
        .unwrap_or_else(|error| panic!("failed to write {name}: {error:#}"));
}

fn headless() -> Renderer {
    let mesh = Mesh::triangle();
    pollster::block_on(Renderer::new_headless(
        backend::create_instance(),
        (64, 64),
        backend::BACKENDS,
        mesh,
        Path::new("."),
        ShadingRegistry::with_builtin(),
    ))
    .unwrap_or_else(|error| panic!("headless renderer failed: {error:#}"))
}

#[test]
fn textures_get_mip_chains_compression_and_fallbacks() {
    let dir = scratch_dir("textures");
    write_png(&dir, "opaque64.png", 64, 64, None);
    write_png(&dir, "alpha8.png", 8, 8, Some(69));
    write_png(&dir, "wide12.png", 12, 8, None);
    write_png(&dir, "odd10.png", 10, 6, None);
    // 不写 missing.png：验证缺文件走白色兜底。

    let renderer = headless();
    let paths: Vec<String> = [
        "opaque64.png",
        "alpha8.png",
        "wide12.png",
        "odd10.png",
        "missing.png",
    ]
    .iter()
    .map(|name| name.to_string())
    .collect();
    let table = TextureTable::load(
        renderer.gpu().device(),
        renderer.gpu().queue(),
        &dir,
        &paths,
    )
    .expect("texture table loads");

    assert_eq!(table.diffuse().len(), paths.len(), "每一条路径都要有一个槽");

    let bc = renderer
        .gpu()
        .features()
        .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);

    // 64×64 不透明：BC 可用时走 BC1，mip 链 64→32→16→8→4 共 5 层
    // （BC1 只能缩到 4 的整数倍，4×4 之后就到顶）。
    let opaque = &table.diffuse()[0];
    assert_eq!(opaque.texture.width(), 64);
    if bc {
        assert_eq!(
            opaque.texture.format(),
            wgpu::TextureFormat::Bc1RgbaUnormSrgb,
            "不透明且 4 对齐的贴图应走 BC1"
        );
        assert_eq!(opaque.texture.mip_level_count(), 5);
    } else {
        assert_eq!(
            opaque.texture.format(),
            wgpu::TextureFormat::Rgba8UnormSrgb,
            "设备没有 BC 时退回 RGBA8"
        );
        assert_eq!(
            opaque.texture.mip_level_count(),
            7,
            "64×64 缩到 1×1 共 7 层"
        );
    }

    // 带 alpha 的贴图不进 BC1：1 位 alpha 会把半透明边切硬。
    let alpha = &table.diffuse()[1];
    assert_eq!(alpha.texture.format(), wgpu::TextureFormat::Rgba8UnormSrgb);
    assert_eq!(alpha.alpha_max, 69);
    assert_eq!(alpha.texture.mip_level_count(), 4, "8×8 缩到 1×1 共 4 层");

    // 12×8：BC 下只能有一层（12→6 不是 4 的倍数）；不压缩时是 4 层。
    let wide = &table.diffuse()[2];
    if bc {
        assert_eq!(wide.texture.mip_level_count(), 1);
    } else {
        assert_eq!(wide.texture.mip_level_count(), 4);
    }

    // 10×6 不是 4 的倍数，无论有没有 BC 都是 RGBA8 + 完整 mip 链。
    let odd = &table.diffuse()[3];
    assert_eq!(odd.texture.format(), wgpu::TextureFormat::Rgba8UnormSrgb);
    assert_eq!(odd.texture.mip_level_count(), 4);

    // 缺文件：1×1 白色兜底，不是 0 层、也不是空槽。
    let missing = &table.diffuse()[4];
    assert_eq!((missing.texture.width(), missing.texture.height()), (1, 1));
    assert_eq!(missing.alpha_max, 255);

    assert!(table.memory_bytes() > 0);
    if bc {
        assert_eq!(table.compressed_count(), 2, "opaque64 与 wide12 走 BC1");
    } else {
        assert_eq!(table.compressed_count(), 0);
    }

    let _ = std::fs::remove_dir_all(&dir);
}
