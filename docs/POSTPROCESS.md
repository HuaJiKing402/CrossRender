# 后处理链设计方案（Post-Processing）

> 状态：**待评审**。承接 `RENDERGRAPH.md`，把后处理作为帧图的一等公民接入。
> 定位：这是「像」阶段的**行为变更刀**（画面会变），与零 diff 结构刀严格分离。
> 动机之一：当前标准帧的瞬态资源（depth/hdr/present）两两不可别名，Cut6 池化无显存收益；
> 后处理引入**半分辨率同格式中间图**后才有可别名对，池化届时才兑现价值。

---

## 0. 现状链路与插入点

当前一帧（窗口路径）：

```
shadow_cast → depth_prepass → outline → opaque → transparent(MSAA resolve)
            → tonemap(hdr→present, 唯一换值步) → blit(present→surface) → gui
```

后处理按「HDR 段 / LDR 段」插入，**不改动场景四节点与材质后端**：

```
… transparent ─(resolve)─► hdr
   ├─[HDR 段] bright → down×N → up×N → composite(hdr + bloom → hdr_post)
   └─► tonemap(hdr_post → present)                      ← 换值步后移，仍唯一
        ├─[LDR 段] fxaa / grading+LUT / vignette(present → present_post)
        └─► blit(present_post → surface) → gui
```

约束：
- **Bloom 必须在 HDR 段**（tonemap 前），否则高光已被压到 LDR，阈值失真。
- **FXAA / grading / vignette 在 LDR 段**（tonemap 后），作用于显示值。
- tonemap 仍是唯一「换显示值」步；HDR 段只做能量叠加，不改值域。
- GUI / FPS 位置不变（FPS 仍在 transparent 节点 resolve 前；gui 仍在 blit 后）。

---

## 1. 目标与非目标

### 目标
- 后处理 = **新增 Transient 资源 + Raster 节点（FullscreenTriangle / Custom stage）**，声明即接入，不改执行器与场景绘制。
- 半分辨率 `SizeSource::Window{scale}` 一等公民；ping-pong 中间图天然产生可别名对。
- 与材质 IR / 着色后端**正交**：后处理 shader 是内核全屏 WGSL，不走 per-material 布局，后端零改动。
- 空链 = 恒等：P0 基础设施落地后不挂任何效果时画面与现在逐像素一致（零 diff 门禁）。
- 每个效果单独成刀、单独基线、单独评审画面（行为变更不混进结构刀）。

### 非目标（本阶段不做）
- 不做 TAA 历史帧（需 `cross_frame` 生命周期标记，留到 AA 刀再定 FXAA vs TAA）。
- 不做 motion blur / DOF / SSR（需要 velocity / 深度重建，成本高，暂不排期）。
- 不做节点图后处理编辑器（效果链由声明固定，参数走 uniform）。
- 不改 MSAA 策略（仍 4x，bloom 读 resolve 后的单采样 hdr）。

---

## 2. 资源与节点声明（fluent，落地图表达）

```rust
// HDR 段（scale 跟随窗口）
let bright   = g.add_resource(ResourceDesc::window_color("bloom_bright", HDR, 0.5).clear_color(BLACK));
let down_i   = g.add_resource(ResourceDesc::window_color("bloom_down_i", HDR, 0.5 / 2^i)…);
let up_i     = …;
let bloom_top= g.add_resource(ResourceDesc::window_color("bloom_top", HDR, 0.5).clear_color(BLACK));
let hdr_post = g.add_resource(ResourceDesc::window_color("hdr_post", HDR, 1.0).clear_color(BLACK));

g.add_pass(PassNode::raster("bloom_bright").reads([hdr]).writes([bright])
    .color_attachment(bright, Clear(BLACK), Store, Never).stage(Custom("bloom_bright")));
// down / up 链：每级 reads 上一级、writes 本级，FullscreenTriangle
g.add_pass(PassNode::raster("bloom_composite").reads([hdr, bloom_top]).writes([hdr_post])
    .color_attachment(hdr_post, Clear(BLACK), Store, Never).stage(Custom("bloom_composite")));

// tonemap 改读 hdr_post（空链时 hdr_post == hdr 的恒等拷贝，或直接读 hdr，见 P0）
// LDR 段
let present_post = g.add_resource(ResourceDesc::window_color("present_post", surface_fmt, 1.0)…);
g.add_pass(PassNode::raster("fxaa").reads([present]).writes([present_post])
    .color_attachment(present_post, Clear(BLACK), Store, Never).stage(Custom("fxaa")));
// blit 改读 present_post
```

- 全屏 pass 复用现有 fullscreen-triangle 顶点路径（`draw(0..3)`，无顶点缓冲），
  片元采样输入纹理；每个效果一个内核 WGSL + 一个 uniform bind group。
- `Custom(&str)` stage 名 → 内核回调注册表（shadow/tonemap 同款机制），**后端不反向依赖图**。
- 空链（P0）：不声明 bright/down/up/composite/fxaa，tonemap 仍读 hdr、blit 仍读 present → 恒等。

---

## 3. 别名机会（让 Cut6 池化兑现）

| 资源对 | 格式/尺寸 | 生命周期 | 可别名 |
|---|---|---|---|
| depth ↔ hdr | 不同 / 重叠 | — | ✗（现状） |
| hdr ↔ present | 不同 / 重叠 | — | ✗（现状） |
| **bloom_bright ↔ bloom_top** | 同 HDR 半分辨率 | bright 早死 / top 晚活，不重叠 | ✓ |
| **down_i ↔ up_j（同尺寸异阶段）** | 同 HDR 同尺寸 | 不重叠者 | ✓ |
| hdr_post ↔ present | 不同格式 | — | ✗ |

> 半分辨率同格式中间图 + ping-pong 是别名池化的经典收益来源。
> 后处理落地后 `alias_slots` < 瞬态资源数，Cut6 的「显存下降断言」此时才可满足。
> **因此 Cut6 池化顺延到后处理链之后**（见 §5 路线）。

---

## 4. 与材质 IR / 后端 / MSAA 的正交性

- 材质 IR（Cut3）管「材质怎么参数化」；后端（Cut4）管「材质怎么绑、管线怎么建」；
  图管「画到哪、按什么顺序」；**后处理管「整帧画完之后怎么再加工」**。四层互不反向依赖。
- 后处理 shader 不读 material bind group，只读输入 RT + 自己的效果 uniform → 与 toon/unlit/lit 全部兼容。
- MSAA：bloom 读 `hdr` 的 **resolve 单采样视图**（§3.3 读看解析视图），不碰 MSAA 附件；
  composite 写 hdr_post 为单采样 HDR，tonemap 读它。无新增 MSAA 解析点。
- 深度：SSAO 若未来要做才读 scene_depth；本阶段 bloom/FXAA 不读深度。

---

## 5. 分阶段路线（每刀独立提交 + 验证）

| 刀 | 内容 | 门禁 | 行为变更 |
|---|---|---|---|
| **P0** | 后处理基础设施：`Custom` stage 回调注册表 + 半分辨率资源创建 + 全屏 pass 复用；**空链恒等** | 全量测试 + 黄金图/阿哈零 diff | 无 |
| **P1** | Bloom（bright 阈值 + dual-filter down×N + tent up×N + additive composite） | 新基线 + 画面评审 + resize 压力 | 有（HDR  glow） |
| **P2** | AA：FXAA（LDR 单 pass）；TAA 留待历史帧标记后再议 | 新基线 + 边缘画质评审 | 有 |
| **P3** | Grading/LUT + vignette（LDR 单 pass 合并） | 新基线 + 色彩评审 | 有 |
| **Cut6′** | 瞬态别名池化（此时有可别名对）+ 死 pass 剔除显式回归 | 零 diff（相对 P3 基线）+ **显存下降断言** + resize 压力 | 有（资源复用） |
| **Cut7** | 门禁脚本 / 文档 / 可选 serde + inspector | check.ps1 全绿 | 视情况 |

> P0 是结构刀（零 diff）；P1–P3 是行为刀（各自新基线，画面由你评审定稿）；
> Cut6′ 回到结构刀（相对 P3 基线零 diff + 显存断言）。顺序保证「先正确→再通用→再像→再省」。
> 用户工作区自有改动（docs / scene.rs 注释 / .idea）全程不卷入提交。

---

## 6. 风险与对策

| 风险 | 对策 |
|---|---|
| Bloom 阈值在 HDR 下过曝/欠曝 | bright 用 soft-knee 阈值；exposure 与 tonemap 解耦，参数 uniform 可调 |
| 半分辨率链边缘泄漏/闪烁 | dual-filter down + tent up（带宽受限、无双线性漏光）；clamp 采样边缘 |
| 空链不恒等（P0 破零 diff） | P0 不声明任何效果节点，tonemap/blit 读原资源；恒等由「不挂节点」保证而非 shader 恒等 |
| 后处理与 MSAA 解析顺序错乱 | bloom 只读 resolve 视图；composite/tonemap 单采样；编译期校验 samples 一致 |
| 行为变更混进结构刀 | P1–P3 各自新基线单独提交；结构刀（P0/Cut6′）只对既有基线零 diff |
| 效果参数散落 | 每效果一个 uniform struct + 默认值；inspector（Cut7）统一调参 |
| TAA 历史帧跨帧生命周期 | 本阶段不做；P2 先 FXAA，TAA 需 `cross_frame` 标记另行设计 |

---

## 7. 待拍板决策点

1. **效果优先级**：默认 Bloom → FXAA → Grading/LUT+vignette。是否调整顺序或增删（如先 SSAO）？
2. **Bloom 算法**：dual-filter down + tent up（推荐，带宽友好）vs 高斯 mip chain。认可推荐？
3. **AA 选型**：P2 先 FXAA（单 pass、无历史帧），TAA 延后。认可？
4. **P0 空链恒等**作为零 diff 门禁，是否认可此「结构/行为分离」切分？
5. **Cut6 池化顺延到 Cut6′**（后处理之后），是否同意此重排？
6. 文档落点 `docs/POSTPROCESS.md`（本文件），是否随 P0 一起提交？

> 认可后按 §5 逐刀推进；先 P0（零 diff 基础设施），再 P1 bloom 出画面给你评审。