// 色调映射：把 HDR 场景（可超过 1 的辐射值）压到显示范围，并落到 sRGB 目标。
//
// 三个模式共用一张全屏三角形：`None` 只做曝光 + 截断（画面与"直接画到 8 位
// sRGB 目标"等价），`Reinhard` 单调压暗高光，`ACES` 走 Narkowicz 的拟合曲线。
// 输出目标是 sRGB 格式，线性→sRGB 的编码由硬件完成，所以这里给的是线性值。

@group(0) @binding(0) var source_texture: texture_2d<f32>;
@group(0) @binding(1) var source_sampler: sampler;
@group(0) @binding(2) var<uniform> params: vec4<f32>;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let position = positions[vertex_index];
    var output: VertexOutput;
    output.position = vec4<f32>(position, 0.0, 1.0);
    output.uv = vec2<f32>(position.x * 0.5 + 0.5, 0.5 - position.y * 0.5);
    return output;
}

// 单参数 Reinhard：x / (1 + x)。保序、不过曝，但整体会显得发灰。
fn reinhard(color: vec3<f32>) -> vec3<f32> {
    return color / (vec3<f32>(1.0) + color);
}

// Narkowicz 2015 的 ACES 拟合：高光滚降更陡，暗部会被抬起一点。
fn aces(color: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((color * (a * color + b)) / (color * (c * color + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    var color = textureSample(source_texture, source_sampler, input.uv).rgb;
    color = max(color * params.x, vec3<f32>(0.0));

    // 模式编号以浮点传进来，取整后比较：0 = None，1 = Reinhard，2 = ACES。
    let mode = i32(params.y);
    if mode == 1 {
        color = reinhard(color);
    } else if mode == 2 {
        color = aces(color);
    } else {
        color = clamp(color, vec3<f32>(0.0), vec3<f32>(1.0));
    }

    return vec4<f32>(color, 1.0);
}
