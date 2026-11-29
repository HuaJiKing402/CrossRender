// 内核的受光着色：半兰伯特 + 阴影图。
//
// 只做"能看见明暗、能看见影子"这一件事：不读 toon 色阶，不算高光，
// 不做逐灯衰减。它的用途是让内核自己就能验证 shadow map 生效，
// 真正的 toon 观感在 mmd 插件里。

struct Uniforms {
    mvp: mat4x4<f32>,
    model: mat4x4<f32>,
    camera_position: vec4<f32>,
    view_rotation: mat4x4<f32>,
    light_view_projection: mat4x4<f32>,
    light_directions: array<vec4<f32>, 4>,
    light_colors: array<vec4<f32>, 4>,
    light_count: vec4<u32>,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> bone_matrices: array<mat4x4<f32>>;

@group(2) @binding(0) var shadow_map: texture_depth_2d;
@group(2) @binding(1) var shadow_sampler: sampler_comparison;

const INVALID_BONE_INDEX: u32 = 4294967295u;
/// 环境光项：不随遮挡变化，否则背光与阴影会一起塌成黑色。
const AMBIENT: f32 = 0.25;

fn identity_matrix() -> mat4x4<f32> {
    return mat4x4<f32>(
        vec4<f32>(1.0, 0.0, 0.0, 0.0),
        vec4<f32>(0.0, 1.0, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, 1.0, 0.0),
        vec4<f32>(0.0, 0.0, 0.0, 1.0),
    );
}

fn bone_matrix(index: u32) -> mat4x4<f32> {
    if (index == INVALID_BONE_INDEX || index >= arrayLength(&bone_matrices)) {
        return identity_matrix();
    }
    return bone_matrices[index];
}

fn safe_normalize(v: vec3<f32>) -> vec3<f32> {
    let len = length(v);
    if (len < 1.0e-6) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    return v / len;
}

struct MaterialParams {
    diffuse: vec4<f32>,
    edge_color: vec4<f32>,
    params: vec4<f32>,
    ambient: vec4<f32>,
    specular: vec4<f32>,
};

@group(1) @binding(0) var<uniform> material: MaterialParams;
@group(1) @binding(1) var diffuse_texture: texture_2d<f32>;
@group(1) @binding(2) var diffuse_sampler: sampler;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) bone_indices: vec4<u32>,
    @location(5) bone_weights: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) color: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) world_position: vec3<f32>,
};

// 与 mmd 的 toon 用同一套约定：沿法线推出一个阴影图纹素，压住自遮挡条纹。
//
// 落在光源图之外的片元按完全受光处理：那片区域本来就没被阴影图覆盖，
// 按遮挡算会在场景边缘刷出一圈假的暗边。
fn shadow_visibility(world_position: vec3<f32>, normal: vec3<f32>) -> f32 {
    const SHADOW_SIZE: f32 = 1024.0;
    let world_per_texel = 2.0 / (abs(uniforms.light_view_projection[0].x) * SHADOW_SIZE);
    let offset_position = world_position + normal * world_per_texel * 1.5;
    let clip = uniforms.light_view_projection * vec4<f32>(offset_position, 1.0);
    if (clip.w <= 0.0) {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        return 1.0;
    }
    let bias = 0.0008;
    return textureSampleCompareLevel(shadow_map, shadow_sampler, uv, ndc.z - bias);
}

// uniform 数组不支持动态下标，四盏灯手写展开；count 之外的不参与。
fn light_contribution(normal: vec3<f32>, index: u32) -> vec3<f32> {
    let direction = safe_normalize(uniforms.light_directions[index].xyz);
    let amount = max(dot(normal, direction), 0.0);
    return uniforms.light_colors[index].rgb * amount;
}

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    let total = input.bone_weights.x + input.bone_weights.y + input.bone_weights.z + input.bone_weights.w;
    var skin = identity_matrix();
    if (total > 0.0001) {
        let w = input.bone_weights / total;
        skin = bone_matrix(input.bone_indices.x) * w.x
            + bone_matrix(input.bone_indices.y) * w.y
            + bone_matrix(input.bone_indices.z) * w.z
            + bone_matrix(input.bone_indices.w) * w.w;
    }
    let skinned = skin * vec4<f32>(input.position, 1.0);
    let world = uniforms.model * skinned;

    var output: VertexOutput;
    output.clip_position = uniforms.mvp * skinned;
    output.normal = safe_normalize((uniforms.model * vec4<f32>(input.normal, 0.0)).xyz);
    output.color = input.color;
    output.uv = input.uv;
    output.world_position = world.xyz;
    return output;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let texel = textureSample(diffuse_texture, diffuse_sampler, input.uv);
    let alpha = material.diffuse.a * texel.a;
    if (alpha < material.params.w) {
        discard;
    }

    let normal = safe_normalize(input.normal);
    let visibility = shadow_visibility(input.world_position, normal);

    let count = min(uniforms.light_count.x, 4u);
    var direct = vec3<f32>(0.0);
    if (count > 0u) {
        direct += light_contribution(normal, 0u);
    }
    if (count > 1u) {
        direct += light_contribution(normal, 1u);
    }
    if (count > 2u) {
        direct += light_contribution(normal, 2u);
    }
    if (count > 3u) {
        direct += light_contribution(normal, 3u);
    }

    // 阴影只减掉方向光，环境光保留：这样"影子"是灰的而不是纯黑，
    // 单一方向光也压不出第二个色阶。
    let base = input.color * texel.rgb * material.diffuse.rgb;
    let color = base * (vec3<f32>(AMBIENT) + direct * visibility);
    return vec4<f32>(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), alpha);
}
