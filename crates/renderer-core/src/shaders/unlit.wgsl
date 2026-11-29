struct Uniforms {
    mvp: mat4x4<f32>,
    model: mat4x4<f32>,
    camera_position: vec4<f32>,
    view_rotation: mat4x4<f32>,
    // 主光的光源视图投影；unlit 不读它。
    light_view_projection: mat4x4<f32>,
    // 与其它着色后端共用的 uniform 布局；unlit 不读取光照。
    light_directions: array<vec4<f32>, 4>,
    light_colors: array<vec4<f32>, 4>,
    light_count: vec4<u32>,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> bone_matrices: array<mat4x4<f32>>;

const INVALID_BONE_INDEX: u32 = 4294967295u;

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
};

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
    var output: VertexOutput;
    output.clip_position = uniforms.mvp * skinned;
    output.normal = safe_normalize((uniforms.model * vec4<f32>(input.normal, 0.0)).xyz);
    output.color = input.color;
    output.uv = input.uv;
    return output;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let texel = textureSample(diffuse_texture, diffuse_sampler, input.uv);
    let alpha = material.diffuse.a * texel.a;
    if (alpha < material.params.w) {
        discard;
    }
    // 无光照：贴图 × 顶点色 × 材质漫反射，不参与光照计算。
    let color = input.color * texel.rgb * material.diffuse.rgb;
    return vec4<f32>(color, alpha);
}
