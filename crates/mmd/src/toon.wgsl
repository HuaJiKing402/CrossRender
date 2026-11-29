const MAX_LIGHTS: u32 = 4u;

struct Uniforms {
    mvp: mat4x4<f32>,
    model: mat4x4<f32>,
    camera_position: vec4<f32>,
    view_rotation: mat4x4<f32>,
    // 主光的光源视图投影，阴影采样用它把世界坐标投回光源空间。
    light_view_projection: mat4x4<f32>,
    // 每盏灯的方向（xyz），由 CPU 端归一化后写入。
    light_directions: array<vec4<f32>, 4>,
    // 每盏灯的颜色 × 强度（rgb）。
    light_colors: array<vec4<f32>, 4>,
    // x 是有效盏数。
    light_count: vec4<u32>,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> bone_matrices: array<mat4x4<f32>>;

// 主光的单级阴影图：比较采样，采样时直接拿参考深度和纹素比出可见性。
@group(2) @binding(0) var shadow_map: texture_depth_2d;
@group(2) @binding(1) var shadow_sampler: sampler_comparison;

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

// 把世界坐标投回光源空间，用比较采样取可见性。
//
// 落在光源图之外（或光源背后）的片元一律按完全受光处理：那条分支本来是
// 没被阴影图覆盖到的地方，按阴影处理会在场景边缘刷出一圈假的暗边。
fn shadow_visibility(world_position: vec3<f32>, normal: vec3<f32>) -> f32 {
    // 沿法线把取样点推出表面一个阴影图纹素：自遮挡条纹（acne）是深度图分辨率
    // 不够的必然产物，只靠深度常量偏移要做得很厚才能压住，那会把贴地的接触阴影
    // 一起吃掉。按纹素尺寸做正常偏移，代价几乎为零。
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
    // 偏移量对应阴影图渲染时的常量/斜率偏移；这两处要一起调，只改一边会重新出现条纹。
    let bias = 0.0008;
    return textureSampleCompareLevel(shadow_map, shadow_sampler, uv, ndc.z - bias);
}

@group(1) @binding(0) var<uniform> material: MaterialParams;
@group(1) @binding(1) var diffuse_texture: texture_2d<f32>;
@group(1) @binding(2) var diffuse_sampler: sampler;
@group(1) @binding(3) var toon_texture: texture_2d<f32>;
@group(1) @binding(4) var sphere_texture: texture_2d<f32>;
// toon 图与 sphere 图都必须 Clamp：它们是查找表/环境球，不是可平铺纹理。
@group(1) @binding(5) var ramp_sampler: sampler;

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
    let skin_normal = mat3x3<f32>(skin[0].xyz, skin[1].xyz, skin[2].xyz) * input.normal;

    var output: VertexOutput;
    output.clip_position = uniforms.mvp * skinned;
    output.normal = safe_normalize((uniforms.model * vec4<f32>(skin_normal, 0.0)).xyz);
    output.color = input.color;
    output.uv = input.uv;
    output.world_position = (uniforms.model * skinned).xyz;
    return output;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let normal = safe_normalize(input.normal);
    // 主光（第 0 盏）决定色阶轴与高光方向；其余灯只贡献颜色。
    let light_direction = safe_normalize(uniforms.light_directions[0].xyz);
    let view_direction = normalize(uniforms.camera_position.xyz - input.world_position);
    // 半兰伯特：把 dot 从 [-1,1] 映射到 [0,1]，让掠射面仍落在线性渐变里，
    // 而不是背光侧一律 clamp 到 0（那样整片背光会塌成同一个色阶）。
    let shade = clamp(dot(normal, light_direction) * 0.5 + 0.5, 0.0, 1.0);
    // 阴影只压暗"已经算出来的颜色"。不要把它乘进 shade：toon 图的亮端在不同
    // 材质上分别位于 v=0 / v=1（代码里有 1-shade 的分支），把取样坐标乘暗会在
    // 那些材质上反向变亮。这里给一个环境光下限，阴影区是压暗而不是纯黑。
    const SHADOW_FLOOR: f32 = 0.35;
    let shadow = mix(SHADOW_FLOOR, 1.0, shadow_visibility(input.world_position, normal));
    // toon 图的渐变轴与亮端位置由 CPU 端检测后编码进 ambient.w，
    // 不能一律按 (shade, 0.5) 采样，否则纵向 toon 图会被压成一条线。
    let toon_code = u32(material.ambient.w + 0.5);
    var toon_uv = vec2<f32>(shade, 0.5);
    if (toon_code == 1u) {
        toon_uv = vec2<f32>(0.5, shade);
    } else if (toon_code == 2u) {
        toon_uv = vec2<f32>(0.5, 1.0 - shade);
    } else if (toon_code == 3u) {
        toon_uv = vec2<f32>(1.0 - shade, 0.5);
    }
    // toon 图是明暗查找表：亮部是白色（×1 保持原色），暗部是影色（直接乘上去），
    // 色阶数量决定阴影是硬卡通还是渐变。用 Clamp 采样，避免两端颜色互相串。
    let toon = textureSample(toon_texture, ramp_sampler, toon_uv).rgb;
    let texel = textureSample(diffuse_texture, diffuse_sampler, input.uv);
    let alpha = material.diffuse.a * texel.a;
    if (alpha < material.params.w) {
        discard;
    }

    let count = min(uniforms.light_count.x, MAX_LIGHTS);
    // 逐盏叠颜色。这里手写展开而不用循环下标：uniform 数组用非常量下标
    // 在部分后端上会被拒，四盏上限写死反而更稳。
    var light_color = uniforms.light_colors[0].rgb;
    if (count > 1u) {
        light_color = light_color + uniforms.light_colors[1].rgb;
    }
    if (count > 2u) {
        light_color = light_color + uniforms.light_colors[2].rgb;
    }
    if (count > 3u) {
        light_color = light_color + uniforms.light_colors[3].rgb;
    }

    // MMD 的像素合成：贴图 × (diffuse × 光强 + ambient) × toon ramp。
    // diffuse 先乘方向光强度（原生默认约 0.6），再与 ambient 相加；
    // 少了光强这一项，diffuse(1.0) + ambient(0.5) 会超过 1，亮面被 clamp 削平、
    // toon 的阴影乘数也被顶到 1 附近，画面就成了一片死平。
    // shade (N·L) 只用于生成 ramp 采样坐标，不再单独乘 diffuse，否则暗部被压暗两次。
    let base = input.color * texel.rgb
        * (material.diffuse.rgb * light_color + material.ambient.rgb);
    var color = base * toon * shadow;
    // specular_strength 在 PMX 里是高光指数；0 表示关闭高光。
    // 直接 clamp 到 1 会把"关闭"变成一层铺满整个表面的宽高光，所以先门控。
    if (material.specular.w > 0.0) {
        let half_direction = normalize(light_direction + view_direction);
        let specular_exponent = clamp(material.specular.w, 1.0, 100.0);
        let highlight = pow(max(dot(normal, half_direction), 0.0), specular_exponent);
        // 高光同样受遮挡：阴影里还能反光会显得浮。
        color += material.specular.rgb * highlight * shadow;
    }

    let sphere_mode = u32(material.params.y);
    let sphere_enabled = material.params.z > 0.5;
    if (sphere_enabled && (sphere_mode == 1u || sphere_mode == 2u)) {
        // MMD 的 sphere map 约定在相机空间：先把法线转到视图空间，
        // 再用视线方向求反射。直接拿世界空间反射向量当 UV，模型一转取样区就跑偏。
        let normal_view = normalize((uniforms.view_rotation * vec4<f32>(normal, 0.0)).xyz);
        let reflection = reflect(vec3<f32>(0.0, 0.0, -1.0), normal_view);
        // 视图空间 +Y 向上，而 sphere 图的 v=0 在顶部，所以 y 取反。
        let sphere_uv = vec2<f32>(reflection.x * 0.5 + 0.5, 0.5 - reflection.y * 0.5);
        let sphere = textureSample(sphere_texture, ramp_sampler, sphere_uv).rgb;
        if (sphere_mode == 1u) {
            color = color * sphere;
        } else {
            color = color + sphere;
        }
    }
    // 高光与 sphere 加算都可能把颜色推出 [0,1]，统一在出口钳制。
    color = clamp(color, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(color, alpha);
}
