@group(0) @binding(0) var ui_cache: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(idx & 1u) * 4 - 1);
    let y = f32(i32(idx >> 1u) * 4 - 1);
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = textureDimensions(ui_cache);
    let coord = clamp(vec2<i32>(pos.xy), vec2<i32>(0), vec2<i32>(dims) - vec2<i32>(1));
    // `ui_cache` is bound with an Rgba8UnormSrgb view, so hardware decodes sRGB -> linear.
    let c = textureLoad(ui_cache, coord, 0);
    return vec4<f32>(c.rgb * c.a, c.a);
}
