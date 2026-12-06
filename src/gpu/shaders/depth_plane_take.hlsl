// Gives a depth plane's twin what the plane holds (gpu/depth_plane_pass.h): converts one subresource of a
// 24-bit depth plane, copied into a buffer (32-bit texels, depth in the low 24 bits), into the twin's texels
// in another part of the same buffer, both laid out as copies lay out a texture. STEPS: 16-bit unsigned
// normalized steps (two texels a thread); otherwise 32-bit floats.

#define ROOT_SIGNATURE "RootConstants(num32BitConstants=6, b0), UAV(u0)"

RWByteAddressBuffer g_buffer : register(u0);

cbuffer Params : register(b0) {
    uint g_from;       // byte offset of the plane's texels
    uint g_from_pitch; // bytes a row
    uint g_to;         // byte offset of the twin's texels
    uint g_to_pitch;
    uint g_width;
    uint g_height;
};

float depth_of(uint texel) {
    return float(texel & 0xffffffu) * (1.0 / 16777215.0);
}

uint step_of(uint texel) {
    return uint(depth_of(texel) * 65535.0 + 0.5);
}

[RootSignature(ROOT_SIGNATURE)]
[numthreads(8, 8, 1)]
void cs_main(uint3 id : SV_DispatchThreadID) {
#ifdef STEPS
    uint x = id.x * 2;
    if (x >= g_width || id.y >= g_height)
        return;
    uint row = g_from + id.y * g_from_pitch + x * 4;
    uint low = step_of(g_buffer.Load(row));
    // An odd width's last pair writes its second half into the row's padding.
    uint high = x + 1 < g_width ? step_of(g_buffer.Load(row + 4)) : 0;
    g_buffer.Store(g_to + id.y * g_to_pitch + x * 2, low | (high << 16));
#else
    if (id.x >= g_width || id.y >= g_height)
        return;
    uint texel = g_buffer.Load(g_from + id.y * g_from_pitch + id.x * 4);
    g_buffer.Store(g_to + id.y * g_to_pitch + id.x * 4, asuint(depth_of(texel)));
#endif
}
