// Draws a depth texture's depth plane from a buffer (gpu/depth_plane_pass.h): one triangle covering the
// target, each pixel writing the depth its texel holds in the buffer, laid out as copies lay out a texture
// (rows `row_pitch` bytes apart). STEPS: 16-bit unsigned normalized steps; otherwise 32-bit floats.

#define ROOT_SIGNATURE                                                                                       \
    "RootConstants(num32BitConstants=1, b0, visibility=SHADER_VISIBILITY_PIXEL), "                           \
    "SRV(t0, visibility=SHADER_VISIBILITY_PIXEL)"

ByteAddressBuffer g_source : register(t0);

cbuffer Params : register(b0) {
    uint g_row_pitch;
};

[RootSignature(ROOT_SIGNATURE)]
float4 vs_main(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}

[RootSignature(ROOT_SIGNATURE)]
float ps_main(float4 position : SV_Position) : SV_Depth {
    uint2 p = uint2(position.xy);
#ifdef STEPS
    uint at = p.y * g_row_pitch + p.x * 2;
    uint pair = g_source.Load(at & ~3u);
    uint step = (at & 2) ? pair >> 16 : pair & 0xffff;
    return float(step) * (1.0 / 65535.0);
#else
    return asfloat(g_source.Load(p.y * g_row_pitch + p.x * 4));
#endif
}
