// One ray through each translated instance and one miss. A stale BLAS or TLAS update changes
// the distance, instance index or geometry index returned by the hardware traversal.
RaytracingAccelerationStructure scene : register(t0);
RWByteAddressBuffer results : register(u0);

[RootSignature("SRV(t0), UAV(u0)")]
[numthreads(3, 1, 1)]
void cs_main(uint i : SV_GroupIndex) {
    RayDesc ray;
    ray.Origin = float3(i * 4 + 0.25f, 0.25f, -1.0f);
    ray.Direction = float3(0, 0, 1);
    ray.TMin = 0;
    ray.TMax = 32;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
    query.TraceRayInline(scene, 0, 0xFF, ray);
    while (query.Proceed()) {}
    uint3 hit = uint3(~0u, ~0u, ~0u);
    if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
        hit = uint3(query.CommittedInstanceIndex(), query.CommittedGeometryIndex(),
                    asuint(query.CommittedRayT()));
    results.Store3(i * 12, hit);
}
