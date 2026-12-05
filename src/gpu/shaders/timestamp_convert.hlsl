// Converts a resolved GPU timestamp to the system clock (see gpu/timestamps.h) and writes it to the
// title's memory, through its segment and through a window (the same address twice when there is none).
// One thread.

#define ROOT_SIGNATURE "RootConstants(num32BitConstants=6, b0), SRV(t0), UAV(u0), UAV(u1)"

// TimestampConversion in gpu/timestamps.h, as pairs of dwords (low first).
struct Params {
    uint2 gpu_reference;
    uint2 system_reference;
    uint2 ratio; // system clock ticks per GPU tick, 32.32 fixed point
};

ConstantBuffer<Params> p : register(b0);
ByteAddressBuffer stamp : register(t0);    // the resolved timestamp
RWByteAddressBuffer dst : register(u0);
RWByteAddressBuffer window : register(u1);

uint64_t join(uint2 v) {
    return (uint64_t)v.x | ((uint64_t)v.y << 32);
}

// timestamp_mul_shift32 in gpu/timestamps.h.
uint64_t mul_shift32(uint64_t a, uint64_t b) {
    uint64_t al = a & 0xffffffffu, ah = a >> 32;
    uint64_t bl = b & 0xffffffffu, bh = b >> 32;
    return (ah * bh << 32) + ah * bl + al * bh + (al * bl >> 32);
}

[RootSignature(ROOT_SIGNATURE)]
[numthreads(1, 1, 1)]
void cs_main() {
    uint64_t gpu = join(stamp.Load2(0));
    uint64_t gpu_reference = join(p.gpu_reference);
    uint64_t system_reference = join(p.system_reference);
    uint64_t ratio = join(p.ratio);
    uint64_t value = gpu >= gpu_reference ? system_reference + mul_shift32(gpu - gpu_reference, ratio)
                                          : system_reference - mul_shift32(gpu_reference - gpu, ratio);
    uint2 halves = uint2((uint)value, (uint)(value >> 32));
    dst.Store2(0, halves);
    window.Store2(0, halves);
}
