#include "gpu/replay_signature_cache.h"
#include "test.h"

#include <thread>
#include <vector>

// The exact cache implementation with ref-counted COM-shaped mocks, runnable
// on all test hosts without a D3D12 device.
struct ReplayCacheTestDevice {
    std::atomic<int> refs{1}, calls{0}, fail{0}, live{0};
    void AddRef() { ++refs; }
    void Release() { --refs; }
};
struct ReplayCacheTestSignature {
    ReplayCacheTestDevice* device;
    u32 value;
    std::atomic<int> refs{1};
    ReplayCacheTestSignature(ReplayCacheTestDevice* d, u32 v) : device(d), value(v) { ++d->live; }
    void AddRef() { ++refs; }
    void Release() {
        if (--refs == 0) {
            --device->live;
            delete this;
        }
    }
};
using Cache = ReplaySignatureCache<ReplayCacheTestDevice, ReplayCacheTestSignature>;

static ReplayCacheTestSignature* create_test_signature(ReplayCacheTestDevice* d, u64,
                                                       const void* bytes, u32 size) {
    ++d->calls;
    if (d->fail.exchange(0) || size != 4)
        return nullptr;
    u32 value;
    std::memcpy(&value, bytes, sizeof(value));
    return new ReplayCacheTestSignature(d, value);
}

void test_replay_signature_cache() {
    struct Record { u64 hash; u32 offset, size; } records[] = {{9, 0, 4}, {9, 4, 4}};
    u32 values[] = {101, 202};
    ReplayCacheTestDevice first, second;
    {
        Cache c;
        CHECK(c.init(&first, records, 2, (const u8*)values, sizeof(values)));
        CHECK(first.refs == 2);
        // Same hash, size, different bytes: wrong slot and device always miss,
        // even after one root has been created. Altered bytes never hit.
        CHECK(c.match(&first, 0, 9, &values[0], 4) == 0);
        CHECK(c.match(&first, 0, 9, &values[1], 4) == Cache::invalid);
        CHECK(c.match(&first, 1, 9, &values[1], 4) == 1);
        CHECK(c.match(&second, 0, 9, &values[0], 4) == Cache::invalid);
        CHECK(c.match(&first, 0, 10, &values[0], 4) == Cache::invalid);
        CHECK(c.match(&first, 0, 9, &values[0], 3) == Cache::invalid);
        CHECK(!c.get(&second, 0, create_test_signature));
        CHECK(!c.get(&first, 2, create_test_signature));
        values[0] = 999;
        CHECK(c.match(&first, 0, 9, &values[0], 4) == Cache::invalid);
        const u32 original = 101;
        CHECK(c.match(&first, 0, 9, &original, 4) == 0);
        // Failed creation isn't memoized. A later request retries unchanged
        // bytes; concurrent successful requests share precisely one object.
        first.fail = 1;
        CHECK(!c.get(&first, 0, create_test_signature));
        std::atomic<bool> good{true};
        std::atomic<ReplayCacheTestSignature*> identity{nullptr};
        std::vector<std::thread> threads;
        for (u32 i = 0; i < 16; ++i)
            threads.emplace_back([&] {
                auto* rs = c.get(&first, 0, create_test_signature);
                if (!rs || rs->value != 101) {
                    good = false;
                    if (rs) rs->Release();
                    return;
                }
                ReplayCacheTestSignature* expected = nullptr;
                if (!identity.compare_exchange_strong(expected, rs) && expected != rs)
                    good = false;
                rs->Release();
            });
        for (auto& th : threads) th.join();
        CHECK(good);
        CHECK(first.calls == 2 && first.live == 1);
        CHECK(c.attempts() == 2 && c.created() == 1 && c.hits() == 15);
        auto* other = c.get(&first, 1, create_test_signature);
        CHECK(other && other != identity && other->value == 202);
        if (other) other->Release();
        CHECK(first.calls == 3 && first.live == 2);
        CHECK(c.attempts() == 3 && c.created() == 2 && c.hits() == 15);
        CHECK(c.match(&first, 0, 9, &values[1], 4) == Cache::invalid);
        CHECK(!c.init(&second, records, 2, (const u8*)values, sizeof(values)));
    }
    CHECK(first.refs == 1 && second.refs == 1 && first.live == 0 && second.live == 0);
    // Capacity and corrupt offset paths leave no cache/device ownership and
    // force original fallback; no overflowing addition can validate an offset.
    Cache refused;
    CHECK(!refused.init(&first, records, Cache::max_entries + 1, (const u8*)values, sizeof(values)));
    CHECK(!refused.init(&first, records, 2, (const u8*)values, Cache::max_bytes + 1));
    records[1].offset = ~0u;
    CHECK(!refused.init(&first, records, 2, (const u8*)values, sizeof(values)));
    records[1].offset = 7;
    CHECK(!refused.init(&first, records, 2, (const u8*)values, sizeof(values)));
    CHECK(refused.match(&first, 0, 9, &values[0], 4) == Cache::invalid);
    CHECK(first.refs == 1 && refused.attempts() == 0);
}
