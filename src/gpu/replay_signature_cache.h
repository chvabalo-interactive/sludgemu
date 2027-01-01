#pragma once

// Startup-only cache for exact serialized root signatures. The book snapshot
// owns immutable bytes and is bounded; a slot is usable only by the same
// device and after a byte-for-byte match against the currently held book.
// Different signatures can be created concurrently, but one slot has one
// in-flight creation. The caller must drain its replay workers before
// destroying the cache. Neither failure nor allocation refusal caches a miss.

#include "common/types.h"
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>

template<class Device, class Signature>
class ReplaySignatureCache {
    struct Entry {
        u64 hash = 0;
        u32 offset = 0, size = 0;
        Signature* rs = nullptr;
        std::mutex lock;
    };
    Device* device_ = nullptr;
    Entry* entries_ = nullptr;
    u8* bytes_ = nullptr;
    u32 count_ = 0;
    std::atomic<u32> attempts_{0}, created_{0}, hits_{0};

public:
    static constexpr u32 invalid = ~0u;
    static constexpr u32 max_entries = 1024;
    static constexpr u32 max_bytes = 4u << 20;
    ReplaySignatureCache() = default;
    ReplaySignatureCache(const ReplaySignatureCache&) = delete;
    ReplaySignatureCache& operator=(const ReplaySignatureCache&) = delete;
    ~ReplaySignatureCache() {
        for (u32 i = 0; i < count_; ++i)
            if (entries_[i].rs)
                entries_[i].rs->Release();
        delete[] entries_;
        std::free(bytes_);
        if (device_)
            device_->Release();
    }

    // Only the startup owner initializes; before any worker obtains a slot.
    template<class Record>
    bool init(Device* device, const Record* records, u32 count, const u8* bytes, u32 size) {
        if (device_ || !device || !records || !bytes || !count || !size ||
            count > max_entries || size > max_bytes)
            return false;
        for (u32 i = 0; i < count; ++i)
            if (!records[i].size || records[i].offset > size ||
                records[i].size > size - records[i].offset)
                return false;
        Entry* entries = new(std::nothrow) Entry[count];
        u8* snapshot = (u8*)std::malloc(size);
        if (!entries || !snapshot) {
            delete[] entries;
            std::free(snapshot);
            return false;
        }
        std::memcpy(snapshot, bytes, size);
        for (u32 i = 0; i < count; ++i) {
            entries[i].hash = records[i].hash;
            entries[i].offset = records[i].offset;
            entries[i].size = records[i].size;
        }
        device->AddRef();
        device_ = device;
        entries_ = entries;
        bytes_ = snapshot;
        count_ = count;
        return true;
    }

    // While the caller still owns a shared hold of the current book. No driver
    // calls, allocating or lock contention are needed for a hit.
    u32 match(Device* device, u32 slot, u64 hash, const void* bytes, u32 size) const {
        if (device != device_ || slot >= count_ || !bytes)
            return invalid;
        const Entry& e = entries_[slot];
        return e.hash == hash && e.size == size &&
               !std::memcmp(bytes_ + e.offset, bytes, size) ? slot : invalid;
    }

    // After releasing the book. 'create' verifies the snapshot hash, creates
    // the root signature on the named device and gives this cache one ref.
    // Success returns another caller-owned ref; failure is retried next time.
    template<class Create>
    Signature* get(Device* device, u32 slot, Create create) {
        if (device != device_ || slot >= count_)
            return nullptr;
        Entry& e = entries_[slot];
        std::lock_guard<std::mutex> guard(e.lock);
        if (e.rs) {
            hits_.fetch_add(1, std::memory_order_relaxed);
        } else {
            attempts_.fetch_add(1, std::memory_order_relaxed);
            e.rs = create(device, e.hash, bytes_ + e.offset, e.size);
            if (e.rs)
                created_.fetch_add(1, std::memory_order_relaxed);
        }
        if (e.rs)
            e.rs->AddRef();
        return e.rs;
    }

    u32 attempts() const { return attempts_.load(std::memory_order_relaxed); }
    u32 created() const { return created_.load(std::memory_order_relaxed); }
    u32 hits() const { return hits_.load(std::memory_order_relaxed); }
};
