#pragma once

#include "state/Slot.h"

#include <algorithm>
#include <array>
#include <cassert>

namespace state {
struct Registry;
// Use Reset(T &, Registry &) when declared beside the type.
template<typename T> inline constexpr void (*ResetOf)(void *, Registry &) = nullptr;
template<typename T>
    requires requires(T &t, Registry &r) { Reset(t, r); }
inline constexpr void (*ResetOf<T>)(void *, Registry &) = [](void *p, Registry &r) { Reset(*static_cast<T *>(p), r); };

// Borrowed resources require an owner that outlives the borrower.
// Reset scene resources to post-init state using only their domain and engine-lifetime resources to allow arbitrary reset order.
// Engine-lifetime resources such as the bindless set omit Reset.
// Select slots at compile time and keep subgraphs in the owning translation unit.
struct Resources {
    struct Slot {
        void *Value{};
        void (*Destroy)(void *){};
        void (*Reset)(void *, Registry &){};
        uint32_t Order{}; // The value's place in its container's creation order.
        ~Slot() { Release(); }
        template<typename T, typename... A> T &Emplace(A &&...args) {
            if (!Value) {
                Value = static_cast<void *>(new T(std::forward<A>(args)...));
                Destroy = [](void *p) { delete static_cast<T *>(p); };
                Reset = ResetOf<T>;
            }
            return *static_cast<T *>(Value);
        }
        // Destroy owned values and detach borrowed ones.
        void Release() {
            if (auto *value = std::exchange(Value, nullptr); value && Destroy) Destroy(value);
        }
    };
    std::array<Slot, SchemaSize> Slots;
    uint32_t Created{};
    Resources() = default;
    Resources(const Resources &) = delete;
    Resources &operator=(const Resources &) = delete;
    ~Resources() { Clear(); }
    template<typename T> T *find() const { return static_cast<T *>(Slots[Type<T>()].Value); }
    template<typename T> T &get() const {
        auto *p = find<T>();
        assert(p);
        return *p;
    }
    template<typename T, typename... A> T &emplace(A &&...args) {
        auto &slot = Slots[Type<T>()];
        if (!slot.Value) slot.Order = ++Created;
        return slot.template Emplace<T>(std::forward<A>(args)...);
    }
    // Borrow into an empty slot and leave reset and destruction to the owner.
    template<typename T> T &borrow(T &value) {
        auto &slot = Slots[Type<T>()];
        assert(!slot.Value);
        slot.Value = static_cast<void *>(&value);
        slot.Destroy = nullptr;
        slot.Reset = nullptr;
        return value;
    }
    template<typename T> void erase() { Slots[Type<T>()].Release(); }
    // Release in reverse creation order to preserve dependencies.
    void Clear() {
        std::array<Slot *, SchemaSize> held;
        size_t count = 0;
        for (auto &slot : Slots) {
            if (slot.Value) held[count++] = &slot;
        }
        std::sort(held.begin(), held.begin() + count, [](const Slot *a, const Slot *b) { return a->Order > b->Order; });
        for (size_t i = 0; i < count; ++i) held[i]->Release();
    }
};
} // namespace state
