#pragma once

#include "state/Slot.h"

#include <algorithm>
#include <array>
#include <cassert>

namespace state {
struct Registry;
// The reset hook of a resource type that declares `void Reset(T &, Registry &)`, and null for one that declares none.
template<typename T> inline constexpr void (*ResetOf)(void *, Registry &) = nullptr;
template<typename T>
    requires requires(T &t, Registry &r) { Reset(t, r); }
inline constexpr void (*ResetOf<T>)(void *, Registry &) = [](void *p, Registry &r) { Reset(*static_cast<T *>(p), r); };

// A slot owns its value, or borrows one that another Resources owns and outlives it with.
// A resource holding scene state declares `void Reset(T &, Registry &)` beside its type, which returns it to its post-init state.
// Reset touches only its own domain and engine-lifetime resources, so resources reset in any order.
// An engine-lifetime resource, such as the bindless set whose allocation is order-independent, declares none.
// Fixed resource slots are selected at compile time.
// Subgraphs stay in the owning TU.
struct Resources {
    struct Slot {
        void *Value{};
        void (*Destroy)(void *){};
        void (*Reset)(void *, Registry &){};
        uint32_t Order{}; // The value's place in its container's creation order.
        ~Slot() { Release(); }
        // Creates the value when the slot is empty and returns it.
        template<typename T, typename... A> T &Emplace(A &&...args) {
            if (!Value) {
                Value = static_cast<void *>(new T(std::forward<A>(args)...));
                Destroy = [](void *p) { delete static_cast<T *>(p); };
                Reset = ResetOf<T>;
            }
            return *static_cast<T *>(Value);
        }
        // Destroys an owned value, and lets go of a borrowed one.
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
    // Points the empty slot at a value its owner destroys and resets.
    template<typename T> T &borrow(T &value) {
        auto &slot = Slots[Type<T>()];
        assert(!slot.Value);
        slot.Value = static_cast<void *>(&value);
        slot.Destroy = nullptr;
        slot.Reset = nullptr;
        return value;
    }
    template<typename T> void erase() { Slots[Type<T>()].Release(); }
    // Releases each value after the ones created after it, which may refer to it.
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
