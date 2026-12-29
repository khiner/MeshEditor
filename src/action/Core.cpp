#include "action/Core.h"
#include "CameraTypes.h"
#include "action/Dispatch.h"
#include "action/Errors.h"
#include "audio/AudioTypes.h"
#include "audio/ContactModel.h"
#include "audio/ContactSurface.h"
#include "audio/ModalModes.h"
#include "gpu/ViewportTheme.h"
#include "graph/Graph.h"
#include "graph/NodeTheme.h"
#include "physics/PhysicsTypes.h"
#include "render/MaterialComponents.h"
#include "render/ObjectGeometry.h"
#include "scene/Instance.h"
#include "snapshot/SnapshotRoles.h"
#include "timeline/Timeline.h"
#include "timeline/TimelineTheme.h"
#include "ui/InterfaceTheme.h"
#include "usd/LightFields.h"
#include "viewport/InteractionComponents.h"
#include "viewport/ViewportInteractionState.h"

namespace action {
template<> struct UpdateTraits<SceneLight> : ComponentUpdateTraits<SceneLight> {
    static void Write(state::Registry &r, state::Entity e, uint16_t offset, const void *src, size_t size) {
        usd::DisconnectLightInput(r, e, offset);
        ComponentUpdateTraits<SceneLight>::Write(r, e, offset, src, size);
    }
};
// Keep the values that an open edit overwrites.
template<graph::Generator C>
struct UpdateTraits<C> : ComponentUpdateTraits<C> {
    static void Write(state::Registry &r, state::Entity e, uint16_t offset, const void *src, size_t size) {
        auto &fields = r.get_or_emplace<graph::StartParameters>(e).Fields;
        if (std::ranges::none_of(fields, [&](const auto &field) { return field.Offset == offset && field.Bytes.size() == size; })) {
            auto &field = fields.emplace_back(offset, std::vector<std::byte>(size));
            ComponentUpdateTraits<C>::Read(r, e, offset, field.Bytes.data(), size);
        }
        ComponentUpdateTraits<C>::Write(r, e, offset, src, size);
    }
};
namespace {
struct UpdateEntry {
    state::TypeKey Key;
    state::TypeId Type;
    std::string_view Name;
    const FieldRange &(*FieldAt)(uint16_t offset);
    bool (*Has)(const state::Registry &, state::Entity);
    state::Entity (*Active)(const state::Registry &);
    void (*ForEachSelected)(state::Registry &, const std::function<void(state::Entity)> &);
    void (*Read)(const state::Registry &, state::Entity, uint16_t offset, void *dst, size_t size);
    void (*Write)(state::Registry &, state::Entity, uint16_t offset, const void *src, size_t size);
    void (*Store)(state::Registry &, state::Entity, state::Entity base, uint16_t offset, const void *src, size_t size);
    const FieldSpec &(*Bounds)(const state::Registry &, state::Entity, uint16_t offset);
    std::optional<Core> (*ReadUpdate)(const state::Registry &, state::Entity, uint16_t offset);
    // Null permits any entity assignment.
    bool (*AcceptsReference)(state::Registry &, const UpdateEntry &, const Update<state::Entity> &);
};

template<typename C>
std::optional<Core> ReadComponentUpdate(const state::Registry &r, state::Entity entity, uint16_t offset) {
    std::optional<Core> result;
    const auto *component = r.try_get<const C>(entity);
    if (!component || snapshot::SnapshotTable()[state::Type<C>()].Kind == snapshot::Role::Workspace) return result;
    const auto visit = [&](this const auto &self, const auto &value) -> void {
        using V = std::remove_cvref_t<decltype(value)>;
        const auto at = reinterpret_cast<const std::byte *>(&value) - reinterpret_cast<const std::byte *>(component);
        if constexpr (std::constructible_from<Core, Update<UpdateValue<V>>>) {
            if (at == offset) result = Update<UpdateValue<V>>{entity, state::Key<C>(), offset, ToUpdateValue(value)};
        } else if constexpr (field::Walkable<V>) {
            field::ForEach(value, [&](const auto &member, auto) { self(member); });
        }
    };
    visit(*component);
    return result;
}

template<typename C> void StoreValue(state::Registry &r, state::Entity e, state::Entity base, uint16_t offset, const void *src, size_t size) {
    const auto *value = r.try_get<const C>(base);
    if (!value) {
        r.remove<C>(e);
        return;
    }
    if (!size) return;
    C stored = *value;
    std::memcpy(reinterpret_cast<std::byte *>(&stored) + offset, src, size);
    if (r.stores<C>(e) && snapshot::ComponentValuesEqual(state::Type<C>(), &r.get<const C>(e), &stored).value_or(false)) return;
    r.store<C>(e, std::move(stored));
}

bool AcceptsObjectReference(state::Registry &r, const UpdateEntry &entry, const Update<state::Entity> &a) {
    std::vector<state::Entity> nodes;
    ForEachTarget(a.Target, [&] { return entry.Active(r); }, [&](auto &&fn) { entry.ForEachSelected(r, fn); }, [&](state::Entity e) { if (entry.Has(r, e)) nodes.push_back(e); });
    if (graph::ObjectReferencesAcyclic(r, nodes, a.Value)) return true;
    Fail(r, "Object references would create a geometry dependency cycle");
    return false;
}
bool AcceptsPlacedSubgraph(state::Registry &r, const UpdateEntry &entry, const Update<state::Entity> &a) {
    if (a.Value != state::Null && !IsSceneSubgraph(r, a.Value)) {
        Fail(r, "Choose a scene subgraph to place");
        return false;
    }
    bool cycle = false;
    const auto uses = graph::SubgraphUses(r);
    ForEachTarget(a.Target, [&] { return entry.Active(r); }, [&](auto &&fn) { entry.ForEachSelected(r, fn); }, [&](state::Entity node) {
        const auto *owner = r.try_get<const graph::GraphNode>(node);
        if (!owner) return;
        const auto meshes = graph::MeshesUsing(r, uses, owner->Graph);
        for (const auto [object, geometry] : r.view<const ObjectGeometry>().each())
            if (std::ranges::contains(meshes, geometry.Entity) && UseRecurses(r, a.Value, SubgraphHolding(r, object))) cycle = true; });
    if (cycle) Fail(r, "The subgraph would recursively instance its producer");
    return !cycle;
}

template<typename C> constexpr UpdateEntry EntryFor() {
    using Traits = UpdateTraits<C>;
    return {
        .Key = state::Key<C>(),
        .Type = state::Type<C>(),
        .Name = state::LeafName<C>(),
        .FieldAt = &FieldAt<C>,
        .Has = &Traits::Has,
        .Active = &Traits::Active,
        .ForEachSelected = &Traits::ForEachSelected,
        .Read = &Traits::Read,
        .Write = &Traits::Write,
        .Store = &StoreValue<C>,
        .Bounds = &Traits::Bounds,
        .ReadUpdate = &ReadComponentUpdate<C>,
        .AcceptsReference = std::same_as<C, graph::ObjectInfo> ? &AcceptsObjectReference : std::same_as<C, graph::InstanceOnPoints> ? &AcceptsPlacedSubgraph :
                                                                                                                                      nullptr,
    };
}
constexpr auto Entries = []<typename... Cs>(TypeList<Cs...>) { return std::array{EntryFor<Cs>()...}; }(UpdatableComponents{});

const UpdateEntry *EntryOf(state::TypeKey key) {
    const auto found = std::ranges::find(Entries, key, &UpdateEntry::Key);
    return found == Entries.end() ? nullptr : &*found;
}

template<typename Field>
void ApplyUpdate(state::Registry &r, const Update<Field> &a) {
    const auto *entry = EntryOf(a.ComponentType);
    if (!entry) return;
    if constexpr (std::same_as<Field, state::Entity>) {
        if (entry->AcceptsReference && !entry->AcceptsReference(r, *entry, a)) return;
    }
    const auto write = [&](state::Entity e, Field value) {
        if constexpr (DeltaField<Field> && !RotationField<Field>) value = ClampField(value, entry->Bounds(r, e, a.Offset));
        entry->Write(r, e, a.Offset, &value, sizeof(Field));
    };
    if constexpr (DeltaField<Field>) {
        if (std::holds_alternative<OnSelectedDelta>(a.Target)) {
            const auto active = entry->Active(r);
            if (active == state::Null) return;
            const auto start = [&](state::Entity e) {
                return FieldGestureStart<Field>(r, e, entry->Type, a.Offset, [&](Field &v) { entry->Read(r, e, a.Offset, &v, sizeof(Field)); });
            };
            const auto active_start = start(active);
            entry->ForEachSelected(r, [&](state::Entity e) {
                if (e == active) {
                    write(e, a.Value);
                } else if constexpr (std::integral<Field>) {
                    // Use wider signed arithmetic to prevent unsigned wrap on negative deltas.
                    const auto value = int64_t(start(e)) + int64_t(a.Value) - int64_t(active_start);
                    write(e, Field(std::clamp<int64_t>(value, std::numeric_limits<Field>::min(), std::numeric_limits<Field>::max())));
                } else if constexpr (std::integral<Limit<Field>>) {
                    using L = Limit<Field>;
                    auto value = start(e);
                    for (int c = 0; c < Components<Field>; ++c) {
                        value[c] = L(std::clamp<int64_t>(int64_t(value[c]) + int64_t(a.Value[c]) - int64_t(active_start[c]), std::numeric_limits<L>::min(), std::numeric_limits<L>::max()));
                    }
                    write(e, value);
                } else if constexpr (RotationField<Field>) {
                    write(e, Normalize(a.Value * Conjugate(active_start) * start(e)));
                } else {
                    write(e, start(e) + (a.Value - active_start));
                }
            });
            return;
        }
    }
    ForEachTarget(
        a.Target,
        [&] { return entry->Active(r); },
        [&](auto &&fn) { entry->ForEachSelected(r, fn); },
        [&](state::Entity e) {
            if (entry->Has(r, e)) write(e, a.Value);
        }
    );
}
} // namespace

ComponentField UpdatedField(state::TypeKey key, uint16_t offset) {
    const auto *entry = EntryOf(key);
    return entry ? ComponentField{std::string{entry->Name}, entry->FieldAt(offset)} : ComponentField{{}, NoField};
}

std::optional<Core> ReadUpdate(const state::Registry &r, state::Entity entity, state::TypeKey key, uint16_t offset) {
    const auto *entry = EntryOf(key);
    return entry ? entry->ReadUpdate(r, entity, offset) : std::nullopt;
}

std::optional<state::TypeId> UpdatedType(state::TypeKey key) {
    const auto *entry = EntryOf(key);
    return entry ? std::optional{entry->Type} : std::nullopt;
}

void StoreField(state::Registry &r, state::Entity entity, state::Entity base, state::TypeKey key, uint16_t offset, const std::array<uint32_t, 4> &words) {
    const auto *entry = EntryOf(key);
    if (!entry) return;
    size_t size = 0;
    if (const auto current = entry->ReadUpdate(r, base, offset)) {
        std::visit([&]<typename A>(const A &update) {
            if constexpr (IsUpdate<A>) {
                static_assert(sizeof(update.Value) <= sizeof(words));
                size = sizeof(update.Value);
            }
        },
                   *current);
    }
    entry->Store(r, entity, base, offset, words.data(), size);
}

void TrackFieldRemovals(state::DirtySet &set) {
    for (const auto &entry : Entries) set.Track(entry.Type, state::Event::Destroy);
}

state::Entity ActiveUpdateTarget(const state::Registry &r, state::TypeKey key) {
    const auto *entry = EntryOf(key);
    return entry ? entry->Active(r) : state::Null;
}

void Apply(state::Registry &r, const Core &action) {
    std::visit(
        overloaded{
            [&]<typename Field>(const Update<Field> &a) { ApplyUpdate(r, a); },
            [&](const DestroyEntity &a) { r.destroy(a.Entity); },
        },
        action
    );
}

bool IsRecordable(const Core &action) {
    return std::visit(
        overloaded{
            []<typename Field>(const Update<Field> &a) {
                const auto *entry = EntryOf(a.ComponentType);
                return entry && snapshot::SnapshotTable()[entry->Type].Kind != snapshot::Role::Workspace;
            },
            [](const DestroyEntity &) { return true; },
        },
        action
    );
}
} // namespace action
