#include "physics/PhysicsStores.h"
#include "physics/PhysicsTypes.h"
#include "state/Registry.h"
namespace {
template<typename C>
void EmplaceIfAbsent(state::Registry &r, state::Entity e) {
    if (r.Restoring) return;
    if (!r.all_of<C>(e)) r.emplace<C>(e);
}

template<typename C>
void RemoveOwned(state::Registry &r, state::Entity e) {
    if (!r.Restoring) r.remove<C>(e);
}

} // namespace
void RegisterPhysicsStoreHandlers(state::Registry &r) {
    // A placed body shows its source's motion and collider, and takes or drops the values they own with them.
    r.on_construct<PhysicsMotion, &EmplaceIfAbsent<PhysicsVelocity>>(state::Observes::Shown);
    r.on_destroy<PhysicsMotion, &RemoveOwned<PhysicsVelocity>>(state::Observes::Shown);
    r.on_construct<ColliderShape, &EmplaceIfAbsent<ColliderMaterial>>(state::Observes::Shown);
    r.on_destroy<ColliderShape, &RemoveOwned<ColliderMaterial>>(state::Observes::Shown);
}
