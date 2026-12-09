#include "usd/PhysicsImport.h"
#include "usd/Scene.h"

#include "object/ObjectOps.h"
#include "physics/PhysicsTypes.h"
#include "render/ObjectGeometry.h"
#include "scene/SceneGraph.h"
#include "scene/SceneGraphOps.h"
#include "state/Registry.h"

#include <format>
#include <map>

namespace usd {
std::vector<state::Entity> ImportPhysics(state::Registry &r, const Scene &scene, std::span<const state::Entity> objects, std::span<const state::Entity> meshes) {
    std::vector<state::Entity> frames;
    const auto &physics = scene.Physics;
    if (physics.Gravity) r.patch<PhysicsSimulationSettings>(state::Document, [&](auto &settings) { settings.Gravity = *physics.Gravity; });
    std::vector<state::Entity> materials, systems, filters;
    for (const auto &material : physics.Materials) {
        materials.push_back(r.create());
        r.emplace<PhysicsMaterial>(materials.back(), material);
    }
    for (const auto &name : physics.Systems) {
        systems.push_back(r.create());
        r.emplace<CollisionSystem>(systems.back(), CollisionSystem{.Name = name});
    }
    const auto systems_of = [&](std::span<const uint32_t> indices) {
        std::vector<state::Entity> entities;
        for (const auto i : indices) entities.push_back(systems[i]);
        return entities;
    };
    for (const auto &filter : physics.Filters) {
        filters.push_back(r.create());
        r.emplace<CollisionFilter>(filters.back(), CollisionFilter{.Systems = systems_of(filter.Systems), .Mode = filter.Mode, .CollideSystems = systems_of(filter.CollideSystems), .Name = filter.Name});
    }
    std::map<uint32_t, state::Entity> physics_entities; // The entity of each body node, and else of each collider node's collider
    for (const auto &body : physics.Bodies) {
        const auto e = objects[body.Node];
        r.emplace<PhysicsMotion>(e, body.Motion);
        if (body.Velocity != PhysicsVelocity{}) r.replace<PhysicsVelocity>(e, body.Velocity);
        physics_entities.emplace(body.Node, e);
    }
    for (const auto &collider : physics.Colliders) {
        auto e = objects[collider.Node];
        const auto *geometry = r.try_get<const ObjectGeometry>(e);
        const auto mesh_entity = !IsMeshBackedShape(collider.Shape) ? state::Null : collider.Mesh ? meshes[*collider.Mesh] :
            geometry                                                                              ? geometry->Entity :
                                                                                                    state::Null;
        // A shape along other axes than its node's takes a frame of its own, rotated onto the shape's axes.
        if (collider.Rotation) {
            const auto frame = AddEmpty(r, {.Name = std::format("{} collider", scene.Nodes[collider.Node].Name), .Transform = {.R = *collider.Rotation}, .Select = MeshObjectCreateInfo::SelectBehavior::None, .BeginTranslate = false});
            SetParent(r, frame, e);
            frames.push_back(frame);
            e = frame;
        }
        r.emplace<ColliderShape>(e, ColliderShape{.Shape = collider.Shape, .MeshEntity = mesh_entity, .LocalOffset = collider.Offset});
        physics_entities.try_emplace(collider.Node, e);
        r.emplace<ColliderPolicy>(e, ColliderPolicy{.AutoFitDims = false, .LockedKind = true});
        if (collider.Trigger) r.emplace<TriggerTag>(e);
        const auto material = collider.Material ? materials[*collider.Material] : state::Null, filter = collider.Filter ? filters[*collider.Filter] : state::Null;
        if (material != state::Null || filter != state::Null) r.replace<ColliderMaterial>(e, ColliderMaterial{.PhysicsMaterialEntity = material, .CollisionFilterEntity = filter});
    }
    for (const auto &trigger : physics.Triggers) {
        if (objects[trigger.Node] == state::Null) continue;
        std::vector<state::Entity> nodes;
        for (const auto node : trigger.Nodes) {
            if (objects[node] != state::Null) nodes.push_back(objects[node]);
        }
        r.emplace<TriggerNodes>(objects[trigger.Node], TriggerNodes{.Nodes = std::move(nodes), .CollisionFilterEntity = trigger.Filter ? filters[*trigger.Filter] : state::Null});
    }
    const auto physics_entity = [&](uint32_t node) {
        const auto found = physics_entities.find(node);
        return found != physics_entities.end() ? found->second : state::Null;
    };
    for (const auto &exclusion : physics.Exclusions) {
        const auto e = physics_entity(exclusion.Node);
        std::vector<state::Entity> nodes;
        for (const auto node : exclusion.Nodes) {
            if (const auto other = physics_entity(node); other != state::Null && other != e) nodes.push_back(other);
        }
        if (e != state::Null && !nodes.empty()) r.emplace<CollisionExclusions>(e, std::move(nodes));
    }
    // Each joint is a frame below its owner body's prim and a frame below its connected body's prim, or at the scene root for the world.
    std::map<uint32_t, state::Entity> shared; // The description of each shared index
    std::map<state::Entity, std::vector<std::pair<uint32_t, state::Entity>>> placed; // The frames with places, with them, by parent
    for (const auto &joint : physics.Joints) {
        const auto frame = [&](const JointFrame &f, std::string name) {
            const auto e = AddEmpty(r, {.Name = std::move(name), .Transform = {.P = f.Position, .R = f.Rotation}, .Select = MeshObjectCreateInfo::SelectBehavior::None, .BeginTranslate = false});
            const auto parent = f.Node != NoIndex ? objects[f.Node] : state::Null;
            if (parent != state::Null) SetParent(r, e, parent);
            if (f.Place) placed[parent].emplace_back(*f.Place, e);
            frames.push_back(e);
            return e;
        };
        const auto owner = frame(joint.Owner, joint.Name), connected = frame(joint.Connected, joint.ConnectedName);
        auto description = state::Null;
        if (const auto found = joint.SharedDescription ? shared.find(*joint.SharedDescription) : shared.end(); found != shared.end() && r.get<const JointDescription>(found->second) == joint.Description) description = found->second;
        if (description == state::Null) {
            description = r.create();
            r.emplace<JointDescription>(description, joint.Description);
            if (joint.SharedDescription) shared.try_emplace(*joint.SharedDescription, description);
        }
        r.emplace<PhysicsJoint>(owner, PhysicsJoint{.ConnectedNode = connected, .JointDescriptionEntity = description, .EnableCollision = joint.EnableCollision, .BreakForce = joint.BreakForce, .BreakTorque = joint.BreakTorque});
        r.emplace<KeptPrims>(owner, KeptPrims{{{joint.Path, joint.Kept}}});
    }
    // Each frame with a place links at it among its parent's children, or among the roots of the acting scene this load makes.
    const auto acting = FrameScene(r);
    auto loaded = std::vector<state::Entity>{objects.begin(), objects.end()};
    loaded.append_range(frames);
    std::ranges::sort(loaded);
    for (auto &[parent, at] : placed) {
        std::ranges::sort(at);
        auto at_frames = at | std::views::values | std::ranges::to<std::vector>();
        std::ranges::sort(at_frames);
        std::vector<state::Entity> ordered;
        auto next = at.begin();
        for (const auto e : ::Children{&r, parent}) {
            if (std::ranges::binary_search(at_frames, e) || (parent == state::Null && (!std::ranges::binary_search(loaded, e) || !InScene(r, e, acting)))) continue;
            for (; next != at.end() && next->first <= ordered.size(); ++next) ordered.push_back(next->second);
            ordered.push_back(e);
        }
        for (; next != at.end(); ++next) ordered.push_back(next->second);
        for (const auto e : ordered | std::views::drop(std::ranges::find(ordered, at.front().second) - ordered.begin())) SetParent(r, e, parent);
    }
    return frames;
}
} // namespace usd
