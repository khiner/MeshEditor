#include "armature/Armature.h"
#include "armature/ArmatureComponents.h"
#include "graph/Graph.h"
#include "mesh/MeshComponents.h"
#include "mesh/MeshStore.h"
#include "mesh/Primitives.h"
#include "object/ObjectOps.h"
#include "render/ObjectGeometry.h"
#include "scene/CameraLens.h"
#include "scene/Defaults.h"
#include "scene/SceneGraph.h"
#include "scene/SceneGraphOps.h"
#include "selection/Selection.h"
void Show(state::Registry &r, state::Entity e) { r.remove<Hidden>(e); }

void Hide(state::Registry &r, state::Entity e) {
    if (!r.all_of<Hidden>(e)) r.emplace<Hidden>(e);
}

void ApplyVisibility(state::Registry &r, state::Entity e) {
    const auto hidden_under = [&](state::Entity node, bool parent_hidden) {
        const auto *visibility = r.try_get<const Visibility>(node);
        return parent_hidden || (visibility && !visibility->Visible);
    };
    const auto parent = ParentOrNull(r, e);
    const bool hidden = hidden_under(e, parent != state::Null && r.all_of<Hidden>(parent));
    // A node keeping its effective visibility keeps its subtree's.
    if (hidden == r.all_of<Hidden>(e)) return;
    const auto apply = [&](this const auto &self, state::Entity node, bool node_hidden) -> void {
        if (node_hidden) Hide(r, node);
        else Show(r, node);
        for (const auto child : Children{&r, node}) self(child, hidden_under(child, node_hidden));
    };
    apply(e, hidden);
}

void ApplySelectBehavior(state::Registry &r, state::Entity e, MeshObjectCreateInfo::SelectBehavior behavior) {
    switch (behavior) {
        case MeshObjectCreateInfo::SelectBehavior::Exclusive:
            Select(r, e);
            break;
        case MeshObjectCreateInfo::SelectBehavior::Additive:
            r.emplace<Selected>(e);
            // Fallthrough
        case MeshObjectCreateInfo::SelectBehavior::None:
            if (r.view<const Active>().empty()) r.emplace<Active>(e);
            break;
    }
}

void SelectLoadedObjects(state::Registry &r, std::span<const state::Entity> objects) {
    const auto priority = [&](state::Entity e) {
        switch (r.get<const ObjectKind>(e).Value) {
            case ObjectType::Camera: return 0;
            case ObjectType::Mesh: return 1;
            case ObjectType::Armature: return 2;
            case ObjectType::Empty: return ParentOrNull(r, e) == state::Null ? 3 : 4;
            default: return 4;
        }
    };
    const auto order = SceneOrder(r);
    const auto active = std::ranges::min_element(objects, {}, [&](state::Entity e) { return std::pair{priority(e), order[state::Index(e)]}; });
    r.clear<Active, Selected>();
    if (active != objects.end()) r.emplace<Active>(*active);
    for (const auto e : objects) r.emplace<Selected>(e);
}

// Creates an object of the type instancing `instanced`, placed by the mesh or object creation `info` in its scene and graph.
state::Entity PlaceObject(state::Registry &r, ObjectType type, state::Entity instanced, const auto &info, std::string_view name) {
    const auto e = r.create();
    r.emplace<ObjectGeometry>(e, instanced);
    EmplaceObject(r, e, type, info.Scene);
    r.emplace<Transform>(e, info.Transform);
    EmplaceUniqueName(r, e, name);
    ApplySelectBehavior(r, e, info.Select);
    graph::PlaceInGraph(r, info.Graph, e);
    return e;
}

state::Entity AddMeshObject(state::Registry &r, state::Entity mesh_entity, const MeshObjectCreateInfo &info) {
    const auto e = PlaceObject(r, ObjectType::Mesh, mesh_entity, info, info.Name);
    if (!info.Visible) Hide(r, e);
    return e;
}

state::Entity AddMeshData(state::Registry &r, uint32_t store_id) {
    using namespace graph;
    const auto source = CreateNode(r, KindOf<Source>);
    r.emplace<SourceState>(source, store::Hash128{}, store_id);
    const auto mesh_entity = r.create();
    RootGraph(r, mesh_entity, source, KindOf<Source>);
    r.emplace<EvaluatedMesh>(mesh_entity, store_id, std::vector{source});
    return mesh_entity;
}

std::pair<state::Entity, state::Entity> AddMesh(state::Registry &r, uint32_t store_id, const MeshObjectCreateInfo &info) {
    const auto mesh_entity = AddMeshData(r, store_id);
    return {mesh_entity, AddMeshObject(r, mesh_entity, info)};
}

std::pair<state::Entity, state::Entity> AddMeshPrimitive(state::Registry &r, const PrimitiveParameters &parameters, const MeshObjectCreateInfo &info) {
    using namespace graph;
    return std::visit(
        [&]<typename K>(const K &shape) {
            const auto node = CreateNode(r, KindOf<K>);
            r.replace<K>(node, shape);
            const auto mesh_entity = r.create();
            RootGraph(r, mesh_entity, node, KindOf<K>);
            auto named = info;
            if (named.Name.empty()) named.Name = field::TypeLabel<K>.c_str();
            return std::pair{mesh_entity, AddMeshObject(r, mesh_entity, named)};
        },
        parameters
    );
}

state::Entity CreateExtrasObject(state::Registry &r, ObjectType type, const ObjectCreateInfo &info, std::string_view default_name) {
    // The buffer starts empty and its wireframe is built later from the object's params.
    const auto buffer_entity = r.create();
    r.emplace<ObjectExtrasTag>(buffer_entity);
    return PlaceObject(r, type, buffer_entity, info, info.Name.empty() ? default_name : info.Name);
}

state::Entity AddEmpty(state::Registry &r, const ObjectCreateInfo &info) {
    return CreateExtrasObject(r, ObjectType::Empty, info, "Empty");
}

state::Entity AddCamera(state::Registry &r, const ObjectCreateInfo &info, std::optional<CameraLens> props) {
    const auto entity = CreateExtrasObject(r, ObjectType::Camera, info, "Camera");
    SetLens(r, entity, props.value_or(CameraLens{Defaults::PerspectiveCamera}));
    return entity;
}

state::Entity CreateBoneEntity(state::Registry &r, state::Entity arm_obj_entity, const Armature &armature, uint32_t bone_index, state::Entity parent_entity, float display_scale) {
    const auto &bone = armature.Bones[bone_index];
    const auto bone_entity = r.create();
    r.emplace<BoneIndex>(bone_entity, bone_index);
    r.emplace<SubElementOf>(bone_entity, arm_obj_entity);
    r.emplace<ObjectGeometry>(bone_entity, arm_obj_entity);
    EmplaceUniqueName(r, bone_entity, bone.Name);
    r.emplace<BoneDisplayScale>(bone_entity, display_scale);
    r.emplace<PosedLocal>(bone_entity, Transform{bone.RestLocal.P, bone.RestLocal.R, vec3{1}});
    r.emplace<BoneDelta>(bone_entity);
    SetParent(r, bone_entity, parent_entity);
    return bone_entity;
}

void CreateBoneJoints(state::Registry &r, state::Entity arm_obj_entity, state::Entity bone_entity, state::Entity joint_entity) {
    const auto make = [&](bool is_tail) {
        const auto e = r.create();
        r.emplace<SubElementOf>(e, arm_obj_entity);
        r.emplace<ObjectGeometry>(e, joint_entity);
        r.emplace<BoneSubPartOf>(e, bone_entity, is_tail);
        return e;
    };
    r.emplace<BoneJointEntities>(bone_entity, make(false), make(true));
}

void CreateBoneEntities(state::Registry &r, MeshStore &meshes, state::Entity arm_obj_entity, state::Entity arm_data_entity) {
    const auto &armature = r.get<const Armature>(arm_data_entity);
    const uint32_t n = armature.Bones.size();

    const auto bone_data = primitive::BoneOctahedron(1.f);
    const auto bone_store_id = meshes.AllocateVertexBuffer(bone_data.Mesh.Positions, bone_data.Normals);
    r.emplace<VertexStoreId>(arm_obj_entity, bone_store_id);

    std::vector<state::Entity> bone_entities(n);
    const auto display_scales = ComputeBoneDisplayScales(armature);
    for (uint32_t i = 0; i < n; ++i) {
        const auto parent_index = armature.Bones[i].ParentIndex;
        const auto parent = parent_index == InvalidBoneIndex ? arm_obj_entity : bone_entities[parent_index];
        bone_entities[i] = CreateBoneEntity(r, arm_obj_entity, armature, i, parent, display_scales[i]);
    }
    auto &arm_obj = r.edit<ArmatureObject>(arm_obj_entity);
    arm_obj.BoneEntities = std::move(bone_entities);

    auto sphere_data = primitive::BoneSphereDisc();
    const auto sphere_store_id = meshes.AllocateVertexBuffer(sphere_data.Mesh.Positions, {});
    const auto joint_entity = r.create();
    r.emplace<BoneJoint>(joint_entity, arm_obj_entity);
    r.emplace<VertexStoreId>(joint_entity, sphere_store_id);

    for (const auto bone_entity : arm_obj.BoneEntities) CreateBoneJoints(r, arm_obj_entity, bone_entity, joint_entity);
    arm_obj.JointEntity = joint_entity;
}

state::Entity AddArmature(state::Registry &r, state::Entity data_entity, const ObjectCreateInfo &info) {
    if (data_entity == state::Null) {
        data_entity = r.create();
        r.emplace<Armature>(data_entity);
    }
    const auto entity = r.create();
    EmplaceObject(r, entity, ObjectType::Armature, info.Scene);
    r.emplace<ArmatureObject>(entity, data_entity);
    r.emplace<Transform>(entity, info.Transform);
    EmplaceUniqueName(r, entity, info.Name.empty() ? "Armature" : info.Name);
    ApplySelectBehavior(r, entity, info.Select);
    CreateBoneEntities(r, r.Resources.get<MeshStore>(), entity, data_entity);
    return entity;
}

state::Entity AddLight(state::Registry &r, const ObjectCreateInfo &info, std::optional<SceneLight> props) {
    const auto entity = CreateExtrasObject(r, ObjectType::Light, info, "Light");
    // SceneLight is the canonical per-light data, the GPU Lights buffer is registered from it later.
    r.emplace<SceneLight>(entity, props.value_or(Defaults::MakeLight(LightType::Point)));
    return entity;
}
