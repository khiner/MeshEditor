#pragma once

#include "state/Entity.h"

struct CollectionKey;
void CollectionEditor(state::Registry &, CollectionKey);
const CollectionKey *PendingCollectionControl(const state::Registry &);
void RequestCollectionPicker(const state::Registry &, state::Entity single = state::Null);
void CollectionPicker(state::Registry &);
void CollectionSummary(state::Registry &, state::Entity, bool single);
void ObjectIdentity(state::Registry &, state::Entity, std::string name);
void SceneBrowser(state::Registry &);

struct ObjectCreateInfo;
void DrawLightMenu(std::unique_ptr<ObjectCreateInfo>);
void DrawLightColorSpace(state::Entity, const std::string &);

// Alt applies active object edits to the viewport selection.
struct NodesPanel;
void RenderEntityControls(state::Registry &, state::Entity object, NodesPanel &);
void DrawObjectMenu(state::Registry &);
void RenderControls(state::Registry &);
void RenderDocumentControls(state::Registry &);
void DrawViewportStyle(state::Registry &);
// Use Scene N from the source index for unnamed scenes.
std::string SceneLabel(const state::Registry &, state::Entity scene);
