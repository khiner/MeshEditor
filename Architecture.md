# Architecture & engineering policies

## Platform and memory

- Target Apple Silicon on macOS 27 or later.
- Use host-visible unified-memory buffers for direct CPU and GPU writes.
  Store each live GPU-readable value exactly once in its buffer.
  Capture affected pages before in-place CPU or GPU writes.
- Treat every buffer that outlives one operation as canonical, whether its data is Persistent or Derived.
  Grow canonical buffers in place.
  Use workspace buffers only for scratch data created and discarded within one operation.
- Store each mesh's elements of one domain in one range and find element `h` at `base + h` in every array of the domain, including its live, hidden and selected bits.
  Number a mesh's blocks from its first element and store references between elements as handles.
  Store the bases in the mesh's GPU record, so that moving a range updates one record.
  Move a range only when it cannot grow in place and after submitted GPU writes to it finish.
- Create one `mtl::Gpu` per process to own the context, queue, shader libraries, pipelines and programs for the device lifetime.
  Every registry borrows that `mtl::Gpu` and uses the same queue.
  Compile each pipeline once.

## Geometry and placement

- Derive each mesh's geometry by evaluating its `GeometryGraph`.
  Operators edit meshes only by appending or changing nodes.
- Store a volume's named grids in its mesh record as references to `.vdb` files or to cooked voxels.
  Keep voxels in Derived storage outside history and saved files.
  Read or cook missing voxels again after undoing an edit or opening a file.
  Write the voxels of a Source node to a project asset that its grids reference.
- Use Instance to place a scene subgraph and Instance on Points to place a subgraph or mesh at each point.
  Store Instance on Points placements as a Persistent record on the mesh.
  Use each placement's transform as the local transform of its placement entity.
- Each document object that places a mesh or subgraph owns a contiguous block of Derived entities, one per node per placement.
  The owner creates and destroys the entire block as a unit.
  Include the placement node for Instance on Points and every placed object and part at every depth.
  Derive parent and child relationships from the block nodes and apply nested port values below their node.
- Use block offset `k × placements + p` for the entity of node `k` at placement `p`.
  Each node's entities occupy one contiguous range.
  Allocate one contiguous run of instance slots per drawing node in placement order and record the owning entity in each slot.
  Draw block slots first by owner ID, then by placement and node.
  Draw document entity slots afterward in entity ID order.
- Placed entities inherit source values and store only Derived values that differ from the source.
  These include render instances, values with references remapped to entities in the same placement, fields set by ports and system-derived state.
  Exclude placed entities from files, history and action payloads.
- Selection actions select the object or placement that a placed entity represents.
  A placed entity can never be selected or active.
  Record placement indices in the object's placement selection without selecting any object.
  Record placed bone selection on the source bone.
- Hide a placed object if its source or any instancer in its placement hierarchy is hidden.
  Ignore parent visibility within the subgraph unless the parent also places the child.
  `Hidden` records each object's visibility in its own scene.

## Registry and components

- `state::Registry` owns entity allocation, native component pages, domain resources and dirty sets.
  Access components and resources through fixed compile-time schema slots without runtime type lookup.
  Keep component definitions, registration and encoding in the owning domain's translation units.
- A registry that draws another registry's materials borrows the owner's bindless set, material records, textures and environments read-only.
  The borrowing registry owns none of these resources.
  It owns its pattern records and attribute rows to resolve named attributes on its own meshes.
- Declare each component as Persistent, Workspace or Derived in its domain's snapshot registration.
  Use ordered containers in Persistent components.
  The Persistent component that defines an entity's kind owns its Workspace components.
  Create and remove them together.
  Preserve Workspace values for each identity across history navigation and use defaults for fresh identities.
- Return const values for reads and use const views for iteration without capture.
  Use `edit` to capture before writing or `patch` to publish an update as well.
  Mutable views capture every exposed value.
- Publish create, update and destroy events and expose the old value to destroy handlers.
  Scene reset discards components without handlers.
  Each resource with scene state must declare `Reset(T &, Registry &)` to restore its post-initialization state.
  Managed dirty sets drop destroyed identities and explicit removal trackers retain them until consumed.
- Record each block's list of base entities and reuse it across placements.
  Use paged registry tables to index each base's positions across blocks with storage proportional to occupied pages.
- For types marked `state::Shown`, an entity inherits its base's value unless it stores a local override.
  Inherited values occupy no local storage.
  Reads, views and change events expose the base value for each entity that inherits it.
  Forward base events for those entities to dirty sets by page and to handlers observing shown values.
  Use `store` for a local override and `remove` to resume inheritance.
  Replace base values through `store` and prohibit in-place mutation.

## Actions, history and replay

- UI and event code emit actions for user-initiated changes to user-visible registry state.
  Make these changes in the action's `Apply` handler, including workspace changes that create no undo step.
  Handle new, open, save, revert and history commands at a project frame boundary.
  Allow direct writes in Derived or reactive systems, engine or GPU write-back and background-worker continuations.
- Keep unsubmitted form input, popup searches and unfinished pointer gestures with their ImGui context, outside the registry and saved workspace.
  Emit an action when the user applies the edit.
  Controls that update the document or workspace live emit actions as the value changes.
- Run work longer than a frame on a worker from a copy of its inputs.
  A posted action writes its result to Persistent state as a project asset in its own history step.
  Start such work only from a command or a cook after a committed step, and cancel pending requests on restore.
- Store only the user's intent in each action payload.
  Resolve selections, compute dependent values and prepare worker inputs in the handler.
  Include input that cannot be reconstructed at execution, such as the pointer anchor for a zoom.
  Each recorded action references the workspace page version captured before execution.
  Execute against the document and captured workspace.
  Preserve the live workspace during document navigation.
- Restrict capture, history, serialization and workspace pages to stored values of document entities.
  History owns native copies of changed CPU records and shares unchanged trie branches.
  Install native values directly and reserve serialization for hashes and persistent records.
- Version document entity generations and the free list once and retire each slot when its generation is exhausted.
  Derived entity generations are unversioned and wrap because files, history and action payloads never contain Derived entity IDs.
  Advance a separate epoch on navigation and reset to reject stale worker results.
- `Project::AfterRestore()` reconciles Derived state and must never mutate Persistent state.
- After every committed action, both cold restore and history replay must reproduce document and workspace state exactly.
  Apply the live workspace in both cases.
  Both must also reproduce rasterized viewport and composed UI pixels exactly at the last refinement frame.
  Raster output depends only on the document, workspace and refinement frame.
- Exclude ray-traced viewports and application images containing them from exact pixel checks.
  Temporal rendering history is Derived state and may reset on restore.
  Validate ray-traced quality, convergence, history rejection and performance separately.
- Use one unversioned current format for MeshEditor-owned files and records.
  Keep no schema revision fields, schema compatibility checks, legacy readers, migrations or old-format tests.
  Follow external specifications for imported formats.
