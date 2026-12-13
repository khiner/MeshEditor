# Architecture & engineering policies

- Target Apple Silicon on macOS 27 or later.
    - Use host-visible unified-memory buffers for direct CPU/GPU writes.
    - Store each GPU-readable live value exactly once, in its UMA buffer.
      Capture changed pages before in-place CPU or GPU writes.
    - A buffer that outlives one operation is canonical, whether its data is Persistent or Derived, because a canonical buffer grows in place.
      A workspace buffer is only for scratch that one operation creates and discards.
- A mesh entity's geometry is the cook of its `GeometryGraph`, so operators edit meshes only by appending or changing nodes.
- A scene subgraph is placed by an Instance, or once per point by an Instance on Points node, which can also place a mesh once per point.
  Each document object that places owns a block of Derived entities, one for each node of what it places at each of its placements.
  The nodes list a node for the placement of an Instance on Points node, and every placed object and part of the subgraph at any depth, with nested port values applied below their node.
  The entity of node `k` at placement `p` is the block's entity `k × placements + p`, so each node's entities form one run, and a placed entity is never in a file, in history or in an action payload.
  A placed entity shows its source's values and stores only Derived values: its render instance, the values whose references map to the entities of its placement, the fields that port values set, and the state systems derive for it.
  Its parent and children follow from its block's nodes.
  A drawing node's entities hold one run of instance slots in placement order, and each slot records the entity that owns it.
  The blocks' slots draw first, by the ID of their object and then by placement and node, and the document entities' slots draw after them by ID, so the document gives the drawing order.
  The placements of an Instance on Points node are a Persistent record on its mesh, and the entity of a placement takes the placement's transform as its local transform.
  A selected placement is an index in its object's placement selection, which selects no object.
  A placed entity is never selected or active, since the selection actions select the object or placement it stands for, and the source's bone holds the selection of a placed bone.
  A placed object draws hidden where its source is hidden or where the object placing it draws hidden, and its parent inside its subgraph does not hide it, since `Hidden` holds each object's visibility in its own scene.
- UI and event code emits actions whose `Apply` handlers mutate document state.
    - Direct writes are also permitted in Derived or reactive systems, engine/GPU write-back, and background-worker continuations.
- One `mtl::Gpu` per process owns the device-lifetime resources: the context and queue, shader libraries, pipelines and programs.
  Every registry borrows it, so registries share one queue and each pipeline compiles once.
- `state::Registry` owns entity allocation, native component pages, domain resources, and dirty sets.
    - A registry can draw another registry's materials in place: it borrows that registry's bindless set, material records, textures and environments, holds none of its own, and never writes them.
      Its pattern records are its own, since they resolve named attributes on its own meshes.
    - Component and resource access uses fixed compile-time schema slots, with no runtime type lookup.
    - Keep component definitions, registration, and encoding in their owning domain TUs.
    - Each component is Persistent, Workspace, or Derived, declared in its domain's snapshot registration.
      Workspace components belong to the Persistent component that defines their entity's kind, are emplaced and removed with it, and belong to the identity through its returns from history.
      A fresh identity starts from defaults.
      Every recorded action references the workspace page version captured before it runs; document navigation leaves the live workspace in place.
      Action payloads contain intent, and execution reads document state and the captured workspace.
    - Reads return const values.
      Use `edit` to capture before a write, or `patch` to also publish an update.
      Mutable views capture each value they expose; use const views for reading.
    - Create/update/destroy publish lifecycle changes.
      Destroy handlers observe the old value.
      A scene reset drops components without handlers, and each resource holding scene state declares `Reset(T &, Registry &)` to restore its post-init state.
      Managed dirty sets discard destroyed identities; explicit removal trackers retain them until consumed.
    - An entity with a base shows each value of a shown type that it does not store, and holds no bytes for it.
      Reads, views and change events give the base's value, and a base's events repeat to the entities that show its value: to the dirty sets by page, and to the handlers that observe shown values.
      A block gives bases: a run of Derived entities that its owner creates and destroys together, which repeats a list of bases, so a placed entity stores only the values that differ from its source's.
      `store` gives an entity its own value, and `remove` returns it to the shown one.
      Each block records its bases, and each base records its places in the blocks in one of the registry's paged tables, so the relation costs what its occupied pages cost.
      A base value never changes in place, and `store` replaces it.
      Capture, history, serialization and workspace pages hold stored values of document entities only.
    - History owns native copies of changed CPU records and shares unchanged trie branches.
      Serialization is for hashes and persistent records, not hot value installation.
    - Entity generation/free-list state is versioned once.
      Exhausted generations retire their slot.
      A Derived entity's generation is unversioned and wraps, since no file, history or payload holds its ID.
      Navigation and reset advance a separate epoch used to reject stale worker results.
- Use ordered containers in Persistent components.
- `Project::AfterRestore()` reconciles Derived state and must not mutate Persistent state.
- After any committed action, a cold restore and a replay of the history, each with the live workspace applied, reproduce document and workspace state exactly. Rasterized viewport and composed UI pixels also reproduce exactly. A rasterized image is a function of document, workspace and refinement frame, and replay checks compare images at their last refinement frame. Ray-traced viewport pixels, and composed application images containing those viewports, are excluded from exact pixel replay checks: temporal rendering history is Derived state and may reset on restoration. Validate ray-traced image quality, convergence, history rejection, and performance separately.
- MeshEditor-owned files and records use one unversioned current format.
  Keep no schema revision fields, schema compatibility checks, legacy readers, migrations, or old-format tests.
  Imported formats follow their external specifications.
