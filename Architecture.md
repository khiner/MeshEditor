#Architecture &engineering policies

- Target Apple Silicon on macOS 27 or later.
    - Use host-visible unified-memory buffers for direct CPU/GPU writes.
    - Store each GPU-readable live value exactly once, in its UMA buffer.
      Capture changed pages before in-place CPU or GPU writes.
    - A buffer that outlives one operation is canonical, whether its data is Persistent or Derived, because a canonical buffer grows in place.
      A workspace buffer is only for scratch that one operation creates and discards.
- A mesh entity's geometry is the cook of its `GeometryGraph`, so operators edit meshes only by appending or changing nodes.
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
      Every recorded action references the workspace page version captured before it runs;
document navigation leaves the live workspace in place.Action payloads contain intent, and execution reads document state and the captured workspace.- Reads return const values.Use `edit` to capture before a write, or `patch` to also publish an update.Mutable views capture each value they expose; use const views for reading.
    - Create/update/destroy publish lifecycle changes.
      Destroy handlers observe the old value.
      A scene reset drops components without handlers, and each resource holding scene state declares `Reset(T &, Registry &)` to restore its post-init state.
      Managed dirty sets discard destroyed identities; explicit removal trackers retain them until consumed.
    - History owns native copies of changed CPU records and shares unchanged trie branches.
      Serialization is for hashes and persistent records, not hot value installation.
    - Entity generation/free-list state is versioned once.
      Exhausted generations retire their slot.
      Navigation and reset advance a separate epoch used to reject stale worker results.
- Use ordered containers in Persistent components.
- `Project::AfterRestore()` reconciles Derived state and must not mutate Persistent state.
- After any committed action, a cold restore and a replay of the history, each with the live workspace applied, reproduce document and workspace state exactly. Rasterized viewport and composed UI pixels also reproduce exactly. A rasterized image is a function of document, workspace and refinement frame, and replay checks compare images at their last refinement frame. Ray-traced viewport pixels, and composed application images containing those viewports, are excluded from exact pixel replay checks: temporal rendering history is Derived state and may reset on restoration. Validate ray-traced image quality, convergence, history rejection, and performance separately.
- MeshEditor-owned files and records use one unversioned current format.
  Keep no schema revision fields, schema compatibility checks, legacy readers, migrations, or old-format tests.
  Imported formats follow their external specifications.
