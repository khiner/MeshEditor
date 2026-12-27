#include "audio/AudioSamples.h"
#include "audio/AudioSystem.h"
#include "audio/AudioTypes.h"
#include "audio/ContactModel.h"
#include "audio/ContactSurface.h"
#include "audio/ModalEigenSummary.h"
#include "audio/ModalModes.h"
#include "audio/RealImpactComponents.h"
#include "audio/SoundVertices.h"
#include "physics/PhysicsContact.h"
#include "snapshot/SnapshotRegistration.h"
#ifdef SURFACE_AUDIO
#include "audio/surface/SurfaceAudio.h"
#endif

namespace snapshot::detail {

void RegisterAudio(Tables &tables) {
    Classify(
        tables,
        TypeList<
            AudioOutputMix, Striker, ModalSoundControls, ContactSurface, SurfaceSoundControls,
            AcousticMaterial, VertexSamples, AudioEmitter, AudioStrike, SoundVerticesModel, ModalModes, ModalGain, ModalTuning, ModalSolveSettings,
            MassProperties, ModalEigenSummary, RealImpactVertices, RealImpactMicrophone, RealImpactActiveMicrophone>{},
        TypeList<>{},
        TypeList<
#ifdef SURFACE_AUDIO
            SurfaceRelief, SurfaceFinishKey,
#endif
            SoundVertices, VertexForce, ContactDynamics, ReportContacts>{}
    );
}
} // namespace snapshot::detail
