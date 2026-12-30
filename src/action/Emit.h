#pragma once

#include <utility>

namespace action {
enum class Phase {
    Record, // Apply and record after committing an open gesture.
    Stage, // Apply and retain until commit.
    Cancel, // Cancel the open gesture, then apply without recording.
};

enum class Destination {
    Gesture, // Gesture opened by Begin
    Step, // Commit queued actions individually
};
// Append accepts leaf actions through conversion to the corresponding domain variant.
// ProjectActions.cpp owns the gesture and action queue.

// Return false after the first gesture in a frame.
bool Begin(Phase);
template<typename A> void AddToGesture(A action) { Append(Destination::Gesture, std::move(action)); }
template<typename A> void Emit(A action, Phase phase = Phase::Record) {
    if (Begin(phase)) AddToGesture(std::move(action));
}
template<typename... As> void Emit(Phase phase, As... actions) {
    if (Begin(phase)) (AddToGesture(std::move(actions)), ...);
}
// Queue one independent action. Frame applies workspace changes during gestures and defers posted edits until commit.
template<typename A> void Post(A action) { Append(Destination::Step, std::move(action)); }
void Commit();
// Restore the gesture's initial state.
void Cancel();
} // namespace action
