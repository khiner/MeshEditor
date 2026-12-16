#pragma once

#include "animation/Fields.h"
#include "usd/Geom.h"

namespace usd {
// Scale converts authored units to scene meters or seconds. Gate dimensions store half extents.
void CameraScalars(double meters, double rate, auto &&field) {
    using C = CameraOptics;
    field.template operator()<&C::Lens>("focalLength", meters / 10, float(CameraFocalLength));
    field.template operator()<&C::Horizontal>("horizontalAperture", meters / 20, float(CameraHorizontalAperture));
    field.template operator()<&C::HalfHeight>("verticalAperture", meters / 20, float(CameraVerticalAperture));
    field.template operator()<&C::ShiftX>("horizontalApertureOffset", meters / 10, 0.f);
    field.template operator()<&C::ShiftY>("verticalApertureOffset", meters / 10, 0.f);
    field.template operator()<&C::FocusDistance>("focusDistance", meters, 0.f);
    field.template operator()<&C::FStop>("fStop", 1, 0.f);
    field.template operator()<&C::Exposure>("exposure", 1, 0.f);
    field.template operator()<&C::ISO>("exposure:iso", 1, 100.f);
    field.template operator()<&C::ExposureTime>("exposure:time", 1, 1.f);
    field.template operator()<&C::ExposureFStop>("exposure:fStop", 1, 1.f);
    field.template operator()<&C::Responsivity>("exposure:responsivity", 1, 1.f);
    field.template operator()<&C::Open>("shutter:open", 1 / rate, 0.);
    field.template operator()<&C::Close>("shutter:close", 1 / rate, 0.);
}
} // namespace usd
