#pragma once

#include <map>
#include <string>

// A selection names a stable choice. Switching never moves the choice's edits.
template<class T> struct VariantSet {
    std::string Name, Selection;
    std::map<std::string, T, std::less<>> Variants;

    auto &Selected(this auto &self) { return self.Variants.at(self.Selection); }
};
