#pragma once

struct HdriRefs {
    std::vector<std::string> Names;
    uint32_t ActiveIndex; // The selected HDRI, or the first when no HDRI has its name.
};
HdriRefs GetHdriRefs(state::Registry &, std::string_view selected);
