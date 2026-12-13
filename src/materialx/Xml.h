#pragma once

#include <expected>
#include <vector>

namespace xml {
struct Attribute {
    std::string Name, Value;
};

struct Element {
    std::string Name;
    std::vector<Attribute> Attributes;
    std::vector<Element> Children;
};

// Return the root without comments, text or declaration and decode five standard entities, preserving other ampersands.
std::expected<Element, std::string> Parse(std::string_view text);

// Emit an XML declaration and one element per line, escaping standard entities except apostrophes.
std::string Write(const Element &root);

// Return an empty value for missing attributes.
std::string_view Find(const Element &, std::string_view name);
} // namespace xml
