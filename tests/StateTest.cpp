#include "Parallel.h"
#include "RangeAllocator.h"
#include "scene/Entity.h"
#include "state/Registry.h"
#include <boost/ut.hpp>

#include <map>
#include <random>
#include <set>

using namespace boost::ut;

const boost::ut::suite State = [] {
    static_assert(std::same_as<decltype(std::declval<state::Registry &>().get<Name>(state::Null)), const Name &>);
    "a parallel sort places every value of long and short spans"_test = [] {
        std::mt19937 random{11u};
        for (const uint32_t count : {0u, 1u, 63u, 65u, 1000u, 100003u}) {
            for (const uint32_t values : {1u, 50u, UINT32_MAX}) {
                std::vector<uint32_t> sorted(count);
                for (auto &value : sorted) value = random() % values;
                auto expected = sorted;
                std::ranges::sort(expected);
                ParallelSort(std::span{sorted});
                expect(sorted == expected) << count << values;
            }
        }
    };
    "owned tables and the values entities show agree with an independent model"_test = [] {
        static_assert(state::Shown<Name> && !state::Shown<Selected>);
        state::Registry r;
        std::mt19937 rng{173};
        // Model each live entity's own name, base and selection and identify blocks by first slot.
        struct Held {
            std::optional<std::string> Name;
            state::Entity Base{state::Null};
            bool Selected{};
        };
        std::map<state::Entity, Held> model;
        std::vector<state::Entity> dead;
        std::vector<uint32_t> blocks;
        // Prefer a local name over the base name.
        const auto shown = [&](state::Entity e) -> std::optional<std::string> {
            for (auto at = model.find(e); at != model.end(); at = model.find(at->second.Base)) {
                if (at->second.Name) return at->second.Name;
            }
            return {};
        };
        // Verify the effective name after each event.
        static std::map<state::Entity, std::string> notified;
        static bool consistent, ordered;
        notified.clear();
        consistent = ordered = true;
        r.on_construct<Name, [](state::Registry &r, state::Entity e) {
            const auto *name = r.try_get<Name>(e);
            consistent &= name && !notified.contains(e);
            // Notify the base before entities inheriting its value.
            if (const auto base = r.BaseOf(e); base != state::Null && !r.stores<Name>(e)) ordered &= notified.contains(base);
            if (name) notified[e] = name->Value;
        }>(state::Observes::Shown);
        r.on_update<Name, [](state::Registry &r, state::Entity e) {
            const auto *name = r.try_get<Name>(e);
            consistent &= name && notified.contains(e);
            if (name) notified[e] = name->Value;
        }>(state::Observes::Shown);
        r.on_destroy<Name, [](state::Registry &r, state::Entity e) {
            const auto *name = r.try_get<Name>(e);
            consistent &= name && notified.contains(e) && notified[e] == name->Value;
            notified.erase(e);
        }>(state::Observes::Shown);
        const auto pick = [&] { return std::next(model.begin(), rng() % model.size())->first; };
        const auto pick_document = [&] {
            const auto e = pick();
            return state::IsDerived(e) ? state::Null : e;
        };
        const auto destroy_block = [&](uint32_t first) {
            const auto &block = r.BlockAt(first);
            for (uint32_t k = 0; k < block.Bases.size(); ++k) {
                for (uint32_t p = 0; p < block.Count; ++p) {
                    dead.push_back(r.BlockEntity(block, k, p));
                    model.erase(r.BlockEntity(block, k, p));
                }
            }
            r.DestroyBlock(first);
        };
        for (unsigned step = 0; step < 8000; ++step) {
            if (model.empty() || (model.size() < 48 && rng() % 8 == 0)) {
                const auto e = r.create();
                auto &held = model[e];
                if (rng() % 2) r.emplace<Name>(e, *(held.Name = std::to_string(rng())));
                continue;
            }
            const auto e = pick();
            auto &held = model.at(e);
            switch (rng() % 13) {
                case 0:
                    if (rng() % 3 || state::IsDerived(e)) break;
                    dead.push_back(e);
                    r.destroy(e);
                    model.erase(e);
                    break;
                case 1:
                    if (!held.Name) break;
                    held.Name = std::string(256 + rng() % 512, char('a' + rng() % 26));
                    r.patch<Name>(e, [&](auto &name) { name.Value = *held.Name; });
                    break;
                case 2:
                    held.Selected = true;
                    r.emplace_or_replace<Selected>(e);
                    break;
                case 3:
                    held.Selected = false;
                    r.remove<Selected>(e);
                    break;
                case 4: {
                    if (model.size() >= 48) break;
                    std::vector<state::Entity> bases;
                    for (auto n = 1 + rng() % 3; n--;) bases.push_back(rng() % 4 ? pick_document() : state::Null);
                    const auto count = 1u + uint32_t(rng() % 3);
                    const auto first = r.CreateBlock(state::Null, bases, count);
                    blocks.push_back(first);
                    for (uint32_t k = 0; k < bases.size(); ++k) {
                        for (uint32_t p = 0; p < count; ++p) model[r.BlockEntity(r.BlockAt(first), k, p)].Base = bases[k];
                    }
                    break;
                }
                case 5: {
                    if (blocks.empty()) break;
                    const auto at = blocks.begin() + rng() % blocks.size();
                    destroy_block(*at);
                    blocks.erase(at);
                    break;
                }
                case 6: {
                    if (state::IsDerived(e) || model.size() >= 48) break;
                    const auto stored = r.create();
                    r.StoreShownValues(stored, e);
                    model[stored].Name = model.at(e).Name;
                    break;
                }
                case 7:
                case 8:
                    held.Name = std::to_string(rng());
                    r.store<Name>(e, *held.Name);
                    break;
                case 9:
                    held.Name.reset();
                    r.remove<Name>(e);
                    break;
                case 10:
                    if (rng() % 100) break;
                    if (rng() % 2) {
                        for (auto &[_, other] : model) other.Name.reset();
                        r.clear<Name>();
                    } else {
                        for (const auto first : blocks) destroy_block(first);
                        blocks.clear();
                    }
                    break;
                case 11: {
                    // Deleting a base must prevent inheritance through a reused index, including during batch removal.
                    const auto base = held.Base;
                    if (!model.contains(base) || rng() % 2) break;
                    std::vector doomed{base};
                    if (const auto other = pick_document(); other != state::Null && other != base && rng() % 2) doomed.push_back(other);
                    r.destroy(doomed);
                    for (const auto d : doomed) {
                        dead.push_back(d);
                        model.erase(d);
                    }
                    break;
                }
                case 12:
                    // Removing all values must preserve the base relationship.
                    if (rng() % 2 || state::IsDerived(e)) break;
                    held = {};
                    r.RemoveComponents(std::span{&e, 1u});
                    break;
            }
            if (step % 40) continue;
            expect(consistent && ordered);
            // Drop reverse references when the base dies.
            const auto showing_listed = [&](state::Entity e) {
                std::vector<state::Entity> showing, expected;
                r.ForEachShowing(e, [&](uint32_t page, uint32_t mask) {
                    for (auto bits = mask; bits; bits &= bits - 1u) showing.push_back(r.EntityAt(page * state::IndexPage + uint32_t(std::countr_zero(bits))));
                });
                for (const auto &[at, other] : model) {
                    if (other.Base == e && r.valid(e)) expected.push_back(at);
                }
                std::ranges::sort(showing, {}, state::Index);
                std::ranges::sort(expected, {}, state::Index);
                return std::ranges::equal(showing, expected);
            };
            std::set<state::Entity> seen, stored;
            for (auto [e, name] : r.view<const Name>().each()) {
                expect(seen.insert(e).second && model.contains(e));
                expect(std::optional{name.Value} == shown(e));
            }
            for (const auto e : r.view<const Name>(state::Stored)) stored.insert(e);
            expect(r.view<const Name>().size() == seen.size());
            expect(r.view<const Name>(state::Stored).size() == stored.size() && r.storage<Name>().size() == stored.size());
            size_t holding = 0, storing = 0;
            for (const auto &[e, value] : model) {
                const auto name = shown(e);
                holding += name.has_value();
                storing += value.Name.has_value();
                expect(r.valid(e));
                expect(r.all_of<Selected>(e) == value.Selected);
                expect(r.stores<Name>(e) == value.Name.has_value() && stored.contains(e) == value.Name.has_value());
                expect((r.try_get<Name>(e) ? std::optional{r.get<Name>(e).Value} : std::nullopt) == name);
                expect(r.BaseOf(e) == value.Base);
                expect(r.view<const Name>(state::Exclude<Selected>).contains(e) == (name && !value.Selected));
                expect(r.view<const Selected>(state::Exclude<Name>).contains(e) == (value.Selected && !name));
                expect(r.view<const Name, const Selected>().contains(e) == (name && value.Selected));
                expect((notified.contains(e) ? std::optional{notified.at(e)} : std::nullopt) == name);
                expect(showing_listed(e));
            }
            expect(seen.size() == holding && stored.size() == storing);
            // A Derived ID can identify another block entity after generation wrap.
            for (const auto e : dead) {
                if (!state::IsDerived(e) || !model.contains(e)) expect(!r.valid(e) && !r.try_get<Name>(e) && !notified.contains(e) && showing_listed(e));
            }
        }
        // Removing the current record while traversing must visit each record once.
        size_t removed = 0;
        for (const auto e : r.view<const Name>(state::Stored)) {
            r.destroy(e);
            ++removed;
        }
        expect(removed > 0u && r.view<const Name>().empty() && notified.empty());
    };
    "generation exhaustion retires a slot"_test = [] {
        state::Registry r;
        const auto first = r.create();
        auto current = first;
        for (uint32_t i = 0; i < state::GenerationCount - 1u; ++i) {
            expect(state::Generation(current) == i);
            r.destroy(current);
            current = r.create();
            expect(!r.valid(first));
        }
        expect(state::Index(current) != state::Index(first));
        std::set<state::Entity> allocated{current};
        for (unsigned i = 0; i < 70; ++i) expect(allocated.insert(r.create()).second);
    };
    "batch destruction notifies every value before erasing any, captures page runs and preserves sparse survivors"_test = [] {
        state::Registry r;
        std::vector<state::Entity> entities, targets;
        for (uint32_t i = 0; i < 160u; ++i) {
            const auto e = r.create();
            entities.push_back(e);
            r.emplace<Name>(e, std::to_string(i));
            r.emplace<Selected>(e);
            r.emplace<Active>(e);
        }
        // Reused slots exercise generation matching as well as page masks.
        const auto stale = entities[64];
        r.destroy(stale);
        entities[64] = r.create();
        r.emplace<Name>(entities[64], "64");
        r.emplace<Selected>(entities[64]);
        r.emplace<Active>(entities[64]);
        r.ClearChanges();
        struct Capture {
            std::vector<std::string> Values;
            uint32_t Calls{};
        };
        Capture captured;
        std::vector<std::string> notified;
        r.HistoryOwner = &captured;
        r.Capture = [](state::Registry &r, state::TypeId type, std::span<const state::PageMask> pages) {
            if (type != state::Type<Name>()) return;
            auto &capture = *static_cast<Capture *>(r.HistoryOwner);
            ++capture.Calls;
            auto &values = capture.Values;
            for (const auto [page, mask] : pages)
                for (auto bits = mask; bits; bits &= bits - 1u) values.push_back(r.get<Name>(r.EntityAt(page * state::Table::PageCount + std::countr_zero(bits))).Value);
        };
        state::DirtySet destroyed;
        destroyed.bind(r, state::Clearing::Explicit);
        destroyed.on<Name>(state::On::Destroy);
        r.on_destroy<Name, [](state::Registry &r, state::Entity e) {
            // Dependent component removals during a callback must not be erased twice.
            expect(!r.get<Name>(e).Value.empty());
            r.remove<Selected>(e);
        }>();
        // Later-bound tables can still observe earlier tables' values during removal.
        r.on_destroy<Active, [](state::Registry &r, state::Entity e) { expect(r.all_of<Name, Selected>(e)); }>();
        for (uint32_t i = 0; i < entities.size(); ++i) {
            if (i < 96u || i % 3u == 0u) {
                targets.push_back(entities[i]);
                notified.push_back(std::to_string(i));
            }
        }
        std::ranges::reverse(targets);
        targets.push_back(targets.front());
        r.destroy(targets);
        expect(captured.Values == notified);
        expect(captured.Calls == 1u);
        expect(destroyed.size() == notified.size());
        expect(r.Living.size() == entities.size() - notified.size());
        for (uint32_t i = 0; i < entities.size(); ++i) {
            const bool removed = i < 96u || i % 3u == 0u;
            expect(r.valid(entities[i]) == !removed);
            expect(r.all_of<Name, Selected, Active>(entities[i]) == !removed);
            if (!removed) expect(r.get<Name>(entities[i]).Value == std::to_string(i));
        }
        r.Capture = nullptr;
        const auto reused = r.create();
        expect(!std::ranges::contains(entities, reused));
        r.emplace<Name>(reused, "survivor");
        r.RemoveComponents(std::span{&stale, 1u});
        expect(r.get<Name>(reused).Value == "survivor");
    };
    "clearing a component captures each page once and notifies every holder"_test = [] {
        state::Registry r;
        std::vector<state::Entity> holders;
        for (uint32_t i = 0; i < 200u; ++i) {
            const auto e = r.create();
            if (i % 7u == 0u || (i >= 64u && i < 96u)) continue;
            r.emplace<Selected>(e);
            holders.push_back(e);
        }
        std::map<uint32_t, uint32_t> captured;
        r.HistoryOwner = &captured;
        r.Capture = [](state::Registry &r, state::TypeId type, std::span<const state::PageMask> pages) {
            if (type != state::Type<Selected>()) return;
            for (const auto [page, mask] : pages) {
                expect(r.storage<Selected>().mask(page) == mask);
                ++(*static_cast<std::map<uint32_t, uint32_t> *>(r.HistoryOwner))[page];
            }
        };
        state::DirtySet destroyed;
        destroyed.bind(r, state::Clearing::Explicit);
        destroyed.on<Selected>(state::On::Destroy);
        r.clear<Selected>();
        r.Capture = nullptr;
        std::map<uint32_t, uint32_t> expected;
        for (const auto e : holders) expected[state::Index(e) / state::Table::PageCount] = 1u;
        const bool each_page_once = captured == expected;
        expect(each_page_once);
        expect(destroyed.size() == holders.size());
        for (const auto e : holders) expect(destroyed.contains(e) && !r.all_of<Selected>(e));
        expect(r.view<const Selected>().empty());
    };
    "capture precedes mutation and dirty lifetime respects generation and reset"_test = [] {
        state::Registry r;
        std::vector<std::string> old;
        r.HistoryOwner = &old;
        r.Capture = [](state::Registry &r, state::TypeId type, std::span<const state::PageMask> pages) {
            if (type == state::Type<Name>()) {
                for (const auto [page, mask] : pages)
                    for (auto bits = mask; bits; bits &= bits - 1u) {
                        const auto e = r.EntityAt(page * state::Table::PageCount + std::countr_zero(bits));
                        static_cast<std::vector<std::string> *>(r.HistoryOwner)->push_back(r.all_of<Name>(e) ? r.get<Name>(e).Value : "absent");
                    }
            }
        };
        state::DirtySet managed;
        managed.bind(r).on<Name>(state::On::Create | state::On::Destroy);
        state::DirtySet removed;
        removed.bind(r, state::Clearing::Explicit);
        removed.on<Name>(state::On::Destroy);
        const auto e = r.create();
        r.emplace<Name>(e, "first");
        r.patch<Name>(e, [](auto &name) { name.Value = "second"; });
        r.destroy(e);
        expect(old == std::vector<std::string>{"absent", "first", "second"});
        expect(managed.empty() && removed.contains(e));
        const auto next = r.create();
        r.emplace<Name>(next, "reused");
        expect(managed.contains(next) && !managed.contains(e));
        r.destroy(next);
        expect(removed.contains(next) && !removed.contains(e));
        r.Reset();
        expect(removed.empty() && managed.empty());
        expect(state::Integral(r.create()) == 0u);
    };
    "bulk range retirement preserves unrelated allocations and address ordering"_test = [] {
        RangeAllocator batch, scalar;
        std::mt19937 random{934};
        std::vector<Range> retired;
        for (uint32_t i = 0u; i < 512u; ++i) {
            const auto count = 1000000u + random() % 6000000u;
            const auto range = batch.Allocate(count);
            const auto other = scalar.Allocate(count);
            expect(range.Offset == other.Offset && range.Count == other.Count);
            if (i % 3u) retired.push_back(range);
        }
        std::shuffle(retired.begin(), retired.end(), random);
        for (const auto range : retired) scalar.Free(range);
        batch.Free(retired);
        for (uint32_t i = 0u; i < 256u; ++i) {
            const auto count = 1u + random() % 1000000u;
            const auto actual = batch.Allocate(count), expected = scalar.Allocate(count);
            expect(actual.Offset == expected.Offset && actual.Count == expected.Count);
        }
        RangeAllocator all;
        std::vector<Range> ranges;
        for (uint32_t i = 0u; i < 512u; ++i) ranges.push_back(all.Allocate(3000000u + random() % 4000000u));
        const auto end = all.HighWaterMark();
        std::shuffle(ranges.begin(), ranges.end(), random);
        all.Free(std::move(ranges));
        const auto restored = all.Allocate(end);
        expect(restored.Offset == 0u && restored.Count == end);
        // Free storage at the end grows to fit a larger range.
        all.Free({end - 32u, 32u});
        expect(all.Reserve({end - 32u, 100u}) && all.HighWaterMark() == end + 68u);
        all.Free({end - 32u, 100u});
        expect(all.Allocate(200u).Offset == end - 32u && all.HighWaterMark() == end + 168u);
    };
};
