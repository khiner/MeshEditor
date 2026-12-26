#include "assets/MeshImport.h"
#include "File.h"
#include "mesh/MeshCreate.h"
#include "mesh/Splats.h"

#include <format>
#include <fstream>
#include <tiny_obj_loader.h>
#include <tinyply.h>

namespace {
std::optional<std::filesystem::path> ResolveTexturePath(const std::filesystem::path &base_dir, std::string_view texture_name) {
    if (texture_name.empty()) return std::nullopt;
    auto texture_path = std::filesystem::path{texture_name};
    if (texture_path.is_relative()) texture_path = base_dir / texture_path;
    if (texture_path.is_relative()) texture_path = std::filesystem::absolute(texture_path);
    return texture_path.lexically_normal();
}

ObjPlyMaterial ToObjPlyMaterial(const tinyobj::material_t &material, uint32_t index, const std::filesystem::path &base_dir) {
    // Approximate metallic roughness from OBJ/MTL Phong terms.
    const vec3 kd{material.diffuse[0], material.diffuse[1], material.diffuse[2]};
    const vec3 ks{material.specular[0], material.specular[1], material.specular[2]};

    const auto shininess = std::max(material.shininess, 0.f);
    const auto roughness = std::clamp(std::sqrt(2.f / (shininess + 2.f)), 0.04f, 1.f);
    const auto specular_strength = std::max({ks.x, ks.y, ks.z});
    const auto metallic = std::clamp((specular_strength - 0.04f) / (1.f - 0.04f), 0.f, 1.f);
    const auto base_color = Mix(kd, ks, metallic);
    const auto alpha = std::clamp(material.dissolve, 0.f, 1.f);
    auto name = material.name.empty() ? "Material" + std::to_string(index) : material.name;
    return {
        .BaseColorFactor = {base_color, alpha},
        .MetallicFactor = metallic,
        .RoughnessFactor = roughness,
        .Name = std::move(name),
        .BaseColorTexturePath = ResolveTexturePath(base_dir, material.diffuse_texname),
        .NormalTexturePath = ResolveTexturePath(base_dir, material.normal_texname.empty() ? material.bump_texname : material.normal_texname),
        .AlphaTexturePath = ResolveTexturePath(base_dir, material.alpha_texname),
    };
}

ObjPlyMaterial DefaultMaterial(std::string name = "Default") {
    return {.BaseColorFactor = {1.f, 1.f, 1.f, 1.f}, .MetallicFactor = 0.f, .RoughnessFactor = 1.f, .Name = std::move(name)};
}

struct MaterialReader : tinyobj::MaterialFileReader {
    std::string Error;
    explicit MaterialReader(const std::filesystem::path &directory) : MaterialFileReader(directory.string()) {}
    bool operator()(const std::string &name, std::vector<tinyobj::material_t> *materials, std::map<std::string, int> *indices, std::string *warn, std::string *err) override {
        const bool loaded = MaterialFileReader::operator()(name, materials, indices, warn, err);
        if (!loaded) Error = "Cannot load OBJ material library: " + name;
        return loaded;
    }
};

std::expected<MeshDataWithMaterials, std::string> ReadObj(const std::filesystem::path &path) {
    tinyobj::attrib_t attrib;
    std::vector<tinyobj::shape_t> shapes;
    std::vector<tinyobj::material_t> materials;
    std::string warn, err;
    std::ifstream input{path};
    if (!input) return std::unexpected{"Cannot open OBJ: " + path.string()};
    MaterialReader reader{path.parent_path()};
    if (!tinyobj::LoadObj(&attrib, &shapes, &materials, &warn, &err, &input, &reader)) return std::unexpected{"Failed to load OBJ: " + err};
    if (!reader.Error.empty()) return std::unexpected{std::move(reader.Error)};

    MeshDataWithMaterials result{};
    auto &data = result.Mesh;
    auto &attrs = result.Attrs;
    // Store positions per vertex and normals and texture coordinates per corner.
    data.Positions.reserve(attrib.vertices.size() / 3u);
    for (size_t i = 0; i + 2u < attrib.vertices.size(); i += 3u) data.Positions.emplace_back(attrib.vertices[i], attrib.vertices[i + 1u], attrib.vertices[i + 2u]);
    if (!attrib.normals.empty()) attrs.Normals = SourceNormals{.Domain = AttributeDomain::Corner};
    std::vector<vec2> uvs;

    const auto append_attr = [](auto &dst, const auto &src, int index, auto fallback) {
        constexpr auto N = decltype(fallback)::ComponentCount;
        if (index >= 0 && size_t(index) * N + (N - 1) < src.size()) {
            for (size_t c = 0; c < N; ++c) fallback[c] = src[size_t(index) * N + c];
        }
        dst.emplace_back(fallback);
    };
    const auto add_corner = [&](const tinyobj::index_t &index) -> uint32_t {
        if (index.vertex_index < 0 || size_t(index.vertex_index) >= data.Positions.size()) {
            throw std::runtime_error{std::format("OBJ '{}' references invalid vertex index {}.", path.string(), index.vertex_index)};
        }
        if (attrs.Normals) append_attr(attrs.Normals->Values, attrib.normals, index.normal_index, vec3{0.f});
        if (!attrib.texcoords.empty()) append_attr(uvs, attrib.texcoords, index.texcoord_index, vec2{0.f});
        return uint32_t(index.vertex_index);
    };

    std::unordered_map<int, uint32_t> material_to_local_index;
    std::unordered_map<int, uint32_t> material_to_primitive;
    std::vector<uint32_t> face_primitive_indices;
    std::vector<uint32_t> primitive_material_indices;
    const auto local_material_index = [&](int material_id) -> uint32_t {
        if (const auto it = material_to_local_index.find(material_id); it != material_to_local_index.end()) return it->second;
        const uint32_t local_index = result.Materials.size();
        if (material_id >= 0 && material_id < int(materials.size())) {
            result.Materials.emplace_back(ToObjPlyMaterial(materials[material_id], material_id, path.parent_path()));
        } else {
            result.Materials.emplace_back(DefaultMaterial());
        }
        material_to_local_index.emplace(material_id, local_index);
        return local_index;
    };
    const auto primitive_index = [&](int material_id) -> uint32_t {
        if (const auto it = material_to_primitive.find(material_id); it != material_to_primitive.end()) return it->second;
        const uint32_t index = primitive_material_indices.size();
        primitive_material_indices.emplace_back(local_material_index(material_id));
        material_to_primitive.emplace(material_id, index);
        return index;
    };

    std::vector<uint32_t> face_verts;
    for (const auto &shape : shapes) {
        size_t vi = 0;
        for (size_t f = 0; f < shape.mesh.num_face_vertices.size(); ++f) {
            const auto fv = shape.mesh.num_face_vertices[f];
            face_verts.clear();
            for (size_t vi_f = 0; vi_f < fv; ++vi_f) {
                face_verts.emplace_back(add_corner(shape.mesh.indices[vi + vi_f]));
            }
            data.AddFace(face_verts);
            const int material_id = f < shape.mesh.material_ids.size() ? shape.mesh.material_ids[f] : -1;
            face_primitive_indices.emplace_back(primitive_index(material_id));
            vi += fv;
        }
    }

    if (!uvs.empty()) attrs.Custom.push_back(TexcoordAttribute(UvSetName(0), uvs));
    if (!face_primitive_indices.empty()) {
        result.Primitives.ElementPrimitiveIndices = std::move(face_primitive_indices);
        result.Primitives.MaterialIndices = std::move(primitive_material_indices);
    }
    return result;
}

template<typename T>
float NormalizeColor(T value) {
    if constexpr (std::is_floating_point_v<T>) {
        return std::clamp(float(value), 0.f, 1.f);
    } else if constexpr (std::is_signed_v<T>) {
        const auto den = float(std::numeric_limits<T>::max());
        return std::clamp(value / den, 0.f, 1.f);
    } else {
        const auto den = float(std::numeric_limits<T>::max());
        return std::clamp(value / den, 0.f, 1.f);
    }
}

template<typename T>
vec3 AverageColor(tinyply::PlyData &colors) {
    const auto *values = reinterpret_cast<const T *>(colors.buffer.get());
    vec3 sum{0.f};
    for (size_t i = 0; i < colors.count; ++i) {
        sum.x += NormalizeColor(values[i * 3]);
        sum.y += NormalizeColor(values[i * 3 + 1]);
        sum.z += NormalizeColor(values[i * 3 + 2]);
    }
    return colors.count > 0 ? sum / float(colors.count) : vec3{1.f};
}

vec3 ComputeAverageVertexColor(tinyply::PlyData &colors) {
    switch (colors.t) {
        case tinyply::Type::UINT8: return AverageColor<uint8_t>(colors);
        case tinyply::Type::UINT16: return AverageColor<uint16_t>(colors);
        case tinyply::Type::UINT32: return AverageColor<uint32_t>(colors);
        case tinyply::Type::INT8: return AverageColor<int8_t>(colors);
        case tinyply::Type::INT16: return AverageColor<int16_t>(colors);
        case tinyply::Type::INT32: return AverageColor<int32_t>(colors);
        case tinyply::Type::FLOAT32: return AverageColor<float>(colors);
        case tinyply::Type::FLOAT64: return AverageColor<double>(colors);
        default: return {1.f, 1.f, 1.f};
    }
}

// Read the vertices as splats if they have the properties of a trained capture.
// It stores opacity before its sigmoid, scales as logarithms and rotations with their real part first.
std::optional<MeshDataWithMaterials> ReadSplatPly(const std::filesystem::path &path, const tinyply::PlyFile &ply, size_t first_byte) {
    const auto elements = ply.get_elements();
    if (elements.empty() || elements[0].name != "vertex") return {};
    std::unordered_map<std::string_view, size_t> offsets;
    size_t stride = 0;
    bool floats = true;
    for (const auto &property : elements[0].properties) {
        offsets.emplace(property.name, stride);
        stride += tinyply::PropertyTable[property.propertyType].stride;
        floats &= property.propertyType == tinyply::Type::FLOAT32 && !property.isList;
    }
    constexpr uint32_t Rotation{3}, Scale{7}, Opacity{10}, Color{11}, Rest{14};
    constexpr std::array<std::string_view, Rest> Required{"x", "y", "z", "rot_0", "rot_1", "rot_2", "rot_3", "scale_0", "scale_1", "scale_2", "opacity", "f_dc_0", "f_dc_1", "f_dc_2"};
    if (!std::ranges::all_of(Required, [&](auto name) { return offsets.contains(name); })) return {};
    if (!floats || !ply.is_binary_file() || ply.is_big_endian()) throw std::runtime_error{"Splats need little-endian binary 32-bit float properties."};
    const auto mapped = File::Map(path);
    if (!mapped) throw std::runtime_error{mapped.error()};
    const auto count = elements[0].size;
    if (count > (mapped->Bytes.size() - first_byte) / stride) throw std::runtime_error{"The file ends before its last splat."};

    auto columns = Required | std::views::transform([&](auto name) { return offsets.at(name); }) | std::ranges::to<std::vector>();
    for (uint32_t k = 0; offsets.contains(std::format("f_rest_{}", k)); ++k) columns.push_back(offsets.at(std::format("f_rest_{}", k)));
    // Each color channel stores its harmonics above degree zero together.
    const auto rest = uint32_t(columns.size() - Rest) / 3u;
    if (columns.size() != Rest + 3u * rest || !std::ranges::contains(std::array{0u, 3u, 8u, 15u}, rest)) throw std::runtime_error{std::format("The splats have {} color coefficients above degree zero.", columns.size() - Rest)};
    const auto read = [&, bytes = mapped->Bytes.data() + first_byte](uint32_t splat, uint32_t column) {
        float value;
        std::memcpy(&value, bytes + splat * stride + columns[column], sizeof(value));
        return value;
    };
    const auto read3 = [&](uint32_t splat, uint32_t first, uint32_t step = 1u) { return vec3{read(splat, first), read(splat, first + step), read(splat, first + 2u * step)}; };
    auto cloud = SplatCloud({
        .Count = uint32_t(count),
        .HarmonicCount = 1u + rest,
        .Position = [&](uint32_t i) { return read3(i, 0u); },
        .Rotation = [&](uint32_t i) { return quat{read(i, Rotation), read(i, Rotation + 1u), read(i, Rotation + 2u), read(i, Rotation + 3u)}; },
        .Scale = [&](uint32_t i) {
            const auto s = read3(i, Scale);
            return vec3{std::exp(s.x), std::exp(s.y), std::exp(s.z)}; },
        .Opacity = [&](uint32_t i) { return 1.f / (1.f + std::exp(-read(i, Opacity))); },
        .Harmonics = [&](uint32_t i, std::span<vec3> values) {
            values[0] = read3(i, Color);
            for (uint32_t k = 0; k < rest; ++k) values[k + 1u] = read3(i, Rest + k, rest); },
    });
    if (cloud.Data.Positions.empty() && count) throw std::runtime_error{"The splats have no finite values."};
    return MeshDataWithMaterials{.Mesh = std::move(cloud.Data), .Attrs = std::move(cloud.Attrs)};
}

MeshDataWithMaterials ReadPly(const std::filesystem::path &path) {
    std::ifstream file{path, std::ios::binary};
    if (!file) throw std::runtime_error{"Failed to open: " + path.string()};

    tinyply::PlyFile ply_file;
    ply_file.parse_header(file);
    if (auto splats = ReadSplatPly(path, ply_file, size_t(file.tellg()))) return std::move(*splats);

    auto vertices = ply_file.request_properties_from_element("vertex", {"x", "y", "z"});
    std::shared_ptr<tinyply::PlyData> colors;
    try {
        colors = ply_file.request_properties_from_element("vertex", {"red", "green", "blue"});
    } catch (...) {
        try {
            colors = ply_file.request_properties_from_element("vertex", {"r", "g", "b"});
        } catch (...) {}
    }
    std::shared_ptr<tinyply::PlyData> faces;
    try {
        faces = ply_file.request_properties_from_element("face", {"vertex_indices"}, 0);
    } catch (...) {
        faces = ply_file.request_properties_from_element("face", {"vertex_index"}, 0);
    }
    ply_file.read(file);

    MeshDataWithMaterials result{};
    auto &data = result.Mesh;
    data.Positions.reserve(vertices->count);
    const auto AddVertices = [&](const auto *raw) {
        for (size_t i = 0; i < vertices->count; ++i) {
            data.Positions.emplace_back(raw[i * 3], raw[i * 3 + 1], raw[i * 3 + 2]);
        }
    };
    if (vertices->t == tinyply::Type::FLOAT32) AddVertices(reinterpret_cast<const float *>(vertices->buffer.get()));
    else if (vertices->t == tinyply::Type::FLOAT64) AddVertices(reinterpret_cast<const double *>(vertices->buffer.get()));
    else throw std::runtime_error{"Unsupported vertex type"};

    const std::span face_buf{faces->buffer.get(), faces->buffer.size_bytes()};
    size_t idx_size;
    switch (faces->t) {
        case tinyply::Type::UINT32:
        case tinyply::Type::INT32: idx_size = 4; break;
        case tinyply::Type::UINT16:
        case tinyply::Type::INT16: idx_size = 2; break;
        case tinyply::Type::UINT8:
        case tinyply::Type::INT8: idx_size = 1; break;
        default: throw std::runtime_error{"Unsupported index type"};
    }

    size_t offset = 0;
    data.ReserveFaces(uint32_t(faces->count), 3u);
    std::vector<uint32_t> face_verts;
    for (size_t f = 0; f < faces->count; ++f) {
        const auto face_size = faces->list_sizes.empty() ? face_buf.size() / idx_size / faces->count : faces->list_sizes[f];
        face_verts.clear();
        for (size_t v = 0; v < face_size; ++v) {
            uint32_t vi = 0;
            std::memcpy(&vi, &face_buf[offset], idx_size);
            offset += idx_size;
            if (vi >= vertices->count) throw std::runtime_error{std::format("PLY '{}' references invalid vertex index {}.", path.string(), vi)};
            face_verts.emplace_back(vi);
        }
        data.AddFace(face_verts);
    }

    if (colors && colors->count == vertices->count && data.FaceCount() > 0) {
        // Average vertex colors into one albedo because rendering lacks a vertex color channel.
        const auto avg = ComputeAverageVertexColor(*colors);
        result.Materials.emplace_back(ObjPlyMaterial{.BaseColorFactor = {avg.x, avg.y, avg.z, 1.f}, .MetallicFactor = 0.f, .RoughnessFactor = 1.f, .Name = "VertexColor"});
        result.Primitives.ElementPrimitiveIndices = std::vector<uint32_t>(data.FaceCount(), 0u);
        result.Primitives.MaterialIndices = std::vector<uint32_t>{0u};
    }

    return result;
}

} // namespace

std::expected<MeshDataWithMaterials, std::string> ReadMeshFile(const std::filesystem::path &path) {
    auto ext = path.extension().string();
    std::ranges::transform(ext, ext.begin(), [](unsigned char c) { return std::tolower(c); });
    try {
        if (ext == ".ply") return ReadPly(path);
        if (ext == ".obj") return ReadObj(path);
    } catch (const std::exception &e) {
        return std::unexpected{e.what()};
    }
    return std::unexpected{"Unsupported file format: " + ext};
}
