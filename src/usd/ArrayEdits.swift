import Foundation
import USDKit

// USDKit exposes an authored VtArrayEdit as an opaque USDValue. Ask the layer
// writer for its operations and the layer reader for the typed literal values.
// Only the edit passes through a text layer, never the underlying point array.
private func operations(_ value: USDValue, type: String) throws -> [String] {
    let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".usda")
    defer { try? FileManager.default.removeItem(at: file) }
    let layer = try USDLayer()
    try layer.importContents(from: "#usda 1.0\ndef \"P\" {\n \(type) a\n}\n")
    layer.setField(at: "/P.a", name: DefaultField, value: value)
    try layer.export(to: file)
    let text = try String(contentsOf: file, encoding: .utf8)
    guard let start = text.range(of: "edit [")?.upperBound, let end = text.lastIndex(of: "]"), start <= end else { throw CocoaError(.fileReadCorruptFile) }
    return text[start..<end].split(separator: ";").map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
}

struct ArrayOpinions {
    final class Site {
        let layer: USDLayer
        let path: USDLayer.Path
        let times: [Double]
        private var last: (USDValue, [String])?

        init(layer: USDLayer, path: USDLayer.Path, times: [Double]) {
            self.layer = layer
            self.path = path
            self.times = times
        }

        func commands(_ value: USDValue, type: String) throws -> [String] {
            if let last, last.0 == value { return last.1 }
            let result = try operations(value, type: type)
            last = (value, result)
            return result
        }

        func value(_ time: Double?) -> USDValue? {
            if let time, let (key, _) = times.bracket(time) {
                return layer.timeSample(at: path, time: .init(key))
            }
            return layer.field(at: path, name: DefaultField)
        }
    }
    let sites: [Site]
    let times: [Double]
    let type: String

    func read<T: FlatValue>(_ b: StageBox, _ time: Double?, _: T.Type) throws -> USDArray<T>? {
        var edits: [[String]] = []
        var result = [T]()
        for site in sites {
            guard let value = site.value(time) else { continue }
            if value.typeName.contains("ArrayEdit") {
                edits.append(try site.commands(value, type: type))
            } else {
                guard value.isArray, let base: USDArray<T> = convert(b, value) else { return nil }
                result = Array(base)
                break
            }
        }
        if time == nil && edits.isEmpty && result.isEmpty { return nil }
        func index(_ token: String) -> Int? {
            guard token.first == "[", token.last == "]", let n = Int(token.dropFirst().dropLast()) else { return nil }
            return n < 0 ? result.count + n : n
        }
        func element(_ token: String) throws -> T? {
            if let n = index(token) { return result.indices.contains(n) ? result[n] : nil }
            let layer = try USDLayer()
            try layer.importContents(from: "#usda 1.0\ndef \"P\" {\n \(type) a = [\(token)]\n}\n")
            guard let v = layer.field(at: "/P.a", name: DefaultField), let data: USDArray<T> = convert(b, v), data.count == 1 else { return nil }
            return data[0]
        }
        for edit in edits.reversed() {
            for operation in edit {
                let fields = operation.split(maxSplits: 1, whereSeparator: \.isWhitespace)
                guard fields.count == 2 else { return nil }
                let args = String(fields[1])
                switch fields[0] {
                case "erase":
                    if let n = index(args), result.indices.contains(n) { result.remove(at: n) }
                case "append", "prepend":
                    if let v = try element(args) { result.insert(v, at: fields[0] == "append" ? result.count : 0) }
                case "write", "insert":
                    let write = fields[0] == "write"
                    let pair = args.components(separatedBy: write ? " to " : " at ")
                    guard pair.count == 2, let n = index(pair[1]) else { return nil }
                    guard n >= 0, n < result.count || (!write && n == result.count), let v = try element(pair[0]) else { continue }
                    if write { result[n] = v } else { result.insert(v, at: n) }
                case "maxsize", "minsize", "resize":
                    let pair = args.components(separatedBy: " fill ")
                    guard let count = Int(pair[0]), count >= 0 else { return nil }
                    if count < result.count && fields[0] != "minsize" { result.removeLast(result.count - count) }
                    if count > result.count && fields[0] != "maxsize" {
                        guard count <= Int(Int32.max) / MemoryLayout<T>.stride else { return nil }
                        let zero = [UInt8](repeating: 0, count: MemoryLayout<T>.stride).withUnsafeBytes { $0.loadUnaligned(as: T.self) }
                        guard let fill = pair.count > 1 ? try element(pair[1]) : zero else { return nil }
                        result.append(contentsOf: repeatElement(fill, count: count - result.count))
                    }
                default: return nil
                }
            }
        }
        return USDArray(result)
    }

    func sample<T: FlatValue>(_ b: StageBox, _ time: Double?, _: T.Type) throws -> USDArray<T>? {
        guard let time, let (lower, upper) = times.bracket(time) else { return try read(b, nil, T.self) }
        guard let a = try read(b, lower, T.self) else { return nil }
        guard !b.held, time > lower, upper > lower, let z = try read(b, upper, T.self) else { return a }
        // Let USDKit apply the stage's normal array interpolation rules to the resolved bracket.
        let scratch = USDStage(displayName: "bracket")
        let attr = scratch.definePrim(at: ScratchPath, type: USDToken()).makeAttribute(named: "a", as: USDArray<T>.valueType)
        attr.setValue(a, at: .init(lower))
        attr.setValue(z, at: .init(upper))
        return attr.value(at: .init(time))
    }
}

extension StageBox {
    // Collect opinions in strength order, following the namespace through nested assets.
    func arrayEdits(_ a: USDPrim.Attribute) -> ArrayOpinions? {
        if let cached = edits[a] { return cached }
        guard USDPrim.Property(a).isAuthored else { return nil }
        var sites = [ArrayOpinions.Site]()
        var seen = Set<Site>()
        var edited = false
        var times = Set<Double>()
        func collect(_ root: USDLayer, _ path: USDLayer.Path) -> Bool {
            guard seen.insert(Site(layer: root.identifier, path: path)).inserted else { return false }
            for layer in layers(of: root) where layer.specType(at: path) != nil {
                let keys = layer.timeSamples(at: path).map(\.value).sorted()
                let site = ArrayOpinions.Site(layer: layer, path: path, times: keys)
                sites.append(site)
                guard let opinion = site.value(keys.first) else { continue }
                times.formUnion(keys)
                if !opinion.typeName.contains("ArrayEdit") { return true }
                edited = true
            }
            return firstSource(root, path, forGeometry: false, matching: collect) != nil
        }
        _ = collect(stage.rootLayer, a.path)
        let result = edited ? ArrayOpinions(sites: sites, times: times.sorted(), type: a.typeName.description) : nil
        edits.updateValue(result, forKey: a)
        return result
    }
}
