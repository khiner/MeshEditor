// See StageApi.h for C declarations, storage types and handle lifetimes.

import Foundation
import System
import USDKit

extension Array where Element == Double {
    func bracket(_ time: Double) -> (Double, Double)? {
        guard !self.isEmpty else { return nil }
        var lo = 0, hi = self.count
        while lo < hi {
            let mid = (lo + hi) / 2
            if self[mid] <= time { lo = mid + 1 } else { hi = mid }
        }
        return (self[Swift.max(0, lo - 1)], self[Swift.min(lo, count - 1)])
    }
}

final class StageBox {
    let stage: USDStage
    let authoredLayer: USDLayer
    var held = false
    var sampling = false
    var schedules: [USDPrim.Attribute: [Double]] = [:]
    var edits: [USDPrim.Attribute: ArrayOpinions?] = [:]
    var arrays: [USDPrim.Attribute: (time: Double?, value: Any, bytes: Int)] = [:]
    var bytes = 0
    func clearSamples() {
        geometrySpecs.removeAll()
        schedules.removeAll()
        edits.removeAll()
        arrays.removeAll()
        bytes = 0
    }

    func times(_ attribute: USDPrim.Attribute) -> [Double] {
        if let times = schedules[attribute] { return times }
        var times = attribute.timeSamples.compactMap(\.value).sorted()
        if !times.isEmpty && attribute.typeName.description.hasSuffix("[]"), let source = arrayEdits(attribute) { times = source.times }
        schedules[attribute] = times
        return times
    }

    func brackets(_ index: Int32, _ time: Double) -> (Double, Double)? {
        let attribute = attributes[Int(index)]
        // USDKit offers interval queries on transform operations only. Keep the
        // composed schedule for each geometry attribute across sample reads.
        return times(attribute).bracket(time)
    }
    var prims: [USDPrim]
    var attributes: [USDPrim.Attribute] = []
    var relationships: [USDPrim.Relationship] = []
    // Use root-layer fields at ScratchPath for typed USDValue conversion.
    lazy var scratchStage: USDStage = {
        let stage = USDStage(displayName: "scratch")
        _ = stage.definePrim(at: ScratchPath, type: USDToken())
        return stage
    }()
    var scratchLayer: USDLayer { scratchStage.rootLayer }
    // Flatten on first read after registering all prototypes.
    lazy var anchor: Anchor? = flattenedAnchor(self)
    // First instance per prototype path
    var prototypeInstances: [String: USDLayer.Path] = [:]

    struct Site: Hashable {
        let layer: String
        let path: USDLayer.Path
    }
    private var geometryLayers: [String: [USDLayer]] = [:]
    private var geometrySpecs: [Site: [USDPrim.Reference]] = [:]
    private var openedLayers: [String: USDLayer?] = [:]

    func layer(_ asset: String, relativeTo anchor: USDLayer) -> USDLayer? {
        let path: String
        if asset.hasPrefix("/") {
            path = asset
        } else if let base = anchor.resolvedPath?.string, !base.contains("[") {
            path = URL(fileURLWithPath: base).deletingLastPathComponent().appendingPathComponent(asset).standardizedFileURL.path
        } else {
            return nil
        }
        if let opened = openedLayers[path] { return opened }
        let opened: USDLayer? = stage.isLayerMuted(path) ? nil : (USDLayer.find(identifier: path) ?? (try? USDLayer.open(path)))
        openedLayers.updateValue(opened, forKey: path)
        return opened
    }

    func layers(of root: USDLayer) -> [USDLayer] {
        if let cached = geometryLayers[root.identifier] { return cached }
        var result: [USDLayer] = []
        var seen: Set<String> = []
        func append(_ current: USDLayer) {
            guard seen.insert(current.identifier).inserted else { return }
            result.append(current)
            for sublayer in current.subLayerPaths {
                if let loaded = layer(sublayer.resolvedPath ?? sublayer.authoredPath, relativeTo: current) { append(loaded) }
            }
        }
        append(root)
        geometryLayers[root.identifier] = result
        return result
    }

    private func geometryReferences(in stack: USDLayer, layer: USDLayer, at path: USDLayer.Path) -> [USDPrim.Reference] {
        let key = Site(layer: layer.identifier, path: path)
        if let cached = geometrySpecs[key] { return cached }
        var arcs = layer.prim(at: path)?.references ?? []
        if stack.identifier == stage.rootLayer.identifier, case let prim = stage.prim(at: path), prim.isValid {
            let sets = prim.variantSets
            for set in sets.names {
                guard let choice = sets[set]?.selection else { continue }
                let branch = path.appending(variantSet: USDToken(set), variant: USDToken(choice))
                arcs += layer.prim(at: branch)?.references ?? []
            }
        }
        let result = arcs.filter { $0.layerOffset == USDLayer.TimeOffset() }
        geometrySpecs[key] = result
        return result
    }

    // Geometry sharing requires unretimed references, including the selected variant.
    // Array edits compose over weaker references and payloads on the property owner.
    func firstSource(_ stack: USDLayer, _ path: USDLayer.Path, forGeometry: Bool,
                     matching accept: (USDLayer, USDLayer.Path) -> Bool) -> (USDLayer, USDLayer.Path)? {
        let layers = layers(of: stack)
        var owner = forGeometry ? path : path.parent
        while let at = owner, at != .absoluteRoot {
            for authored in layers {
                func resolve(_ asset: String?, _ target: USDLayer.Path?) -> (USDLayer, USDLayer.Path)? {
                    guard let child = asset.map({ layer($0, relativeTo: authored) }) ?? stack,
                          let dest = target ?? child.defaultPrim.map({ USDLayer.Path($0.string.hasPrefix("/") ? $0.string : "/" + $0.string) }),
                          dest.description.hasPrefix("/") else { return nil }
                    let source = at == path ? dest : path.relative(to: at).absolute(at: dest)
                    return accept(child, source) ? (child, source) : nil
                }
                let spec = forGeometry ? nil : authored.prim(at: at)
                let references = forGeometry ? geometryReferences(in: stack, layer: authored, at: at) : spec?.references ?? []
                for ref in references {
                    if let result = resolve(ref.isInternal ? nil : ref.assetPath, ref.primPath) { return result }
                }
                for ref in spec?.payloads ?? [] {
                    if let result = resolve(ref.assetPath, ref.primPath) { return result }
                }
            }
            owner = at.parent
        }
        return nil
    }

    func geometrySource(of path: USDLayer.Path) -> String? {
        let placement = stage.prim(at: path)
        guard placement.isValid else { return nil }
        let type: USDToken? = placement.metadata(TypeName)
        let root = stage.rootLayer
        func matches(_ asset: USDLayer, _ source: USDLayer.Path) -> Bool {
            if asset.identifier != root.identifier { return layers(of: asset).contains { $0.prim(at: source) != nil } }
            let prim = stage.prim(at: source)
            guard prim.isValid, let sourceType: USDToken = prim.metadata(TypeName) else { return false }
            return sourceType == type
        }
        var stack = root
        var source = path
        var visited: Set<Site> = [Site(layer: root.identifier, path: path)]
        while let (layer, next) = firstSource(stack, source, forGeometry: true, matching: matches),
              visited.insert(Site(layer: layer.identifier, path: next)).inserted {
            stack = layer
            source = next
        }
        if stack.identifier != root.identifier { return stack.identifier + ":" + source.description }
        return source == path ? nil : source.description
    }

    init(_ stage: USDStage, authoredLayer: USDLayer? = nil) {
        self.stage = stage
        self.authoredLayer = authoredLayer ?? stage.rootLayer
        prims = [stage.pseudoRoot]
    }
}

let ScratchPath = USDLayer.Path("/Scratch")
let ScratchField = USDToken("value")
let AnchorPath = USDLayer.Path("/Anchor")
let DefaultField = USDToken("default")
let CustomData = USDToken("customData")
let TypeName = USDToken("typeName")
let VariantSelection = USDToken("variantSelection")
let Active = USDToken("active")
let ApiSchemas = USDToken("apiSchemas")
let PropertyOrder = USDToken("propertyOrder")
let TransformOrder = USDToken("xformOpOrder")
let ResetTransformStack = USDToken("!resetXformStack!")

func box(_ stage: UnsafeMutableRawPointer) -> StageBox { Unmanaged<StageBox>.fromOpaque(stage).takeUnretainedValue() }

func string(_ text: UsdText) -> String {
    text.Count == 0 ? "" : String(decoding: UnsafeRawBufferPointer(start: text.Data, count: Int(text.Count)), as: UTF8.self)
}

func timeCode(_ time: Double, _ atDefault: Bool) -> USDStage.TimeCode { atDefault ? .default : USDStage.TimeCode(time) }

func append(_ b: StageBox, _ prim: USDPrim) -> Int32 {
    guard prim.isValid else { return -1 }
    b.prims.append(prim)
    return Int32(b.prims.count - 1)
}

func appendRange(_ b: StageBox, _ prims: [USDPrim], _ first: UnsafeMutablePointer<Int32>) -> Int32 {
    first.pointee = Int32(b.prims.count)
    b.prims.append(contentsOf: prims)
    return Int32(prims.count)
}

func object(_ b: StageBox, _ kind: UsdObjectKind, _ index: Int32) -> any USDStage.Object.MetadataCollection {
    switch kind {
        case .prim: b.prims[Int(index)]
        case .attribute: b.attributes[Int(index)]
        case .relationship: b.relationships[Int(index)]
    }
}

func overSpec(_ layer: USDLayer, _ path: USDLayer.Path) -> USDPrim.Spec? {
    if let spec = layer.prim(at: path) { return spec }
    guard let parentPath = path.parent else { return nil }
    let created: USDPrim.Spec?
    if parentPath == .absoluteRoot {
        created = USDPrim.Spec(parentLayer: layer, name: path.name, specifier: .over, typeName: "")
    } else {
        guard let parent = overSpec(layer, parentPath) else { return nil }
        created = USDPrim.Spec(parentPrimSpec: parent, name: path.name, specifier: .over, typeName: "")
    }
    // Clear the placeholder type authored for a typeless prim.
    if let created { layer.setField(at: created.path, name: TypeName, value: USDValue()) }
    return created
}

func send(_ value: String, _ context: UnsafeMutableRawPointer?, _ sink: UsdStringSink) {
    var value = value
    value.withUTF8 { sink(context, UnsafeRawPointer($0.baseAddress)?.assumingMemoryBound(to: CChar.self), Int64($0.count)) }
}

func sendEvent(_ value: String, _ event: UsdValueEvent, _ storage: UsdStorage, _ isArray: Bool, _ context: UnsafeMutableRawPointer?, _ sink: UsdValueSink) {
    var value = value
    value.withUTF8 { sink(context, event, storage, isArray, UnsafeRawPointer($0.baseAddress), Int64($0.count)) }
}

func convert<T: USDPrim.Attribute.Value>(_ b: StageBox, _ value: USDValue) -> T? {
    b.scratchLayer.setField(at: ScratchPath, name: ScratchField, value: value)
    let converted: T? = T._get(layer: b.scratchLayer, path: ScratchPath, fieldName: ScratchField, defaultValue: nil)
    return converted
}

// MARK: Flat values

typealias FlatValue = USDPrim.Attribute.Value & USDValueProtocol

let FlatTypes: [UsdStorage: any FlatValue.Type] = [
    .bool: Bool.self, .uChar: UInt8.self, .int: Int32.self, .uInt: UInt32.self, .int64: Int64.self, .uInt64: UInt64.self,
    .half: Float16.self, .float: Float.self, .double: Double.self,
    .int2: USDValue.Vec2i.self, .int3: USDValue.Vec3i.self, .int4: USDValue.Vec4i.self,
    .half2: USDValue.Vec2h.self, .half3: USDValue.Vec3h.self, .half4: USDValue.Vec4h.self,
    .float2: USDValue.Vec2f.self, .float3: USDValue.Vec3f.self, .float4: USDValue.Vec4f.self,
    .double2: USDValue.Vec2d.self, .double3: USDValue.Vec3d.self, .double4: USDValue.Vec4d.self,
    .quath: USDValue.Quath.self, .quatf: USDValue.Quatf.self, .quatd: USDValue.Quatd.self,
    .matrix2d: USDValue.Matrix2d.self, .matrix3d: USDValue.Matrix3d.self, .matrix4d: USDValue.Matrix4d.self,
]

// USDArray follows VtArray layout with count in the first word and data address in the last.
func storageAddress<T>(_ array: USDArray<T>) -> UnsafeRawPointer? {
    withUnsafeBytes(of: array) { $0.load(fromByteOffset: 32, as: UnsafeRawPointer?.self) }
}

func checkAddressPath<T: FlatValue>(_: T.Type, _ storage: UsdStorage) -> Bool {
    precondition(MemoryLayout<T>.size == Int(UsdStorageSize(storage)) && MemoryLayout<T>.stride == MemoryLayout<T>.size, "USD element size mismatch")
    let count = 7
    let bytes = UnsafeMutableRawBufferPointer.allocate(byteCount: count * MemoryLayout<T>.stride, alignment: 16)
    defer { bytes.deallocate() }
    // Use valid Bool bytes for patterns valid across all element types.
    for i in 0 ..< bytes.count { bytes[i] = UInt8((i / 3 + i / MemoryLayout<T>.stride) & 1) }
    let source = UnsafeRawPointer(bytes.baseAddress!)
    var built = USDArray<T>()
    T._reserveCapacity(count, in: &built)
    for i in 0 ..< count { built.append(source.loadUnaligned(fromByteOffset: i * MemoryLayout<T>.stride, as: T.self)) }
    guard withUnsafeBytes(of: built, { $0.load(as: Int.self) }) == count, let data = storageAddress(built) else { return false }
    return memcmp(data, source, count * MemoryLayout<T>.stride) == 0
}

// Check Swift sizes against StageApi.h and verify array storage addresses once before crossing the interface.
let AddressPathWorks: Bool = {
    guard MemoryLayout<USDArray<Float>>.size == 40 else { return false }
    for (storage, type) in FlatTypes where !checkAddressPath(type, storage) { return false }
    return true
}()

// Retain an array copy to keep element addresses valid.
func view<T: FlatValue>(_ array: USDArray<T>) -> UsdArrayView {
    precondition(AddressPathWorks, "USDArray layout mismatch")
    return UsdArrayView(Holder: Unmanaged.passRetained(array as AnyObject).toOpaque(), Data: storageAddress(array), Count: Int64(array.count))
}

func sendFlatValue<T: FlatValue>(_: T.Type, _ b: StageBox, _ value: USDValue, _ storage: UsdStorage, _ isArray: Bool, _ context: UnsafeMutableRawPointer?, _ sink: UsdValueSink) -> Bool {
    if isArray {
        guard let array = convert(b, value) as USDArray<T>? else { return false }
        let out = view(array)
        sink(context, .elements, storage, true, out.Data, out.Count)
        Unmanaged<AnyObject>.fromOpaque(out.Holder).release()
    } else {
        guard let scalar = value.value(as: T.self) else { return false }
        withUnsafeBytes(of: scalar) { sink(context, .elements, storage, false, $0.baseAddress, 1) }
    }
    return true
}

func getFlat<T: FlatValue>(_: T.Type, _ attribute: USDPrim.Attribute, _ time: USDStage.TimeCode, _ out: UnsafeMutableRawPointer) -> Bool {
    guard let value: T = attribute.value(at: time) else { return false }
    out.storeBytes(of: value, as: T.self)
    return true
}

func getFlatArray<T: FlatValue>(_: T.Type, _ b: StageBox, _ attribute: USDPrim.Attribute, _ time: USDStage.TimeCode, _ key: Double?, _ out: UnsafeMutablePointer<UsdArrayView>) -> Bool {
    let cache = b.sampling && time.value != nil
    if cache, let entry = b.arrays[attribute], entry.time == key, let array = entry.value as? USDArray<T> {
        out.pointee = view(array)
        return true
    }
    let resolved: USDArray<T>?
    if let edits = b.arrayEdits(attribute) {
        resolved = try? edits.sample(b, time.value, T.self)
    } else {
        resolved = attribute.value(at: time)
    }
    guard let array = resolved else { return false }
    let size = array.count * MemoryLayout<T>.stride, budget = 64 << 20
    if cache && size <= budget {
        b.bytes -= b.arrays[attribute]?.bytes ?? 0
        if b.bytes + size > budget { b.arrays.removeAll(keepingCapacity: true); b.bytes = 0 }
        b.arrays[attribute] = (key, array, size)
        b.bytes += size
    }
    out.pointee = view(array)
    return true
}

// MARK: Text values

// Send non-flat types one element per event.
protocol TextValue: USDPrim.Attribute.Value, USDValueProtocol {
    func send(_ isArray: Bool, _ context: UnsafeMutableRawPointer?, _ sink: UsdValueSink)
}

extension String: TextValue {
    func send(_ isArray: Bool, _ context: UnsafeMutableRawPointer?, _ sink: UsdValueSink) { sendEvent(self, .string, .string, isArray, context, sink) }
}

extension USDToken: TextValue {
    func send(_ isArray: Bool, _ context: UnsafeMutableRawPointer?, _ sink: UsdValueSink) { sendEvent(string, .string, .token, isArray, context, sink) }
}

extension USDLayer.AssetPath: TextValue {
    func send(_ isArray: Bool, _ context: UnsafeMutableRawPointer?, _ sink: UsdValueSink) {
        sendEvent(authoredPath, .string, .asset, isArray, context, sink)
        sendEvent(resolvedPath ?? "", .resolved, .asset, isArray, context, sink)
    }
}

extension USDLayer.PathExpression: TextValue {
    func send(_ isArray: Bool, _ context: UnsafeMutableRawPointer?, _ sink: UsdValueSink) { sendEvent(text, .string, .pathExpression, isArray, context, sink) }
}

extension USDLayer.TimeCode: TextValue {
    func send(_ isArray: Bool, _ context: UnsafeMutableRawPointer?, _ sink: UsdValueSink) {
        var time = value
        sink(context, .elements, .timeCode, isArray, &time, 1)
    }
}

let TextTypes: [UsdStorage: any TextValue.Type] = [
    .string: String.self, .token: USDToken.self, .asset: USDLayer.AssetPath.self, .pathExpression: USDLayer.PathExpression.self, .timeCode: USDLayer.TimeCode.self,
]

func sendText<T: TextValue>(_ value: T?, _ context: UnsafeMutableRawPointer?, _ sink: UsdValueSink) -> Bool {
    guard let value else { return false }
    value.send(false, context, sink)
    return true
}

func sendTextArray<T: TextValue>(_ array: USDArray<T>?, _ storage: UsdStorage, _ context: UnsafeMutableRawPointer?, _ sink: UsdValueSink) -> Bool {
    guard let array else { return false }
    if array.isEmpty { sink(context, .elements, storage, true, nil, 0) }
    for element in array { element.send(true, context, sink) }
    return true
}

func sendTextValue<T: TextValue>(_: T.Type, _ b: StageBox, _ value: USDValue, _ storage: UsdStorage, _ isArray: Bool, _ context: UnsafeMutableRawPointer?, _ sink: UsdValueSink) -> Bool {
    isArray ? sendTextArray(convert(b, value) as USDArray<T>?, storage, context, sink) : sendText(value.value(as: T.self), context, sink)
}

func getText<T: TextValue>(_: T.Type, _ attribute: USDPrim.Attribute, _ time: USDStage.TimeCode, _ storage: UsdStorage, _ isArray: Bool, _ context: UnsafeMutableRawPointer?, _ sink: UsdValueSink) -> Bool {
    isArray ? sendTextArray(attribute.value(at: time) as USDArray<T>?, storage, context, sink) : sendText(attribute.value(at: time) as T?, context, sink)
}

// MARK: Generic values

let StorageOfValueName: [String: UsdStorage] = [
    "bool": .bool, "unsigned char": .uChar, "int": .int, "unsigned int": .uInt, "long long": .int64, "unsigned long long": .uInt64,
    "pxr_half::half": .half, "float": .float, "double": .double, "SdfTimeCode": .timeCode,
    "string": .string, "TfToken": .token, "SdfAssetPath": .asset, "SdfPathExpression": .pathExpression,
    "GfVec2i": .int2, "GfVec3i": .int3, "GfVec4i": .int4, "GfVec2h": .half2, "GfVec3h": .half3, "GfVec4h": .half4,
    "GfVec2f": .float2, "GfVec3f": .float3, "GfVec4f": .float4, "GfVec2d": .double2, "GfVec3d": .double3, "GfVec4d": .double4,
    "GfQuath": .quath, "GfQuatf": .quatf, "GfQuatd": .quatd, "GfMatrix2d": .matrix2d, "GfMatrix3d": .matrix3d, "GfMatrix4d": .matrix4d,
    "VtDictionary": .dictionary,
]

// Send sorted dictionary leaves after colon-separated key paths and one Unsupported Elements event per unsupported leaf.
func sendValue(_ b: StageBox, _ value: USDValue, _ prefix: String, _ context: UnsafeMutableRawPointer?, _ sink: UsdValueSink) -> Bool {
    let name = value.typeName
    if name.contains("vector<TfToken") {
        b.scratchLayer.setField(at: ScratchPath, name: PropertyOrder, value: value)
        let tokens = b.scratchLayer.prim(at: ScratchPath)?.propertyOrder ?? []
        if tokens.isEmpty { sink(context, .elements, .tokenList, true, nil, 0) }
        for token in tokens { sendEvent(token.string, .string, .tokenList, true, context, sink) }
        return true
    }
    // Apply int64 list operations before sending items such as inactiveIds.
    if name == "SdfListOp<long long>" {
        guard let operation = value.value(as: USDLayer.ListOperation<Int64>.self) else { return false }
        operation.appliedItems.withUnsafeBufferPointer { sink(context, .elements, .int64, true, $0.baseAddress, Int64($0.count)) }
        return true
    }
    let isArray = name.hasPrefix("VtArray<")
    guard let storage = StorageOfValueName[isArray ? String(name.dropFirst(8).dropLast()) : name] else { return false }
    if let type = FlatTypes[storage] { return sendFlatValue(type, b, value, storage, isArray, context, sink) }
    if let type = TextTypes[storage] { return sendTextValue(type, b, value, storage, isArray, context, sink) }
    guard !isArray else { return false }
    b.scratchLayer.setField(at: ScratchPath, name: CustomData, value: value)
    let entries = b.scratchLayer.prim(at: ScratchPath)?.customData ?? [:]
    for key in entries.keys.sorted() {
        let entry = entries[key]!
        let path = prefix.isEmpty ? key : prefix + ":" + key
        if entry.typeName != "VtDictionary" {
            sendEvent(path, .key, .unsupported, false, context, sink)
            if !sendValue(b, entry, path, context, sink) { sink(context, .elements, .unsupported, false, nil, 0) }
        } else {
            _ = sendValue(b, entry, path, context, sink)
        }
    }
    return true
}

// MARK: Stage

@_cdecl("usd_open")
public func usd_open(_ path: UsdText, _ loadPayloads: Bool, _ selections: UnsafePointer<UsdText>?, _ selectionCount: Int32) -> UnsafeMutableRawPointer? {
    var session: USDLayer?
    if selectionCount > 0 {
        guard let layer = try? USDLayer() else { return nil }
        for i in 0..<Int(selectionCount) {
            guard let path = USDLayer.Path(validating: string(selections![4 * i])), let spec = overSpec(layer, path) else { continue }
            let set = USDToken(string(selections![4 * i + 1])), variant = string(selections![4 * i + 2])
            // Instance proxies cannot own overrides. Expand just the ancestors of this choice in the temporary layer.
            let instance = string(selections![4 * i + 3])
            if !instance.isEmpty {
                var parent = path.parent
                while let at = parent, at.description == instance || at.description.hasPrefix(instance + "/") {
                    layer.setField(at: at, name: USDToken("instanceable"), value: USDValue(false))
                    parent = at.parent
                }
            }
            if variant.isEmpty { spec.blockVariantSelection(for: set) } else { spec.setVariantSelection(for: set, to: USDToken(variant)) }
        }
        session = layer
    }
    guard let stage = try? USDStage.open(FilePath(string(path)), sessionLayer: session, options: loadPayloads ? [] : [.loadRule(.none)]) else { return nil }
    return Unmanaged.passRetained(StageBox(stage)).toOpaque()
}

@_cdecl("usd_open_over")
public func usd_open_over(_ stage: UnsafeMutableRawPointer, _ prims: UnsafePointer<Int32>?, _ count: Int32) -> UnsafeMutableRawPointer? {
    guard let layer = try? USDLayer() else { return nil }
    let b = box(stage)
    layer.subLayerPaths = [USDLayer.AssetPath(b.stage.rootLayer.identifier)]
    for i in 0..<Int(count) {
        let prim = b.prims[Int(prims![i])]
        _ = overSpec(layer, prim.path)
        var parent = prim.parent
        while let next = parent {
            if next.prototype.isValid { overSpec(layer, next.path)?.isInstanceable = false }
            parent = next.parent
        }
    }
    guard let over = try? USDStage.open(rootLayer: layer) else { return nil }
    return Unmanaged.passRetained(StageBox(over, authoredLayer: b.authoredLayer)).toOpaque()
}

@_cdecl("usd_release")
public func usd_release(_ stage: UnsafeMutableRawPointer) { Unmanaged<StageBox>.fromOpaque(stage).release() }

@_cdecl("usd_up_axis")
public func usd_up_axis(_ stage: UnsafeMutableRawPointer, _ context: UnsafeMutableRawPointer?, _ sink: UsdStringSink) {
    send(box(stage).stage.upAxis.string, context, sink)
}

@_cdecl("usd_meters_per_unit")
public func usd_meters_per_unit(_ stage: UnsafeMutableRawPointer) -> Double { box(stage).stage.metersPerUnit }

@_cdecl("usd_time_codes_per_second")
public func usd_time_codes_per_second(_ stage: UnsafeMutableRawPointer) -> Double { box(stage).stage.timeCodesPerSecond }

@_cdecl("usd_time_bounds")
public func usd_time_bounds(_ stage: UnsafeMutableRawPointer, _ range: UnsafeMutablePointer<Double>) -> Bool {
    let b = box(stage)
    let layer = b.stage.rootLayer
    var lo = layer.startTimeCode?.value
    var hi = layer.endTimeCode?.value
    // Layer-local samples omit composed clips and use the wrong clock for offset references.
    if lo == nil || hi == nil {
        var first = Double.infinity, last = -Double.infinity
        for prim in b.prims[0].allDescendants {
            for attribute in prim.authoredAttributes {
                for key in attribute.timeSamples {
                    guard let t = key.value else { continue }
                    first = min(first, t)
                    last = max(last, t)
                }
            }
        }
        if first <= last {
            lo = lo ?? first
            hi = hi ?? last
        }
    }
    guard let start = lo, let end = hi, end >= start else { return false }
    range[0] = start
    range[1] = end
    return true
}

@_cdecl("usd_time_code_range")
public func usd_time_code_range(_ stage: UnsafeMutableRawPointer, _ range: UnsafeMutablePointer<Double>) {
    // Use authored root-layer times because reversed ranges trap in USDStage.timeCodeRange.
    let layer = box(stage).stage.rootLayer
    range[0] = layer.startTimeCode?.value ?? 0
    range[1] = layer.endTimeCode?.value ?? 0
}

@_cdecl("usd_default_prim")
public func usd_default_prim(_ stage: UnsafeMutableRawPointer) -> Int32 {
    let b = box(stage)
    return b.stage.defaultPrim.map { append(b, $0) } ?? -1
}

// MARK: Prims

@_cdecl("usd_prim_at")
public func usd_prim_at(_ stage: UnsafeMutableRawPointer, _ path: UsdText) -> Int32 {
    guard let path = USDLayer.Path(validating: string(path)) else { return -1 }
    let b = box(stage)
    return append(b, b.stage.prim(at: path))
}

@_cdecl("usd_children")
public func usd_children(_ stage: UnsafeMutableRawPointer, _ prim: Int32, _ first: UnsafeMutablePointer<Int32>) -> Int32 {
    let b = box(stage)
    return appendRange(b, b.prims[Int(prim)].allChildren, first)
}

@_cdecl("usd_descendants")
public func usd_descendants(_ stage: UnsafeMutableRawPointer, _ prim: Int32, _ first: UnsafeMutablePointer<Int32>) -> Int32 {
    let b = box(stage)
    return appendRange(b, b.prims[Int(prim)].allDescendants, first)
}

@_cdecl("usd_geometry_source")
public func usd_geometry_source(_ stage: UnsafeMutableRawPointer, _ pathText: UsdText, _ context: UnsafeMutableRawPointer?, _ sink: UsdStringSink) {
    if let path = USDLayer.Path(validating: string(pathText)), let source = box(stage).geometrySource(of: path) {
        send(source, context, sink)
    }
}

@_cdecl("usd_prim_path")
public func usd_prim_path(_ stage: UnsafeMutableRawPointer, _ prim: Int32, _ context: UnsafeMutableRawPointer?, _ sink: UsdStringSink) {
    send(box(stage).prims[Int(prim)].path.description, context, sink)
}

@_cdecl("usd_prim_type")
public func usd_prim_type(_ stage: UnsafeMutableRawPointer, _ prim: Int32, _ context: UnsafeMutableRawPointer?, _ sink: UsdStringSink) {
    let type: USDToken? = box(stage).prims[Int(prim)].metadata(TypeName)
    send(type?.string ?? "", context, sink)
}

@_cdecl("usd_prim_specifier")
public func usd_prim_specifier(_ stage: UnsafeMutableRawPointer, _ prim: Int32) -> UsdSpecifier {
    switch box(stage).prims[Int(prim)].specifier {
        case .def: .def
        case .over: .over
        case .class: .class
        @unknown default: .def
    }
}

@_cdecl("usd_prim_active")
public func usd_prim_active(_ stage: UnsafeMutableRawPointer, _ prim: Int32) -> Bool {
    let active: Bool? = box(stage).prims[Int(prim)].metadata(Active)
    return active ?? true
}

@_cdecl("usd_prototype")
public func usd_prototype(_ stage: UnsafeMutableRawPointer, _ prim: Int32) -> Int32 {
    let b = box(stage)
    let instance = b.prims[Int(prim)]
    let prototype = instance.prototype
    if prototype.isValid, b.prototypeInstances[prototype.path.description] == nil { b.prototypeInstances[prototype.path.description] = instance.path }
    return append(b, prototype)
}

@_cdecl("usd_is_schema")
public func usd_is_schema(_ stage: UnsafeMutableRawPointer, _ prim: Int32, _ schema: UsdText) -> Bool {
    box(stage).prims[Int(prim)].isSchema(USDToken(string(schema)))
}

@_cdecl("usd_has_api_schema")
public func usd_has_api_schema(_ stage: UnsafeMutableRawPointer, _ prim: Int32, _ schema: UsdText) -> Bool {
    box(stage).prims[Int(prim)].hasAPISchema(USDToken(string(schema)))
}

@_cdecl("usd_api_schemas")
public func usd_api_schemas(_ stage: UnsafeMutableRawPointer, _ prim: Int32, _ context: UnsafeMutableRawPointer?, _ sink: UsdStringSink) {
    let schemas = box(stage).prims[Int(prim)].allAuthoredMetadata[ApiSchemas]?.value(as: USDLayer.ListOperation<USDToken>.self)
    for schema in schemas?.appliedItems ?? [] { send(schema.string, context, sink) }
}

@_cdecl("usd_property_names")
public func usd_property_names(_ stage: UnsafeMutableRawPointer, _ prim: Int32, _ context: UnsafeMutableRawPointer?, _ sink: UsdStringSink) {
    for name in box(stage).prims[Int(prim)].propertyNames { send(name.string, context, sink) }
}

@_cdecl("usd_attribute")
public func usd_attribute(_ stage: UnsafeMutableRawPointer, _ prim: Int32, _ name: UsdText) -> Int32 {
    let b = box(stage)
    let attribute = b.prims[Int(prim)].attribute(named: USDToken(string(name)))
    guard attribute.isValid else { return -1 }
    b.attributes.append(attribute)
    return Int32(b.attributes.count - 1)
}

@_cdecl("usd_relationship")
public func usd_relationship(_ stage: UnsafeMutableRawPointer, _ prim: Int32, _ name: UsdText) -> Int32 {
    let b = box(stage)
    let prim = b.prims[Int(prim)]
    let name = USDToken(string(name))
    guard prim.hasRelationship(named: name) else { return -1 }
    b.relationships.append(prim.relationship(named: name))
    return Int32(b.relationships.count - 1)
}

@_cdecl("usd_variant_sets")
public func usd_variant_sets(_ stage: UnsafeMutableRawPointer, _ prim: Int32, _ context: UnsafeMutableRawPointer?, _ sink: UsdStringSink) {
    for name in box(stage).prims[Int(prim)].variantSets.names { send(name, context, sink) }
}

@_cdecl("usd_variants")
public func usd_variants(_ stage: UnsafeMutableRawPointer, _ prim: Int32, _ set: UsdText, _ context: UnsafeMutableRawPointer?, _ sink: UsdStringSink) {
    for name in box(stage).prims[Int(prim)].variantSets[string(set)]?.variantNames ?? [] { send(name, context, sink) }
}

@_cdecl("usd_variant_selection")
public func usd_variant_selection(_ stage: UnsafeMutableRawPointer, _ prim: Int32, _ set: UsdText, _ context: UnsafeMutableRawPointer?, _ sink: UsdStringSink) -> Bool {
    guard let selection = box(stage).prims[Int(prim)].variantSets[string(set)]?.selection else { return false }
    send(selection, context, sink)
    return true
}

@_cdecl("usd_local_transform")
public func usd_local_transform(_ stage: UnsafeMutableRawPointer, _ prim: Int32, _ time: Double, _ atDefault: Bool, _ matrix: UnsafeMutableRawPointer) -> Bool {
    guard let transform = box(stage).prims[Int(prim)].transform(at: timeCode(time, atDefault)) else { return false }
    matrix.storeBytes(of: transform, as: USDValue.Matrix4d.self)
    return true
}

@_cdecl("usd_resets_transform_stack")
public func usd_resets_transform_stack(_ stage: UnsafeMutableRawPointer, _ prim: Int32) -> Bool {
    let order: USDArray<USDToken>? = box(stage).prims[Int(prim)].attribute(named: TransformOrder).value()
    return order.map { $0.contains(ResetTransformStack) } ?? false
}

// MARK: Metadata

@_cdecl("usd_metadata_keys")
public func usd_metadata_keys(_ stage: UnsafeMutableRawPointer, _ kind: UsdObjectKind, _ index: Int32, _ context: UnsafeMutableRawPointer?, _ sink: UsdStringSink) {
    for key in object(box(stage), kind, index).allAuthoredMetadata.keys.map(\.string).sorted() { send(key, context, sink) }
}

@_cdecl("usd_metadata")
public func usd_metadata(_ stage: UnsafeMutableRawPointer, _ kind: UsdObjectKind, _ index: Int32, _ key: UsdText, _ context: UnsafeMutableRawPointer?, _ sink: UsdValueSink) -> Bool {
    let b = box(stage)
    let o = object(b, kind, index)
    let field = USDToken(string(key))
    // Key checks and token reads cost less than fetching the full dictionary.
    guard o.hasAuthoredMetadata(field) else { return false }
    if let token: USDToken = o.metadata(field) { return sendValue(b, USDValue(token), "", context, sink) }
    guard let value = o.allAuthoredMetadata[field] else { return false }
    return sendValue(b, value, "", context, sink)
}

// MARK: Properties

@_cdecl("usd_attribute_type")
public func usd_attribute_type(_ stage: UnsafeMutableRawPointer, _ attribute: Int32, _ context: UnsafeMutableRawPointer?, _ sink: UsdStringSink) {
    send(box(stage).attributes[Int(attribute)].typeName.description, context, sink)
}

@_cdecl("usd_attribute_uniform")
public func usd_attribute_uniform(_ stage: UnsafeMutableRawPointer, _ attribute: Int32) -> Bool {
    box(stage).attributes[Int(attribute)].variability == .uniform
}

func property(_ b: StageBox, _ kind: UsdObjectKind, _ index: Int32) -> USDPrim.Property {
    kind == .attribute ? USDPrim.Property(b.attributes[Int(index)]) : USDPrim.Property(b.relationships[Int(index)])
}

@_cdecl("usd_property_custom")
public func usd_property_custom(_ stage: UnsafeMutableRawPointer, _ kind: UsdObjectKind, _ index: Int32) -> Bool {
    property(box(stage), kind, index).isCustom
}

@_cdecl("usd_property_authored")
public func usd_property_authored(_ stage: UnsafeMutableRawPointer, _ kind: UsdObjectKind, _ index: Int32) -> Bool {
    property(box(stage), kind, index).isAuthored
}

@_cdecl("usd_has_default")
public func usd_has_default(_ stage: UnsafeMutableRawPointer, _ attribute: Int32) -> Bool {
    box(stage).attributes[Int(attribute)].hasAuthoredMetadata(DefaultField)
}

// Spline data is omitted from allAuthoredMetadata and timeSamples.
@_cdecl("usd_has_spline")
public func usd_has_spline(_ stage: UnsafeMutableRawPointer, _ attribute: Int32) -> Bool {
    box(stage).attributes[Int(attribute)].hasAuthoredMetadata(USDToken("spline"))
}

@_cdecl("usd_time_samples")
public func usd_time_samples(_ stage: UnsafeMutableRawPointer, _ attribute: Int32, _ context: UnsafeMutableRawPointer?, _ sink: UsdDoublesSink) {
    // Negative layer scales reverse USDKit sample order.
    let times = box(stage).times(box(stage).attributes[Int(attribute)])
    times.withUnsafeBufferPointer { sink(context, $0.baseAddress, Int64($0.count)) }
}

@_cdecl("usd_connections")
public func usd_connections(_ stage: UnsafeMutableRawPointer, _ attribute: Int32, _ context: UnsafeMutableRawPointer?, _ sink: UsdStringSink) {
    for path in box(stage).attributes[Int(attribute)].connections { send(path.description, context, sink) }
}

@_cdecl("usd_targets")
public func usd_targets(_ stage: UnsafeMutableRawPointer, _ relationship: Int32, _ context: UnsafeMutableRawPointer?, _ sink: UsdStringSink) {
    for path in box(stage).relationships[Int(relationship)].targets { send(path.description, context, sink) }
}

@_cdecl("usd_cache_layers")
public func usd_cache_layers(_ stage: UnsafeMutableRawPointer, _ context: UnsafeMutableRawPointer?, _ sink: UsdStringSink) {
    let b = box(stage)
    var seen: Set<String> = []
    func visit(_ layer: USDLayer) {
        guard seen.insert(layer.identifier).inserted else { return }
        if let path = layer.resolvedPath?.string { send(path, context, sink) }
        var paths = layer.subLayerPaths.map { $0.resolvedPath ?? $0.authoredPath }
        func clips(_ value: USDValue) {
            if value.typeName == "VtDictionary" {
                b.scratchLayer.setField(at: ScratchPath, name: CustomData, value: value)
                let entries = b.scratchLayer.prim(at: ScratchPath)?.customData ?? [:]
                for entry in entries.values { clips(entry) }
            } else if value.typeName == "SdfAssetPath", let asset = value.value(as: USDLayer.AssetPath.self) {
                paths.append(asset.authoredPath)
            } else if value.typeName == "VtArray<SdfAssetPath>", let assets: USDArray<USDLayer.AssetPath> = convert(b, value) {
                for asset in assets { paths.append(asset.authoredPath) }
            }
        }
        layer.traverse(at: .absoluteRoot) { path in
            guard let prim = layer.prim(at: path) else { return }
            for ref in prim.references ?? [] { if let asset = ref.assetPath { paths.append(asset) } }
            for payload in prim.payloads ?? [] { if let asset = payload.assetPath { paths.append(asset) } }
            if let value = layer.field(at: path, name: USDToken("clips")) { clips(value) }
        }
        for path in Set(paths) where !path.isEmpty {
            if let child = b.layer(path, relativeTo: layer) { visit(child) }
        }
    }
    visit(b.stage.rootLayer)
}

@_cdecl("usd_reload")
public func usd_reload(_ stage: UnsafeMutableRawPointer) -> Bool {
    let b = box(stage)
    b.clearSamples()
    do { try b.stage.reload(); return true } catch { return false }
}

@_cdecl("usd_brackets")
public func usd_brackets(_ stage: UnsafeMutableRawPointer, _ attribute: Int32, _ time: Double,
                         _ lower: UnsafeMutablePointer<Double>, _ upper: UnsafeMutablePointer<Double>) -> Bool {
    guard let pair = box(stage).brackets(attribute, time) else { return false }
    lower.pointee = pair.0
    upper.pointee = pair.1
    return true
}

// A playback reader owns no borrowed handles between requests.
@_cdecl("usd_begin_sample")
public func usd_begin_sample(_ stage: UnsafeMutableRawPointer, _ held: Bool) {
    let b = box(stage)
    b.attributes.removeAll(keepingCapacity: true)
    b.relationships.removeAll(keepingCapacity: true)
    b.prims.removeLast(b.prims.count - 1)
    b.sampling = true
    b.held = held
}

private func sampleTime(_ b: StageBox, _ attribute: Int32, _ time: Double, _ atDefault: Bool) -> USDStage.TimeCode {
    if b.held && !atDefault, let pair = b.brackets(attribute, time) { return USDStage.TimeCode(pair.0) }
    return timeCode(time, atDefault)
}

@_cdecl("usd_get_scalar")
public func usd_get_scalar(_ stage: UnsafeMutableRawPointer, _ attribute: Int32, _ storage: UsdStorage, _ time: Double, _ atDefault: Bool, _ out: UnsafeMutableRawPointer) -> Bool {
    guard let type = FlatTypes[storage] else { return false }
    return getFlat(type, box(stage).attributes[Int(attribute)], sampleTime(box(stage), attribute, time, atDefault), out)
}

@_cdecl("usd_get_array")
public func usd_get_array(_ stage: UnsafeMutableRawPointer, _ attribute: Int32, _ storage: UsdStorage, _ time: Double, _ atDefault: Bool, _ out: UnsafeMutablePointer<UsdArrayView>) -> Bool {
    guard let type = FlatTypes[storage] else { return false }
    let b = box(stage)
    let a = b.attributes[Int(attribute)]
    let code = sampleTime(b, attribute, time, atDefault)
    if !b.sampling || atDefault { return getFlatArray(type, b, a, code, nil, out) }
    // Value and index arrays have independent schedules. Retain one value per
    // stream, so an animated index table can borrow its static UVs on every frame.
    let key: Double?
    switch storage {
    case .bool, .uChar, .int, .uInt, .int64, .uInt64, .int2, .int3, .int4:
        key = b.brackets(attribute, time)?.0
    default:
        let times = b.times(a)
        key = times.count < 2 ? times.first : code.value
    }
    return getFlatArray(type, b, a, code, key, out)
}

@_cdecl("usd_array_release")
public func usd_array_release(_ holder: UnsafeMutableRawPointer) { Unmanaged<AnyObject>.fromOpaque(holder).release() }

@_cdecl("usd_get_text")
public func usd_get_text(_ stage: UnsafeMutableRawPointer, _ attribute: Int32, _ storage: UsdStorage, _ isArray: Bool, _ time: Double, _ atDefault: Bool, _ context: UnsafeMutableRawPointer?, _ sink: UsdValueSink) -> Bool {
    guard let type = TextTypes[storage] else { return false }
    let a = box(stage).attributes[Int(attribute)]
    // At default time USDKit returns empty asset or expression values for blocks and type mismatches.
    // Other times return absence and resolve the default when unsampled.
    let readsDefaultAtZero = atDefault && (storage == .asset || storage == .pathExpression) && a.timeSamples.isEmpty
    return getText(type, a, readsDefaultAtZero ? USDStage.TimeCode(0) : timeCode(time, atDefault), storage, isArray, context, sink)
}

// Flatten the stage to anchor default asset paths because USDKit omits the authoring layer.
@_cdecl("usd_anchored_asset")
public func usd_anchored_asset(_ stage: UnsafeMutableRawPointer, _ attribute: Int32, _ context: UnsafeMutableRawPointer?, _ sink: UsdStringSink) -> Bool {
    let b = box(stage)
    let attribute = b.attributes[Int(attribute)]
    let scope = shadingScope(attribute.prim)
    guard let anchor = b.anchor, let at = anchor.scopes[scope.path.description],
          let anchored = anchor.layer.field(at: attribute.path.relative(to: scope.path).absolute(at: at), name: DefaultField)?.value(as: USDLayer.AssetPath.self)?.authoredPath else { return false }
    send(anchored, context, sink)
    return true
}

// Use instance paths for prototype prims absent from the source layers.
func layerPath(_ b: StageBox, _ path: USDLayer.Path) -> USDLayer.Path? {
    var path = path
    while true {
        var root: USDPrim? = b.stage.prim(at: path)
        while let prim = root, !prim.isPrototype { root = prim.parent }
        guard let prototype = root else { return path }
        guard let instance = b.prototypeInstances[prototype.path.description] else { return nil }
        path = path.relative(to: prototype.path).absolute(at: instance)
    }
}

// Flatten the enclosing material to preserve internal connections or the prim itself outside materials.
func shadingScope(_ prim: USDPrim) -> USDPrim {
    var material: USDPrim? = prim
    while let p = material, (p.metadata(TypeName) as USDToken?)?.string != "Material" { material = p.parent }
    return material ?? prim
}

struct Anchor {
    let layer: USDLayer
    let scopes: [String: USDLayer.Path]
}

// Include unresolved relative UDIM paths.
func unresolvedAsset(_ attribute: USDPrim.Attribute) -> Bool {
    guard attribute.typeName.description == "asset", let path = attribute.value(at: .default) as USDLayer.AssetPath? else { return false }
    return !path.authoredPath.isEmpty && (path.resolvedPath ?? "").isEmpty
}

// Flatten references below AnchorPath once for shading scopes with unresolved assets across stage and registered prototype prims.
func flattenedAnchor(_ b: StageBox) -> Anchor? {
    var scopes: [String: USDLayer.Path] = [:]
    var text = "#usda 1.0\ndef \"\(AnchorPath.name)\"\n{\n"
    let roots = [b.stage.pseudoRoot] + b.prototypeInstances.keys.sorted().map { b.stage.prim(at: USDLayer.Path($0)) }
    for prim in roots.flatMap(\.allDescendants) {
        guard ["Material", "NodeGraph", "Shader"].contains((prim.metadata(TypeName) as USDToken?)?.string), prim.attributes.contains(where: unresolvedAsset) else { continue }
        let scope = shadingScope(prim)
        let key = scope.path.description
        guard scopes[key] == nil, let path = layerPath(b, scope.path) else { continue }
        let name = "Scope\(scopes.count)"
        scopes[key] = USDLayer.Path("\(AnchorPath)/\(name)")
        text += "def \"\(name)\" (references = @\(b.stage.rootLayer.identifier)@<\(path)>) {}\n"
    }
    text += "}\n"
    guard let layer = try? USDLayer(), (try? layer.importContents(from: text)) != nil, let stage = try? USDStage.open(rootLayer: layer) else { return nil }
    let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".usda")
    defer { try? FileManager.default.removeItem(at: file) }
    guard (try? stage.exportFlattened(to: file)) != nil, let flattened = try? USDLayer.open(file.path) else { return nil }
    return Anchor(layer: flattened, scopes: scopes)
}

// MARK: Variant selection

@_cdecl("usd_set_variant_selection")
public func usd_set_variant_selection(_ stage: UnsafeMutableRawPointer, _ prim: Int32, _ set: UsdText, _ variant: UsdText, _ blocked: UnsafePointer<UsdText>?, _ blockedCount: Int32) -> Bool {
    let b = box(stage)
    guard let spec = overSpec(b.stage.rootLayer, b.prims[Int(prim)].path) else { return false }
    // Prepare the selection on the scratch prim for a single field write on the over.
    guard let scratch = b.scratchLayer.prim(at: ScratchPath) else { return false }
    for name in scratch.variantSelections.keys { scratch.clearVariantSelection(for: name) }
    for i in 0..<Int(blockedCount) { scratch.blockVariantSelection(for: USDToken(string(blocked![i]))) }
    if set.Count > 0 {
        if variant.Count == 0 { scratch.blockVariantSelection(for: USDToken(string(set))) }
        else { scratch.setVariantSelection(for: USDToken(string(set)), to: USDToken(string(variant))) }
    }
    b.clearSamples()
    b.stage.rootLayer.setField(at: spec.path, name: VariantSelection, value: b.scratchLayer.field(at: ScratchPath, name: VariantSelection) ?? USDValue())
    return true
}

@_cdecl("usd_variant_reference")
public func usd_variant_reference(_ stage: UnsafeMutableRawPointer, _ ownerText: UsdText, _ set: UsdText, _ variant: UsdText, _ context: UnsafeMutableRawPointer?, _ sink: UsdStringSink) -> Bool {
    let b = box(stage)
    guard let owner = USDLayer.Path(validating: string(ownerText)) else { return false }
    let site = owner.appending(variantSet: USDToken(string(set)), variant: USDToken(string(variant)))
    for layer in b.layers(of: b.authoredLayer) {
        guard let arcs = layer.prim(at: site)?.references, !arcs.isEmpty else { continue }
        guard arcs.count == 1, arcs[0].isInternal, let path = arcs[0].primPath else { return false }
        let child = path.appending(child: USDToken(string(set)))
        if let inner = layer.prim(at: child)?.references, inner.count == 1, inner[0].isInternal, let source = inner[0].primPath {
            send(source.description, context, sink)
        } else {
            send(path.description, context, sink)
        }
        return true
    }
    return false
}

@_cdecl("usd_authored_variant_target")
public func usd_authored_variant_target(_ stage: UnsafeMutableRawPointer, _ ownerText: UsdText, _ set: UsdText, _ variant: UsdText, _ targetText: UsdText, _ relationship: UsdText, _ context: UnsafeMutableRawPointer?, _ sink: UsdStringSink) -> Bool {
    let b = box(stage)
    guard let owner = USDLayer.Path(validating: string(ownerText)), let target = USDLayer.Path(validating: string(targetText)),
          target.hasPrefix(owner) else { return false }
    let selection = owner.appending(variantSet: USDToken(string(set)), variant: USDToken(string(variant)))
    let site = target == owner ? selection : selection.appending(path: target.relative(to: owner))
    let path = site.appending(property: USDToken(string(relationship)))
    for layer in b.layers(of: b.authoredLayer) {
        if let targets = layer.relationship(at: path)?.targetPaths {
            guard targets.count <= 1 else { return false }
            send(targets.first?.absolute(at: target).description ?? "", context, sink)
            return true
        }
    }
    return false
}
