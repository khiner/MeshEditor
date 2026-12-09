"""Writes the canonical text dump of USD stages as OpenUSD reads them.

Usage: UsdOracle.py <archive.zst> <repo_root>
       UsdOracle.py --stdout <stage path>

The stages are the USD and MaterialX files under the corpus directories of `repo_root`.
The archive holds each stage's dump as `<relative path>.txt`, and `manifest.txt` listing every stage with its status.
The status is `ok`, `unopened` when OpenUSD cannot open the stage, `error` when the dump raises, `crash` when OpenUSD crashes on it, or `excluded` for a stage that composes other stages of the corpus and holds nothing they do not.
Lines starting with `~` hold what OpenUSD's schema classes compute.
The stage layer reads none of them except the material surfaces and shader input sources, which its shading reads compute.
Zeros print and hash without their sign, which the crate format drops from integral values.
An asset path that resolves into a package shows the hash of the member's bytes.
Run it with an OpenUSD Python build, with `-I` since the corpora are downloaded data.
"""

import concurrent.futures
import hashlib
import math
import os
import struct
import subprocess
import sys

import numpy as np
from pxr import Ar, Gf, Sdf, Tf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdSkel, Vt

Tf.Debug.SetOutputFile(sys.__stderr__)

STORAGE = {name: name for name in (
    "bool uchar int uint int64 uint64 half float double timecode string token asset pathExpression "
    "int2 int3 int4 half2 half3 half4 float2 float3 float4 double2 double3 double4 quath quatf quatd matrix2d matrix3d matrix4d"
).split()}
STORAGE["frame4d"] = "matrix4d"
for role in ("point3", "vector3", "normal3", "color3", "texCoord3"):
    for suffix, scalar in (("h", "half3"), ("f", "float3"), ("d", "double3")):
        STORAGE[role + suffix] = scalar
for role, width in (("color4", "4"), ("texCoord2", "2")):
    for suffix, scalar in (("h", "half"), ("f", "float"), ("d", "double")):
        STORAGE[role + suffix] = scalar + width

DTYPE = {
    "bool": np.bool_, "uchar": np.uint8, "int": np.int32, "uint": np.uint32, "int64": np.int64, "uint64": np.uint64,
    "half": np.float16, "float": np.float32, "double": np.float64,
}
for width in "234":
    DTYPE["int" + width] = np.int32
    DTYPE["half" + width] = np.float16
    DTYPE["float" + width] = np.float32
    DTYPE["double" + width] = np.float64
DTYPE.update({"quath": np.float16, "quatf": np.float32, "quatd": np.float64, "matrix2d": np.float64, "matrix3d": np.float64, "matrix4d": np.float64})

# Python classes of scalar values whose type names carry none.
SCALAR_CLASS = {
    "bool": bool, "uchar": int, "int": int, "uint": int, "int64": int, "uint64": int, "half": float, "float": float, "double": float,
    "timecode": Sdf.TimeCode, "string": str, "token": str, "asset": Sdf.AssetPath, "pathExpression": Sdf.PathExpression,
}

# Fields the dump shows in their own lines, and composition fields whose results it shows.
PRIM_FIELDS = {
    "specifier", "typeName", "apiSchemas", "references", "payload", "inherits", "specializes", "variantSetNames", "variantSelection",
    "clips", "clipSets", "subLayers", "subLayerOffsets",
}
PROPERTY_FIELDS = {"typeName", "custom", "variability", "default", "timeSamples", "connectionPaths", "targetPaths", "spline"}
CORPUS_DIRS = ("tests/fixtures/usd", "external/usd-assets", "external/usd-museum")
CORPUS_EXTENSIONS = (".usd", ".usda", ".usdc", ".usdz", ".mtlx")
MUSEUM_WINGS = ("animation", "cameras", "composition", "foundations", "geometry", "instancing", "lights", "materials", "physics", "rigging", "stage")
# The museum's tours and wings, which reference its exhibits, and a thumbnail that references its asset.
EXCLUDED = {"external/usd-museum/tour.usda", "external/usd-museum/museum.usda", "external/usd-assets/full_assets/ElephantWithMonochord/SoC-ElephantWithMonochord_thumbnail.usda"}
EXCLUDED.update("external/usd-museum/%s/%s.usda" % (wing, name) for wing in MUSEUM_WINGS for name in ("tour", wing))
# Array elements dumped in full up to this count, and from each end beyond it.
FULL_COUNT = 16
END_COUNT = 3
# Time samples dumped in full up to this count, and beyond it as their count, the hash of their lines, and the first and last.
FULL_SAMPLES = 4


def number(x):
    if isinstance(x, bool):
        return "1" if x else "0"
    if isinstance(x, int):
        return str(x)
    # Adding zero clears the sign of a zero.
    x = float(x) + 0.0
    return "nan" if math.isnan(x) else "%.17g" % x


def quote(text):
    out = ['"']
    for c in text:
        if c in '"\\':
            out.append("\\" + c)
        elif c == "\n":
            out.append("\\n")
        elif ord(c) < 0x20 or ord(c) == 0x7F:
            out.append("\\x%02x" % ord(c))
        else:
            out.append(c)
    out.append('"')
    return "".join(out)


class Dumper:
    def __init__(self, stage, root_dir):
        self.stage = stage
        self.root_dir = root_dir
        self.prototypes = {}
        self.queue = []
        self.lines = []
        self.physics = physics_lines(stage)

    def relative(self, resolved):
        if not resolved:
            return ""
        bracket = resolved.find("[")
        outer, inner = (resolved, "") if bracket < 0 else (resolved[:bracket], resolved[bracket:])
        return os.path.relpath(outer, self.root_dir) + inner

    def map_path(self, path):
        text = str(path)
        if not text.startswith("/__Prototype_"):
            return text
        end = 1
        while end < len(text) and text[end] not in "/.{[":
            end += 1
        head = text[:end]
        if head not in self.prototypes:
            self.prototypes[head] = len(self.prototypes)
            self.queue.append(head)
        return "<proto#%d>%s" % (self.prototypes[head], text[end:])

    def element(self, storage, e):
        if storage == "bool":
            return number(bool(e))
        if storage in ("string", "token"):
            return quote(str(e))
        if storage == "asset":
            resolved = self.relative(e.resolvedPath)
            if e.resolvedPath.endswith("]"):
                resolved += " #" + self.member_hash(e.resolvedPath)
            return "@%s@ %s" % (e.path, resolved) if resolved else "@%s@" % e.path
        if storage == "pathExpression":
            return quote(e.GetText())
        if storage == "timecode":
            return number(float(e))
        if storage.startswith("quat"):
            return " ".join(number(float(c)) for c in list(e.GetImaginary()) + [e.GetReal()])
        if storage.startswith("matrix"):
            n = int(storage[6])
            return " ".join(number(float(e[r][c])) for r in range(n) for c in range(n))
        if storage in ("int", "uint", "int64", "uint64", "uchar"):
            return str(int(e))
        if storage in ("half", "float", "double"):
            return number(float(e))
        integral = storage.startswith("int")
        return " ".join(str(int(c)) if integral else number(float(c)) for c in e)

    def member_hash(self, resolved):
        asset = Ar.GetResolver().OpenAsset(Ar.ResolvedPath(resolved))
        return hashlib.sha256(asset.GetBuffer()).hexdigest()[:16] if asset else "-"

    def array_hash(self, storage, values):
        if storage in ("string", "token"):
            data = b"".join(str(e).encode() + b"\0" for e in values)
        elif storage == "asset":
            data = b"".join(e.path.encode() + b"\0" for e in values)
        elif storage == "pathExpression":
            data = b"".join(e.GetText().encode() + b"\0" for e in values)
        elif storage == "timecode":
            data = struct.pack("<%dd" % len(values), *(float(e) + 0.0 for e in values))
        elif len(values) == 0:
            data = b""
        else:
            rows = [list(e.GetImaginary()) + [e.GetReal()] for e in values] if storage.startswith("quat") else values
            array = np.array(rows, dtype=DTYPE[storage])
            if array.dtype.kind == "f":
                array = array + array.dtype.type(0)
            data = np.ascontiguousarray(array).tobytes()
        return hashlib.sha256(data).hexdigest()[:16]

    def array(self, storage, values):
        count = len(values)
        indices = range(count) if count <= FULL_COUNT else list(range(END_COUNT)) + list(range(count - END_COUNT, count))
        parts = []
        for n, i in enumerate(indices):
            if count > FULL_COUNT and n == END_COUNT:
                parts.append("...")
            parts.append(self.element(storage, values[i]))
        return " ".join(["[%d] #%s" % (count, self.array_hash(storage, values))] + ([" | ".join(parts)] if parts else []))

    def value(self, storage, is_array, value):
        return self.array(storage, value) if is_array else self.element(storage, value)

    # Metadata values carry no declared type, so they are formatted from the Python value.
    def loose(self, v):
        name = type(v).__name__
        if isinstance(v, (bool, int, float)):
            return number(v)
        if isinstance(v, str):
            return quote(v)
        if isinstance(v, Sdf.AssetPath):
            return self.element("asset", v)
        if isinstance(v, Sdf.PathExpression):
            return self.element("pathExpression", v)
        if isinstance(v, Sdf.TimeCode):
            return number(float(v))
        if isinstance(v, Sdf.Int64ListOp):
            # The items the list op's operations apply, as a point instancer reads its `inactiveIds`.
            return self.loose(v.ApplyOperations([]))
        if name.startswith(("Vec", "Quat", "Matrix")):
            return self.element(("int" if name.endswith("i") else "float") + name[3] if name.startswith("Vec") else name.lower(), v)
        if name.endswith("Array") or isinstance(v, (list, tuple)):
            items = [self.loose(e) for e in v]
            if "?" in items:
                return "?"
            return " ".join(["[%d]" % len(items)] + ([" | ".join(items)] if items else []))
        return "?"

    def flatten(self, prefix, d, out):
        for key, v in d.items():
            path = prefix + ":" + key if prefix else key
            if isinstance(v, dict):
                self.flatten(path, v, out)
            else:
                out[path] = v

    def metadata(self, indent, obj, excluded):
        for key, v in sorted(obj.GetAllAuthoredMetadata().items()):
            if key in excluded:
                continue
            if isinstance(v, dict):
                leaves = {}
                self.flatten("", v, leaves)
                if not leaves:
                    self.lines.append("%smeta %s = {}" % (indent, key))
                for path in sorted(leaves):
                    self.lines.append("%smeta %s:%s = %s" % (indent, key, path, self.loose(leaves[path])))
            else:
                self.lines.append("%smeta %s = %s" % (indent, key, self.loose(v)))

    def samples(self, indent, label, lines):
        if len(lines) > FULL_SAMPLES:
            self.lines.append("%s%ss %d #%s" % (indent, label, len(lines), hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]))
            lines = [lines[0], lines[-1]]
        for line in lines:
            self.lines.append("%s%s %s" % (indent, label, line))

    def attribute(self, attr):
        type_name = str(attr.GetTypeName())
        is_array = type_name.endswith("[]")
        storage = STORAGE.get(type_name[:-2] if is_array else type_name)
        uniform = attr.GetVariability() == Sdf.VariabilityUniform
        self.lines.append("  attr %s %s %s custom=%d authored=%d" % (attr.GetName(), type_name, "uniform" if uniform else "varying", attr.IsCustom(), attr.IsAuthored()))
        self.metadata("    ", attr, PROPERTY_FIELDS)
        # A value stored with a type other than the declared one reads as absent.
        declared = attr.GetTypeName().type.pythonClass or SCALAR_CLASS.get(storage)
        def typed(v):
            return v if v is not None and storage and (declared is None or isinstance(v, declared)) else None
        v = typed(attr.Get())
        if v is not None:
            self.lines.append("    default = " + self.value(storage, is_array, v))
        lines = []
        for t in attr.GetTimeSamples():
            v = typed(attr.Get(t))
            lines.append("%s = %s" % (number(t), "-" if v is None else self.value(storage, is_array, v)))
        self.samples("    ", "sample", lines)
        connections = attr.GetConnections()
        if connections:
            self.lines.append("    connections " + " ".join(self.map_path(p) for p in connections))

    def relationship(self, rel):
        self.lines.append("  rel %s custom=%d authored=%d" % (rel.GetName(), rel.IsCustom(), rel.IsAuthored()))
        self.metadata("    ", rel, PROPERTY_FIELDS)
        targets = rel.GetTargets()
        if targets:
            self.lines.append("    targets " + " ".join(self.map_path(p) for p in targets))

    def prim(self, prim):
        specifier = {Sdf.SpecifierDef: "def", Sdf.SpecifierOver: "over", Sdf.SpecifierClass: "class"}[prim.GetSpecifier()]
        self.lines.append("prim %s %s %s" % (self.map_path(prim.GetPath()), prim.GetTypeName() or "-", specifier))
        schemas = prim.GetPrimTypeInfo().GetAppliedAPISchemas()
        if schemas:
            self.lines.append("  schemas " + " ".join(schemas))
        self.metadata("  ", prim, PRIM_FIELDS)
        variant_sets = prim.GetVariantSets()
        for name in sorted(variant_sets.GetNames()):
            variant_set = variant_sets.GetVariantSet(name)
            self.lines.append("  variant %s [%s] = %s" % (name, " ".join(variant_set.GetVariantNames()), variant_set.GetVariantSelection() or "-"))
        if prim.IsInstance():
            self.lines.append("  instance " + self.map_path(prim.GetPrototype().GetPath()))
        # A transform is read from the transform operations of any prim with an `xformOpOrder` property, whatever its type.
        if prim.HasAttribute("xformOpOrder"):
            xformable = UsdGeom.Xformable(prim)
            if xformable.GetResetXformStack():
                self.lines.append("  xform reset")
            self.lines.append("  xform default " + self.element("matrix4d", xformable.GetLocalTransformation()))
            times = sorted({t for op in xformable.GetOrderedXformOps() for t in op.GetAttr().GetTimeSamples()})
            self.samples("  ", "xform", ["%s %s" % (number(t), self.element("matrix4d", xformable.GetLocalTransformation(t))) for t in times])
        for name in sorted(prim.GetPropertyNames()):
            attr = prim.GetAttribute(name)
            if attr:
                self.attribute(attr)
            else:
                self.relationship(prim.GetRelationship(name))
        self.computed(prim)
        for child in prim.GetAllChildren():
            self.prim(child)

    def computed(self, prim):
        if prim.IsA(UsdGeom.Imageable):
            imageable = UsdGeom.Imageable(prim)
            self.lines.append("~ visibility %s purpose %s" % (imageable.ComputeVisibility(), imageable.ComputePurpose()))
        if prim.IsA(UsdGeom.Gprim) or prim.IsA(UsdGeom.Subset):
            binding = UsdShade.MaterialBindingAPI(prim)
            material, _ = binding.ComputeBoundMaterial(UsdShade.Tokens.full)
            self.lines.append("~ material full %s" % (self.map_path(material.GetPath()) if material else "-"))
        if prim.IsA(UsdGeom.Gprim):
            for primvar in sorted(UsdGeom.PrimvarsAPI(prim).FindPrimvarsWithInheritance(), key=lambda p: p.GetPrimvarName()):
                self.lines.append("~ primvar %s %s %s" % (primvar.GetPrimvarName(), primvar.GetInterpolation(), self.map_path(primvar.GetAttr().GetPrim().GetPath())))
        # A point instancer's instance transforms at the default time, or `-` where OpenUSD rejects its arrays.
        if prim.IsA(UsdGeom.PointInstancer):
            instancer = UsdGeom.PointInstancer(prim)
            time = Usd.TimeCode.Default()
            indices = instancer.GetProtoIndicesAttr().Get() or []
            unmasked = instancer.ComputeInstanceTransformsAtTime(time, time, UsdGeom.PointInstancer.IncludeProtoXform, UsdGeom.PointInstancer.IgnoreMask)
            transforms = instancer.ComputeInstanceTransformsAtTime(time, time)
            self.lines.append("~ instances default %s" % (self.array("matrix4d", Vt.Matrix4dArray(transforms)) if len(unmasked) == len(indices) else "-"))
        # A material's surface is the shader output its `mtlx` render context reads, else its universal one.
        if prim.IsA(UsdShade.Material):
            shader, name, _ = UsdShade.Material(prim).ComputeSurfaceSource("mtlx")
            self.lines.append("~ surface %s %s" % (self.map_path(prim.GetPath()), self.map_path(shader.GetPath()) + ".outputs:" + name if shader else "-"))
        # Each shader input's value comes from the shader outputs or authored inputs its connections reach.
        if prim.IsA(UsdShade.Shader):
            for shader_input in sorted(UsdShade.Shader(prim).GetInputs(), key=lambda i: i.GetFullName()):
                sources = UsdShade.Utils.GetValueProducingAttributes(shader_input, shaderOutputsOnly=False)
                self.lines.append("~ source %s %s" % (self.map_path(shader_input.GetAttr().GetPath()), " ".join(self.map_path(a.GetPath()) for a in sources) or "-"))
        self.lines.extend(self.physics.get(str(prim.GetPath()), []))
        if prim.IsA(UsdSkel.Root):
            cache = UsdSkel.Cache()
            root = UsdSkel.Root(prim)
            cache.Populate(root, Usd.TraverseInstanceProxies())
            for binding in cache.ComputeSkelBindings(root, Usd.TraverseInstanceProxies()):
                skeleton = binding.GetSkeleton()
                query = cache.GetSkelQuery(skeleton)
                self.lines.append("~ skeleton %s joints %s" % (self.map_path(skeleton.GetPrim().GetPath()), self.array("token", query.GetJointOrder())))
                self.pose(skeleton, query)
                for target in binding.GetSkinningTargets():
                    mapper = target.GetJointMapper()
                    order = target.GetJointOrder()
                    self.lines.append("~ skinned %s geomBind %s mapper %s joints %s" % (
                        self.map_path(target.GetPrim().GetPath()), self.element("matrix4d", target.GetGeomBindTransform()),
                        "null" if mapper is None or mapper.IsNull() else "identity" if mapper.IsIdentity() else "sparse" if mapper.IsSparse() else "remap",
                        self.array("token", order) if order is not None else "-"))
                    self.influences(target, query.GetJointOrder())

    # A skeleton's bind transforms, rest transforms, and joint local transforms at each time its animation samples, in full to nine digits.
    def pose(self, skeleton, query):
        path = self.map_path(skeleton.GetPrim().GetPath())
        def line(label, matrices):
            if matrices is not None:
                self.lines.append("~ pose %s %s %s" % (path, label, " ".join("%.9g" % (m[r][c] + 0.0) for m in matrices for r in range(4) for c in range(4))))
        line("bind", skeleton.GetBindTransformsAttr().Get())
        line("rest", query.ComputeJointLocalTransforms(Usd.TimeCode.Default(), atRest=True))
        animation = query.GetAnimQuery()
        if animation:
            for t in animation.GetJointTransformTimeSamples():
                line(number(t), query.ComputeJointLocalTransforms(Usd.TimeCode(t)))

    # A skinned mesh's joint influences per point, as the count per point and the hashes of the indices and weights.
    # Each index is of the skeleton's joint order, mapped through the mesh's own joint order where it has one, and -1 for a joint the skeleton lacks.
    def influences(self, target, skeleton_order):
        points = UsdGeom.PointBased(target.GetPrim()).GetPointsAttr().Get()
        if points is None or not target.HasJointInfluences():
            return
        result = target.ComputeVaryingJointInfluences(len(points))
        if result is None:
            self.lines.append("~ influences %s -" % self.map_path(target.GetPrim().GetPath()))
            return
        indices, weights = result
        order = target.GetJointOrder()
        position = {str(joint): i for i, joint in enumerate(skeleton_order)}
        names = [str(joint) for joint in order] if order is not None else [str(joint) for joint in skeleton_order]
        indices = Vt.IntArray([position.get(names[i], -1) if 0 <= i < len(names) else -1 for i in indices])
        self.lines.append("~ influences %s %d %s %s" % (
            self.map_path(target.GetPrim().GetPath()), target.GetNumInfluencesPerComponent(), self.array_hash("int", indices), self.array_hash("float", weights)))

    def dump(self):
        stage = self.stage
        start, end = stage.GetStartTimeCode(), stage.GetEndTimeCode()
        self.lines.append("stage upAxis %s metersPerUnit %s timeCodesPerSecond %s range %s %s" % (
            UsdGeom.GetStageUpAxis(stage), number(UsdGeom.GetStageMetersPerUnit(stage)), number(stage.GetTimeCodesPerSecond()), number(start), number(end)))
        default = stage.GetDefaultPrim()
        self.lines.append("  defaultPrim " + (str(default.GetPath()) if default else "-"))
        self.metadata("  ", stage.GetPseudoRoot(), PRIM_FIELDS)
        for child in stage.GetPseudoRoot().GetAllChildren():
            self.prim(child)
        done = 0
        while done < len(self.queue):
            head = self.queue[done]
            done += 1
            prototype = stage.GetPrimAtPath(head)
            self.lines.append("prototype " + self.map_path(head))
            for child in prototype.GetAllChildren():
                self.prim(child)
        return "\n".join(self.lines) + "\n"


def physics_lines(stage):
    """The `~ physics` lines of each prim the UsdPhysics parser reads, by path, in the stage's units and frame.
    A joint's frames are the world positions of its local positions in the space of their relationship targets.
    A prim's filtered pairs, which the parser gives each of its body, collider and articulation, appear once."""
    lines = {}
    paths = lambda targets: " ".join(sorted(str(p) for p in targets)) or "-"
    vector = lambda v: " ".join(number(x) for x in v)
    cache = UsdGeom.XformCache()
    parsed = UsdPhysics.LoadUsdPhysicsFromRange(stage, ["/"])
    for kind, (prim_paths, descs) in parsed.items():
        kind = str(kind).split(".")[-1]
        for path, desc in zip(prim_paths, descs):
            out = lines.setdefault(str(path), [])
            filtered = getattr(desc, "filteredCollisions", None)
            if filtered and not any(line.startswith("~ physics filtered ") for line in out):
                out.append("~ physics filtered %s" % paths(filtered))
            if kind == "Scene":
                out.append("~ physics scene gravity %s %s" % (vector(desc.gravityDirection), number(desc.gravityMagnitude)))
            elif kind == "RigidBodyMaterial":
                out.append("~ physics material static %s dynamic %s restitution %s density %s" % (number(desc.staticFriction), number(desc.dynamicFriction), number(desc.restitution), number(desc.density)))
            elif kind == "RigidBody":
                out.append("~ physics body enabled %s kinematic %s" % (number(bool(desc.rigidBodyEnabled)), number(bool(desc.kinematicBody))))
            elif kind.endswith("Shape"):
                axial = lambda: "%s %s %s" % (desc.axis, number(desc.radius), number(desc.halfHeight))
                dims = {"SphereShape": lambda: number(desc.radius), "CubeShape": lambda: vector(desc.halfExtents), "CapsuleShape": axial, "CylinderShape": axial, "ConeShape": axial,
                        "PlaneShape": lambda: str(desc.axis), "MeshShape": lambda: str(desc.approximation)}.get(kind, lambda: "-")()
                out.append("~ physics collider %s %s scale %s enabled %s body %s materials %s groups %s" % (
                    kind, dims, vector(desc.localScale), number(bool(desc.collisionEnabled)), str(desc.rigidBody) or "-", paths(desc.materials), paths(desc.collisionGroups)))
            elif kind.endswith("Joint"):
                frames = []
                for i in (0, 1):
                    prim = stage.GetPrimAtPath(path)
                    position = prim.GetAttribute("physics:localPos%d" % i).Get() or Gf.Vec3f(0)
                    target = desc.rel0 if i == 0 else desc.rel1
                    target_prim = stage.GetPrimAtPath(target) if target else None
                    world = cache.GetLocalToWorldTransform(target_prim) if target_prim and target_prim.IsA(UsdGeom.Xformable) else Gf.Matrix4d(1)
                    frames.append(vector(world.Transform(Gf.Vec3d(position))))
                line = "~ physics joint %s enabled %s collision %s body0 %s body1 %s frame0 %s frame1 %s" % (
                    kind, number(bool(desc.jointEnabled)), number(bool(desc.collisionEnabled)), str(desc.body0) or "-", str(desc.body1) or "-", frames[0], frames[1])
                if kind in ("RevoluteJoint", "PrismaticJoint", "SphericalJoint"):
                    line += " axis %s limit %s %s %s" % (desc.axis, number(bool(desc.limit.enabled)), number(desc.limit.lower), number(desc.limit.upper))
                if kind in ("RevoluteJoint", "PrismaticJoint"):
                    d = desc.drive
                    line += " drive %s %s %s %s %s %s %s" % (number(bool(d.enabled)), number(d.targetPosition), number(d.targetVelocity), number(d.forceLimit), number(d.stiffness), number(d.damping), number(bool(d.acceleration)))
                out.append(line)
            elif kind == "CollisionGroup":
                out.append("~ physics group filtered %s invert %s merge %s" % (paths(desc.filteredGroups), number(bool(desc.invertFilteredGroups)), desc.mergeGroupName or "-"))
            elif kind == "Articulation":
                out.append("~ physics articulation bodies %s" % paths(p for p in desc.articulatedBodies if str(p)))
    return lines


def dump_file(path):
    """Dumps one stage in its own process, since OpenUSD crashes on some files."""
    result = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--stdout", path], capture_output=True, text=True)
    status = {0: "ok", 1: "error", 2: "unopened"}.get(result.returncode, "crash")
    return status, result.stdout if status == "ok" else None, result.stderr


# An entry of the archive format of MeshEditor's `Decompress`, one zstd stream of path and data records.
def archive_entry(path, data):
    name = path.encode()
    return struct.pack("<I", len(name)) + name + struct.pack("<Q", len(data)) + data


def main():
    if sys.argv[1] == "--stdout":
        path = sys.argv[2]
        try:
            stage = Usd.Stage.Open(path)
        except Tf.ErrorException as error:
            print(error, file=sys.stderr)
            sys.exit(2)
        try:
            text = Dumper(stage, os.path.dirname(os.path.abspath(path))).dump()
        except Exception as error:
            print(error, file=sys.stderr)
            sys.exit(1)
        sys.stdout.write(text)
        return
    archive, repo_root = sys.argv[1], sys.argv[2]
    paths = sorted(
        os.path.relpath(os.path.join(directory, name), repo_root)
        for corpus in CORPUS_DIRS
        for directory, _, names in os.walk(os.path.join(repo_root, corpus))
        for name in names
        if name.endswith(CORPUS_EXTENSIONS)
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda relative: ("excluded", None, "") if relative in EXCLUDED else dump_file(os.path.join(repo_root, relative)), paths))
    manifest, entries = [], []
    for relative, (status, text, errors) in zip(paths, results):
        if status not in ("ok", "excluded"):
            print("%s: %s\n%s" % (relative, status, errors[-2000:]), file=sys.stderr)
        manifest.append("%s\t%s" % (relative, status))
        if text is not None:
            entries.append(archive_entry(relative + ".txt", text.encode()))
    entries.insert(0, archive_entry("manifest.txt", ("\n".join(manifest) + "\n").encode()))
    subprocess.run(["zstd", "-q", "-19", "-T4", "-f", "-o", archive], input=b"".join(entries), check=True)

if __name__ == "__main__":
    main()
