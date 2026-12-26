"""Write .vdb files with OpenVDB and check what tests/VolumeTest.cpp makes of them.

Usage: VdbOracle.py write <directory>
       VdbOracle.py check <directory>

Use Blender's OpenVDB Python build with -I.
write makes written/*.vdb, with one file per value type and edits.vdb for the grids to edit.
check compares written/*.vdb with rewritten/*.vdb, and the grids of edited.vdb with their formulas.
"""

import struct
import sys
from pathlib import Path

import numpy as np
import openvdb

VECTOR_TYPES = ["", "invariant", "covariant", "covariant normalize", "contravariant relative", "contravariant absolute"]


def write(directory):
    rng = np.random.default_rng(1)
    kinds = (
        ("half", openvdb.FloatGrid), ("float", openvdb.FloatGrid), ("double", openvdb.DoubleGrid), ("int32", openvdb.Int32Grid), ("int64", openvdb.Int64Grid),
        ("bool", openvdb.BoolGrid), ("vec3h", openvdb.Vec3SGrid), ("vec3s", openvdb.Vec3SGrid), ("vec3d", openvdb.Vec3DGrid), ("vec3i", openvdb.Vec3IGrid),
    )
    for number, (name, kind) in enumerate(kinds):
        def draw():
            if name == "bool":
                return bool(rng.integers(2))
            # Quarters are exact in every real type.
            values = (rng.integers(-1000, 1000, 3) / (1 if "int" in name or name == "vec3i" else 4)).tolist()
            values = [int(v) for v in values] if "int" in name or name == "vec3i" else values
            return tuple(values) if "vec3" in name else values[0]

        background = draw()
        grid = kind(background)
        grid.name, grid.saveFloatAsHalf = name, name in ("half", "vec3h")
        grid.gridClass = [openvdb.GridClass.UNKNOWN, openvdb.GridClass.FOG_VOLUME, openvdb.GridClass.STAGGERED][number % 3]
        if "vec3" in name and number != 7:
            grid.vectorType = VECTOR_TYPES[number % 6 + 1]
        # Fill tiles at each level, with one side in negative coordinates.
        grid.fill((-4096,) * 3, (-1,) * 3, draw())
        grid.fill((-128, 0, 0), (-1, 127, 127), draw())
        grid.fill((256, 8, 8), (263, 15, 15), draw(), False)
        negative = tuple(-v for v in background) if "vec3" in name else not background if name == "bool" else -background
        accessor = grid.getAccessor()
        # Fill bricks with 0 to 3 distinct inactive values, which select each inactive value encoding.
        for b, inactive in enumerate(([background], [negative], [draw()], [background, negative], [background, draw()], [draw(), draw()], [draw(), draw(), draw()])):
            for density in (0.0, 0.3, 1.0):
                for i in range(512):
                    at = (int(density * 10) * 8 + (i >> 6), b * 8 - 24 + (i >> 3 & 7), (4096 if b == 3 else -8 * b) + (i & 7))
                    if rng.random() < density:
                        accessor.setValueOn(at, draw())
                    else:
                        accessor.setValueOff(at, inactive[rng.integers(len(inactive))])
        openvdb.write(str(directory / f"{name}.vdb"), [grid])
    sphere = openvdb.createLevelSetSphere(radius=20.0, center=(1.0, 2.0, 3.0), voxelSize=0.5)
    fog = openvdb.FloatGrid(0.0)
    fog.fill((0, 0, 0), (12, 9, 30), 0.5)
    fog.transform = openvdb.createLinearTransform([[0.1, 0.02, 0, 0], [0, 0.2, 0, 0], [0.03, 0, 0.3, 0], [4, 5, 6, 1]])
    # A deep copy shares nothing. A copy shares its values, which OpenVDB writes once.
    several = [sphere, fog, fog.deepCopy(), fog.copy()]
    for grid, name in zip(several, ("surface", "density", "temperature", "shared")):
        grid.name = name
    openvdb.write(str(directory / "several.vdb"), several)

    def filled(name, kind, size, background, draw):
        """Fill most voxels of most bricks of a box, next to two tiles."""
        grid = kind(background)
        grid.name, grid.transform, grid.saveFloatAsHalf = name, openvdb.createLinearTransform(voxelSize=size), name in ("fog", "faces")
        values = draw((32, 32, 24, 3) if isinstance(background, tuple) else (32, 32, 24))
        values[(rng.random((32, 32, 24)) < 0.2) | (np.kron(rng.random((4, 4, 3)), np.ones((8, 8, 8))) < 0.2)] = background
        grid.copyFromArray(values, (-8, -8, -8))
        if kind in (openvdb.FloatGrid, openvdb.Vec3SGrid):
            for y, value in ((0, 0.25), (8, 0.75)):
                grid.fill((24, y, 0), (31, y + 7, 7), (value,) * 3 if isinstance(background, tuple) else value)
        return grid

    real = lambda shape: rng.random(shape, "f4")
    fog, faces = filled("fog", openvdb.FloatGrid, 0.1, 0.0, real), filled("faces", openvdb.Vec3SGrid, 0.1, (0.0,) * 3, real)
    fog.gridClass, faces.gridClass = openvdb.GridClass.FOG_VOLUME, openvdb.GridClass.STAGGERED
    steady = openvdb.Vec3SGrid()
    steady.name, steady.transform = "steady", openvdb.createLinearTransform(voxelSize=0.1)
    steady.fill((-128,) * 3, (127,) * 3, (0.6, -0.4, 0.2))
    openvdb.write(str(directory / "edits.vdb"), [
        fog, faces, steady, filled("other", openvdb.FloatGrid, 0.13, 0.25, real), filled("wind", openvdb.Vec3SGrid, 0.12, (0.125,) * 3, real),
        filled("count", openvdb.Int32Grid, 0.1, 2, lambda shape: rng.integers(-9, 10, shape, "i4")),
    ])


def value_bytes(value):
    if isinstance(value, (bool, int)):
        return struct.pack("<iii", np.int64(value).astype(np.int32), 0, 0)
    return struct.pack("<fff", *(value if isinstance(value, tuple) else (value, 0, 0)))


def described(path):
    """List what a file holds, without tiles that equal their surroundings."""
    grids = []
    for grid in sorted(openvdb.readAll(str(path))[0], key=lambda g: g.name):
        corners = [grid.transform.indexToWorld(at) for at in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))]
        items = [(tuple(i.min), tuple(i.max), i.active, value_bytes(i.value)) for i in grid.citerAllValues() if i.depth == 3 or i.active or i.value != grid.background]
        # MeshEditor takes the vectors of a staggered grid for velocities.
        vectors = VECTOR_TYPES[4] if grid.gridClass == openvdb.GridClass.STAGGERED else grid.metadata.get("vector_type")
        grids.append((grid.name, str(grid.gridClass), vectors, grid.saveFloatAsHalf, value_bytes(grid.background), np.round(corners, 5).tolist(), sorted(items)))
    return grids


class Dense:
    """A grid's values in an array, with its background value outside."""

    def __init__(self, grid, pad=6):
        low, high = (np.array(corner) for corner in grid.evalActiveVoxelBoundingBox())
        self.low, self.grid = low - pad, grid
        self.background = np.array(grid.background, "f4").reshape(-1)
        values = np.empty((*(high - low + 1 + 2 * pad), len(self.background)), "i4" if isinstance(grid, openvdb.Int32Grid) else "f4")
        grid.copyToArray(values if len(self.background) == 3 else values[..., 0], tuple(self.low.tolist()))
        self.values = values.astype("f4")
        self.origin = np.array(grid.transform.indexToWorld((0, 0, 0)))
        self.linear = np.array([np.subtract(grid.transform.indexToWorld(axis), self.origin) for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]).T
        self.voxels = np.moveaxis(np.indices(self.values.shape[:3]), 0, -1) + self.low
        self.points = self.to_world(self.voxels)

    def to_world(self, voxels):
        return voxels @ self.linear.T + self.origin

    def at(self, voxels):
        local = voxels - self.low
        inside = np.all((local >= 0) & (local < self.values.shape[:3]), -1)
        x, y, z = np.moveaxis(np.where(inside[..., None], local, 0), -1, 0)
        return np.where(inside[..., None], self.values[x, y, z], self.background)

    def filtered(self, points):
        """Interpolate at points in world space."""
        return self.interpolated((points - self.origin) @ np.linalg.inv(self.linear).T)

    def interpolated(self, voxels):
        """Interpolate at points in voxels. The components of a staggered grid lie at the lower faces of its voxels."""
        if self.grid.gridClass != openvdb.GridClass.STAGGERED:
            return self.trilinear(voxels)
        return np.stack([self.trilinear(voxels + np.eye(3)[c] / 2)[..., c] for c in range(3)], -1)

    def trilinear(self, voxels):
        first = np.floor(np.round(voxels, 4)).astype(int)
        above = voxels - first
        return sum(np.prod(np.where(corner, above, 1 - above), -1, keepdims=True) * self.at(first + corner) for corner in np.ndindex(2, 2, 2))


def resampled(source, made):
    counts = np.maximum(np.ceil(np.linalg.norm(np.linalg.inv(source.linear) @ made.linear, axis=0) - 1e-3), 1).astype(int)
    return np.mean([source.filtered(made.to_world(made.voxels + (np.array(at) + 0.5) / counts - 0.5)) for at in np.ndindex(*counts)], 0)


def smoothed(source, made, radius):
    for axis, step in enumerate(np.eye(3, dtype=int)):
        reach = radius / np.linalg.norm(source.linear[:, axis])
        offsets = np.arange(-int(reach), int(reach) + 1)
        weights = np.exp(-4.5 * (offsets / reach) ** 2)
        out = Dense(source.grid, 10)
        out.values = sum(w * source.at(out.voxels + k * step) for k, w in zip(offsets, weights)) / weights.sum()
        source = out
    return source.at(made.voxels)


def derivative(source, made, kind):
    inverse, voxels, steps = np.linalg.inv(source.linear), made.voxels, np.eye(3, dtype=int)
    if kind == "laplacian":
        # Second differences along pairs of world axes, by way of the voxels' axes.
        second = [[source.at(voxels + a) - 2 * source.at(voxels) + source.at(voxels - a) if a @ b else
                   sum(i * j * source.at(voxels + i * a + j * b) for i in (-1, 1) for j in (-1, 1)) / 4 for b in steps] for a in steps]
        return np.einsum("ia,ja,ij...->...", inverse, inverse, second)
    along = np.stack([(source.interpolated(voxels + a) - source.interpolated(voxels - a)) / 2 for a in steps], -1)
    if kind == "divergence" and source.grid.gridClass == openvdb.GridClass.STAGGERED:
        for i, a in enumerate(steps):
            along[..., i, i] = (source.at(voxels + a) - source.at(voxels))[..., i]
    d = along @ inverse  # Of each component along each world axis
    if kind == "gradient":
        return d[..., 0, :]
    if kind == "curl":
        return np.stack([d[..., 2, 1] - d[..., 1, 2], d[..., 0, 2] - d[..., 2, 0], d[..., 1, 0] - d[..., 0, 1]], -1)
    return np.trace(d, axis1=-2, axis2=-1)[..., None]


def advected(source, made, velocity, seconds, steps):
    points, h = made.points, -seconds / steps
    for _ in range(steps):
        a = velocity.filtered(points)
        b = velocity.filtered(points + h / 2 * a)
        c = velocity.filtered(points + h / 2 * b)
        points = points + h / 6 * (a + 2 * b + 2 * c + velocity.filtered(points + h * c))
    return source.filtered(points)


def check(directory):
    for path in directory.glob("written/*.vdb"):
        assert described(path) == described(directory / "rewritten" / path.name), path
    grids = {grid.name: grid for grid in openvdb.readAll(str(directory / "edited.vdb"))[0]}
    fog, other, wind, velocity, faces, count = (Dense(grids[name], 3) for name in ("fog", "other", "wind", "velocity", "faces", "count"))
    # The volume of these grids was transformed by a matrix and a translation.
    matrix = wind.linear / 0.12
    inverse = np.linalg.inv(matrix)
    outside = lambda made: np.any((made.points < (-0.53, 0.33, 0.17)) | (made.points > (1.64, 2.13, 2.24)), -1, keepdims=True)
    ball = lambda points, center=(0.1, 0, 0), radius=0.5: np.linalg.norm(points - np.array(center), axis=-1) - radius
    near = lambda points: ball(points, (0.5, 0.2, 0.1))
    balls = lambda points: np.minimum(ball(points), near(points))

    def cube(points):
        apart = np.abs(points) - 1
        return np.linalg.norm(np.maximum(apart, 0), axis=-1) + np.minimum(apart.max(-1), 0)

    # The values of each grid from those of the grids that it was made of.
    values = {
        "velocity": lambda made: wind.at(made.voxels) @ matrix.T,
        "places": lambda made: wind.at(made.voxels) @ matrix.T + (0.3, 0.1, -0.2),
        "normals": lambda made: wind.at(made.voxels) @ inverse,
        "units": lambda made: wind.at(made.voxels) @ inverse / np.maximum(np.linalg.norm(wind.at(made.voxels) @ inverse, axis=-1, keepdims=True), 1e-12),
        "faces turned": lambda made: faces.interpolated(made.voxels) @ matrix.T,
        "fog coarse": lambda made: resampled(fog, made),
        "fog fine": lambda made: resampled(fog, made),
        "velocity coarse": lambda made: resampled(velocity, made),
        "faces coarse": lambda made: resampled(faces, made),
        "fog smooth": lambda made: smoothed(fog, made, 0.25),
        "wind smooth": lambda made: smoothed(wind, made, 0.3),
        "fog clip": lambda made: np.where(outside(made), 0, fog.at(made.voxels)),
        "count clip": lambda made: np.where(outside(made), count.at(made.voxels), 2),
        "count deactivate": lambda made: np.where(np.abs(count.at(made.voxels) - 2) <= 3, 2, count.at(made.voxels)),
        "gradient": lambda made: derivative(other, made, "gradient"),
        "laplacian": lambda made: derivative(other, made, "laplacian"),
        "divergence": lambda made: derivative(velocity, made, "divergence"),
        "curl": lambda made: derivative(velocity, made, "curl"),
        "faces divergence": lambda made: derivative(faces, made, "divergence"),
        "fog add": lambda made: fog.at(made.voxels) + other.filtered(made.points),
        "fog subtract": lambda made: fog.at(made.voxels) - other.filtered(made.points),
        "fog multiply": lambda made: fog.at(made.voxels) * other.filtered(made.points),
        "fog minimum": lambda made: np.minimum(fog.at(made.voxels), other.filtered(made.points)),
        "fog maximum": lambda made: np.maximum(fog.at(made.voxels), other.filtered(made.points)),
        "fog velocity": lambda made: fog.at(made.voxels) * velocity.filtered(made.points),
        "fog advect": lambda made: advected(fog, made, velocity, 0.13, 3),
        "faces advect": lambda made: advected(faces, made, faces, -0.2, 1),
        "balls fog": lambda made: 2 * np.clip(-balls(made.points) / 0.11, 0, 1)[..., None],
        "cube fog": lambda made: 2 * np.clip(-cube(made.points) / 0.11, 0, 1)[..., None],
    }
    for name, expected in values.items():
        made = Dense(grids[name])
        wanted = expected(made)
        error = np.abs(made.values - wanted).max()
        assert error <= 1e-3 * max(1, np.abs(wanted).max()), (name, error)
        assert grids[name].activeVoxelCount() >= (np.abs(wanted - made.background).max(-1) > 0.002).sum(), name
    types = {"wind": 0, "velocity": 4, "places": 5, "normals": 2, "units": 3, "gradient": 2, "faces": 4, "fog velocity": 4}
    assert all(grids[name].metadata.get("vector_type", "") == VECTOR_TYPES[number] for name, number in types.items())
    # Cubes of voxels grow around the active ones, which keep their values.
    source = Dense(grids["fog"], 12)
    active = source.values[..., 0] != 0
    for axis in range(3):
        active = np.logical_or.reduce([np.roll(active, k, axis) for k in range(-9, 10)])
    assert grids["fog grown"].activeVoxelCount() == active.sum() and np.array_equal(Dense(grids["fog grown"], 3).values, source.values)

    # The distance to each surface.
    distances = {
        "ball": ball, "balls": balls, "ball meshes": balls, "cube": cube,
        "cubes": lambda p: np.minimum(cube(p), cube(p - 6)),
        "ball union": balls,
        "ball intersection": lambda p: np.maximum(ball(p), near(p)),
        "ball difference": lambda p: np.maximum(ball(p), -near(p)),
        "ball offset": lambda p: ball(p, radius=0.87),
        "ball smooth": lambda p: ball(p) + 0.01 / np.maximum(ball(p, radius=0), 1e-6),
        "ball coarse": ball,
        "ball advect": lambda p: ball(p - np.array([0.3, -0.2, 0.1])),
        "ball clip": lambda p: np.maximum(ball(p), p[..., 0] - 0.2),
        "ball scaled": lambda p: 3 * ball(p / 3),
    }
    for name, distance in distances.items():
        made = Dense(grids[name], 2)
        width, expected = np.linalg.norm(made.linear[:, 0]), distance(made.points)
        # Compare near the surface, away from the edges of the shapes, where measured distances differ from the formula's.
        error = np.abs(made.values[..., 0] - expected)[np.abs(expected) < 1.5 * width] / width
        assert abs(made.background[0] - 3 * width) < 2e-3 * width and np.quantile(error, 0.97) < 0.12 and error.max() < 0.35, (name, np.quantile(error, 0.97), error.max())


{"write": lambda directory: write(directory / "written"), "check": check}[sys.argv[1]](Path(sys.argv[2]))
