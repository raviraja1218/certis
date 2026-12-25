"""Step 2.1: the tissue flap mesh and its named areas. Lengths are in mm.
Usage: python -m sim.mesh"""
from itertools import permutations, product

import numpy as np

from tools import config

OUT = config.ROOT / "results" / "phase2"
EXAMPLE_BAND_MM = 12.0
EXAMPLE_GRIP_MM = (80.0, 50.0)


def volumes(points, tets):
    return np.linalg.det(points[tets[:, 1:]] - points[tets[:, :1]]) / 6


def build(size_mm, cells):
    """Split a box into small blocks, and each block into 6 tetrahedra."""
    nx, ny, nz = cells
    axes = [np.linspace(0, s, n + 1) for s, n in zip(size_mm, cells)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    tets = []
    for cell in product(range(nx), range(ny), range(nz)):
        for order in permutations(range(3)):
            p, tet = list(cell), []
            for axis in (None, *order):
                if axis is not None:
                    p[axis] += 1
                tet.append((p[0] * (ny + 1) + p[1]) * (nz + 1) + p[2])
            tets.append(tet)
    tets = np.array(tets)
    flip = volumes(points, tets) < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    return points, tets


def flap(thickness_mm=None, fine=False):
    """The project flap. Thickness changes the point positions, never the numbering."""
    mesh = config.contract()["mesh"]
    size = list(mesh["size_mm"])
    if thickness_mm is not None:
        size[2] = thickness_mm
    return build(size, mesh["fine_cells"] if fine else mesh["cells"])


def surface(tets):
    """Outer triangles, with corners ordered so that normals point outwards."""
    faces = np.concatenate([tets[:, f] for f in ([0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2])])
    _, first, count = np.unique(np.sort(faces, 1), axis=0, return_index=True, return_counts=True)
    return faces[np.sort(first[count == 1])]


def clamped(points):
    """Points on the fixed edge x = 0."""
    return np.flatnonzero(points[:, 0] == 0)


def band(points, tets, width_mm):
    """Tetrahedra of the attachment band, where tearing is checked."""
    return np.flatnonzero(points[tets].mean(1)[:, 0] <= width_mm)


def grip(points, centre_xy_mm, radius_mm=None):
    """Points held by the gripper, through the full thickness."""
    if radius_mm is None:
        radius_mm = config.load(config.SOLVER)["grip_radius_mm"]
    distance = np.hypot(points[:, 0] - centre_xy_mm[0], points[:, 1] - centre_xy_mm[1])
    return np.flatnonzero(distance <= radius_mm)


def picture(points, tets, faces, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fixed, held = np.zeros(len(points), bool), np.zeros(len(points), bool)
    fixed[clamped(points)], held[grip(points, EXAMPLE_GRIP_MM)] = True, True
    in_band = np.zeros(len(tets), bool)
    in_band[band(points, tets, EXAMPLE_BAND_MM)] = True
    owner = {tuple(sorted(t[list(f)])): i for i, t in enumerate(tets)
             for f in ((0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3))}
    colours = np.full(len(faces), "#9fd8d0", dtype=object)
    colours[[in_band[owner[tuple(sorted(f))]] for f in faces]] = "#f2b84b"
    colours[held[faces].all(1)] = "#3b6fd4"
    colours[fixed[faces].all(1)] = "#4a4a4a"

    figure = plt.figure(figsize=(9, 4.6))
    axis = figure.add_axes((0, -0.05, 1, 0.95), projection="3d")
    skin = Poly3DCollection(points[faces], facecolors=list(colours), edgecolors="#2b2b2b", linewidths=0.25)
    axis.add_collection3d(skin)
    skin.set_clip_on(False)
    top = points.max(0)
    axis.set(xlim=(0, top[0]), ylim=(0, top[1]), zlim=(0, top[2]))
    axis.set_xlabel("x (mm)", labelpad=14)
    axis.set_ylabel("y (mm)", labelpad=10)
    axis.set_zticks([0, top[2]])
    axis.set_zlabel("z (mm)")
    axis.set_box_aspect(top, zoom=1.3)
    axis.view_init(28, -120)
    figure.legend(handles=[Patch(color="#4a4a4a", label="Clamped edge, x = 0"),
                           Patch(color="#f2b84b", label=f"Attachment band, example {EXAMPLE_BAND_MM:g} mm"),
                           Patch(color="#3b6fd4", label="Grip area, example corner"),
                           Patch(color="#9fd8d0", label="Free tissue")],
                  loc="upper center", ncols=2, frameon=False)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    points, tets = flap()
    faces, volume = surface(tets), volumes(points, tets)
    np.savez_compressed(OUT / "mesh.npz", points_mm=points, tetrahedra=tets,
                        surface=faces, clamped=clamped(points))
    picture(points, tets, faces, OUT / "mesh.png")
    inverted = int((volume <= 0).sum())
    print(f"points            {len(points)}")
    print(f"tetrahedra        {len(tets)}")
    print(f"inverted          {inverted}")
    print(f"volume            {volume.sum():.6f} mm3")
    print(f"clamped points    {len(clamped(points))}")
    print(f"surface triangles {len(faces)}")
    print(f"band tetrahedra   {len(band(points, tets, EXAMPLE_BAND_MM))} (example {EXAMPLE_BAND_MM:g} mm)")
    print(f"grip points       {len(grip(points, EXAMPLE_GRIP_MM))} (example corner)")
    good = (len(points), len(tets), len(clamped(points)), len(faces)) == (1200, 4320, 48, 1752) \
        and config.meets("inverted_elements", inverted) and abs(volume.sum() - 24000) < 1e-6
    print("STEP 2.1 PASSED" if good else "STEP 2.1 FAILED")


if __name__ == "__main__":
    main()
