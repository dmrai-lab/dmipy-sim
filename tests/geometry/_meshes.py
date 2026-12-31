"""Small triangle meshes the geometry tests generate on the fly: an icosphere, an open circular tube,
a round body with straight branches, and a closed capped tube."""
import numpy as np


def icosphere(sub, r=5e-6):
    """``(V, F)`` of trimesh's icosphere of ``sub`` subdivisions and radius ``r`` (m): closed and outward."""
    import trimesh
    m = trimesh.creation.icosphere(subdivisions=sub, radius=r)
    return np.asarray(m.vertices, float), np.asarray(m.faces, int)


def open_tube(r=4e-6, L=12e-6, nt=32, nz=24):
    """``(V, F)`` of a genuinely open (non-periodic) circular tube of radius ``r`` along z from 0 to ``L``,
    ``nt`` vertices round and ``nz`` rings: no axis closes its rims by identification."""
    th = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    zs = np.linspace(0, L, nz)
    V = np.array([[r * np.cos(t), r * np.sin(t), z] for z in zs for t in th])
    F = []
    for iz in range(nz - 1):
        for j in range(nt):
            a = iz * nt + j; b = iz * nt + (j + 1) % nt
            c = (iz + 1) * nt + j; d = (iz + 1) * nt + (j + 1) % nt
            F.append([a, b, d]); F.append([a, d, c])
    return V, np.array(F)


def capped_tube(r, L, nt=16, nz=32, z0=0.0):
    """``(V, F)`` of a CLOSED circular tube of radius ``r`` along z from ``z0`` to ``z0 + L``: the open
    tube plus a triangle-fan cap at each end, wound outward."""
    V, F = open_tube(r=r, L=L, nt=nt, nz=nz)
    V = V.copy(); V[:, 2] += z0
    zs = np.unique(V[:, 2])
    caps_V, caps_F = [], []
    base = len(V)
    for k, z in enumerate((zs[0], zs[-1])):
        ring = np.flatnonzero(V[:, 2] == z)
        caps_V.append([0.0, 0.0, z])
        ci = base + len(caps_V) - 1
        for i in range(len(ring)):
            a, b = ring[i], ring[(i + 1) % len(ring)]
            caps_F.append((ci, b, a) if k == 0 else (ci, a, b))
    return np.concatenate([V, np.asarray(caps_V, float)]), np.concatenate([F, np.asarray(caps_F, int)])


def branched_body(r_body=4e-6, n_branch=20, r_branch=0.5e-6, length=50e-6, edge=0.6e-6, subdivisions=3):
    """``(V, F)`` of a round body with straight branches: an icosphere of radius ``r_body`` plus
    ``n_branch`` closed capped cylinders of radius ``r_branch`` and ``length`` radiating from it on a
    Fibonacci sphere, each starting inside the body, triangles of about ``edge``. Every component is
    closed and wound outward; the components interpenetrate where a branch meets the body. Long thin
    branches in a big box are the grid shape whose dense table is almost all empty rows."""
    from dmipy_sim.geometry import mesh_shapes

    Vb, Fb = mesh_shapes.icosphere(r_body, subdivisions=subdivisions)
    i = np.arange(n_branch) + 0.5
    phi = np.arccos(1 - 2 * i / n_branch)
    theta = np.pi * (1 + 5 ** 0.5) * i
    dirs = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)
    Vs, Fs = [Vb], [Fb]
    off = len(Vb)
    nt = max(8, int(round(2 * np.pi * r_branch / edge)))
    nz = max(4, int(round(length / edge)))
    for d in dirs:
        Vc, Fc = capped_tube(r_branch, length, nt=nt, nz=nz, z0=0.5 * r_body)
        d = d / np.linalg.norm(d)
        a = np.array([0.0, 0.0, 1.0])
        v = np.cross(a, d); c = float(a @ d)
        if np.linalg.norm(v) < 1e-12:
            R = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
        else:
            vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
            R = np.eye(3) + vx + vx @ vx * ((1 - c) / (np.linalg.norm(v) ** 2))
        Vs.append(Vc @ R.T); Fs.append(Fc + off)
        off += len(Vc)
    return np.concatenate(Vs), np.concatenate(Fs)
