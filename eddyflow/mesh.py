"""Triangle mesh: cotangent weights, vertex areas, Laplace-Beltrami eigenmodes."""
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh


@dataclass
class Mesh:
    pt: np.ndarray       # (V, 3) vertex coordinates
    tri: np.ndarray      # (T, 3) triangles, 0-based
    area: np.ndarray     # (V,)   barycentric vertex areas A_i
    ei: np.ndarray       # (E,)   directed edges i -> j
    ej: np.ndarray       # (E,)
    c: np.ndarray        # (E,)   cotangent weights c_ij

    @property
    def n_vertices(self):
        return self.pt.shape[0]

    def stiffness(self):
        """Sparse cotangent stiffness matrix S (S_ij = -c_ij, S_ii = sum_j c_ij)."""
        V = self.n_vertices
        C = sp.coo_matrix((self.c, (self.ei, self.ej)), shape=(V, V)).tocsr()
        return sp.diags(np.asarray(C.sum(1)).ravel()) - C

    def mean_edge_length(self):
        """Mean length of the edges that meet at every vertex."""
        V = self.n_vertices
        length, count = np.zeros(V), np.zeros(V)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            d = np.linalg.norm(self.pt[self.tri[:, a]] - self.pt[self.tri[:, b]], axis=1)
            for idx in (self.tri[:, a], self.tri[:, b]):
                np.add.at(length, idx, d)
                np.add.at(count, idx, 1.0)
        return length / np.maximum(count, 1.0)


def build_mesh(pt, tri):
    """Mesh from vertex coordinates (V, 3) and 0-based triangles (T, 3)."""
    pt, tri = np.asarray(pt, np.float64), np.asarray(tri, np.int64)
    V = pt.shape[0]
    rows, cols, vals = [], [], []
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        u, v = pt[tri[:, a]] - pt[tri[:, c]], pt[tri[:, b]] - pt[tri[:, c]]
        cot = (u * v).sum(1) / np.linalg.norm(np.cross(u, v), axis=1)
        rows += [tri[:, a], tri[:, b]]
        cols += [tri[:, b], tri[:, a]]
        vals += [0.5 * cot, 0.5 * cot]
    C = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(V, V)).tocoo()
    C.sum_duplicates()
    tri_area = 0.5 * np.linalg.norm(np.cross(pt[tri[:, 1]] - pt[tri[:, 0]], pt[tri[:, 2]] - pt[tri[:, 0]]), axis=1)
    area = np.zeros(V)
    for k in range(3):
        np.add.at(area, tri[:, k], tri_area / 3.0)
    return Mesh(pt=pt, tri=tri, area=area, ei=C.row.astype(np.int32), ej=C.col.astype(np.int32), c=C.data)


def load_freesurfer(surf_path, scale=0.01, center=True):
    """Mesh from a FreeSurfer surface file (default: centred and scaled by 0.01)."""
    from nibabel.freesurfer import read_geometry
    pt, tri = read_geometry(surf_path)
    pt = np.asarray(pt, np.float64)
    if center:
        pt = pt - pt.mean(0)
    return build_mesh(pt * scale, tri)


def icosphere(level=4, radius=1.0):
    """Subdivided icosahedron (level 4: 2,562 vertices)."""
    t = (1.0 + 5.0 ** 0.5) / 2.0
    pt = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                   [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    tri = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
                    [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11],
                    [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    pt /= np.linalg.norm(pt, axis=1, keepdims=True)
    for _ in range(level):
        cache, pts, new = {}, list(pt), []

        def mid(i, j):
            key = (min(i, j), max(i, j))
            if key not in cache:
                m = pts[i] + pts[j]
                pts.append(m / np.linalg.norm(m))
                cache[key] = len(pts) - 1
            return cache[key]

        for a, b, c in tri:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        pt, tri = np.array(pts), np.array(new)
    return build_mesh(pt * radius, tri)


def laplace_beltrami_modes(mesh, k):
    """First k non-constant Laplace-Beltrami eigenmodes: modes (k, V) and eigenvalues (k,)."""
    v0 = np.random.default_rng(0).standard_normal(mesh.n_vertices)      # fixed start vector: reproducible modes
    vals, vecs = eigsh(mesh.stiffness().tocsc(), k=k + 1, M=sp.diags(mesh.area), sigma=-1e-6, which='LM', v0=v0)
    order = np.argsort(vals)
    vals, vecs = vals[order][1:], vecs[:, order][:, 1:]
    vecs = vecs / np.sqrt((mesh.area[:, None] * vecs ** 2).sum(0) / mesh.area.sum())
    return vecs.T.astype(np.float32), vals.astype(np.float32)
