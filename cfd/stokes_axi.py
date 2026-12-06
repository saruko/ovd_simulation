#!/usr/bin/env python3
"""軸対称のストークス流（慣性なし）を P2–P1（Taylor–Hood）の有限要素で解く小さなライブラリ。

座標は (r, z)。r = 0 が対称軸。速度 u = (u_r, u_z)、圧力 p。
  弱形式：a(u, v) − (p, div v) = (f, v)、(q, div u) = 0（f は体積力。body_force_rhs で右辺を作る）
  a(u, v) = ∫ [2μ ∂r u_r ∂r v_r + 2μ ∂z u_z ∂z v_z + μ(∂z u_r + ∂r u_z)(∂z v_r + ∂r v_z) + 2μ u_r v_r / r²] r dA
  div u = ∂r u_r + u_r / r + ∂z u_z
境界：壁・流入は速度を与える（Dirichlet）。軸は u_r = 0。出口は何も与えない（応力 0）。
粘度 μ は要素の積分点ごとの配列で渡す（OVD の分率とずり速度で決まる）。

WSL の python3（numpy・scipy・matplotlib）だけで動く。メッシュは gmsh の msh 2.2（ASCII）を読む。
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.tri as mtri

# 7 点・5 次の Dunavant の積分（重心座標、重みの和 1）
_a1, _b1, _w1 = 0.059715871789770, 0.470142064105115, 0.132394152788506
_a2, _b2, _w2 = 0.797426985353087, 0.101286507323456, 0.125939180544827
QL = np.array([[1 / 3, 1 / 3, 1 / 3],
               [_a1, _b1, _b1], [_b1, _a1, _b1], [_b1, _b1, _a1],
               [_a2, _b2, _b2], [_b2, _a2, _b2], [_b2, _b2, _a2]])
QW = np.array([0.225, _w1, _w1, _w1, _w2, _w2, _w2])


def p2_basis(L):
    """重心座標 L (..., 3) → P2 の形状関数 (..., 6)。順は頂点 0,1,2、辺 01,12,20 の中点"""
    L1, L2, L3 = L[..., 0], L[..., 1], L[..., 2]
    return np.stack([L1 * (2 * L1 - 1), L2 * (2 * L2 - 1), L3 * (2 * L3 - 1),
                     4 * L1 * L2, 4 * L2 * L3, 4 * L3 * L1], axis=-1)


def p2_dbasis_dL(L):
    """形状関数の重心座標についての微分 (..., 6, 3)"""
    L1, L2, L3 = L[..., 0], L[..., 1], L[..., 2]
    z = np.zeros_like(L1)
    rows = [
        [4 * L1 - 1, z, z], [z, 4 * L2 - 1, z], [z, z, 4 * L3 - 1],
        [4 * L2, 4 * L1, z], [z, 4 * L3, 4 * L2], [4 * L3, z, 4 * L1],
    ]
    return np.stack([np.stack(r, axis=-1) for r in rows], axis=-2)


def read_msh22(path):
    """gmsh msh 2.2 ASCII を読む。節点 (N,2)、三角形 (E,3)、物理名ごとの線要素 {名前: (M,2)}"""
    with open(path) as f:
        lines = f.read().split("\n")
    i = 0
    names, nodes, tris, lines_by_tag = {}, None, [], {}
    while i < len(lines):
        s = lines[i].strip()
        if s == "$PhysicalNames":
            n = int(lines[i + 1])
            for k in range(n):
                dim, tag, nm = lines[i + 2 + k].split(maxsplit=2)
                names[int(tag)] = nm.strip('"')
            i += n + 2
        elif s == "$Nodes":
            n = int(lines[i + 1])
            arr = np.array([lines[i + 2 + k].split() for k in range(n)], dtype=float)
            ids = arr[:, 0].astype(int)
            nodes = np.zeros((ids.max() + 1, 2))
            nodes[ids] = arr[:, 1:3]
            i += n + 2
        elif s == "$Elements":
            n = int(lines[i + 1])
            for k in range(n):
                v = [int(x) for x in lines[i + 2 + k].split()]
                et, ntag, phys = v[1], v[2], v[3]
                conn = v[3 + ntag:]
                if et == 2:
                    tris.append(conn)
                elif et == 1:
                    lines_by_tag.setdefault(phys, []).append(conn)
            i += n + 2
        else:
            i += 1
    tris = np.array(tris)
    used = np.unique(np.concatenate([tris.ravel()] + [np.array(v).ravel() for v in lines_by_tag.values()]))
    remap = -np.ones(nodes.shape[0], dtype=int)
    remap[used] = np.arange(len(used))
    pts = nodes[used]
    tris = remap[tris]
    edges = {names.get(t, str(t)): remap[np.array(v)] for t, v in lines_by_tag.items()}
    # 三角形の向きを反時計回りにそろえる
    a = pts[tris[:, 1]] - pts[tris[:, 0]]
    b = pts[tris[:, 2]] - pts[tris[:, 0]]
    neg = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) < 0
    tris[neg] = tris[neg][:, [0, 2, 1]]
    return pts, tris, edges


class Mesh:
    """P1 の三角形から P2 の節点（辺の中点）を作り、積分に要る量を前計算する"""

    def __init__(self, pts, tris, edges):
        self.p1 = pts
        self.tri = tris
        self.edges_named = edges
        E = len(tris)
        # 辺の中点の節点
        loc = [(0, 1), (1, 2), (2, 0)]
        all_e = np.sort(np.concatenate([tris[:, [a, b]] for a, b in loc]), axis=1)
        uniq, inv = np.unique(all_e, axis=0, return_inverse=True)
        inv = inv.reshape(3, E).T
        n1 = len(pts)
        self.n1 = n1
        self.n2 = n1 + len(uniq)
        self.p2 = np.vstack([pts, 0.5 * (pts[uniq[:, 0]] + pts[uniq[:, 1]])])
        self.conn = np.hstack([tris, n1 + inv])  # (E, 6)
        self._edge_mid = {tuple(e): n1 + k for k, e in enumerate(uniq)}
        # 写像
        x0 = pts[tris[:, 0]]
        J = np.stack([pts[tris[:, 1]] - x0, pts[tris[:, 2]] - x0], axis=2)  # (E,2,2): 列が辺
        det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
        self.area = 0.5 * det
        Jinv = np.empty_like(J)
        Jinv[:, 0, 0] = J[:, 1, 1] / det
        Jinv[:, 0, 1] = -J[:, 0, 1] / det
        Jinv[:, 1, 0] = -J[:, 1, 0] / det
        Jinv[:, 1, 1] = J[:, 0, 0] / det
        self.x0, self.Jinv = x0, Jinv
        # 積分点
        dLdxi = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])  # dL_k/d(ξ,η)
        self.N = p2_basis(QL)  # (Q,6)
        dNdL = p2_dbasis_dL(QL)  # (Q,6,3)
        dNdxi = dNdL @ dLdxi  # (Q,6,2)
        # dN/dx = dN/dξ · J^{-1}
        self.G = np.einsum("qik,ekj->eqij", dNdxi, Jinv)  # (E,Q,6,2)
        self.rq = np.einsum("qk,ekd->eqd", QL, pts[tris])[..., 0]  # (E,Q) 積分点の r
        self.zq = np.einsum("qk,ekd->eqd", QL, pts[tris])[..., 1]
        self.wq = QW[None, :] * self.area[:, None]  # (E,Q)
        self.psi = QL  # P1 の圧力の形状関数 = 重心座標 (Q,3)
        self.vol = 2 * np.pi * np.sum(self.wq * self.rq, axis=1)  # 要素の回転体の体積
        self.triang = mtri.Triangulation(pts[:, 0], pts[:, 1], tris)
        self.finder = self.triang.get_trifinder()

    def boundary_nodes(self, name):
        """物理名の線要素の P2 節点（頂点と中点）"""
        seg = self.edges_named[name]
        mids = [self._edge_mid[tuple(sorted(s))] for s in seg]
        return np.unique(np.concatenate([seg.ravel(), np.array(mids, dtype=int)]))

    # ---- 組み立て ----
    def assemble(self, mu_q):
        E, Q = self.rq.shape
        G, N, r, w = self.G, self.N, self.rq, self.wq
        Gr, Gz = G[..., 0], G[..., 1]
        c = w * mu_q * r  # (E,Q)
        Arr = (np.einsum("eq,eqi,eqj->eij", 2 * c, Gr, Gr) + np.einsum("eq,eqi,eqj->eij", c, Gz, Gz)
               + np.einsum("eq,qi,qj->eij", 2 * w * mu_q / r, N, N))
        Azz = np.einsum("eq,eqi,eqj->eij", 2 * c, Gz, Gz) + np.einsum("eq,eqi,eqj->eij", c, Gr, Gr)
        Arz = np.einsum("eq,eqi,eqj->eij", c, Gz, Gr)  # 試験 v_r（i）× 試行 u_z（j）
        psi = self.psi
        Br = np.einsum("eq,qk,eqj->ekj", w * r, psi, Gr) + np.einsum("eq,qk,qj->ekj", w, psi, N)
        Bz = np.einsum("eq,qk,eqj->ekj", w * r, psi, Gz)
        n2, n1 = self.n2, self.n1
        cv = self.conn
        cp = self.tri
        rows, cols, vals = [], [], []

        def add(block, roff, coff, ri, ci):
            rows.append((ri[:, :, None] + roff).repeat(ci.shape[1], axis=2).ravel())
            cols.append((ci[:, None, :] + coff).repeat(ri.shape[1], axis=1).ravel())
            vals.append(block.ravel())

        add(Arr, 0, 0, cv, cv)
        add(Azz, n2, n2, cv, cv)
        add(Arz, 0, n2, cv, cv)
        add(np.transpose(Arz, (0, 2, 1)), n2, 0, cv, cv)
        add(-Br, 2 * n2, 0, cp, cv)
        add(-Bz, 2 * n2, n2, cp, cv)
        add(-np.transpose(Br, (0, 2, 1)), 0, 2 * n2, cv, cp)
        add(-np.transpose(Bz, (0, 2, 1)), n2, 2 * n2, cv, cp)
        ndof = 2 * n2 + n1
        K = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(ndof, ndof)).tocsr()
        return K

    def body_force_rhs(self, fz_q, fr_q=None):
        """体積力 f（積分点ごとの値、N/m³）の右辺 ∫ f·v r dA（a(u, v) と同じく r を掛け、2π は掛けない）。
        返り値は自由度の長さのベクトル（圧力の行は 0）。重力なら f_z = −(ρ − ρ_ref) g（ρ_ref の静水圧は p に入れて引く）"""
        b = np.zeros(2 * self.n2 + self.n1)
        c = self.wq * self.rq
        np.add.at(b, self.n2 + self.conn.ravel(), np.einsum("eq,qi->ei", c * fz_q, self.N).ravel())
        if fr_q is not None:
            np.add.at(b, self.conn.ravel(), np.einsum("eq,qi->ei", c * fr_q, self.N).ravel())
        return b

    def solve(self, mu_q, dirichlet, rhs=None, slip=None):
        """dirichlet: {dof: 値}。返り値は (u_r, u_z, p)。
        slip: {P2 節点: (n_r, n_z)}（滑り壁：u·n = 0、接線方向の応力 0）。節点の速度を接線方向の 1 自由度 s に
        置き換える（u = s t、t = (−n_z, n_r)）。x = T y と変数を変え、Tᵀ K T y = Tᵀ b を解く。
        slip に入れた節点は dirichlet から除く（2026-11-28 追加）"""
        K = self.assemble(mu_q)
        ndof = K.shape[0]
        b = np.zeros(ndof) if rhs is None else rhs.copy()
        T = None
        n2 = self.n2
        if slip:
            dirichlet = dict(dirichlet)
            nodes = np.fromiter(slip.keys(), dtype=int)
            nrm = np.array([slip[k] for k in nodes], dtype=float)
            nrm /= np.linalg.norm(nrm, axis=1)[:, None]
            diag = np.ones(ndof)
            diag[nodes] = -nrm[:, 1]          # u_r = t_r s（s は u_r の自由度に置く）
            diag[n2 + nodes] = 0.0            # u_z の自由度は使わない（0 に固定）
            rows = np.concatenate([np.arange(ndof), n2 + nodes])
            cols = np.concatenate([np.arange(ndof), nodes])
            vals = np.concatenate([diag, nrm[:, 0]])  # u_z = t_z s
            T = sp.coo_matrix((vals, (rows, cols)), shape=(ndof, ndof)).tocsr()
            K = (T.T @ K @ T).tocsr()
            b = T.T @ b
            for nd in nodes:
                dirichlet.pop(int(nd), None)
                dirichlet[int(n2 + nd)] = 0.0
        fixed = np.fromiter(dirichlet.keys(), dtype=int)
        g = np.fromiter(dirichlet.values(), dtype=float)
        free = np.setdiff1d(np.arange(ndof), fixed)
        x = np.zeros(ndof)
        x[fixed] = g
        rhs_f = b[free] - K[free][:, fixed] @ g
        x[free] = spla.spsolve(K[free][:, free].tocsc(), rhs_f)
        if T is not None:
            x = T @ x
        return x[:n2], x[n2:2 * n2], x[2 * n2:]

    # ---- 後処理 ----
    def strain_rate(self, ur, uz):
        """積分点のずり速度 γ̇ = sqrt(2 D:D)（軸対称、θθ 成分を含む） (E,Q)"""
        Ur, Uz = ur[self.conn], uz[self.conn]  # (E,6)
        G = self.G
        drr = np.einsum("eqi,ei->eq", G[..., 0], Ur)
        dzz = np.einsum("eqi,ei->eq", G[..., 1], Uz)
        drz = 0.5 * (np.einsum("eqi,ei->eq", G[..., 1], Ur) + np.einsum("eqi,ei->eq", G[..., 0], Uz))
        dtt = np.einsum("qi,ei->eq", self.N, Ur) / self.rq
        return np.sqrt(2 * (drr ** 2 + dzz ** 2 + dtt ** 2 + 2 * drz ** 2))

    def locate(self, pts):
        """点 (M,2) → 要素番号（外なら −1）と重心座標 (M,3)"""
        e = np.asarray(self.finder(pts[:, 0], pts[:, 1]))
        L = np.zeros((len(pts), 3))
        ok = e >= 0
        d = pts[ok] - self.x0[e[ok]]
        xi = np.einsum("mij,mj->mi", self.Jinv[e[ok]], d)
        L[ok, 1], L[ok, 2] = xi[:, 0], xi[:, 1]
        L[ok, 0] = 1 - xi[:, 0] - xi[:, 1]
        return e, L

    def streamfunction(self, ur, uz):
        """速度から軸対称の流れ関数 ψ（P2）を最小二乗で作る。

        ∂ψ/∂r = r u_z、∂ψ/∂z = −r u_r。ψ から作り直した速度
        u_r = −(1/r)∂ψ/∂z、u_z = (1/r)∂ψ/∂r は要素の中で発散が厳密に 0 で、
        ψ が連続なので要素の辺を横切る流量も連続になる。P2–P1 の速度は境界（粘度の跳び）で
        点ごとの発散を持ち、マーカーが偏って溜まるので、マーカーはこちらの速度で動かす。
        重み 1/r の最小二乗：∫(1/r)∇ψ·∇φ dA = ∫(u_z ∂rφ − u_r ∂zφ) dA。原点で ψ = 0 に固定。
        """
        G, N, w, r = self.G, self.N, self.wq, self.rq
        Ur = np.einsum("qi,ei->eq", N, ur[self.conn])
        Uz = np.einsum("qi,ei->eq", N, uz[self.conn])
        c = w / r
        K = np.einsum("eq,eqi,eqj->eij", c, G[..., 0], G[..., 0]) + np.einsum("eq,eqi,eqj->eij", c, G[..., 1], G[..., 1])
        f = np.einsum("eq,eqi->ei", w * Uz, G[..., 0]) - np.einsum("eq,eqi->ei", w * Ur, G[..., 1])
        cv = self.conn
        rows = np.repeat(cv, 6, axis=1).ravel()
        cols = np.tile(cv, (1, 6)).ravel()
        A = sp.coo_matrix((K.ravel(), (rows, cols)), shape=(self.n2, self.n2)).tocsr()
        b = np.zeros(self.n2)
        np.add.at(b, cv.ravel(), f.ravel())
        pin = int(np.argmin(np.hypot(self.p2[:, 0], self.p2[:, 1])))
        free = np.setdiff1d(np.arange(self.n2), [pin])
        psi = np.zeros(self.n2)
        psi[free] = spla.spsolve(A[free][:, free].tocsc(), b[free])
        return psi

    def velocity_psi_at(self, pts, psi, e=None, L=None):
        """流れ関数から作った（発散のない）速度を点で評価する"""
        if e is None:
            e, L = self.locate(pts)
        v = np.zeros((len(pts), 2))
        ok = e >= 0
        dLdxi = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
        dNdxi = p2_dbasis_dL(L[ok]) @ dLdxi                       # (M,6,2)
        dN = np.einsum("mik,mkj->mij", dNdxi, self.Jinv[e[ok]])   # (M,6,2)
        ps = psi[self.conn[e[ok]]]
        dpr = np.sum(dN[..., 0] * ps, axis=1)
        dpz = np.sum(dN[..., 1] * ps, axis=1)
        r = np.maximum(pts[ok, 0], 1e-9)
        v[ok, 0] = -dpz / r
        v[ok, 1] = dpr / r
        return v, e

    def velocity_at(self, pts, ur, uz, e=None, L=None):
        if e is None:
            e, L = self.locate(pts)
        v = np.zeros((len(pts), 2))
        ok = e >= 0
        Nm = p2_basis(L[ok])
        cn = self.conn[e[ok]]
        v[ok, 0] = np.sum(Nm * ur[cn], axis=1)
        v[ok, 1] = np.sum(Nm * uz[cn], axis=1)
        return v, e
