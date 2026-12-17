"""観測点の親閉包、発見順の増分分解、条件付き補完、元の座標への逆写像。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular


def require_finite(a, where):
    if not np.isfinite(a).all():
        raise FloatingPointError(f"{where}に非有限値がある")


@dataclass(frozen=True)
class ForwardState:
    # 公開後は values と factors の配列を読み取り専用として扱う。
    values: np.ndarray
    factors: dict


class Geometry:
    def __init__(self, backend):
        self.b = backend
        g = backend.graph
        self.graph = g
        self.parents = []
        self.owner = []
        for i, node in enumerate(g.nodes):
            for k in range(g.node_n[i]):
                self.owner.append(g.node_type[i])
                self.parents.append(tuple(
                    g.node_offset[q] + g.parent_index[i][d][k]
                    for d, q in enumerate(node.parents)
                ))

        def points(nodes):
            return tuple(
                g.node_offset[i] + k for i in nodes for k in range(g.node_n[i])
            )

        self.schedule = tuple(q for block in g.schedule for q in points(block.nodes))
        original = []
        roots = []
        self.root_factor = {}
        for t, order in enumerate(g.type_chol_order):
            rows = points(order)
            lo, hi = backend.block_bounds[t]
            if lo != len(original) or hi - lo != len(rows):
                raise ValueError("型の点順序と block_bounds が一致しない")
            original.extend(rows)
            if g.is_layer1(t):
                roots.extend(rows)
                self.root_factor[t] = np.asarray(
                    backend._layer1_chol_T[t], dtype=np.float64
                ).T
        self.initial = Layout(self, roots)
        self.original = Layout(self, original)

    def extend(self, old, cells=(), *, complete=False):
        if complete:
            wanted = set(self.schedule).difference(old.position)
        else:
            pending = []
            for cell in cells:
                cell = int(cell)
                if not 0 <= cell < len(self.graph.cand_flat_index):
                    raise IndexError(cell)
                pending.append(int(self.graph.cand_flat_index[cell]))
            wanted = set()
            while pending:
                q = pending.pop()
                if q in old.position or q in wanted:
                    continue
                wanted.add(q)
                pending.extend(self.parents[q])
        if not wanted:
            return old
        new = [q for q in self.schedule if q in wanted]
        return Layout(self, (*old.ids, *new))

    @staticmethod
    def append_white(x, layout, rng):
        extra = len(layout.ids) - x.shape[1]
        if extra < 0:
            raise ValueError("追加先の座標数が不足している")
        if extra == 0:
            return x
        return np.concatenate((x, rng.standard_normal((len(x), extra))), axis=1)

    def complete(self, layout, x, values, rng, *, factors=None):
        """values は x に対応する既知値。factors を渡す場合も同じ粒子順とする。"""
        x = layout.matrix(x)
        values = layout.matrix(values)
        if values.shape != x.shape:
            raise ValueError("補完元の粒子数が一致しない")
        full = self.extend(layout, complete=True)
        original = self.original
        permutation = np.asarray([full.position[q] for q in original.ids], dtype=np.intp)
        same_order = [
            tuple(full.ids[j] for j in src) == tuple(original.ids[j] for j in dst)
            for src, dst in zip(full.columns, original.columns, strict=True)
        ]
        result = np.empty((len(x), len(full.ids)), dtype=np.float64)
        for sl in full.chunks(len(x)):
            white = self.append_white(x[sl], full, rng)
            cached = None if factors is None else {t: a[sl] for t, a in factors.items()}
            state = full.build(white, values[sl], cached)
            ordered = state.values[:, permutation]
            dest = result[sl]
            for t, dst in enumerate(original.columns):
                if not len(dst):
                    continue
                if same_order[t]:
                    dest[:, dst] = white[:, full.columns[t]]
                else:
                    dest[:, dst] = original.encode_type(ordered, t)
        require_finite(result, "補完後の白色座標")
        return result


class Layout:
    """ids[j] は列 j の点識別子。columns[t] は型 t の発見順。"""

    def __init__(self, geometry, ids):
        self.geometry = geometry
        self.ids = tuple(ids)
        self.position = {q: j for j, q in enumerate(self.ids)}
        if len(self.position) != len(self.ids):
            raise ValueError("点識別子が重複している")
        self.columns = []
        self.inputs = []
        for t, ty in enumerate(geometry.graph.types):
            cols = np.asarray([
                j for j, q in enumerate(self.ids) if geometry.owner[q] == t
            ], dtype=np.intp)
            self.columns.append(cols)
            if t in geometry.root_factor:
                if len(cols) != geometry.root_factor[t].shape[0]:
                    raise ValueError("層 1 の点数が固定因子の幅と一致しない")
                self.inputs.append(None)
            else:
                self.inputs.append(np.asarray([
                    [self.position[p] for p in geometry.parents[self.ids[j]]]
                    for j in cols
                ], dtype=np.intp).reshape(len(cols), ty.arity))
        self.counts = tuple(len(c) for c in self.columns)
        self._plans = {}
        self._moves = {}

    def matrix(self, a):
        a = np.asarray(a, dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != len(self.ids):
            raise ValueError("粒子行列の幅が点数と一致しない")
        return a

    def steps(self, prefix):
        if not 0 <= prefix <= len(self.ids):
            raise ValueError("既知列数が範囲外である")
        if prefix in self._plans:
            return self._plans[prefix]
        ready = np.arange(len(self.ids)) < prefix
        used = [int(np.count_nonzero(ready[c])) for c in self.columns]
        result = []
        while not ready.all():
            previous = len(result)
            for t, cols in enumerate(self.columns):
                start = used[t]
                end = len(cols)
                if start == end:
                    continue
                parents = self.inputs[t]
                if parents is not None:
                    blocked = np.flatnonzero(~ready[parents[start:]].all(axis=1))
                    if blocked.size:
                        end = start + int(blocked[0])
                if end > start:
                    result.append((t, start, end))
                    ready[cols[start:end]] = True
                    used[t] = end
            if len(result) == previous:
                raise ValueError("型内の問い合わせ順が親依存に反する")
        plan = tuple(result)
        self._plans[prefix] = plan
        return plan

    def move_plan(self, moved):
        """各要素は (型, 値の開始行, 終了行, この区間での因子の更新開始行)。"""
        if moved in self._moves:
            return self._moves[moved]
        dirty = np.zeros(len(self.ids), dtype=bool)
        first_factor = list(self.counts)
        result = []
        for t, start, end in self.steps(0):
            parents = self.inputs[t]
            if parents is not None and first_factor[t] >= start:
                hits = np.flatnonzero(dirty[parents[start:end]].any(axis=1))
                if hits.size:
                    first_factor[t] = min(first_factor[t], max(1, start + int(hits[0])))
            split = min(end, max(start, first_factor[t]))
            first_value = start if t == moved else split
            if first_value < end:
                result.append((t, first_value, end, split))
                dirty[self.columns[t][first_value:end]] = True
        plan = tuple(result)
        self._moves[moved] = plan
        return plan

    def chunks(self, n):
        # この予算は一時配列用であり、全粒子分の保持状態を含まない。
        squares = [k * k for t, k in enumerate(self.counts) if self.inputs[t] is not None]
        elements = sum(squares) + 5 * max(squares, default=0) + 4 * len(self.ids)
        size = max(1, self.geometry.b._chunk_target_bytes // (8 * max(1, elements)))
        for start in range(0, n, size):
            yield slice(start, min(n, start + size))

    def kernel(self, f, t, rows, cols):
        ty = self.geometry.graph.types[t]
        parents = self.inputs[t]
        distance = None
        for d in range(ty.arity):
            left = f[:, parents[rows, d]]
            right = f[:, parents[cols, d]]
            term = ((left[:, :, None] - right[:, None, :]) / ty.lengthscale) ** 2
            distance = term if distance is None else distance + term
        return ty.amplitude ** 2 * np.exp(-0.5 * distance)

    def append_factor(self, f, t, lower, start, end):
        new = slice(start, end)
        schur = self.kernel(f, t, new, new)
        diag = np.arange(end - start)
        schur[:, diag, diag] += self.geometry.b._jitter_const
        if start:
            cross = self.kernel(f, t, slice(0, start), new)
            vt = solve_triangular(lower[:, :start, :start], cross, lower=True)
            v = vt.swapaxes(1, 2)
            lower[:, new, :start] = v
            schur -= v @ vt
        require_finite(schur, f"型 {t} の区間 [{start},{end}) の Schur 補行列")
        try:
            block = np.linalg.cholesky(schur)
        except np.linalg.LinAlgError as exc:
            raise np.linalg.LinAlgError(
                f"型 {t} の区間 [{start},{end}) の Cholesky 分解に失敗した"
            ) from exc
        require_finite(block, f"型 {t} の区間 [{start},{end}) の因子")
        lower[:, new, new] = block

    def factor(self, values, t, end):
        """入力がすべて既知の非ルート型について prefix を一括分解する。"""
        lower = np.zeros((len(values), end, end), dtype=np.float64)
        if end:
            self.append_factor(values, t, lower, 0, end)
        return lower

    def _advance(self, x, f, factors, plan):
        for t, start, end, split in plan:
            cols = self.columns[t]
            dst = cols[start:end]
            if self.inputs[t] is None:
                lower = self.geometry.root_factor[t]
                f[:, dst] = x[:, cols[:end]] @ lower[start:end, :end].T
            else:
                lower = factors[t]
                if split < end:
                    self.append_factor(f, t, lower, split, end)
                f[:, dst] = np.einsum(
                    "pij,pj->pi", lower[:, start:end, :end], x[:, cols[:end]]
                )
            require_finite(f[:, dst], f"型 {t} の区間 [{start},{end}) の関数値")

    def build(self, x, known=None, cached=None):
        """親について閉じた既知 prefix から、保持する関数値と因子を構成する。"""
        x = self.matrix(x)
        require_finite(x, "白色座標")
        f = np.empty_like(x)
        prefix = 0
        if known is not None:
            known = np.asarray(known, dtype=np.float64)
            if known.ndim != 2 or known.shape[0] != len(x) or known.shape[1] > x.shape[1]:
                raise ValueError("既知の関数値の形状が一致しない")
            require_finite(known, "既知の関数値")
            prefix = known.shape[1]
            f[:, :prefix] = known
        plan = tuple((t, s, e, s) for t, s, e in self.steps(prefix))
        factors = {}
        missing = []
        for t, cols in enumerate(self.columns):
            if self.inputs[t] is None or not len(cols):
                continue
            nold = int(np.searchsorted(cols, prefix))
            if nold and np.any(self.inputs[t][:nold] >= prefix):
                raise ValueError("既知の prefix が親について閉じていない")
            prev = None if cached is None else cached.get(t)
            if prev is not None and prev.shape != (len(x), nold, nold):
                raise ValueError("既知因子の形状が一致しない")
            if prev is not None and nold == len(cols):
                factors[t] = prev
                continue
            lower = np.zeros((len(x), len(cols), len(cols)), dtype=np.float64)
            factors[t] = lower
            if prev is not None:
                lower[:, :nold, :nold] = prev
            elif nold:
                missing.append((t, nold))
        for sl in self.chunks(len(x)):
            part = {t: a[sl] for t, a in factors.items()}
            for t, end in missing:
                self.append_factor(f[sl], t, part[t], 0, end)
            self._advance(x[sl], f[sl], part, plan)
        return ForwardState(f, factors)

    def decode(self, x, known=None):
        x = self.matrix(x)
        if known is not None:
            known = np.asarray(known, dtype=np.float64)
            if known.ndim != 2 or len(known) != len(x) or known.shape[1] > x.shape[1]:
                raise ValueError("既知の関数値の形状が一致しない")
        f = np.empty_like(x)
        for sl in self.chunks(len(x)):
            prefix = None if known is None else known[sl]
            f[sl] = self.build(x[sl], prefix).values
        return f

    def propose(self, x, current, moved):
        """x は提案済み座標。共有している旧状態の配列には書き込まない。"""
        x = self.matrix(x)
        require_finite(x[:, self.columns[moved]], "提案した白色座標")
        plan = self.move_plan(moved)
        f = current.values.copy()
        factors = current.factors.copy()
        changed = {t for t, _, end, split in plan if split < end}
        for t in changed:
            factors[t] = factors[t].copy()
        for sl in self.chunks(len(x)):
            part = {t: a[sl] for t, a in factors.items()}
            self._advance(x[sl], f[sl], part, plan)
        return ForwardState(f, factors)

    @staticmethod
    def select(current, proposal, accept):
        """提案専用の配列だけを変更し、棄却粒子の旧状態を復元する。"""
        reject = ~accept
        if not reject.any():
            return proposal
        if reject.all():
            return current
        proposal.values[reject] = current.values[reject]
        for t, lower in proposal.factors.items():
            if lower is not current.factors[t]:
                lower[reject] = current.factors[t][reject]
        return proposal

    def encode_type(self, f, t):
        rhs = f[:, self.columns[t]]
        if self.inputs[t] is None:
            return solve_triangular(self.geometry.root_factor[t], rhs.T, lower=True).T
        lower = self.factor(f, t, rhs.shape[1])
        return solve_triangular(lower, rhs[..., None], lower=True)[..., 0]

    def encode(self, values):
        values = self.matrix(values)
        require_finite(values, "再符号化元の関数値")
        x = np.empty_like(values)
        for sl in self.chunks(len(x)):
            for t, cols in enumerate(self.columns):
                if len(cols):
                    x[sl][:, cols] = self.encode_type(values[sl], t)
        require_finite(x, "再符号化後の白色座標")
        return x

    def observation_columns(self, idx, active):
        graph = self.geometry.graph
        return np.asarray([
            self.position[int(graph.cand_flat_index[i])] if a else 0
            for i, a in zip(idx, active, strict=True)
        ], dtype=np.intp)
