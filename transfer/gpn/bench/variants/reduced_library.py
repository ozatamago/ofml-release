"""親閉包を持つ縮約設計上で既存の DesignSharedGpnBackend を使用する。"""
from __future__ import annotations

import argparse
import logging
import re
from copy import copy
from dataclasses import dataclass
from time import perf_counter

import jax
import numpy as np

import p1_common as P1
import p1_gpn_tools as TL
import p2_common as C
from ofml_gpn import padded_observations_u15
from ofml_gpn.design_backends import DesignSharedGpnBackend
from ofml_gpn.design_library import build_design_library
from ofml_gpn.numerics import derive_stream_seed

from .observed_geometry import Geometry, Layout, require_finite


class _CompileLog(logging.Handler):
    """JAX が完了時に記録する XLA compilation 区間の秒数を合計する。"""

    pattern = re.compile(
        r"Finished XLA compilation of .*? in ([0-9.eE+-]+) sec", re.DOTALL
    )

    def __init__(self):
        super().__init__()
        self.seconds = 0.0
        self.events = 0

    def emit(self, record):
        match = self.pattern.search(record.getMessage())
        if match:
            self.seconds += float(match.group(1))
            self.events += 1


def measured(fn, *args):
    """同期を行う関数の壁時計時間と、その内側の JAX コンパイル時間を返す。"""
    handler = _CompileLog()
    logger = logging.getLogger("jax")
    logger.addHandler(handler)
    try:
        with jax.log_compiles(True):
            start = perf_counter()
            result = fn(*args)
            wall = perf_counter() - start
    finally:
        logger.removeHandler(handler)
    return result, dict(
        wall_seconds=wall,
        jit_compile_seconds=handler.seconds,
        compile_events=handler.events,
    )


def check_compile_clock():
    """計時環境で JAX の完了ログを取得できることを確認する。"""
    fn = jax.jit(lambda x: x * x + 0.375)
    _, timing = measured(
        lambda: fn(np.arange(13, dtype=np.float64)).block_until_ready()
    )
    if not timing["compile_events"]:
        raise RuntimeError("JAX の XLA compilation 完了ログを取得できない")
    return timing


@dataclass(eq=False)
class Entry:
    backend: DesignSharedGpnBackend
    layout: Layout
    cells: tuple
    local: dict


class Catalog:
    """基準バックエンドと同じ設定を用い、具体的な点集合ごとに保持する。"""

    def __init__(self, base):
        self.base = base
        self.graph = g = base.graph
        self.terms = P1.library()
        template = self.terms.library
        if (g.types, g.nodes, g.protocols, g.schedule) != (
            template.types, template.nodes, template.protocols, template.schedule
        ):
            raise ValueError("縮約対象の節点・型・評価順が P2 基準と異なる")
        if base.terminal_lowrank or base.inner_collapsed_sweeps:
            raise ValueError("縮約設計には厳密な終端尤度と通常の pCN が必要である")

        # calib_bench.prepare が使う格子。生成後に固定因子も照合する。
        self.wx = np.linspace(0.0, 4.0, g.G)
        self.geometry = Geometry(base)
        all_cells = tuple(range(base.n_candidates))
        self.full = Entry(
            base, self.geometry.original, all_cells, {i: i for i in all_cells}
        )
        self.entries = {all_cells: self.full}
        self.full_node_position = [
            {point: off + k for k, point in enumerate(points)}
            for off, points in zip(g.node_offset, g.node_points, strict=True)
        ]

        levels = set(np.rint(
            np.asarray(C.SOURCE_GRID) * ((g.G - 1) / (C.G - 1))
        ).astype(int))
        initial = set()
        for p in self.terms.sources:
            for k, point in enumerate(g.protocol_design[p]):
                if len(point) > 1 or point[0] in levels:
                    initial.add(g.cand_offset[p] + k)
            # build_design_library はプロトコルごとに非空の設計を要求する。
            if not any(g.cand_offset[p] + k in initial for k in range(g.cand_counts[p])):
                initial.add(g.cand_offset[p])
        targets = self.terms.targets
        self.target_order = tuple(
            g.cand_offset[p] + k
            for k in range(max(g.cand_counts[p] for p in targets))
            for p in targets if k < g.cand_counts[p]
        )
        self.target_set = frozenset(self.target_order)
        initial.update(g.cand_offset[p] for p in targets)
        self.required = frozenset(initial)

    def rounded(self, cells, pad):
        if pad < 1:
            raise ValueError("reduced_pad は正の整数を要する")
        selected = set(cells)
        n = len(selected & self.target_set)
        goal = min(len(self.target_order), ((n + pad - 1) // pad) * pad)
        for cell in self.target_order:
            if n == goal:
                break
            if cell not in selected:
                selected.add(cell)
                n += 1
        return tuple(sorted(selected))

    def initial_key(self, pad):
        return self.rounded(self.required, pad)

    def next_key(self, key, cell, pad):
        if not 0 <= cell < self.base.n_candidates:
            raise IndexError(cell)
        if cell in key:
            return key
        return self.rounded((*key, cell), pad)

    def entry(self, key):
        saved = self.entries.get(key)
        if saved is not None:
            return saved
        g = self.graph
        by_protocol = [[] for _ in g.protocols]
        for cell in key:
            p = int(g.cand_protocol[cell])
            by_protocol[p].append(g.protocol_design[p][cell - g.cand_offset[p]])
        reduced = build_design_library(self.terms, by_protocol, g.G)
        b = self.base
        backend = DesignSharedGpnBackend(
            self.wx, b.library_spec, reduced, b._noise_variance, b._jitter_const,
            b.n_particles, b.pcn_steps, pcn_mode=b.pcn_mode,
            pcn_segment_length=b.pcn_segment_length, adapt_beta=b.adapt_beta,
            n_max_buckets=b.n_max_buckets, chunk_target_bytes=b._chunk_target_bytes,
            allow_repeat_observations=b.allow_repeat_observations,
            incremental=b.incremental, fast_chol=b.fast_chol,
            l2_null_refresh=b.l2_null_refresh, mixing_diagnostics=b.mixing_diagnostics,
            frozen_blocks=tuple(b.frozen_blocks),
        )
        for t, factor in b._layer1_chol_T.items():
            if not np.array_equal(np.asarray(factor), np.asarray(backend._layer1_chol_T[t])):
                raise ValueError("縮約設計と基準の層 1 の固定因子が異なる")

        ids = tuple(
            self.full_node_position[i][point]
            for order in reduced.type_chol_order for i in order
            for point in reduced.node_points[i]
        )
        layout = Layout(self.geometry, ids)
        cells = tuple(
            g.cand_offset[p] + k
            for p, design in enumerate(g.protocol_design)
            for k in range(len(design)) if g.cand_offset[p] + k in key
        )
        if cells != key or len(cells) != backend.n_candidates:
            raise ValueError("縮約セルの順序が元のプロトコル順と一致しない")
        for j, cell in enumerate(cells):
            p = int(g.cand_protocol[cell])
            node = reduced.protocols[p]
            k = int(reduced.cand_flat_index[j]) - reduced.node_offset[node]
            if self.full_node_position[node][reduced.node_points[node][k]] != g.cand_flat_index[cell]:
                raise ValueError("縮約セルが異なる節点値を指している")
        saved = Entry(backend, layout, cells, {c: j for j, c in enumerate(cells)})
        self.entries[key] = saved
        return saved


def catalog_for(base):
    # 同じ prepare の複数の rep でコンパイル済み backend を共有する。
    catalog = getattr(base, "_o11_reduced_catalog", None)
    if catalog is None:
        catalog = Catalog(base)
        base._o11_reduced_catalog = catalog
    return catalog


def transfer(old, new, latent, rng):
    """旧点を条件に追加し、新設計の白色座標をデバイスへ配置する。"""
    src, dst = old.layout, new.layout
    if src.geometry is not dst.geometry:
        raise ValueError("移行元と移行先の基準設計が異なる")
    if src.ids == dst.ids:
        return latent.block_until_ready()
    if not src.position.keys() <= dst.position.keys():
        raise ValueError("移行先が旧設計の点を欠いている")

    geo = src.geometry
    extra = tuple(q for q in geo.schedule if q in dst.position and q not in src.position)
    bridge = Layout(geo, (*src.ids, *extra))
    order = np.asarray([bridge.position[q] for q in dst.ids], dtype=np.intp)
    unchanged = [
        tuple(bridge.ids[j] for j in a) == tuple(dst.ids[j] for j in b)
        for a, b in zip(bridge.columns, dst.columns, strict=True)
    ]
    x = src.matrix(old.backend.host_particles(latent))
    result = np.empty((len(x), len(dst.ids)), dtype=np.float64)
    for sl in bridge.chunks(len(x)):
        state = src.build(x[sl])
        white = geo.append_white(x[sl], bridge, rng)
        added = bridge.build(white, state.values, state.factors)
        values = added.values[:, order]
        out = result[sl]
        for t, cols in enumerate(dst.columns):
            if unchanged[t]:
                out[:, cols] = white[:, bridge.columns[t]]
            else:
                out[:, cols] = dst.encode_type(values, t)
    require_finite(result, "移行先の白色座標")
    return new.backend.shard_particles(result).block_until_ready()


class ReducedSystem:
    """公開インターフェースのセル番号と粒子座標は常に全幅基準に従う。"""

    def __init__(self, base, seed, n_initial, ess_fraction, pad):
        self.b = base
        self.pad = int(pad)
        self.catalog = catalog_for(base)
        self.observed = []

        def initialise():
            entry = self.catalog.entry(self.catalog.initial_key(self.pad))
            core = TL.SmcSystem(entry.backend, seed, n_initial, ess_fraction)
            return entry, core

        (self.entry, self.core), setup = measured(initialise)
        self.latent, completion = measured(self._complete, self.entry, self.core)
        self.initial_timing = dict(setup=setup, completion=completion)

    def __getattr__(self, name):
        if name in {
            "ys", "beta", "ll", "logw", "n_rej", "lineage0", "lineage_src",
            "seed", "n_initial", "ess_fraction",
        }:
            return getattr(self.core, name)
        raise AttributeError(name)

    def weights(self):
        return self.core.weights()

    def padded(self):
        return padded_observations_u15(
            self.observed, np.zeros(self.b.n_candidates),
            n_max=self.b.n_max_for(len(self.observed)),
            observed_y=np.asarray(self.ys, dtype=np.float64),
        )

    @staticmethod
    def _stream(core, n, purpose):
        return np.random.default_rng(
            derive_stream_seed(core.seed, core.n_initial, n, purpose=purpose)
        )

    def _complete(self, entry, core):
        return transfer(
            entry, self.catalog.full, core.latent,
            self._stream(core, len(core.observed), 22),
        )

    def assimilate(self, cell, y):
        start = perf_counter()
        cell = int(cell)
        key = self.catalog.next_key(self.entry.cells, cell, self.pad)
        core = copy(self.core)
        core.ys = self.core.ys.copy()
        phases = {}
        entry = self.entry
        moved = key != entry.cells
        if moved:
            entry, phases["build"] = measured(self.catalog.entry, key)
            core.latent, phases["transfer"] = measured(
                transfer, self.entry, entry, core.latent,
                self._stream(core, len(self.observed) + 1, 21),
            )
            core.b = entry.backend
            core.observed = [entry.local[c] for c in self.observed]
        else:
            core.observed = self.core.observed.copy()

        rec, phases["smc"] = measured(core.assimilate, entry.local[cell], float(y))
        full, phases["completion"] = measured(self._complete, entry, core)
        require_finite(core.ll, "取り込み後の対数尤度")
        require_finite(core.logw, "取り込み後の対数重み")

        def exclusive(name):
            phase = phases.get(name)
            return 0.0 if phase is None else phase["wall_seconds"] - phase["jit_compile_seconds"]

        rec.update(
            cell=cell,
            local_cell=entry.local[cell],
            library_changed=moved,
            retained_targets=len(self.catalog.target_set.intersection(entry.cells)),
            retained_points_by_type={
                ty.name: w for ty, w in zip(
                    self.b.graph.types, entry.layout.counts, strict=True
                )
            },
            jit_compile_seconds=sum(p["jit_compile_seconds"] for p in phases.values()),
            library_build_seconds=exclusive("build"),
            library_transfer_seconds=exclusive("transfer"),
            completion_reencode_seconds=exclusive("completion"),
            timing_by_phase=phases,
            assim_seconds=perf_counter() - start,
        )
        if not self.observed:
            rec["before_first_assimilation"] = self.initial_timing
        self.entry, self.core, self.latent = entry, core, full
        self.observed.append(cell)
        return rec


def _positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("刻みは 1 以上でなければならない")
    return value


def add_arguments(parser):
    parser.add_argument("--reduced-pad", type=_positive, default=32)


def make_system(backend, inference_seed, n_initial, ess_fraction, options):
    return ReducedSystem(
        backend, inference_seed, n_initial, ess_fraction, options.reduced_pad
    )
