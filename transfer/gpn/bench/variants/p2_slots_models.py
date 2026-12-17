"""P2 モデルの構築。import 時に引数処理、デバイス選択、実行を行わない。

幅表の名前は両モデルとも元のモデルの型 A, B, C1, C2, M を指す。
Independent の各私有系では、そのプロトコルに出現する元の型だけを
正準名 L1, L2, U1, U2, M1 に写す。例えば L1 が A を指すか B を
指すかはプロトコルによる。source / target は今回取り込む観測の
段階である。Independent の更新は第 1 局所観測からすべて target。
初期設計の局所セル 0 は設計点であり、その時点で観測を追加しない。
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

import p1_common as P1
import p2_common as C
from ofml_gpn import ProtocolLibrarySpec
from ofml_gpn.design_backends import DesignSharedGpnBackend
from ofml_gpn.design_library import build_design_library
from ofml_gpn.term_library import build_term_library, parse_term, term_str
from . import reduced_device as rd
from . import reduced_slots as slots
from .observed_geometry import Geometry


TYPES = ("A", "B", "C1", "C2", "M")


def step_table(overrides=None):
    table = {phase: dict.fromkeys(TYPES, 0.30) for phase in ("source", "target")}
    if overrides is None:
        return table
    if not isinstance(overrides, dict) or overrides.keys() - table.keys():
        raise ValueError("幅表の第 1 キーには source または target を指定する")
    for phase, values in overrides.items():
        if not isinstance(values, dict) or values.keys() - set(TYPES):
            raise ValueError(f"{phase} の型名が不正")
        for name, value in values.items():
            if type(value) not in (int, float) or not np.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"{phase}/{name} の幅は (0, 1] の有限値を要する")
            table[phase][name] = float(value)
    return table


def o38_table():
    widths = dict(A=0.06, B=0.06, C1=0.30, C2=0.30, M=0.10)
    return step_table({"source": widths, "target": widths})


def canonical(term):
    mapping = {}
    counts = dict(L=0, U=0, M=0)

    def walk(node):
        name, children = node
        args = tuple(walk(child) for child in children)
        if name not in mapping:
            if name not in TYPES:
                raise ValueError(f"未知の型 {name}")
            kind = "L" if name in ("A", "B") else "M" if name == "M" else "U"
            counts[kind] += 1
            mapping[name] = f"{kind}{counts[kind]}"
        return mapping[name], args

    return term_str(walk(parse_term(term))), mapping


def private_graph(term, points, grid):
    can, mapping = canonical(term)
    kinds = sorted(mapping.values())
    roots = [k for k in kinds if k.startswith("L")]
    inner = {k: 1 if k.startswith("U") else 2 for k in kinds if k not in roots}
    args = (f"IND-{can}", roots, inner, [can], [])
    private = build_term_library(*args, require_target_types_in_sources=False,
                                 stage_policy="leaf")
    auto = build_term_library(*args, require_target_types_in_sources=False)
    if auto.library.resolved_stage_policy == "old":
        def blocks(lib):
            return tuple((e.type_idx, e.nodes) for e in lib.schedule)
        if blocks(auto.library) != blocks(private.library):
            raise ValueError(f"{can}: leaf と old の評価ブロックが異なる")
    return build_design_library(private, [points], grid)


class PrivateCatalog:
    def __init__(self, base):
        if base.graph.n_protocols != 1:
            raise ValueError("私有カタログは単一プロトコル専用")
        self.geometry = Geometry(base)
        cells = tuple(range(base.n_candidates))
        self.full = rd.ref.Entry(base, self.geometry.original, cells, {c: c for c in cells})

    def initial_key(self, pad):
        if pad != 1:
            raise ValueError("私有カタログのセル刻みは 1")
        return (0,)

    def next_key(self, key, cell, pad):
        if pad != 1 or not 0 <= cell < len(self.full.cells):
            raise ValueError("私有セルまたは刻みが不正")
        return key if cell in key else tuple(sorted((*key, cell)))


@dataclass(frozen=True)
class Settings:
    grid: int = 64
    islands: int = 8
    per_island: int = 2048
    sweeps: int = 96
    segment: int = 8
    slot_width: int = 16
    chunk_mb: int = 4096
    kernel: str = "block"

    def validate(self):
        if self.kernel == "o39" and self.sweeps <= 3:
            raise ValueError("O39 は4スイープ以上を要する")
        if self.kernel in ("o41", "o43") and (self.sweeps, self.segment) != (16, 8):
            raise ValueError("O41・O43 の対象最終移動は16スイープ、区間長8を要する")
        if self.kernel == "o44" and (self.sweeps, self.segment) != (96, 8):
            raise ValueError("O44 の対象移動は96スイープ、区間長8を要する")
        if self.kernel not in ("block", "o38", "o39", "o41", "o43", "o44"):
            raise ValueError("未知の移動核")
        if self.grid < 2 or min(self.islands, self.per_island, self.sweeps,
                                self.segment, self.slot_width, self.chunk_mb) < 1:
            raise ValueError("格子または計算設定が不正")
        if self.sweeps % self.segment:
            raise ValueError("スイープ数を区間長で等分できない")


@dataclass
class Block:
    system: slots.System
    candidates: np.ndarray
    original_names: tuple
    protocol: int | None
    term: str | None

    def widths(self, table, phase):
        return np.array([table[phase][name] for name in self.original_names])


def source_seed(teacher_seed, requested):
    seed = teacher_seed + 4 if requested is None else requested
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("転移元の推論 seed は uint32 の範囲の整数を要する")
    return seed


def build_blocks(model, design, prob, settings, *, source_inference_seed=None):
    if source_inference_seed is not None and model != "ofml":
        raise ValueError("転移元の推論 seed は OFML 専用")
    settings.validate()
    if C.NOISE_SD != 0.10:
        raise ValueError("観測雑音の標準偏差は 0.10 を要する")
    grid = settings.grid
    if design.info["G"] != grid:
        raise ValueError("設計と計算設定の格子が異なる")
    private = model == "indep"
    if model not in ("ofml", "indep"):
        raise ValueError("モデル指定が不正")
    options = SimpleNamespace(islands=settings.islands, island_beta="per-island",
                              seed_offset=0, slot_width=settings.slot_width,
                              fixed_island_kernel=False)
    total = C.T_ADAPT + (0 if private else len(prob.src_cells))
    ladder = (16, 32, 48, 64, 96, 128, 160) if private else (40, 64, 100, 128, 160, 200, 240)
    buckets = tuple(n for n in ladder if n < total) + (total,)
    wx = np.linspace(0.0, 4.0, grid)

    def engine(graph):
        base = DesignSharedGpnBackend(
            wx, ProtocolLibrarySpec(), graph, 0.10**2, C.JIT,
            settings.islands * settings.per_island, settings.sweeps,
            n_max_buckets=buckets, pcn_segment_length=settings.segment,
            adapt_beta=False, allow_repeat_observations=True, fast_chol=True,
            l2_null_refresh=1, mixing_diagnostics=True, inner_collapsed_sweeps=0,
            terminal_lowrank=0, chunk_target_bytes=settings.chunk_mb << 20)
        catalog = PrivateCatalog(base) if private else rd.Catalog(base)
        eng = slots.Engine(base, settings.slot_width, catalog)
        eng.o38 = settings.kernel == "o38"
        if settings.kernel in ("o41", "o43", "o44"):
            from .o39_width import WIDTHS
            eng.target_width_trial = True
            eng.probe_widths = WIDTHS
            eng.increment_tempering = settings.kernel == "o43"
        return eng

    if not private:
        graph = build_design_library(P1.library(), list(design.points), grid)
        eng = engine(graph)
        seed = source_seed(prob.seed, source_inference_seed)
        s = slots.System(eng.base, seed, len(prob.src_cells), 0.65, options,
                         engine=eng, targets=prob.tgt_cells, production=True)
        return [Block(s, np.arange(len(prob.tgt_cells)), tuple(t.name for t in graph.types),
                      None, None)]

    engines = {}
    blocks = []
    for j, protocol in enumerate(C.TARGETS):
        term = C.PROTOCOL_TERMS[protocol]
        can, mapping = canonical(term)
        points = np.ascontiguousarray(design.points[protocol], dtype=np.int64)
        key = (can, points.shape, points.tobytes())
        if key not in engines:
            engines[key] = engine(private_graph(term, points, grid))
        eng = engines[key]
        inverse = {new: old for old, new in mapping.items()}
        original = tuple(inverse[t.name] for t in eng.base.graph.types)
        candidates = np.flatnonzero(prob.tgt_protocol == protocol)
        local = np.arange(eng.base.n_candidates)
        if (len(local) != len(points) or len(candidates) != len(local)
                or not np.array_equal(candidates, candidates[0] + local)
                or not np.array_equal(prob.tgt_cells[candidates],
                                      design.cand_offset[protocol] + local)):
            raise ValueError(f"対象 {j} の局所セル順が設計と異なる")
        s = slots.System(eng.base, prob.seed + 10 + j, 0, 0.65, options,
                         engine=eng, targets=local, production=True)
        blocks.append(Block(s, candidates, original, protocol, term))
    return blocks
