"""Run compatible 1.5 tables along the ensemble batch axis."""

from __future__ import annotations

from collections import defaultdict
from typing import NamedTuple

import numpy as np
import torch

from .cache import cache_sizes
from .direct import EnsembleRunner, predict_chunks
from .fit import FitState
from .memory import available_bytes, estimate_table_workspace_bytes
from .outputs import member_output

# H100 throughput ceilings per padded member, before the memory budget.
# Cached requests count only query cells here and price the KV copy separately.
_MAX_MIXED_CONTEXT = 6144
_SMALL_CONTEXT = 2048
_SMALL_CELLS = 4096
_MEDIUM_CELLS = 16384
_SMALL_GROUP_MEMBERS = 16
_MEDIUM_GROUP_MEMBERS = 8
_LARGE_GROUP_MEMBERS = 4
_MAX_PADDING_RATIO = 1.5


class Shape(NamedTuple):
    context: int
    width: int
    rows: int

    @property
    def cells(self):
        return (self.context + self.rows) * self.width


def _extent(shapes):
    return Shape(*(max(axis) for axis in zip(*shapes, strict=True)))


def _bucket(state, output_type, levels):
    if not isinstance(state, FitState) or state.dataset.codec is not None:
        return None
    runner, dataset = state.runner, state.dataset
    if (
        not isinstance(runner, EnsembleRunner)
        or runner.weights is not None
        or runner.device.type not in ("cpu", "cuda")
    ):
        return None
    if state.caches is not None:
        # Host-offloaded and split caches keep the original streaming/replay path.
        if len(state.caches) != 1:
            return None
        cache = state.caches[0]
        if cache.column_ecdf_context.device != runner.device or any(
            tensor.device != runner.device
            for block in (cache.columns, cache.prediction)
            for pair in block.layers.values()
            for tensor in (pair.key, pair.value)
        ):
            return None
    # A shared head must request the same quantiles, including complements
    # for negative target signs. Each table still owns its inverse transform.
    ensemble = dataset.ensemble
    regression = None
    if ensemble.target_signs is not None:
        regression = (dataset.target_limits is not None, ensemble.trim_count, bool(np.any(ensemble.target_signs < 0)))
    return (
        id(runner.model), runner.device, runner.memory_budget_bytes, state.caches is not None,
        len(ensemble.feature_signs), regression, output_type, None if levels is None else tuple(levels),
    )


def _cuda_member_limit(shape, cached, different_lengths):
    """Distinct long contexts require separate attention calls on CUDA."""
    if different_lengths and not cached and shape.context > _MAX_MIXED_CONTEXT:
        return 1
    cells = shape.rows * shape.width if cached else shape.cells
    if cells <= _SMALL_CELLS and shape.context <= _SMALL_CONTEXT:
        return _SMALL_GROUP_MEMBERS
    return _MEDIUM_GROUP_MEMBERS if cells <= _MEDIUM_CELLS else _LARGE_GROUP_MEMBERS


def _capacity(state, shape, output_width, *, different_lengths=False):
    cached = state.caches is not None
    if state.runner.device.type == "cuda":
        limit = _cuda_member_limit(shape, cached, different_lengths)
    else:
        total = shape.rows if cached else shape.context + shape.rows
        limit = state.runner.member_capacity(total, shape.width)

    runner = state.runner
    context, width, rows = shape
    members = len(state.dataset.ensemble.feature_signs)
    total = rows if cached else context + rows
    if limit < 2 * members:
        return 1

    # Price the entire padded group independently of the single-table
    # runner's eight-member ceiling. Reserve space for a temporary cache,
    # head activations and interpolation intermediates alongside the grid.
    workspace = estimate_table_workspace_bytes(runner.model, (1, total, width), runner.device)
    if cached:
        workspace += sum(cache_sizes(runner.model, context, width, runner.device, weighted=False))
    workspace += 8 * rows * output_width * 4
    limit = min(limit, runner._working_memory() // workspace)
    host_bytes = 4 * (total * (4 * width + 1) + rows * output_width)
    limit = min(limit, available_bytes(torch.device("cpu")) // host_bytes)
    return max(1, limit // members)


def _groups(keys, states, shapes, plan):
    """Keep exact matches together, then combine nearby shapes left over."""
    by_shape = defaultdict(list)
    for key in keys:
        state, shape = states[key], shapes[key]
        limit = state.runner.query_batch_size(
            state.dataset, shape.rows, cached=state.caches is not None, output_width=plan.output_width,
        )
        if limit < shape.rows:
            yield [key]
        else:
            by_shape[shape].append(key)

    model = states[keys[0]].runner.model
    head_width = max(model.prediction.head.output.out_features, len(plan.member_levels or ()))
    pending = []
    for shape, same in sorted(by_shape.items()):
        capacity = _capacity(states[same[0]], shape, head_width)
        for start in range(0, len(same), capacity):
            group = same[start:start + capacity]
            if len(group) > 1 or capacity == 1:
                yield group
                continue
            if pending:
                sizes = [shapes[k] for k in pending + group]
                padded = _extent(sizes)
                # Limit wasted cell work and the quadratic prediction attention cost.
                if (
                    padded.cells * len(sizes) > _MAX_PADDING_RATIO * sum(s.cells for s in sizes)
                    or padded.context > _MAX_PADDING_RATIO * min(s.context for s in sizes)
                    or len(sizes) > _capacity(
                        states[group[0]], padded, head_width,
                        different_lengths=sizes[0].context != padded.context,
                    )
                ):
                    yield pending
                    pending = []
            pending.extend(group)
    if pending:
        yield pending


def _predict_group(keys, states, queries, shapes, plan):
    first = states[keys[0]]
    members = len(first.dataset.ensemble.feature_signs)
    context, width, rows = _extent([shapes[k] for k in keys])
    cached = first.caches is not None
    offset = 0 if cached else context
    # Nonfinite context cells do not participate in ECDF ranks. Zero is a legal
    # dummy target for both heads. Only true context prefixes can be keys.
    x = np.full((len(keys) * members, offset + rows, width), np.nan, dtype=np.float32)
    y = None if cached else np.zeros((len(x), context), dtype=np.float32)
    caches = []
    for index, key in enumerate(keys):
        data = states[key].dataset
        table, layout = queries[key]
        size = shapes[key]
        section = slice(index * members, (index + 1) * members)
        try:
            query = data.query_table(table, slice(None), layout=layout)
            x[section, offset:offset + size.rows, :size.width] = data.signed_views(query, slice(None))
            if cached:
                caches.extend(states[key].caches)
            else:
                x[section, :size.context, :size.width] = data.signed_views(data.training_table(), slice(None))
                y[section, :size.context] = data.targets_for(slice(None))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"Table {key!r}: {exc}") from exc

    host = first.runner.predict_packed(
        x, y, num_classes=max(states[k].dataset.num_classes for k in keys), plan=plan,
        shapes=[shapes[k] for k in keys], caches=caches,
    )
    results = {}
    for key, part in zip(keys, np.split(host, len(keys)), strict=True):
        data = states[key].dataset
        part = part[:, :shapes[key].rows]
        if data.num_classes:
            part = part[..., :data.num_classes]
        try:
            results[key] = plan.combine(data, part)
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"Table {key!r}: {exc}") from exc
    return results


def predict_groups(states, queries, options, single):
    """Bound each allocation to a group of complete ensembles, preserving query order."""
    buckets = defaultdict(list)
    shapes = {}
    for key, (_, layout) in queries.items():
        signature = _bucket(states[key], *options[key])
        buckets[signature].append(key)
        if signature is not None:
            shapes[key] = Shape(*states[key].dataset.training.shape, layout[0])
    results = {}
    for signature, keys in buckets.items():
        if signature is None or len(keys) == 1:
            for key in keys:
                results[key] = single(key)
            continue
        first = states[keys[0]]
        plan = member_output(first.dataset, *options[keys[0]], first.runner.model)
        for group in _groups(keys, states, shapes, plan):
            def dispatch(section):
                selected = group[section]
                if len(selected) == 1:
                    return {selected[0]: single(selected[0])}
                return _predict_group(selected, states, queries, shapes, plan)

            for part in predict_chunks(dispatch, rows=len(group), batch_size=len(group), device=first.runner.device):
                results.update(part)
    return {key: results[key] for key in queries}
