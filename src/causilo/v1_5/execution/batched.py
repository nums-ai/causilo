"""Execute compatible uncached 1.5 tables along the ensemble batch axis."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from ..data.dataset import join_context
from .direct import EnsembleRunner, predict_chunks
from .fit import FitState
from .memory import available_bytes, estimate_table_workspace_bytes
from .outputs import member_output


def _bucket(state, rows, output_type, levels):
    if not isinstance(state, FitState) or state.caches is not None or state.dataset.codec is not None:
        return None
    runner, dataset = state.runner, state.dataset
    if (
        not isinstance(runner, EnsembleRunner)
        or runner.weights is not None
        or runner.device.type not in ("cpu", "cuda")
    ):
        return None
    # Exact encoded shapes keep the true context length at every attention layer.
    return (
        id(runner.model),
        runner.device,
        runner.memory_budget_bytes,
        dataset.training.shape,
        rows,
        dataset.num_classes,
        len(dataset.ensemble.feature_signs),
        output_type,
        None if levels is None else tuple(levels),
    )


def _capacity(state, rows, output_width):
    dataset, runner = state.dataset, state.runner
    context, width = dataset.training.shape
    members = len(dataset.ensemble.feature_signs)
    if runner.query_batch_size(dataset, rows, cached=False, output_width=output_width) < rows:
        return 1
    limit = runner.member_capacity(context + rows, width)
    if runner.device.type == "cpu":
        workspace = estimate_table_workspace_bytes(runner.model, (1, context + rows, width), runner.device)
        limit = min(limit, runner._working_memory() // workspace)
    # Leave host room for unsigned views, the packed input and the returned member outputs.
    host_bytes = 4 * ((context + rows) * (4 * width + 1) + rows * max(output_width, dataset.num_classes))
    limit = min(limit, available_bytes(torch.device("cpu")) // host_bytes)
    return max(1, limit // members)


def _predict_group(keys, states, queries, plan):
    first = states[keys[0]]
    dataset, runner = first.dataset, first.runner
    members = len(dataset.ensemble.feature_signs)
    context, width = dataset.training.shape
    rows = queries[keys[0]][1][0]
    x = np.empty((len(keys) * members, context + rows, width), dtype=np.float32)
    y = np.empty((len(x), context), dtype=np.float32)
    for index, key in enumerate(keys):
        data = states[key].dataset
        table, layout = queries[key]
        section = slice(index * members, (index + 1) * members)
        try:
            query = data.query_table(table, slice(None), layout=layout)
            inputs = join_context(data.training_table(), query)
            x[section] = data.signed_views(inputs, slice(None))
            y[section] = data.targets_for(slice(None))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"Table {key!r}: {exc}") from exc

    host = runner.predict_packed(x, y, num_classes=dataset.num_classes, plan=plan)
    results = {}
    for key, part in zip(keys, np.split(host, len(keys)), strict=True):
        try:
            results[key] = plan.combine(states[key].dataset, part)
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"Table {key!r}: {exc}") from exc
    return results


def predict_groups(states, queries, options, single):
    """Bound each allocation to a group of complete ensembles, preserving query order."""
    buckets = defaultdict(list)
    for key, (_, layout) in queries.items():
        buckets[_bucket(states[key], layout[0], *options[key])].append(key)
    results = {}
    for signature, keys in buckets.items():
        if signature is None or len(keys) == 1:
            for key in keys:
                results[key] = single(key)
            continue
        first = states[keys[0]]
        plan = member_output(first.dataset, *options[keys[0]], first.runner.model)
        capacity = _capacity(first, queries[keys[0]][1][0], plan.output_width)

        def dispatch(section):
            group = keys[section]
            if len(group) == 1:
                # The existing runner can shrink members and query chunks independently.
                return {group[0]: single(group[0])}
            return _predict_group(group, states, queries, plan)

        for part in predict_chunks(dispatch, rows=len(keys), batch_size=capacity, device=first.runner.device):
            results.update(part)
    return {key: results[key] for key in queries}
