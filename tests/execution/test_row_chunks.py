from types import SimpleNamespace

import numpy as np
import pytest
import torch

from causilo import CausiloClassifier, CausiloRegressor
from causilo.v1_5.execution.chunks import ChunkPlan, ChunkRunner
from causilo.v1_5.execution.memory import Stage, Workload
from causilo.v1_5.execution.row import RowRunner
from causilo.v1_5.nn.model_config import ROW_LATENTS, ModelConfig
from causilo.v1_5.nn.row import RowBlock

CPU = torch.device("cpu")


def limit_rows(monkeypatch, limit):
    choose = ChunkPlan.choose

    def choose_plan(items, workload, device):
        plan = choose(items, workload, device)
        if workload.stage is Stage.ROW:
            plan.limit = min(plan.limit, limit)
        return plan

    monkeypatch.setattr(ChunkPlan, "choose", choose_plan)


def test_row_partitions_cover_each_destination_once():
    for items in range(1, 65):
        for limit in range(1, items + 1):
            plan = ChunkPlan(items, limit, CPU, True)
            parts = list(plan.partitions(independent_rows=True))
            assert len(parts) == (items + limit - 1) // limit
            size, extra = divmod(items, len(parts))
            width = size + bool(extra)
            assert width <= limit
            start = 0
            for i, (read, write) in enumerate(parts):
                assert write == slice(start, start + size + (i < extra))
                assert read == slice(write.stop - width, write.stop)
                assert 0 <= read.start <= write.start < write.stop <= items
                start = write.stop
            assert start == items


@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("failure", [None, "allocation", "second_chunk"])
def test_row_inputs_stay_aligned_across_retries(monkeypatch, transposed, failure):
    features = torch.arange(40).view(2, 5, 2, 2).float()
    latents = features[:, :, :1].clone() + 100
    if transposed:
        features, latents = features.transpose(0, 1), latents.transpose(0, 1)
    original = features.clone(), latents.clone()
    attempts = []

    def refine(part, context, *, layer_index):
        assert torch.equal(context, part[:, :1] + 100)
        if not transposed:
            assert part.untyped_storage().data_ptr() == features.untyped_storage().data_ptr()
        attempts.append(len(part))
        if failure == "second_chunk" and len(attempts) == 2:
            raise torch.cuda.OutOfMemoryError("after writing the first chunk")
        return torch.cat((context, part), dim=1) + len(part)

    block = SimpleNamespace(width=2, num_latents=1, layers=[SimpleNamespace(final=False)], refine=refine)
    runner = RowRunner(block, CPU)
    limit_rows(monkeypatch, 6 if failure else 4)
    allocate = runner.chunks._allocate_output_buffer

    def fail_first_allocation(*args):
        if len(attempts) == 1:
            raise RuntimeError("DefaultCPUAllocator: can't allocate memory")
        return allocate(*args)

    if failure == "allocation":
        monkeypatch.setattr(runner.chunks, "_allocate_output_buffer", fail_first_allocation)
    result = runner.refine(features, latents, 0, prefill=False)
    if failure:
        assert attempts == [5] * (1 if failure == "allocation" else 2) + [3] * 4
    else:
        assert attempts == [4, 4, 4]
    assert torch.equal(result, torch.cat((original[1], original[0]), dim=2) + attempts[-1])
    assert torch.equal(features, original[0]) and torch.equal(latents, original[1])


@pytest.mark.parametrize(
    "members, rows, limit, pair, count, width",
    [
        # HELOC queries 2119 and 2120 follow 6972 context rows. The first
        # four logical chunks have 2273 items and the remaining 14 have 2272.
        pytest.param(4, 10225, 2273, (9091, 9092), 18, 2273, id="heloc-forced"),
        # First-split duplicate pairs in the evaluator's shuffled input order.
        pytest.param(1, 3845, 1550, (2845, 3303), 3, 1282, id="hiva"),
        pytest.param(1, 5742, 2075, (4076, 5221), 3, 1914, id="qsar-tid-11"),
    ],
)
def test_duplicate_rows_see_the_same_projection_size(monkeypatch, members, rows, limit, pair, count, width):
    limit_rows(monkeypatch, limit)
    features = torch.arange(members * rows).view(members, rows, 1, 1).float()
    left, right = pair
    features[0, right] = features[0, left]
    sizes = []

    def project(part, context, *, layer_index):
        # Make a change of projection size observable even on CPU.
        assert context is None
        sizes.append(len(part))
        return part + len(part)

    block = SimpleNamespace(width=1, num_latents=1, layers=[SimpleNamespace(final=True)], refine=project)
    output = RowRunner(block, CPU).refine(features, None, 0, prefill=False)
    assert torch.equal(output[0, left], output[0, right])
    assert sizes == [width] * count
    assert torch.equal(output, features + width)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("tokens", [255, 256, 257])
@torch.inference_mode()
def test_duplicate_rows_across_cuda_normalization_boundary(monkeypatch, tokens):
    # The second partition owns 255 rows but reads 256. At 256 tokens this
    # makes both FP32 feature tiles exactly 64 MiB before normalization.
    limit_rows(monkeypatch, 256)
    device = torch.device("cuda", torch.cuda.current_device())
    block = RowBlock(ModelConfig(column_depth=1)).to(device).eval()
    features = torch.randn(511, tokens + 1, 256, device=device)[:, 1:]
    latents = torch.randn(511, ROW_LATENTS, 256, device=device)
    features[256].copy_(features[255])
    latents[256].copy_(latents[255])
    result = RowRunner(block, device).refine(features, latents, 0, prefill=False)
    assert torch.equal(result[255], result[256])


@pytest.mark.parametrize(
    "cached, queries, boundary, widths",
    [
        # With seven training rows, the second direct tile ends after three queries.
        pytest.param(False, 7, 3, [5, 5, 5], id="direct"),
        # Cached queries start at zero. The second tile rereads the fifth row.
        pytest.param(True, 9, 5, [5, 5], id="cached-boundary"),
        # Balance 5 + 5 + 1 into 4 + 4 + 3 before overlapping the last tile.
        pytest.param(True, 11, 4, [4, 4, 4], id="cached-balanced"),
    ],
)
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_duplicate_predictions_and_cache_partitioning(
    monkeypatch, checkpoint15, batch_runtime, task, cached, queries, boundary, widths,
):
    limit_rows(monkeypatch, 5)
    sizes = []
    refine = RowBlock.refine

    def record(self, features, latents, *, layer_index):
        sizes.append(len(features))
        return refine(self, features, latents, layer_index=layer_index)

    monkeypatch.setattr(RowBlock, "refine", record)
    data = np.random.default_rng(15).normal(size=(7 + queries, 3))
    train, query = data[:7], data[7:]
    query[boundary] = query[boundary - 1]
    classifier = task == "classification"
    estimator = CausiloClassifier if classifier else CausiloRegressor
    model = estimator(
        device="cpu", n_estimators=1, use_kv_cache=cached, checkpoint_path=checkpoint15(task),
    ).fit(train, np.arange(7) % 2 if classifier else train[:, 0])
    assert sizes == ([5, 2] * 2 if cached else [])
    sizes.clear()

    predict = model.predict_proba if classifier else model.predict
    outputs = predict(query)
    np.testing.assert_array_equal(outputs[boundary - 1], outputs[boundary])
    assert sizes == widths * 2


def test_overlap_rejects_other_stages():
    with pytest.raises(ValueError, match="independent row"):
        ChunkRunner(CPU).run_indexed(
            lambda part, _: part, torch.empty(10, 2, 1), Workload(Stage.COLUMN, 2, 1), independent_rows=True,
        )
