"""Transfer large fitted K/V layers without changing attention batches."""

from contextlib import contextmanager
from threading import Lock

import torch

from ..nn.cache import KVPair
from .memory import execution_budget, host_available_bytes, is_allocation_error

_MIN_LAYER_BYTES = 64 << 20
_host_allocation = Lock()


def _pinning_fits(payload_bytes):
    # Locked-page allocations round up to blocks. Reserve headroom for other users of host RAM.
    registered = torch.cuda.memory.host_memory_stats().get("allocated_bytes.current")
    return registered is not None and registered + 2 * payload_bytes <= host_available_bytes() // 4


def _pinned_buffers(tensors):
    # Concurrent fits own independent destinations and share only this allocator budget check.
    with _host_allocation:
        if _pinning_fits(sum(t.nbytes for t in tensors)):
            try:
                return tuple(torch.empty_like(t, device="cpu", pin_memory=True) for t in tensors)
            except (MemoryError, RuntimeError) as error:
                if not is_allocation_error(error) and "operation not permitted" not in str(error).lower():
                    raise
    return None


@contextmanager
def host_cache_copies(device, payload_bytes):
    """Give this fitted cache its own host storage and finish every copy before returning it."""
    stream = None
    if device.type == "cuda" and payload_bytes >= _MIN_LAYER_BYTES and _pinning_fits(payload_bytes):
        try:
            stream = torch.cuda.Stream(device=device)
        except torch.cuda.OutOfMemoryError:
            pass
    enabled = stream is not None

    def to_host(pair):
        nonlocal enabled
        if enabled:
            source = pair.transfer_tensors()
            host = _pinned_buffers(source)
            if host is not None:
                stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(stream):
                    for src, dst in zip(source, host, strict=True):
                        src.record_stream(stream)
                        dst.copy_(src, non_blocking=True)
                return KVPair.from_transfer(host)
            enabled = False
        return pair.to("cpu")

    try:
        yield to_host
    finally:
        if stream is not None:
            stream.synchronize()


def streamable_layers(cache, rows, workload, device):
    """Keep native dense/tiling boundaries and the layouts of both projected heads."""
    if device.type != "cuda" or len(cache.layers) < 2:
        return False
    first = cache.layers[0]
    size = first.key.nbytes + first.value.nbytes
    if first.key.device.type != "cpu" or size < _MIN_LAYER_BYTES:
        return False
    members = rows.shape[0]
    full_bytes = len(cache.layers) * size + members * workload.bytes_per_item(device) + workload.destination_bytes(members)
    if full_bytes > execution_budget(device):
        return False
    return all(
        value.device.type == "cpu" and value.shape == reference.shape
        and value.stride() == reference.stride() and value.dtype == reference.dtype
        for pair in cache.layers.values()
        for value, reference in ((pair.key, first.key), (pair.value, first.value))
    )


@contextmanager
def device_cache_layers(cache, device):
    """Stage one ordered layer while the previous layer is running, using two private GPU buffers."""
    sources = [cache.layers[i].transfer_tensors() for i in range(len(cache.layers))]
    first = sources[0]
    # Matching strides alone do not guarantee that all layers share a packed layout.
    if any(len(source) != len(first) for source in sources):
        yield None
        return
    compute = torch.cuda.current_stream(device)
    try:
        transfer = torch.cuda.Stream(device=device)
        with torch.cuda.stream(transfer):
            slots = [
                tuple(torch.empty_like(t, device=device) for t in first)
                for _ in range(2)
            ]
    except torch.cuda.OutOfMemoryError:
        slots = None
    if slots is None:
        yield None
        return

    def stages():
        done = [None, None]
        for index, source in enumerate(sources):
            slot = index % 2
            buffers = slots[slot]
            with torch.cuda.stream(transfer):
                if done[slot] is not None:
                    transfer.wait_event(done[slot])
                for src, dst in zip(source, buffers, strict=True):
                    dst.copy_(src, non_blocking=True)
                ready = transfer.record_event()
            compute.wait_event(ready)
            yield KVPair.from_transfer(buffers)
            done[slot] = compute.record_event()

    try:
        yield stages()
    finally:
        for buffers in slots:
            for tensor in buffers:
                tensor.record_stream(compute)
