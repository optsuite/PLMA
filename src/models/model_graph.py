"""Model initialization and CUDA graph reuse for single-instance fine-tuning."""
import gc
import os
import threading
from collections import OrderedDict
from pathlib import Path

import torch

from src.models.model import QAPNet


_local = threading.local()


def _load_weights(checkpoint, device, cache):
    if not cache or not isinstance(checkpoint, (str, os.PathLike)):
        return torch.load(checkpoint, map_location=device)
    path = Path(checkpoint).resolve()
    stat = path.stat()
    key = (path, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns,
           stat.st_ctime_ns, device, torch.cuda.current_stream(device).cuda_stream)
    entry = getattr(_local, "checkpoint", None)
    if entry is None or entry[0] != key:
        entry = (key, torch.load(path, map_location=device))
        _local.checkpoint = entry
    return entry[1]


def _graph_key(D, F, model_params):
    def layout(matrix):
        return (tuple(matrix.shape), matrix.stride(), matrix.dtype, matrix.requires_grad)

    return (
        D.device, torch.cuda.current_stream(D.device).cuda_stream, layout(D), layout(F),
        tuple(sorted(model_params.items())), torch.get_default_dtype(),
        torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else None,
        torch.are_deterministic_algorithms_enabled(), torch.get_float32_matmul_precision(),
    )


def prepare_model(D, F, net, model_params, checkpoint, use_graph, cache_graph):
    """Restore weights for each solve. Only internally constructed models enter the cache."""
    if net is not None:
        # Graphing an externally owned module replaces its forward method and
        # would capture an existing graph on the caller's next solve.
        if checkpoint is not None:
            net.load_state_dict(_load_weights(checkpoint, D.device, False))
        return net
    params = model_params or {}
    # Construct even on a cache hit: random initialization advances the
    # caller's generator exactly once, including when a checkpoint is used.
    net = QAPNet(**params)
    cache = use_graph and cache_graph
    state = _load_weights(checkpoint, D.device, cache) if checkpoint is not None else None
    if cache:
        if not hasattr(_local, "models"):
            _local.models = OrderedDict()
        models = _local.models
        key = _graph_key(D, F, params)
        if key in models:
            model = models[key]
            models.move_to_end(key)
            model.load_state_dict(net.state_dict() if state is None else state)
            model.zero_grad(set_to_none=True)
            return model
    net = net.to(D.device)
    if state is not None:
        net.load_state_dict(state)
    if not use_graph:
        return net

    # make_graphed_callables writes subsequent arguments into these buffers.
    static_D = D.detach().clone().requires_grad_(D.requires_grad)
    static_F = F.detach().clone().requires_grad_(F.requires_grad)
    if (D.dtype == F.dtype == torch.float32
            and not (D.requires_grad or F.requires_grad or torch.is_autocast_enabled())
            and torch.__version__.split("+")[0] == "2.4.0"
            and torch.cuda.get_device_capability(D.device) == (8, 0)
            and all(p.dtype == torch.float32 and p.requires_grad for p in net.parameters())):
        net = _capture_qapnet(net, static_D, static_F)
    else:
        net = torch.cuda.make_graphed_callables(net, (static_D, static_F), num_warmup_iters=3)

    if cache:
        models[key] = net
        if len(models) > 16:
            models.popitem(last=False)
            # PyTorch's graphed module can contain a reference cycle.
            gc.collect()
    return net


def _capture_qapnet(net, static_D, static_F):
    """Use one side-stream warmup and a common pool for both graph replays.

    The owner supplies private static inputs and serializes calls on its
    cached model. Only parameter gradients are required. Each forward has
    at most one backward, before the next training forward overwrites the
    saved activations.
    """
    params = tuple(p for p in net.parameters() if p.requires_grad)
    with torch.cuda.device(static_D.device):
        current = torch.cuda.current_stream()
        stream = torch.cuda.Stream()
        stream.wait_stream(current)
        forward = torch.cuda.CUDAGraph()
        backward = torch.cuda.CUDAGraph()
        pool = torch.cuda.graph_pool_handle()

        with torch.cuda.stream(stream):
            warmup = net(static_D, static_F)
            upstream = torch.zeros_like(warmup)
            torch.autograd.grad(warmup, params, upstream)
            del warmup
            stream.synchronize()

            forward.capture_begin(pool=pool)
            try:
                output = net(static_D, static_F)
            finally:
                forward.capture_end()

            backward.capture_begin(pool=pool)
            try:
                gradients = torch.autograd.grad(output, params, upstream)
            finally:
                backward.capture_end()
        current.wait_stream(stream)

    class Replay(torch.autograd.Function):
        @staticmethod
        def forward(ctx, D, F, *weights):
            static_D.copy_(D)
            static_F.copy_(F)
            forward.replay()
            return output.detach()

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, grad_output):
            upstream.copy_(grad_output)
            backward.replay()
            return (None, None, *(g.detach() for g in gradients))

    def run_forward(D, F):
        return Replay.apply(D, F, *params)

    net.forward = run_forward
    return net
