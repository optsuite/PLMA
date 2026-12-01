"""Fused FP32 Adam for the single-instance QAP solver."""
import ctypes
from functools import lru_cache

import torch


@lru_cache(maxsize=8)
def _cpu_tiles(sizes):
    # This mapping is immutable and depends only on the shapes. Keeping the
    # cached copy on CPU avoids device/stream ownership across separate solves.
    tiles = [(i, start) for i, size in enumerate(sizes) for start in range(0, size, 1024)]
    return torch.tensor(tiles, dtype=torch.int32, device="cpu")


class FusedAdam:
    def __init__(self, params, lr, library):
        self.params = params
        self.lr = lr
        self.number = 0
        self.eager = None
        self.grad_ptrs = None
        self.update = library.plma_dataset_adam_cuda
        ptr, scalar = ctypes.c_void_p, ctypes.c_float
        self.update.argtypes = [ptr, ptr, ctypes.c_int, ptr, ptr, scalar, scalar, ptr]
        self.update.restype = ctypes.c_int

    def _switch_to_eager(self):
        self.eager = torch.optim.Adam(self.params, lr=self.lr)
        if self.number:
            for p, start in zip(self.params, self.offsets):
                end = start + p.numel()
                self.eager.state[p] = dict(
                    step=torch.tensor(float(self.number), dtype=torch.float32, device="cpu"),
                    exp_avg=self.m[start:end].view_as(p),
                    exp_avg_sq=self.v[start:end].view_as(p),
                )

    @torch.no_grad()
    def step(self):
        if self.eager is not None:
            self.eager.step()
            return
        grads = [p.grad for p in self.params]
        if any(g is None or not g.is_contiguous() for g in grads):
            self._switch_to_eager()
            self.eager.step()
            return

        device = self.params[0].device
        ptrs = tuple(g.data_ptr() for g in grads)
        if self.grad_ptrs is None:
            sizes = tuple(p.numel() for p in self.params)
            self.tiles = _cpu_tiles(sizes).to(device)
            self.m = torch.zeros(sum(sizes), dtype=torch.float32, device=device)
            self.v = torch.zeros_like(self.m)
            self.offsets = []
            count = 0
            for size in sizes:
                self.offsets.append(count)
                count += size
        if ptrs != self.grad_ptrs:
            rows = [[p.data_ptr(), g, offset, p.numel()]
                    for p, g, offset in zip(self.params, ptrs, self.offsets)]
            self.descriptors = torch.tensor(rows, dtype=torch.int64, device=device)
            self.grad_ptrs = ptrs

        self.number += 1
        # Match the eager foreach path's CPU bias corrections and its FP32
        # scalar-list casts. The elementwise update preserves each rounding.
        scale = -self.lr / (1 - 0.9 ** self.number)
        correction = (1 - 0.999 ** self.number) ** 0.5
        with torch.cuda.device(device):
            error = self.update(self.descriptors.data_ptr(), self.tiles.data_ptr(), len(self.tiles),
                                self.m.data_ptr(), self.v.data_ptr(), scale, correction,
                                torch.cuda.current_stream(device).cuda_stream)
        if error:
            raise RuntimeError(f"Fused Adam kernel launch failed with CUDA error {error}")
        for p in self.params:
            torch.autograd.graph.increment_version(p)


def single_optimizer(model, lr, backend, private_model):
    params = [p for p in model.parameters() if p.requires_grad]
    if (private_model and params and isinstance(lr, (float, int))
            and torch.__version__.split('+')[0] == "2.4.0"
            and torch.get_default_dtype() == torch.float32 and params[0].is_cuda
            and torch.cuda.get_device_capability(params[0].device) == (8, 0)
            and all(p.device == params[0].device and p.dtype == torch.float32
                    and p.is_contiguous() and 0 < p.numel() < 2**31 for p in params)
            and hasattr(backend.lib, "plma_dataset_adam_cuda")):
        return FusedAdam(params, lr, backend.lib)
    return torch.optim.Adam(params, lr=lr)
