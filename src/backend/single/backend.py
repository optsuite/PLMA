"""Single-instance QAP backend with FP64 swap decisions."""
import ctypes
from functools import lru_cache
from pathlib import Path

from typing import NamedTuple

import numpy as np
import torch


_MAX_FUSED_ACTIONS = 256


class Grid(NamedTuple):
    codes: torch.Tensor
    values: torch.Tensor
    directional: bool
    full_flow: bool


def _encode(table, max_code):
    values = table.cpu().numpy()
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
        return None
    scales = np.arange(1, max_code + 1)[:, None]
    scaled = scales * values
    rounded = np.rint(scaled)
    errors = np.abs(scaled - rounded).max(axis=1)
    best = int(errors.argmin())
    mapping = rounded[best].astype(np.uint8)
    _, distinct = np.unique(values.view(np.uint64), return_index=True)
    if np.unique(mapping[distinct]).size != len(distinct):
        return None
    lookup = np.zeros(256, dtype=np.float64)
    lookup[mapping] = values
    return best + 1, errors[best], mapping, lookup


def prepare_grid(D, F, *, directional):
    """Return a certified grid, or None when its swap ordering cannot be certified."""
    codes, tables = [], []
    for matrix in (D, F):
        bits, inverse = torch.unique(matrix.detach().contiguous().view(torch.int32),
                                     sorted=True, return_inverse=True)
        if bits.numel() > 256:
            return None
        table = torch.zeros(256, dtype=torch.float64, device=matrix.device)
        table[:bits.numel()] = bits.view(torch.float32).double()
        tables.append(table)
        codes.append(inverse.flatten().to(torch.uint8))

    full_flow = not directional and bits.numel() > 128
    distance = _encode(tables[0], 127)
    flow = _encode(tables[1], 255 if full_flow else 127)
    if distance is None or flow is None:
        return None

    a, error_a, _, _ = distance
    b, error_b, _, _ = flow
    terms = 2 * D.size(-1) + 2
    # Bound two-input difference errors and FP64 rounding over a full delta.
    # Error below one half separates distinct integer scores. Ties and zero
    # scores are compared in FP64 with the original values on the device.
    error = terms * (2 * error_a * b + 2 * error_b * a + 4 * error_a * error_b)
    error += 32 * terms**2 * np.finfo(np.float64).eps * a * b
    if error >= (0.49 if full_flow else 0.25):
        return None

    recoded, lookups = [], []
    for code, (_, _, mapping, lookup) in zip(codes, (distance, flow)):
        recoded.append(torch.as_tensor(mapping, device=D.device)[code.long()])
        lookups.append(torch.as_tensor(lookup, device=D.device))
    return Grid(torch.cat(recoded), torch.cat(lookups), directional, full_flow)


@lru_cache(maxsize=1)
def _library():
    lib = ctypes.CDLL(str(Path(__file__).with_name("solver.so")))
    ptr = ctypes.c_void_p
    integer = ctypes.c_int
    lib.dataset_error_string.argtypes = [integer]
    lib.dataset_error_string.restype = ctypes.c_char_p

    def check_status(status, function, arguments):
        if status:
            reason = lib.dataset_error_string(status).decode()
            raise RuntimeError(f"{function.__name__}: {reason}")

    signatures = {
        "dataset_seed": [ptr, ctypes.c_longlong, ctypes.c_ulonglong, ptr],
        "dataset_metropolis": [ptr, ptr, ptr, integer, integer, integer, integer, ptr],
        "dataset_cost": [ptr, ptr, ptr, ptr, integer, integer, integer, ctypes.c_bool, ptr],
        "dataset_search": [ptr, ptr, ptr, ptr, integer, integer, integer, integer, integer,
                           integer, ctypes.c_bool, ptr],
        "dataset_search_grid": [ptr, ptr, ptr, ptr, integer, integer, integer, integer,
                                ctypes.c_bool, ctypes.c_bool, ptr],
        "dataset_search_paired": [ptr, ptr, ptr, ptr, integer, integer, integer, integer,
                                  ctypes.c_bool, ptr],
    }
    for name, arguments in signatures.items():
        function = getattr(lib, name)
        function.argtypes = arguments
        function.restype = integer
        function.errcheck = check_status
    lib.dataset_rng_bytes.argtypes = []
    lib.dataset_rng_bytes.restype = integer
    lib.dataset_shared_limit.argtypes = []
    lib.dataset_shared_limit.restype = integer
    return lib


class SingleQAPBackend:
    """One RNG state per candidate. Calls on one backend are serialized."""

    def __init__(self, device="cuda", *, paired_search=True):
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("QAP search requires a CUDA device")
        self.device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        self.lib = _library()
        with torch.cuda.device(self.device):
            self._shared_limit = self.lib.dataset_shared_limit()
        self._optimized = torch.cuda.get_device_capability(self.device) == (8, 0)
        self._allow_paired = paired_search
        self._states = None
        self._state_stream = None
        self._num_states = 0
        self._sources = None
        self._versions = None
        self._matrices = None
        self._grid = None
        self._pairs = None
        self._symmetric = False
        self._matrix_stream = None
        self._matrix_ready = None

    def setup_rand_states(self, num_states, seed=None):
        seed = torch.initial_seed() if seed is None else int(seed)
        if num_states <= 0 or not 0 <= seed < 2**64:
            raise ValueError("num_states must be positive and seed must fit uint64")
        with torch.cuda.device(self.device):
            self._state_stream = torch.cuda.current_stream(self.device)
            self._states = torch.empty(num_states * self.lib.dataset_rng_bytes(),
                                       device=self.device, dtype=torch.uint8)
            self.lib.dataset_seed(self._states.data_ptr(), num_states, seed, self._state_stream.cuda_stream)
        self._num_states = num_states

    def close(self):
        self._states = None
        self._state_stream = None
        self._num_states = 0

    def _rng(self, required, n, stream):
        if n < 2:
            raise ValueError("A swap requires at least two locations")
        if self._states is None or self._num_states < required:
            raise RuntimeError(f"Call setup_rand_states with at least {required} states")
        if stream != self._state_stream:
            stream.wait_stream(self._state_stream)
            self._states.record_stream(stream)
            self._state_stream = stream
        return self._states.data_ptr()

    def prepare_matrices(self, D, F):
        try:
            versions = D._version, F._version
        except RuntimeError:
            versions = None  # Inference tensors have no mutation counter.
        if (versions is not None and versions == self._versions and
                self._sources[0] is D and self._sources[1] is F):
            return
        if D.ndim != 3 or D.size(0) != 1 or D.size(-1) != D.size(-2) or F.shape != D.shape:
            raise ValueError("Expected D and F in shape (1, n, n)")
        if D.device != self.device or F.device != self.device:
            raise ValueError("Both matrices must be on the backend CUDA device")

        # FP32 inputs fit in a float2 without losing bits. Both layouts use
        # exactly the same FP64 arithmetic for costs and candidate ranking.
        dtype = torch.float32 if D.dtype == F.dtype == torch.float32 else torch.float64
        matrices = []
        for matrix in (D, F):
            matrix = matrix.detach().to(dtype)
            matrices.append(torch.stack((matrix, matrix.transpose(-1, -2)), dim=-1))
        self._grid = None
        self._pairs = None
        self._symmetric = False
        n = D.size(-1)
        if self._optimized and dtype == torch.float32:
            if 2 <= n <= 192 and torch.equal(F, F.transpose(-1, -2)):
                self._symmetric = torch.equal(D, D.transpose(-1, -2))
                directional = not self._symmetric
                stride = (((n + 3) // 4) | 1) * 4
                # Reserve scratch for the largest permitted candidate block.
                shared = (512 + _MAX_FUSED_ACTIONS) * 8
                shared += (_MAX_FUSED_ACTIONS + ((n + 3) & ~1) + 1) * 4
                shared += (3 if directional else 2) * n * stride
                if (not directional or n <= 128) and shared <= self._shared_limit:
                    self._grid = prepare_grid(D, F, directional=directional)
            if self._grid is None and self._allow_paired and n <= 45:
                self._pairs = tuple(matrix.detach().contiguous().double() for matrix in (D, F))
        self._matrices = tuple(matrices)
        self._sources = D, F
        self._versions = versions
        self._matrix_stream = torch.cuda.current_stream(self.device)
        self._matrix_ready = self._matrix_stream.record_event()

    def _prepare_on_stream(self, D, F, stream):
        self.prepare_matrices(D, F)
        if stream != self._matrix_stream:
            stream.wait_event(self._matrix_ready)
            for matrix in self._matrices:
                matrix.record_stream(stream)

    def _matrix_arguments(self, D, F, stream):
        self._prepare_on_stream(D, F, stream)
        distances, flows = self._matrices
        return distances.data_ptr(), flows.data_ptr(), distances.dtype == torch.float64

    def _permutations(self, permutations):
        if permutations.device != self.device or permutations.ndim != 3:
            raise ValueError("Expected [batch, samples, n] permutations on the backend device")
        if permutations.numel() == 0:
            raise ValueError("Empty permutations are not supported")
        return permutations.contiguous().to(dtype=torch.int32)

    def compute_cost(self, p_samples_batch, D_batch, F_batch):
        p = self._permutations(p_samples_batch)
        batch, samples, n = p.shape
        if D_batch.shape != (batch, n, n):
            raise ValueError("Matrix sizes must match the permutations")
        costs = torch.empty((batch, samples), dtype=torch.float64, device=self.device)
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            D, F, fp64 = self._matrix_arguments(D_batch, F_batch, stream)
            p.record_stream(stream)
            self.lib.dataset_cost(D, F, p.data_ptr(), costs.data_ptr(), n, batch, samples, fp64, stream.cuda_stream)
        return costs

    def mcmc_step(self, p_samples_batch, heatmap, mcmc_steps):
        p = self._permutations(p_samples_batch)
        batch, samples, n = p.shape
        if heatmap.device != self.device or heatmap.shape != (batch, n, n) or mcmc_steps < 0:
            raise ValueError("Expected one square heatmap per instance and a nonnegative step count")
        h = heatmap.contiguous().to(dtype=torch.float64)
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            rng = self._rng(batch * samples, n, stream)
            p.record_stream(stream)
            h.record_stream(stream)
            self.lib.dataset_metropolis(p.data_ptr(), h.data_ptr(), rng, n, batch, samples,
                                        mcmc_steps, stream.cuda_stream)
        return p

    def local_search(self, p_samples_batch, D_batch, F_batch, num_actions, max_iter):
        p = self._permutations(p_samples_batch)
        batch, samples, n = p.shape
        if num_actions <= 0 or max_iter < 0:
            raise ValueError("num_actions must be positive and max_iter nonnegative")
        if D_batch.shape != (batch, n, n):
            raise ValueError("Matrix sizes must match the permutations")
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            self._prepare_on_stream(D_batch, F_batch, stream)
            rng = self._rng(batch * samples * num_actions, n, stream)
            p.record_stream(stream)
            if num_actions <= _MAX_FUSED_ACTIONS and self._grid is not None:
                codes, values, directional, full_flow = self._grid
                codes.record_stream(stream)
                values.record_stream(stream)
                self.lib.dataset_search_grid(p.data_ptr(), codes.data_ptr(), values.data_ptr(), rng,
                                             n, samples, num_actions, max_iter, directional,
                                             full_flow, stream.cuda_stream)
            elif num_actions <= _MAX_FUSED_ACTIONS and self._pairs is not None:
                D, F = self._pairs
                D.record_stream(stream)
                F.record_stream(stream)
                self.lib.dataset_search_paired(p.data_ptr(), D.data_ptr(), F.data_ptr(), rng,
                                               n, samples, num_actions, max_iter, self._symmetric,
                                               stream.cuda_stream)
            else:
                D, F = self._matrices
                self.lib.dataset_search(p.data_ptr(), D.data_ptr(), F.data_ptr(), rng, n,
                                        batch, samples, num_actions, max_iter, self._shared_limit,
                                        D.dtype == torch.float64, stream.cuda_stream)
        return p
