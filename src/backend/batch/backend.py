"""Stream-aware CUDA QAP backend with explicit, reproducible cuRAND seeding."""
import ctypes
from pathlib import Path

import torch


class BatchQAPBackend:
    def __init__(self, device="cuda"):
        self.device = torch.device(device)
        self.rand_states_ptr = None
        self.num_states = 0
        self.symmetric = False
        self.lib = ctypes.CDLL(str(Path(__file__).with_name("solver.so")))
        ptr, integer = ctypes.c_void_p, ctypes.c_int
        self.lib.create_curand_states_batch.argtypes = [ctypes.c_longlong, ctypes.c_ulonglong, ptr]
        self.lib.create_curand_states_batch.restype = ptr
        self.lib.destroy_curand_states_batch.argtypes = [ptr]
        self.lib.destroy_curand_states_batch.restype = None
        self.lib.compute_cost_batch_qap_cuda.argtypes = [integer, ptr, ptr, ptr, ptr, integer, integer, ptr]
        self.lib.mcmc_step_batch_cuda.argtypes = [integer, ptr, ptr, ptr, integer, integer, integer, ptr]
        search_args = [ptr, ptr, ptr, integer, integer, integer, integer, integer, ptr]
        self.lib.local_search_batch_qap_cuda.argtypes = search_args + [ptr]
        self.lib.local_search_batch_qap_f32_cuda.argtypes = search_args + [integer, ptr]
        self.lib.sample_permutations_cuda.argtypes = [ptr, ptr, ptr, integer, integer, integer, ptr]
        for name in ("compute_cost_batch_qap_cuda", "mcmc_step_batch_cuda",
                     "local_search_batch_qap_cuda", "local_search_batch_qap_f32_cuda",
                     "sample_permutations_cuda"):
            getattr(self.lib, name).restype = None

    @property
    def stream(self):
        return torch.cuda.current_stream(self.device).cuda_stream

    def setup_rand_states(self, num_states, seed=None):
        """Reset the RNG to seed; omitted seed inherits torch.manual_seed's seed."""
        seed = torch.initial_seed() if seed is None else int(seed)
        if num_states <= 0 or not 0 <= seed < 2**64:
            raise ValueError("num_states must be positive and seed must fit uint64")
        self.close()
        with torch.cuda.device(self.device):
            self.rand_states_ptr = self.lib.create_curand_states_batch(num_states, seed, self.stream)
        self.num_states = num_states
        self.seed = seed

    def close(self):
        if self.rand_states_ptr:
            with torch.cuda.device(self.device):
                self.lib.destroy_curand_states_batch(self.rand_states_ptr)
            self.rand_states_ptr = None
            self.num_states = 0

    def __del__(self):
        self.close()

    def _check_states(self, required, n):
        if n < 2:
            raise ValueError("MCMC and swap search require n >= 2")
        if required > self.num_states or not self.rand_states_ptr:
            raise RuntimeError(f"Call setup_rand_states with at least {required} states")

    def compute_cost(self, p_samples_batch, D_batch, F_batch):
        """Compute float64 costs for permutations shaped [instances, samples, n]."""
        batch, samples, n = p_samples_batch.shape
        p = p_samples_batch.contiguous().to(torch.int32)
        D, F = [matrix.contiguous().to(torch.float64) for matrix in (D_batch, F_batch)]
        costs = torch.empty((batch, samples), dtype=torch.float64, device=self.device)
        with torch.cuda.device(self.device):
            self.lib.compute_cost_batch_qap_cuda(
                n, F.data_ptr(), D.data_ptr(), p.data_ptr(), costs.data_ptr(), batch, samples, self.stream)
        return costs

    def sample_permutations(self, logits, num_samples, uniforms=None):
        """Sample masked row-wise softmax permutations without constructing logprobs.

        Finite FP32 logits, 1 <= n <= 128. Optional uniforms must contain values
        in [0, 1), and allow direct inverse-CDF checks. The default uses PyTorch's
        seeded RNG independently of the backend's search/MCMC cuRAND states.
        The distribution is unchanged; samples are not bitwise identical to
        torch.distributions.Categorical's exponential-race implementation.
        """
        if (logits.ndim != 3 or logits.shape[1] != logits.shape[2]
                or not 1 <= logits.shape[-1] <= 128 or logits.shape[0] < 1
                or logits.dtype != torch.float32 or logits.device.type != 'cuda'
                or logits.device.index != (self.device.index if self.device.index is not None
                                           else torch.cuda.current_device())
                or num_samples < 1):
            raise ValueError('Expected CUDA FP32 [batch,n,n] logits, n <= 128, and positive samples')
        batch, n, _ = logits.shape
        logits = logits.detach().contiguous()
        if uniforms is None:
            uniforms = torch.rand((batch, num_samples, n), dtype=torch.float32, device=logits.device)
        elif (uniforms.shape != (batch, num_samples, n) or uniforms.dtype != torch.float32
              or uniforms.device != logits.device):
            raise ValueError('uniforms must be FP32 [batch,samples,n] on the logits device')
        uniforms = uniforms.contiguous()
        p = torch.empty((batch, num_samples, n), dtype=torch.int32, device=logits.device)
        with torch.cuda.device(logits.device):
            self.lib.sample_permutations_cuda(
                logits.data_ptr(), uniforms.data_ptr(), p.data_ptr(), n, batch, num_samples, self.stream)
        return p

    def mcmc_step(self, p_samples_batch, heatmap, mcmc_steps):
        """Run an entire transition chain in one kernel; update int32 input in place."""
        batch, samples, n = p_samples_batch.shape
        self._check_states(batch * samples, n)
        if mcmc_steps < 0:
            raise ValueError("mcmc_steps must be nonnegative")
        p = p_samples_batch.contiguous().to(torch.int32)
        h = heatmap.contiguous().to(torch.float64)
        with torch.cuda.device(self.device):
            self.lib.mcmc_step_batch_cuda(
                n, p.data_ptr(), h.data_ptr(), self.rand_states_ptr, batch, samples, mcmc_steps, self.stream)
        return p

    def local_search(self, p_samples_batch, D_batch, F_batch, num_actions, max_iter):
        """Rank float32 candidates in float32 and verify each accepted move in float64.

        Float64 inputs and unusually large action batches retain the float64 path.
        Set symmetric only when both input matrices have been checked for symmetry.
        """
        batch, samples, n = p_samples_batch.shape
        self._check_states(batch * samples * num_actions, n)
        if num_actions <= 0 or max_iter < 0:
            raise ValueError("num_actions must be positive and max_iter nonnegative")
        p = p_samples_batch.contiguous().to(torch.int32)
        use_float = D_batch.dtype == F_batch.dtype == torch.float32 and num_actions <= 1024
        dtype = torch.float32 if use_float else torch.float64
        D, F = [matrix.contiguous().to(dtype) for matrix in (D_batch, F_batch)]
        search = self.lib.local_search_batch_qap_f32_cuda if use_float else self.lib.local_search_batch_qap_cuda
        with torch.cuda.device(self.device):
            search(p.data_ptr(), D.data_ptr(), F.data_ptr(), n, batch, samples, num_actions, max_iter,
                   self.rand_states_ptr, *([int(self.symmetric)] if use_float else []), self.stream)
        return p
