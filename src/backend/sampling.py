"""Permutation sampling and the shared steps of PLMA fine-tuning."""

from collections import OrderedDict
import threading

import torch

from src.utils.ops import qap_cost


def local_search(states_batch, D_batch, F_batch, backend, local_search_iter=20, num_actions=20):
    """Improve a copy of each permutation and return its final cost."""
    improved = backend.local_search(states_batch.clone(), D_batch, F_batch, num_actions, local_search_iter)
    return improved, backend.compute_cost(improved, D_batch, F_batch)


def run_mcmc_and_improve(D_batch, F_batch, start_states, heatmap, backend, num_chains, chain_length, **kwargs):
    """
    Run MCMC sampling and local search to improve the solutions.
    
    Args:
        D_batch: (num_instances, n, n)
        F_batch: (num_instances, n, n)
        start_states: (num_instances, num_starts, n)
        heatmap: (num_instances, n, n)
    """
    num_instances, num_starts, n = start_states.shape
    num_total_samples_per_instance = num_starts * num_chains
    local_search_iter = kwargs.get("local_search_iter", 20)
    num_actions = kwargs.get("num_actions", 20)

    # --- MCMC Sampling ---
    # Expand start states for parallel chains: [B, K, n] -> [B,K,M,n] -> [B, K*M, n]
    start_states = start_states.unsqueeze(2).repeat(1, 1, num_chains, 1).view(num_instances, num_total_samples_per_instance, n)
    terminal_states = backend.mcmc_step(start_states, torch.exp(heatmap.detach()), chain_length) # [B, K*M, n]

    # --- Local Search ---
    improved_states, costs = local_search(terminal_states, D_batch, F_batch, backend, local_search_iter, num_actions)
    changed = (terminal_states != improved_states).any(dim=2)
    ratio = changed.float().mean()
    improved_states = improved_states.to(torch.int64).view(num_instances, num_starts, num_chains, n) # [B, K*M, n] -> [B, K, M, n]

    # --- Compute Loss ---
    component_scores = torch.take_along_dim(heatmap.unsqueeze(1), terminal_states.to(torch.int64).unsqueeze(-1), dim=3).squeeze(-1) # [B, K*M, n]
    total_score = component_scores.sum(dim=2)  # [B, K*M]
    advantage = (costs.detach() - costs.mean(-1, keepdim=True).detach()) / (costs.std(-1, keepdim=True).detach() + 1e-8) # [B, K*M]
    rl_loss = (advantage * total_score).mean()

    # Note that heatmap is in the log space
    entropy = - torch.sum(heatmap * torch.exp(heatmap), dim=(1,2)).mean() 
    loss = rl_loss - entropy * kwargs["entropy_weight"]

    # --- Update Start States ---
    costs_matrix = costs.view(num_instances, num_starts, num_chains)
    best_cost_over_chains, best_chain_indices = costs_matrix.min(dim=2) # [B, K]

    updated_start_states = improved_states.take_along_dim(best_chain_indices[..., None, None], dim=2).squeeze(2)

    iter_best_costs, epoch_best_sol_idx = best_cost_over_chains.min(dim=1) # [B]
    iter_best_solutions = updated_start_states[torch.arange(num_instances), epoch_best_sol_idx]

    return updated_start_states, iter_best_solutions, iter_best_costs, loss, entropy, ratio


def ar_decode_and_improve(D_batch, F_batch, heatmap, backend, num_samples, **kwargs):
    """
    Autoregressive decode and local search to improve the solutions.

    Args:
        D_batch: (num_instances, n, n)
        F_batch: (num_instances, n, n)
        start_states: (num_instances, num_starts, n)
        heatmap: (num_instances, n, n)
    """
    num_instances = D_batch.shape[0]
    local_search_iter = kwargs.get("local_search_iter", 20)
    num_actions = kwargs.get("num_actions", 20)

    # --- MCMC Sampling ---
    states, init_costs, logprobs = sequential_sampling(heatmap, num_samples, D_batch, F_batch)

    # --- Local Search ---
    improved_states, costs = local_search(states, D_batch, F_batch, backend, local_search_iter, num_actions)
    improved_states = improved_states.to(torch.int64)
    changed = (states != improved_states).any(dim=2)
    ratio = changed.float().mean()

    # --- Compute Loss ---
    advantage = (costs.detach() - costs.mean(-1, keepdim=True).detach()) / (costs.std(-1, keepdim=True).detach() + 1e-8)  # [B, S]
    rl_loss = (advantage * logprobs).mean()
    # Note that heatmap is in the log space
    entropy = -torch.sum(heatmap * torch.exp(heatmap), dim=(1, 2)).mean()
    loss = rl_loss - entropy * kwargs["entropy_weight"]

    # --- Obtain iteation best costs and solutions ---
    iter_best_costs, epoch_best_sol_idx = costs.min(dim=1)  # [B]
    iter_best_solutions = improved_states[torch.arange(num_instances), epoch_best_sol_idx]

    return iter_best_solutions, iter_best_costs, loss, entropy, ratio


def sequential_sampling(heatmap, num_samples, D_batch, F_batch):
    """
    Construct an autoregressive model from heatmap and sample permutations sequentially (row by row).

    Args:
        heatmap: (B, n, n)
        num_samples: int, number of samples to generate

    Returns:
        permutations: (B, num_samples, n)
        costs: (B, num_samples)
        logprobs: (B, num_samples)
    """
    B, n, _ = heatmap.shape
    permutations = torch.zeros(B, num_samples, n, dtype=torch.long, device=heatmap.device)
    logprobs = torch.zeros(B, num_samples, device=heatmap.device)
    used = torch.zeros(B, num_samples, n, dtype=torch.bool, device=heatmap.device)

    for i in range(n):
        row_heatmap = heatmap[:, None, i, :].expand(B, num_samples, n)  # (B, S, n)

        # Mask already used facilities
        masked_heatmap = row_heatmap.masked_fill(used, float('-inf'))  # (B, S, n)
        logp = torch.log_softmax(masked_heatmap, -1)  # (B, S, n)

        # Sample based on masked log-softmax
        sampled = torch.distributions.Categorical(logits=masked_heatmap).sample()  # (B, S)
        permutations[:, :, i] = sampled

        # Accumulate log-probs using the sampled positions
        gathered = torch.gather(logp, dim=2, index=sampled.unsqueeze(-1)).squeeze(-1)  # (B, S)
        logprobs += gathered

        used = used.scatter(2, sampled.unsqueeze(-1), True)

    costs = qap_cost(D_batch, F_batch, permutations) 

    return permutations, costs, logprobs


def initial_permutations(heatmap, num_starts, D, F, *, use_graph, cache_graph):
    """Draw the initial states for one instance using the original sampler."""
    if (use_graph and heatmap.dtype == torch.float32
            and torch.__version__.split("+")[0] == "2.4.0"
            and torch.cuda.get_device_capability(heatmap.device) == (8, 0)):
        return _graph_initial_permutations(heatmap, num_starts, cache_graph)
    permutations, _, _ = sequential_sampling(heatmap, num_starts, D, F)
    return permutations


class _RowSampler:
    def __init__(self, heatmap, starts):
        self.logits = torch.empty_like(heatmap, memory_format=torch.contiguous_format)
        device = heatmap.device
        _, n, _ = heatmap.shape
        self.used = torch.empty((1, starts, n), dtype=torch.bool, device=device)
        self.perms = torch.empty((1, starts, n), dtype=torch.long, device=device)
        self.row = torch.empty(1, dtype=torch.long, device=device)
        self.graph = torch.cuda.CUDAGraph()
        # No capture-time RNG draws or runtime inputs are consumed by capture.
        # Use the same normalization and multinomial kernel as Categorical.sample.
        capture = torch.cuda.Stream(device=device)
        capture.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.device(device), torch.cuda.stream(capture):
            self.graph.capture_begin()
            try:
                logits = self.logits.index_select(1, self.row).expand(-1, starts, -1)
                masked = logits.masked_fill(self.used, float('-inf'))
                prob = torch.distributions.Categorical(logits=masked, validate_args=False).probs.view(starts, n)
                # PyTorch's one-sample multinomial uses an exponential race.
                # Splitting out its three tensor ops also avoids a host sync in
                # multinomial's input validation during capture.
                noise = torch.empty_like(prob).exponential_()
                torch.div(prob, noise, out=noise)
                chosen = noise.argmax(dim=-1).view(1, starts)
                self.perms.index_copy_(2, self.row, chosen.unsqueeze(2))
                self.used.scatter_(2, chosen.unsqueeze(2), True)
                self.row.add_(1)
            finally:
                self.graph.capture_end()
        torch.cuda.current_stream(device).wait_stream(capture)

    def draw(self, heatmap):
        self.logits.copy_(heatmap)
        self.used.zero_()
        self.row.zero_()
        for _ in range(heatmap.size(1)):
            self.graph.replay()
        return self.perms.clone()


_local = threading.local()


def _graph_initial_permutations(heatmap, starts, cache_enabled):
    if not cache_enabled:
        return _RowSampler(heatmap, starts).draw(heatmap)
    if not hasattr(_local, "samplers"):
        _local.samplers = OrderedDict()
    samplers = _local.samplers
    device = heatmap.device
    stream = torch.cuda.current_stream(device)
    key = (device, stream.cuda_stream, tuple(heatmap.shape), heatmap.dtype, starts,
           torch.are_deterministic_algorithms_enabled())
    sampler = samplers.get(key)
    if sampler is None:
        sampler = _RowSampler(heatmap, starts)
        samplers[key] = sampler
        if len(samplers) > 16:
            samplers.popitem(last=False)
    samplers.move_to_end(key)
    return sampler.draw(heatmap)
