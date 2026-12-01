"""Batch, single-instance, and autoregressive PLMA fine-tuning."""

import logging
import os
import time
from pathlib import Path

import pandas as pd
import torch

from src.backend.batch.backend import BatchQAPBackend
from src.backend.single.backend import SingleQAPBackend
from src.backend.sampling import (
    ar_decode_and_improve,
    initial_permutations,
    run_mcmc_and_improve,
    sequential_sampling,
)
from src.fused_adam import single_optimizer
from src.models.model import QAPNet
from src.models.model_graph import prepare_model
from src.utils.utils import seed_everything


def setup_logger_and_log_header():
    """Setup console logger and print header."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s',
        force=True
    )
    logger = logging.getLogger(__name__)
    
    logger.info("=" * 90)
    logger.info(f"{'Iter':^6} | {'BestCost':^12} {'Gap':^10} {'Incumbent':^12} | "
               f"{'Loss':^8} {'Entropy':^8} {'Ratio':^8}")
    logger.info("=" * 90)
    
    return logger

def mcmc_finetune(
    D_batch,
    F_batch,
    config,
    opt=None,
    early_stop=True,
    net=None,
    model_params=None,
    checkpoint=None,
    verbose=True,
    save_path=None,
):
    """
    Args:
        opt: (num_instances,)
        D_batch: (num_instances, n, n)
        F_batch: (num_instances, n, n)
        config: Set synthetic_cuda_graph=True to capture the internally created
            QAPNet forward/backward. Sampling, local search and Adam stay eager.
    Returns:
        
    """
    num_instances, problem_size, _ = D_batch.size()
    if "seed" in config:
        seed_everything(config["seed"])
    if torch.cuda.is_available():
        device = torch.device("cuda")
        backend = BatchQAPBackend(device=device)
        backend.symmetric = (
            torch.equal(D_batch, D_batch.transpose(-1, -2))
            and torch.equal(F_batch, F_batch.transpose(-1, -2))
        )
        total_random_threads = num_instances * config["num_starts"] * config["num_chains"] * config.get("num_actions")
        backend.setup_rand_states(total_random_threads, seed=config.get("seed", torch.initial_seed()))
    else:
        raise RuntimeError("CUDA is not available. Please run on a machine with a GPU.")
    graph_enabled = net is None and bool(config.get("synthetic_cuda_graph", False))
    if net is None:
        net = QAPNet(**model_params).to(device)
    if checkpoint is not None:
        net.load_state_dict(torch.load(checkpoint))

    model_forward = net
    if graph_enabled:
        # Inputs remain at the same addresses for this solve. There is no
        # cross-batch cache, so replay never copies another batch into D or F.
        torch.cuda.make_graphed_callables(net, (D_batch, F_batch), num_warmup_iters=3)
        model_forward = net.forward
        # The replay closure references its module. Keep it on this stack
        # frame only, so even a failed solve can release the graph pool.
        del net.forward

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, net.parameters()), lr=config["learning_rate"])

    global_best_solutions = torch.zeros(num_instances, problem_size, dtype=torch.long, device=device)
    global_best_costs = torch.full((num_instances,), float("inf"), device=device, dtype=torch.float64)
    global_best_costs_list, global_best_gap_list, iter_best_costs_list = [], [], []
    logger = setup_logger_and_log_header() if verbose else None
    torch.cuda.synchronize(device)
    start_time = time.perf_counter()

    # Get initial states
    if config.get("initial_samples") is None:
        heatmap_init = model_forward(D_batch, F_batch).detach()
        states, _, _ = sequential_sampling(heatmap_init, config["num_starts"], D_batch, F_batch)
    else:
        states = config["initial_samples"].to(device)

    for iter in range(config["num_finetune_steps"]):
        heatmap = model_forward(D_batch, F_batch)
        states, iter_best_sols, iter_best_costs, loss, entropy, ratio = run_mcmc_and_improve(D_batch, F_batch, states, heatmap, backend, **config)

        optimizer.zero_grad()    
        loss.backward()
        optimizer.step()

        improvement_mask = iter_best_costs < global_best_costs
        global_best_solutions[improvement_mask] = iter_best_sols[improvement_mask]
        global_best_costs[improvement_mask] = iter_best_costs[improvement_mask]

        gap = (global_best_costs - opt) / opt * 100 if opt is not None else torch.tensor(float('inf'), device=device)

        if verbose:
            best_gap_str = f"{gap.mean().item():.2f}%" if gap is not None else ""
            logger.info(
                f"{iter:^6} | "
                f"{global_best_costs.mean().item():^12.2f} "
                f"{best_gap_str:^10} "
                f"{iter_best_costs.mean().item():^12.2f} | "
                f"{loss.item():^8.2f} "
                f"{entropy.item():^8.2f} "
                f"{ratio:^8.2f}"
            )

        if early_stop and (gap < 0.0005).all():
            print("All instances in the batch have reached or exceeded the known optimal solution. Terminating early.")
            break

        global_best_costs_list.append(global_best_costs.mean().item())
        iter_best_costs_list.append(iter_best_costs.mean().item())
        global_best_gap_list.append(gap.mean().item())

    torch.cuda.synchronize(device)
    run_time = time.perf_counter() - start_time

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df = pd.DataFrame({
            'iter': range(len(global_best_costs_list)),
            'global_best_cost': global_best_costs_list,
            'iter_best_cost': iter_best_costs_list,
            'gap': global_best_gap_list
        })
        df.to_csv(save_path, index=False)

    return global_best_solutions, global_best_costs, gap, run_time


def mcmc_finetune_single(
    D_batch,
    F_batch,
    config,
    opt=None,
    early_stop=True,
    net=None,
    model_params=None,
    checkpoint=None,
    verbose=True,
    save_path=None,
    *,
    paired_search=True,
):
    """Return the best permutation, cost, percentage gap and elapsed solve time.

    D_batch and F_batch have shape (1, n, n). The same search handles arbitrary
    distance and flow matrices. A supplied model receives its parameter updates
    in place. Internally constructed models start afresh for each instance.
    """
    steps = config["num_finetune_steps"]
    if steps < 1:
        raise ValueError("num_finetune_steps must be positive")
    if "seed" in config:
        seed_everything(config["seed"])

    device = D_batch.device
    backend = SingleQAPBackend(device=device, paired_search=paired_search)
    backend.prepare_matrices(D_batch, F_batch)
    problem_size = D_batch.size(-1)
    num_starts = config["num_starts"]
    random_threads = num_starts * config["num_chains"] * config["num_actions"]
    backend.setup_rand_states(random_threads, seed=config.get("seed", torch.initial_seed()))

    private_model = net is None
    use_graph = config.get("dataset_cuda_graph", True)
    cache_graph = config.get("dataset_graph_cache", True)
    net = prepare_model(D_batch, F_batch, net, model_params, checkpoint, use_graph, cache_graph)
    optimizer = single_optimizer(net, config["learning_rate"], backend, private_model)
    stop_at_target = early_stop and opt is not None
    update_final_step = not private_model or D_batch.requires_grad or F_batch.requires_grad
    best_solution = torch.zeros((1, problem_size), dtype=torch.long, device=device)
    best_cost = torch.full((1,), float("inf"), dtype=torch.float64, device=device)
    logger = setup_logger_and_log_header() if verbose else None
    history = []
    torch.cuda.synchronize(device)
    start = time.perf_counter()

    initial_samples = config.get("initial_samples")
    if initial_samples is None:
        initial_heatmap = net(D_batch, F_batch).detach()
        states = initial_permutations(initial_heatmap, num_starts, D_batch, F_batch,
                                     use_graph=use_graph and private_model, cache_graph=cache_graph)
    else:
        states = initial_samples.to(device)

    for iteration in range(steps):
        heatmap = net(D_batch, F_batch)
        states, solution, cost, loss, entropy, ratio = run_mcmc_and_improve(
            D_batch, F_batch, states, heatmap, backend, **config
        )
        better = cost < best_cost
        best_solution = torch.where(better[:, None], solution, best_solution)
        best_cost = torch.where(better, cost, best_cost)
        gap = ((best_cost - opt) / opt * 100
               if opt is not None else torch.tensor(float("inf"), device=device))
        if verbose:
            logger.info(
                f"{iteration:^6} | {best_cost.mean().item():^12.2f} "
                f"{gap.mean().item():.2f}%     {cost.mean().item():^12.2f} | "
                f"{loss.item():^8.2f} {entropy.item():^8.2f} {ratio:^8.2f}"
            )

        finished = stop_at_target and bool((gap < 0.0005).all())
        # The last backward still matters when the caller owns parameters or
        # requested input gradients. Otherwise only updates feeding a later
        # search iteration can affect the returned solution.
        if update_final_step or (not finished and iteration + 1 < steps):
            if private_model:
                net.zero_grad(set_to_none=True)
            else:
                optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if finished:
            print("All instances in the batch have reached or exceeded the known "
                  "optimal solution. Terminating early.")
            break

        if save_path is not None:
            history.append(torch.stack((best_cost.mean(), cost.mean(), gap.mean())).detach())

    rows = torch.stack(history).cpu().tolist() if history else []
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(rows, columns=["global_best_cost", "iter_best_cost", "gap"])
        frame.insert(0, "iter", range(len(frame)))
        frame.to_csv(path, index=False)
    return best_solution, best_cost, gap, elapsed


def autoregressive_finetune(
    D_batch,
    F_batch,
    config,
    opt=None,
    early_stop=True,
    net=None,
    model_params=None,
    checkpoint=None,
    verbose=True,
    save_path=None,
):
    """
    Args:
        opt: (num_instances,)
        D_batch: (num_instances, n, n)
        F_batch: (num_instances, n, n)
    Returns:

    """
    num_instances, problem_size, _ = D_batch.size()
    if "seed" in config:
        seed_everything(config["seed"])
    if torch.cuda.is_available():
        device = torch.device("cuda")
        backend = BatchQAPBackend(device=device)
        total_random_threads = num_instances * config["num_samples"] * config.get("num_actions")
        backend.setup_rand_states(total_random_threads, seed=config.get("seed", torch.initial_seed()))
    else:
        raise RuntimeError("CUDA is not available. Please run on a machine with a GPU.")
    if net is None:
        net = QAPNet(**model_params).to(device)
    if checkpoint is not None:
        net.load_state_dict(torch.load(checkpoint))

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, net.parameters()), lr=config["learning_rate"])

    global_best_solutions = torch.zeros(num_instances, problem_size, dtype=torch.long, device=device)
    global_best_costs = torch.full((num_instances,), float("inf"), device=device, dtype=torch.float64)
    global_best_costs_list, global_best_gap_list, iter_best_costs_list = [], [], []
    logger = setup_logger_and_log_header() if verbose else None
    torch.cuda.synchronize(device)
    start_time = time.perf_counter()

    for iter in range(config["num_finetune_steps"]):
        heatmap = net(D_batch, F_batch)
        iter_best_sols, iter_best_costs, loss, entropy, ratio = ar_decode_and_improve(D_batch, F_batch, heatmap, backend, **config)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        improvement_mask = iter_best_costs < global_best_costs
        global_best_solutions[improvement_mask] = iter_best_sols[improvement_mask]
        global_best_costs[improvement_mask] = iter_best_costs[improvement_mask]

        gap = (global_best_costs - opt) / opt * 100 if opt is not None else torch.tensor(float('inf'), device=device)

        if verbose:
            best_gap_str = f"{gap.mean().item():.2f}%" if gap is not None else ""
            logger.info(
                f"{iter:^6} | "
                f"{global_best_costs.mean().item():^12.2f} "
                f"{best_gap_str:^10} "
                f"{iter_best_costs.mean().item():^12.2f} | "
                f"{loss.item():^8.2f} "
                f"{entropy.item():^8.2f} "
                f"{ratio:^8.2f}"
            )

        if early_stop and (gap < 0.0005).all():
            print("All instances in the batch have reached or exceeded the known optimal solution. Terminating early.")
            break

        global_best_costs_list.append(global_best_costs.mean().item())
        iter_best_costs_list.append(iter_best_costs.mean().item())
        global_best_gap_list.append(gap.mean().item())

    torch.cuda.synchronize(device)
    run_time = time.perf_counter() - start_time

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df = pd.DataFrame(
            {
                'iter': range(len(global_best_costs_list)),
                'global_best_cost': global_best_costs_list,
                'iter_best_cost': iter_best_costs_list,
                'gap': global_best_gap_list,
            }
        )
        df.to_csv(save_path, index=False)

    return global_best_solutions, global_best_costs, gap, run_time
