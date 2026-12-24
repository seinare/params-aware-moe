"""Paired PA probe diagnostics and frozen-checkpoint ablations on validation sequences."""

import argparse
import json
import os
import random
from pathlib import Path

import torch
import torch.nn.functional as F

import train_gpt
from analysis.analyze_routes import infer_spec, load_model


def entropy(p):
    return -(p * p.clamp_min(1e-30).log()).sum(-1)


def routing_metrics(probs, k, dtype):
    """Per-token metrics before routing and after averaging in the model's precision."""
    m = probs.size(1)
    mean = probs.mean(1)
    normed = F.normalize(probs, dim=-1)
    cosine = normed @ normed.transpose(1, 2)
    candidates = torch.zeros_like(probs).scatter_(2, probs.topk(k).indices, 1)
    overlap = (candidates @ candidates.transpose(1, 2)) / k
    pair = torch.triu_indices(m, m, offset=1, device=probs.device)
    # Center the probe rows about their mean. Eigenvalues are squared singular values.
    centered = probs - mean.unsqueeze(1)
    gram = centered @ centered.transpose(1, 2)
    eigen = torch.linalg.eigvalsh(gram.cpu().double()).clamp_min(0)[:, 1:]
    eigen = eigen.masked_fill(eigen < eigen[:, -1:] * 1e-6, 0)
    energy = eigen / eigen.sum(1, keepdim=True).clamp_min(1e-30)
    effective_rank = entropy(energy).exp().masked_fill(eigen.sum(1) == 0, 0)
    boundary = mean.to(dtype).topk(k + 1).values.float()
    gap = boundary[:, k - 1] - boundary[:, k]
    exact = mean.topk(k + 1).values
    metrics = {
        "cosine": cosine[:, pair[0], pair[1]].mean(),
        "mean_js_nats": (entropy(mean) - entropy(probs).mean(1)).mean(),
        "topk_overlap": overlap[:, pair[0], pair[1]].mean(),
        "candidate_union": (candidates.sum(1) > 0).float().sum(1).mean(),
        "effective_rank": effective_rank.mean(),
        "topk_mass": boundary[:, :k].sum(1).mean(),
        "relative_margin": (gap / boundary[:, k - 1].clamp_min(1e-30)).mean(),
        "boundary_tie": (gap == 0).float().mean(),
        "fp32_boundary_tie": (exact[:, k - 1] == exact[:, k]).float().mean(),
    }
    return {name: float(value) for name, value in metrics.items()}


class ProbeRouter(torch.nn.Module):
    """Frozen PA router with an optional layer-specific subset of probe pairs."""

    def __init__(self, router):
        super().__init__()
        self.router = router
        if not router.share_key_proj or router.dense_residual is not None or router.aux_loss_coef:
            raise ValueError("Expected shared key projection, no dense residual and LB=0")
        self.aux_loss_coef = 0.0
        self.keep = None
        self.collect = False
        self.samples = []
        self.observed = []

    def forward(self, x):
        r = self.router
        q = r.make_queries(x)
        act = r.pool.make_keys(r.key_embed, r.router_key_detach)
        keys = torch.einsum("emh,hp->emp", act, r.key_proj).to(q.dtype)
        keys = F.rms_norm(keys, (keys.size(-1),))
        if self.keep is not None:
            q = q.index_select(2, self.keep)
            keys = keys.index_select(1, self.keep)
        scores = torch.einsum("btmp,emp->btme", q, keys) * r.score_scale
        probs = scores.float().softmax(-1)
        if self.collect:
            # Sample every 32nd token, rotating the offset across batches.
            flat = probs.flatten(0, 1)
            sample = flat[len(self.samples) % 32::32].clone()
            self.samples.append(sample)
        mass, idx = probs.mean(2).to(x.dtype).topk(r.top_k)
        gates = mass / mass.sum(-1, keepdim=True).clamp_min(1e-12)
        if self.collect:
            self.observed.append(idx.flatten(0, 1).clone())
        out = r.pool.selected_forward(x.flatten(0, 1), idx.flatten(0, 1), gates.flatten(0, 1))
        return out.reshape_as(x), x.new_zeros(())


def validation_split(path, calibration, evaluation, seed):
    tokens = train_gpt.load_validation_tokens(str(path), 1024)
    # Sample nonadjacent sequences so even the one-token lookahead is disjoint.
    indices = random.Random(seed).sample(range(0, (tokens.numel() - 1) // 1024, 2),
                                         calibration + evaluation)
    data = tokens.unfold(0, 1025, 1024)[indices].long().cuda()
    return data[:calibration], data[calibration:], indices


def evaluate(model, data, batch):
    losses = []
    for sequences in data.split(batch):
        x, y = sequences[:, :-1].contiguous(), sequences[:, 1:].contiguous()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses.append(model(x, y).float())
    losses = torch.stack(losses)
    if not torch.isfinite(losses).all():
        raise ValueError("Non-finite validation CE")
    return losses.cpu().tolist()


def diverse_subset(samples, count):
    """Greedily minimize mean pairwise cosine on calibration tokens."""
    unit = F.normalize(samples, dim=-1)
    sim = (unit @ unit.transpose(1, 2)).mean(0).cpu()
    keep = [int(sim.mean(1).argmin())]
    while len(keep) < count:
        score = sim[keep].mean(0)
        score[keep] = torch.inf
        keep.append(int(score.argmin()))
    return sorted(keep)


def mass_subset(samples, k, count):
    """Rank probes by calibration probability mass on the full router's top-k."""
    chosen = samples.mean(1).bfloat16().topk(k).indices
    mass = samples.gather(2, chosen[:, None, :].expand(-1, samples.size(1), -1))
    return sorted(mass.sum(2).mean(0).topk(count).indices.tolist())


def set_subset(routers, indices):
    for router, keep in zip(routers, indices, strict=True):
        router.keep = torch.tensor(keep, device="cuda", dtype=torch.long)


def write_result(path, result):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False))
    temp.replace(path)


@torch.no_grad()
def analyze(checkpoint, calibration, evaluation, indices, args):
    spec = infer_spec(checkpoint)
    if spec is None or spec.router_type != "param":
        raise ValueError(f"Expected a PA scaling checkpoint: {checkpoint}")
    model = load_model(spec, torch.device("cuda")).eval()
    # Keep trained FP32 controls and projection weights intact.
    model.tok_emb.bfloat16()
    for block in model.blocks:
        block.mlp.pool.bfloat16()
        block.mlp.key_embed.data = block.mlp.key_embed.data.bfloat16()
        block.mlp.key_proj.data = block.mlp.key_proj.data.bfloat16()
        # Inductor computes positions and phase products in FP32 from BF16 frequencies.
        # Eager BF16 arange would round away distinct positions beyond 256.
        rotary = block.attn.rotary
        rotary.inv_freq = rotary.inv_freq.bfloat16().float()
    x = evaluation[:args.batch]
    reference = evaluate(model, x, args.batch)
    routers = []
    for block in model.blocks:
        router = ProbeRouter(block.mlp)
        block.mlp = router
        routers.append(router)
    torch.testing.assert_close(evaluate(model, x, args.batch), reference, rtol=0, atol=0)
    path = args.out / (checkpoint.stem + ".json")
    result = dict(model=spec.name, m=spec.router_m, experts=spec.num_experts, k=spec.top_k,
                  shared_key=spec.share_router_key_embed, scaled_query=spec.share_router_query,
                  query_count=routers[0].router.query_groups, seed=args.seed, batch=args.batch,
                  calibration_seqs=len(calibration), eval_seqs=len(evaluation), seq_ids=indices,
                  layer_metrics=[], ablations=[], complete=False)
    for router in routers:
        router.collect = True
    result["baseline"] = evaluate(model, evaluation, args.batch)
    for router in routers:
        samples = torch.cat(router.samples)
        metrics = routing_metrics(samples, spec.top_k, model.tok_emb.weight.dtype)
        counts = torch.bincount(torch.cat(router.observed).flatten(), minlength=spec.num_experts)
        metrics["expert_coverage"] = float((counts > 0).float().mean())
        metrics["top_expert_selection_rate"] = float(counts.max()) / (evaluation.size(0) * 1024)
        metrics["sample_tokens"] = len(samples)
        result["layer_metrics"].append(metrics)
        router.samples.clear()
        router.observed.clear()
        router.collect = False
    write_result(path, result)
    print(spec.name, "baseline CE", sum(result["baseline"]) / len(result["baseline"]), flush=True)
    if spec.router_m == 32 and args.trials:
        for router in routers:
            router.collect = True
        evaluate(model, calibration, args.batch)
        diverse = [diverse_subset(torch.cat(r.samples), 16) for r in routers]
        high_mass = [mass_subset(torch.cat(r.samples), spec.top_k, 16) for r in routers]
        for router in routers:
            router.collect = False
            router.samples.clear()
            router.observed.clear()

        def trial(name, keep):
            set_subset(routers, keep)
            losses = evaluate(model, evaluation, args.batch)
            result["ablations"].append(dict(name=name, keep=keep, ce=losses))
            write_result(path, result)
            print(spec.name, name, sum(losses) / len(losses), flush=True)

        trial("diverse16", diverse)
        trial("mass16", high_mass)
        rng = random.Random(args.seed)
        for i in range(args.trials):
            orders = [rng.sample(range(32), 32) for _ in routers]
            for n in (31, 24, 16, 8):
                trial(f"random{n}_{i:02d}", [sorted(order[:n]) for order in orders])
            if i < 3:
                for layer, order in enumerate(orders):
                    keep = [list(range(32)) for _ in routers]
                    keep[layer] = sorted(order[:16])
                    trial(f"layer{layer}_keep16_{i:02d}", keep)
    result["complete"] = True
    write_result(path, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--calibration", type=int, default=64)
    parser.add_argument("--evaluation", type=int, default=256)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    if min(args.calibration, args.evaluation, args.batch) < 1 or args.trials < 0:
        parser.error("Use positive sequence counts and batch size, and non-negative trials")
    if args.calibration % args.batch or args.evaluation % args.batch:
        parser.error("Both split sizes must be divisible by batch size")
    args.out.mkdir(parents=True, exist_ok=True)
    # Use a fixed reduction order for the no-intervention equality check and paired runs.
    os.environ["MOE_COMBINE_IMPL"] = "token_sum"
    torch.backends.cuda.enable_cudnn_sdp(False)
    calibration, evaluation, indices = validation_split(args.validation, args.calibration,
                                                       args.evaluation, args.seed)
    for checkpoint in args.checkpoints:
        analyze(checkpoint, calibration, evaluation, indices, args)


if __name__ == "__main__":
    main()
