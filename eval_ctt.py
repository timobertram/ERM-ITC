import argparse

import numpy as np
import torch
import yaml

from dataset.ctt_dataset import collate, expand_paths, load_instances
from models.recursive_reasoning.trm_ctt import TRMCTT, TRMCTTConfig
from pretrain_ctt import solution_metrics


def evaluate(model, records, steps, batch_size, lecture_tag, seed):
    """Mean metrics per step count and per-instance hard violations at the last count."""
    rng = np.random.default_rng([seed, 1])
    totals = {s: {} for s in steps}
    per_instance = []
    for start in range(0, len(records), batch_size):
        chunk = records[start:start + batch_size]
        batch = {k: v.to(model.zl_init.device) for k, v in collate([r.arrays for r in chunk], rng, lecture_tag).items()}
        z = model.init_z(batch)
        for s in range(1, max(steps) + 1):
            z, p = model(z, batch)
            if s in steps:
                for k, v in solution_metrics(p, batch["room_mask"].shape[1], [r.problem for r in chunk]).items():
                    totals[s][k] = totals[s].get(k, 0) + v * len(chunk) / len(records)
        for r, row in zip(chunk, p):
            per_instance.append((r.name, solution_metrics(row[None], batch["room_mask"].shape[1], [r.problem])["hard_violations"]))
    return totals, per_instance


@torch.no_grad()
def main():
    """Evaluate a checkpoint on the config's eval sets at several sup_steps."""
    cli = argparse.ArgumentParser()
    cli.add_argument("--config", required=True)
    cli.add_argument("--checkpoint", required=True)
    cli.add_argument("--steps", type=int, nargs="+", default=[16, 64, 256])
    cli.add_argument("--sets", nargs="+", default=None, help="names in data.eval; default all")
    cli.add_argument("--batch-size", type=int, default=64)
    args = cli.parse_args()
    cfg = yaml.safe_load(open(args.config))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    model = TRMCTT(TRMCTTConfig(**ckpt["config"])).to(device).eval()
    model.load_state_dict(ckpt["state_dict"])
    steps = sorted(args.steps)
    print(f"{args.checkpoint} (step {ckpt['step']})")
    for name, patterns in cfg["data"]["eval"].items():
        if args.sets and name not in args.sets:
            continue
        totals, per_instance = evaluate(model, load_instances(expand_paths(patterns)), steps, args.batch_size,
                                        cfg["data"].get("lecture_tag", "course"), cfg["training"]["seed"])
        for s in steps:
            t = totals[s]
            print(f"{name:12s} steps={s:4d}  hard {t['hard_violations']:7.2f}  feasible {100 * t['feasible']:5.1f}%  soft {t['soft_objective']:8.1f}")
        if len(per_instance) <= 50:
            print(f"{'':12s} feasible at {steps[-1]}: {[n for n, h in per_instance if h == 0]}")


if __name__ == "__main__":
    main()
