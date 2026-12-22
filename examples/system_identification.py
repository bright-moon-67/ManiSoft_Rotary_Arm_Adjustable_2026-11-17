"""Fit normalized arm parameters from tip samples and test a held-out excitation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares

from experiment_io import ROOT, original, save_json
from diffmanisoft import Simulator


SCALARS = ["youngs_modulus_pa", "chamber_time_constant_s", "damping", "max_length_ratio"]
CASES = {"ID01": [0], "ID02": [1], "ID03": [2], "ID04": [4, 5, 6],
         "ID05": [3], "ID06": [0, 1, 2, 3, 4, 5, 6]}
PERTURBATION = np.array([0.88, 1.16, 1.20, 0.92, 1.12, 0.85, 1.16])


def physical(sim, factors):
    params = {key: factors[..., i] * sim.arm[key] for i, key in enumerate(SCALARS)}
    params["max_length_ratio"] = 1 + factors[..., 3] * (sim.arm["max_length_ratio"] - 1)
    params["section_bending_scales"] = factors[..., 4:] * sim.arm["section_bending_scales"]
    return {key: value.tolist() for key, value in params.items()}


@torch.no_grad()
def predict(actions, factors):
    sim = Simulator(batch_size=len(factors))
    controls = sim.tensor(actions)[:, None].expand(-1, len(factors), -1, -1)
    states = sim.rollout(sim.reset(), controls, physical(sim, factors))
    return states.tip_position.transpose(0, 1).numpy() * 1000


def identify(case, directory, actions, validation, max_evals):
    sim = Simulator()
    indices = CASES[case]
    truth = np.ones(7)
    truth[indices] = PERTURBATION[indices]
    parameters = physical(sim, truth)
    synthetic = case in ("ID01", "ID02", "ID03")
    directory.mkdir(parents=True, exist_ok=True)

    def observe(name, drives):
        if synthetic:
            return predict(drives, truth[None])[0]
        return original(directory, name, drives, parameters)[0]

    observed = observe("train", actions)
    held_out = observe("validation", validation)
    history = []

    def expand(x):
        factors = np.ones((len(x), 7))
        factors[:, indices] = x
        return factors

    def residual(x):
        error = predict(actions, expand(x[None]))[0] - observed
        history.append(float(np.sum(error ** 2)))
        return error.ravel()

    def jacobian(x):
        # One batched central difference rollout for all parameter columns.
        h = 1e-4
        delta = h * np.eye(len(x))
        batch = expand(np.vstack([x + delta, x - delta]))
        plus, minus = np.split(predict(actions, batch), 2)
        return ((plus - minus) / (2 * h)).reshape(len(x), -1).T

    fit = least_squares(residual, np.ones(len(indices)), jac=jacobian,
                        bounds=(0.5, 1.5), max_nfev=max_evals, gtol=1e-9)
    factors = expand(fit.x[None])[0]
    before, after = predict(validation, np.stack([np.ones(7), factors]))
    _, singular, vectors = np.linalg.svd(fit.jac, full_matrices=False)
    names = SCALARS + [f"section_bending_scales[{i}]" for i in range(3)]
    active = [names[i] for i in indices]
    relative = np.abs(fit.x / truth[indices] - 1)
    weak = np.any(np.abs(vectors[singular < singular[0] * 1e-6]) > 0.1, axis=0)
    unreliable = [name for i, name in enumerate(active) if relative[i] > 0.05 or weak[i]
                  or np.linalg.norm(fit.jac[:, i]) < 1e-9]
    np.savez_compressed(directory / "fit.npz", train_actions=actions, validation_actions=validation,
                        train_mm=observed, validation_mm=held_out, before_mm=before, after_mm=after,
                        sensitivity=fit.jac, right_singular_vectors=vectors)

    def rmse(values):
        return float(np.sqrt(np.mean(np.sum((values - held_out) ** 2, axis=1))))

    return dict(source="PyTorch" if synthetic else "PyElastica", active=active,
                nominal=physical(sim, np.ones(7)), truth=parameters, fitted=physical(sim, factors),
                relative_error=dict(zip(active, relative.tolist())),
                singular_values=singular.tolist(), unreliable=unreliable,
                training_sse_mm2=history, validation_before_mm=rmse(before),
                validation_after_mm=rmse(after), converged=bool(fit.success), status=fit.message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--max-evals", type=int, default=10)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.steps < 3 or args.max_evals < 1:
        parser.error("Use at least three samples and one evaluation")
    torch.set_num_threads(1)
    if Simulator().sections != 3:
        parser.error("ID01-ID06 use the three-section configuration")
    rng = np.random.default_rng(20261222)
    train, validation = rng.uniform(0.05, 0.65, (2, args.steps, 3, 4))
    summary = args.output / "identified_parameters.json"
    records = json.loads(summary.read_text(encoding="utf-8")) if summary.exists() else {}
    for case in args.case:
        result = identify(case, args.output / case, train, validation, args.max_evals)
        records[case] = result
        save_json(args.output / case / "report.json", result)
        save_json(summary, records)
        print(case, result["validation_before_mm"], result["validation_after_mm"],
              result["unreliable"], flush=True)


if __name__ == "__main__":
    main()
