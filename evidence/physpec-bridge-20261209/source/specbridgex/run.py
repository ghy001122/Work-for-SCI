"""Run one seed-2026 SpecBridge-X task in an immutable experiment context."""

import argparse
import json
import os
from pathlib import Path
import shutil


def write_json(path, value):
    pending = path.with_name(path.name + ".pending")
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def cohort(args):
    source = args.bundle / "dec07audit/runs/v32_independent_preflight"
    previous = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    strict = json.loads((source / "full_archive_metadata/summary.json").read_text(encoding="utf-8"))
    shutil.copyfile(source / "metadata_disposition.csv", args.out / "metadata_disposition.csv")
    gate = args.bundle / "dec07audit/runs/autodl/spectrogen-data-gate-20261207/data_gate.json"
    if gate.is_file():
        shutil.copyfile(gate, args.out / "last_public_source_status.json")
    write_json(args.out / "metadata.json", {
        "strict": strict, "directional_prescreen": previous, "targets_accessed": False,
        "eligibility": "strict protocol, or separately pre-registered directional qualification",
        "future_confirmation": "predictions and cohort frozen before Raman can be read",
    })


def smoke(args):
    import torch

    from scripts.check_smoke import template
    from specbridgex import anchors, flagship, physics, surgery

    if not torch.cuda.is_available() or args.fold != 0:
        raise RuntimeError("One-fold smoke requires CUDA on outer fold zero")
    report = template()
    report.update(evidence_type="measured_training_batch", device=str(torch.device("cuda:0")))
    write_json(args.out / "smoke_partial.json", report)
    version = flagship.smoke(args)
    report.update(version)
    write_json(args.out / "smoke_partial.json", report)
    report["budget_isolation"] = anchors.smoke(args)
    write_json(args.out / "smoke_partial.json", report)
    torch.cuda.empty_cache()
    report["surgery_mixup"] = surgery.smoke(args, batch_ids=report["batch_ids"])
    write_json(args.out / "smoke_partial.json", report)
    report["shared_physics_queue"] = physics.smoke(args, batch_ids=report["batch_ids"])
    write_json(args.out / "smoke.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=2026, choices=[2026])
    parser.add_argument("--task", required=True, choices=["smoke", "flagship", "anchors", "physics", "observation",
        "cohort", "surgery", "surgery_report"])
    parser.add_argument("--arm", required=True)
    parser.add_argument("--fold", type=int, choices=range(4))
    parser.add_argument("--variant")
    parser.add_argument("--pcgrad", choices=["off", "on"], default="off")
    parser.add_argument("--source-arm")
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--lmm-mixup", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    import yaml

    args.out = args.out.resolve()
    args.config_path = args.config.resolve()
    args.config = yaml.safe_load(args.config_path.read_text(encoding="utf-8"))
    if args.config["protocol"] != "specbridgex-sprint1-v2" or args.config["seed"] != args.seed:
        raise ValueError("Expected fixed Sprint 1 v2 seed-2026 configuration")
    args.bundle = Path(os.environ[args.config["bundle_env"]]).resolve(strict=True)
    if args.source_dir:
        args.source_dir = args.source_dir.resolve(strict=True)
    if args.lmm_mixup and (args.arm not in args.config["lmm_mixup"]["arms"] or args.variant is None):
        parser.error("Mixup requires an explicitly identified comparison variant in an eligible arm")
    if args.task in {"flagship", "surgery"} and args.fold is None:
        parser.error("A training arm must specify --fold")
    args.out.mkdir(parents=True, exist_ok=True)
    implementation = os.environ.get("SBX_IMPL_REV", "development")
    receipt = {"protocol": args.config["protocol"], "implementation": implementation, "task": args.task,
               "seed": args.seed, "fold": args.fold, "arm": args.arm, "variant": args.variant,
               "pcgrad": args.pcgrad, "source_arm": args.source_arm,
               "source_dir": str(args.source_dir) if args.source_dir else None,
               "lmm_mixup": args.lmm_mixup, "bundle": str(args.bundle)}
    existing = args.out / "task_spec.json"
    if existing.is_file() and json.loads(existing.read_text(encoding="utf-8")) != receipt:
        raise ValueError(f"Task already has a different immutable specification: {args.out}")
    write_json(existing, receipt)

    if args.task == "smoke":
        smoke(args)
        return
    if args.task == "flagship":
        from specbridgex.flagship import run
        run(args)
    elif args.task == "anchors":
        from specbridgex.anchors import run
        run(args)
    elif args.task == "physics":
        from specbridgex.physics import run_physics
        run_physics(args)
    elif args.task == "observation":
        from specbridgex.physics import run_observation
        run_observation(args)
    elif args.task == "cohort":
        cohort(args)
    elif args.task == "surgery":
        from specbridgex.surgery import run
        run(args)
    elif args.task == "surgery_report":
        from specbridgex.surgery import summarize
        summarize(args)
    write_json(args.out / "EVALUATED", receipt)


if __name__ == "__main__":
    main()
