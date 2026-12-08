"""Run the registered PASTE2 fixed-plate jobs from the staged rotations."""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import mkdtemp

import pandas as pd
import yaml

from score_paste2 import artifacts_are_valid

INPUTS = Path(__file__).resolve().parents[2] / "Zenodo/inputs/02_alignment"


def job_paths(args, rotation):
    output = args.output_dir / rotation.alteration / f"angle_{rotation.angle_degrees:g}"
    return output, output.with_name(f"{output.name}.runner.log")


def completed_job_is_valid(args, job, rotation, public_seed):
    output, log_path = job_paths(args, rotation)
    return (
        job.status == "ok"
        and job.return_code == 0
        and job.method == "paste2"
        and job.configuration_id == f"study02-paste2-{rotation.alteration}-{rotation.angle_degrees:g}"
        and job.public_seed == public_seed
        and job.feast_version == rotation.feast_version
        and job.method_python == str(args.python.absolute())
        and (args.output_dir / job.reference).resolve() == args.reference.resolve()
        and (args.output_dir / job.moving).resolve() == (args.rotation_dir / rotation.output_path).resolve()
        and (args.output_dir / job.output_dir).resolve() == output.resolve()
        and math.isclose(job.retained_fraction, rotation.retained_fraction)
        and log_path.is_file()
        and artifacts_are_valid(job, output)
    )


def run_job(args, rotation, public_seed):
    alteration = rotation.alteration
    angle = float(rotation.angle_degrees)
    output, log_path = job_paths(args, rotation)
    moving = args.rotation_dir / rotation.output_path
    worker = Path(__file__).parent / "methods/run_paste2.py"
    configuration = f"study02-paste2-{alteration}-{angle:g}"
    command = [
        str(args.python), str(worker), "--reference", str(args.reference), "--moving", str(moving),
        "--output-dir", str(output), "--seed", str(public_seed), "--configuration-id", configuration,
        "--overlap-fraction", repr(float(rotation.retained_fraction)), "--config", str(args.config),
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.resume and (output.exists() or log_path.exists()):
        failures = args.output_dir / "failures"
        failures.mkdir(exist_ok=True)
        archive = Path(mkdtemp(prefix=f"{alteration}__{output.name}__", dir=failures))
        for path in (output, log_path):
            if path.exists():
                path.rename(archive / path.name)
    started = time.monotonic()
    print(f"Running PASTE2 {alteration}/{angle:g}°", flush=True)
    with log_path.open("w", buffering=1) as log:
        log.write(shlex.join(command) + "\n")
        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    status = "ok" if completed.returncode == 0 else "failed"
    artifacts = [{"path": path.name} for path in sorted(output.glob("*")) if path.is_file()]
    return {
        "job_id": f"paste2__{alteration}__angle_{angle:g}",
        "configuration_id": configuration, "method": "paste2", "alteration": alteration,
        "angle_degrees": angle, "retained_fraction": float(rotation.retained_fraction),
        "feast_version": rotation.feast_version, "public_seed": public_seed,
        "reference": os.path.relpath(args.reference, args.output_dir),
        "moving": os.path.relpath(moving, args.output_dir),
        "output_dir": output.relative_to(args.output_dir).as_posix(),
        "status": status, "return_code": completed.returncode,
        "method_python": str(args.python.absolute()), "artifacts": json.dumps(artifacts),
        "runtime_seconds": round(time.monotonic() - started, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--rotation-dir", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=INPUTS / "paste2_config.yaml")
    parser.add_argument("--rotation-config", type=Path, help="Main fixed-plate geometry configuration")
    parser.add_argument("--jobs", type=int, default=1, help="Concurrent independent CPU solver jobs")
    parser.add_argument("--resume", action="store_true", help="Reuse verified completed jobs after an interruption")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    config = yaml.safe_load((args.rotation_config or args.config.with_name("config.yaml")).read_text())
    rotations = pd.read_csv(args.rotation_dir / "rotation_manifest.csv").sort_values(["alteration", "angle_degrees"])
    expected = {(alteration, float(angle)) for alteration in config["alterations"] for angle in config["angles"]}
    if len(rotations) != len(expected) or set(zip(rotations.alteration, rotations.angle_degrees)) != expected:
        raise RuntimeError("Rotation manifest does not cover the registered PASTE2 grid")
    public_seed = int(config["seed"])
    if not rotations.public_seed.eq(public_seed).all():
        raise RuntimeError("PASTE2 rotation inputs have a different simulation seed")
    args.output_dir.mkdir(parents=True, exist_ok=args.resume)
    manifest_path = args.output_dir / "method_manifest.csv"
    saved = {}
    if args.resume and manifest_path.is_file():
        previous = pd.read_csv(manifest_path, float_precision="round_trip")
        for job in previous.itertuples(index=False):
            key = (job.alteration, job.angle_degrees)
            if key in saved or key not in expected:
                raise RuntimeError(f"Unexpected or duplicate PASTE2 manifest row: {key}")
            saved[key] = job

    rows = []
    pending = []
    for rotation in rotations.itertuples(index=False):
        key = (rotation.alteration, rotation.angle_degrees)
        job = saved.get(key)
        if job is not None and completed_job_is_valid(args, job, rotation, public_seed):
            rows.append(job._asdict())
        else:
            pending.append(rotation)
    if saved:
        print(f"Reusing {len(rows)} completed jobs; running {len(pending)} remaining", flush=True)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(run_job, args, rotation, public_seed) for rotation in pending]
        for job in as_completed(jobs):
            row = job.result()
            rows.append(row)
            pending_manifest = manifest_path.with_suffix(".csv.tmp")
            pd.DataFrame(rows).sort_values(["alteration", "angle_degrees"]).to_csv(
                pending_manifest, index=False,
            )
            pending_manifest.replace(manifest_path)
            print(f"[{len(rows)}/{len(expected)}] {row['job_id']}: {row['status']}", flush=True)
    return 0 if all(row["status"] == "ok" for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
