"""Run the declared Study 05 jobs, scoring and ten-draw comparison."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

from workflow import STUDY_DIR, check_job_provenance, check_run_config, declared_jobs, expected_job_path, generation_method, job_id, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feast-source", type=Path, required=True, help="FEAST checkout or unpacked source archive")
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--zenodo", type=Path, default=Path("Zenodo"))
    parser.add_argument("--config", type=Path, default=STUDY_DIR / "config_modeled.yaml")
    parser.add_argument("--output-root", type=Path, help="Write a separate reproduction with the same deposited inputs")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--skip-resampling", action="store_true",
                        help="Finish after validating the FEAST scores. S4d–e use no resampling baseline.")
    args = parser.parse_args()
    source = args.feast_source.resolve()
    if (source / ".git").exists():
        revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if revision != args.source_revision:
            raise ValueError(f"FEAST checkout revision is {revision}")
    inputs = args.zenodo / "inputs" / STUDY_DIR.name
    results = args.output_root or args.zenodo / "results" / STUDY_DIR.name
    config_path = args.config.resolve()
    config = load_config(config_path)
    run_config = results / "run_config.yaml"
    check_run_config(run_config, config)
    results.mkdir(parents=True, exist_ok=True)
    logs = results / "logs"
    logs.mkdir(exist_ok=True)
    if not run_config.exists():
        with run_config.open("x") as handle:
            handle.write(config_path.read_text())
    executed_manifest = results / "executed_input_files.csv"
    if not executed_manifest.exists():
        executed_manifest.write_text((inputs / "input_files.csv").read_text())
    data_args = [
        "--config", os.path.relpath(config_path), "--manifest", str(inputs / "input_files.csv"),
        "--input-dir", str(inputs),
    ]
    environment = dict(os.environ, PYTHONPATH=str(source / "src"), FEAST_SOURCE_REVISION=args.source_revision)
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        environment[variable] = "1"
    identity = subprocess.check_output(
        [sys.executable, "-c", "import FEAST; print(FEAST.__version__); print(FEAST.__file__)"],
        env=environment, text=True,
    ).splitlines()
    if identity != [str(config["required_feast_version"]), str(source / "src/FEAST/__init__.py")]:
        raise ValueError(f"Unexpected FEAST import: {identity}")
    print(*identity, flush=True)

    def run(script, arguments, log):
        command = [sys.executable, os.path.relpath(STUDY_DIR / script), *data_args, *map(str, arguments)]
        with (logs / f"{log}.log").open("w") as handle:
            handle.write(json.dumps(command) + "\n")
            handle.flush()
            subprocess.run(command, env=environment, stdout=handle, stderr=subprocess.STDOUT, check=True)
        print(log, flush=True)

    jobs = declared_jobs(config)
    preflight = results / "preflight.json"
    if not preflight.exists():
        run("preflight.py", ["--report", preflight], "preflight")
    else:
        report = json.loads(preflight.read_text())
        if (report["status"], report["configuration_id"], report["declared_jobs"]) != (
                "ok", config["configuration_id"], len(jobs)):
            raise ValueError(f"Different Study 05 preflight in {preflight}")
    generation = results / "final"

    def run_job(job):
        directory = expected_job_path(generation, job)
        if directory.exists():
            check_job_provenance(directory, config, job, args.source_revision)
            return
        options = ["--mode", job.mode, "--dataset", job.dataset, "--output-dir", generation]
        if job.mode == "cross_slice":
            options += ["--source", job.source, "--target", job.target, "--assignment-randomness", job.assignment_randomness]
        else:
            options += ["--slice", job.source]
        run("run.py", options, job_id(config, job))

    if args.workers == 1:
        for job in jobs:
            run_job(job)
    elif generation_method(config) == "empirical_reference":
        with ThreadPoolExecutor(max_workers=args.workers) as workers:
            list(workers.map(run_job, jobs))
    else:
        # Jobs that share fitted reference tables run in the same worker.
        by_reference = {}
        for job in jobs:
            by_reference.setdefault((job.dataset, job.source, job.mode), []).append(job)

        def run_reference(reference_jobs):
            for job in reference_jobs:
                run_job(job)

        with ThreadPoolExecutor(max_workers=args.workers) as workers:
            list(workers.map(run_reference, by_reference.values()))
    scores = results / "scores"
    if not scores.exists():
        run("score.py", ["--generation-dir", generation, "--output-dir", scores, "--workers", args.workers], "score")
    validation = results / "study05_complete_validation.json"
    if not validation.exists():
        run("validate.py", ["--all", "--output-dir", generation, "--scores-dir", scores, "--report", validation, "--workers", args.workers], "validate")
    if args.skip_resampling:
        return
    comparison = results / "baselines/conditional_metric_comparison"
    if not comparison.exists():
        run("evaluate_resampling_metrics.py",
            ["--feast-root", generation, "--replicates", 10, "--output-dir", comparison], "resampling")


if __name__ == "__main__":
    main()
