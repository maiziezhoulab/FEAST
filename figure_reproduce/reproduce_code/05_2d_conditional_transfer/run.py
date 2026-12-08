"""Run one fresh Study 05 cross-slice or half-slice conditional job."""
from __future__ import annotations
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import anndata as ad
import numpy as np
import pandas as pd
from workflow import Job, STUDY_DIR, check_run_config, dataset_config, expected_job_path, generation_method, input_artifact_id, inspect_inputs, job_id, prepare_job, require_declared_job, validate_generated, validate_generation_model

def cache_reference_counts_dense_float32(reference: ad.AnnData) -> dict:
    """Cache the immutable reference counts once for FEAST's empirical decoder.

    FEAST's public conditional path converts counts to dense float32 whenever
    it reads them.  Keeping that exact representation in the in-memory
    reference avoids repeating the same sparse-to-dense conversion for every
    label/gene without changing the values passed to FEAST.
    """
    if 'counts' not in reference.layers:
        raise KeyError('reference is missing the required counts layer')
    original = reference.layers['counts']
    original_type = f'{type(original).__module__}.{type(original).__name__}'
    if hasattr(original, 'toarray'):
        original = original.toarray()
    dense = np.asarray(original, dtype=np.float32)
    if dense.shape != reference.shape:
        raise AssertionError('cached reference counts shape changed')
    if not np.isfinite(dense).all():
        raise ValueError('reference counts must be finite before caching')
    reference.layers['counts'] = dense
    return {'strategy': 'one_time_dense_float32_public_input_cache', 'original_type': original_type, 'cached_dtype': str(dense.dtype), 'shape': [int(value) for value in dense.shape], 'value_transform': 'none'}

def feast_runtime() -> dict:
    import FEAST
    return {
        'version': str(FEAST.__version__),
        'import_path': str(Path(FEAST.__file__).resolve()),
        'source_revision': os.environ.get('FEAST_SOURCE_REVISION'),
        'interpreter': sys.executable,
        'python': sys.version.split()[0],
        'packages': {name: version(name) for name in ('numpy', 'scipy', 'POT', 'anndata', 'pandas', 'scikit-learn')},
        'threads': {name: os.environ.get(name) for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
    }

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('cross_slice', 'mask_half'), required=True)
    parser.add_argument('--dataset', choices=('dlpfc', 'merfish'), required=True)
    parser.add_argument('--source')
    parser.add_argument('--target')
    parser.add_argument('--slice')
    parser.add_argument('--assignment-randomness', type=float)
    parser.add_argument('--config', type=Path, default=STUDY_DIR / 'config_modeled.yaml')
    parser.add_argument('--manifest', type=Path, default=STUDY_DIR / 'data' / 'input_files.csv')
    parser.add_argument('--input-dir', type=Path, default=STUDY_DIR / 'data' / 'local')
    parser.add_argument('--output-dir', type=Path, default=STUDY_DIR / 'outputs' / 'final')
    parser.add_argument('--verbose', action='store_true')
    return parser

def job_from_args(args: argparse.Namespace, config: dict) -> Job:
    if args.mode == 'cross_slice':
        if args.source is None or args.target is None or args.assignment_randomness is None:
            raise ValueError('cross_slice requires --source, --target, and --assignment-randomness')
        if args.slice is not None:
            raise ValueError('cross_slice does not accept --slice')
        job = Job('cross_slice', str(args.dataset), str(args.source), str(args.target), float(args.assignment_randomness))
    else:
        if args.slice is None or args.source is not None or args.target is not None:
            raise ValueError('mask_half requires --slice and does not accept source/target')
        randomness = float(config['mask_half']['assignment_randomness'])
        if args.assignment_randomness is not None and (not np.isclose(float(args.assignment_randomness), randomness, rtol=0.0, atol=1e-12)):
            raise ValueError('mask_half assignment randomness differs from the frozen value')
        job = Job('mask_half', str(args.dataset), str(args.slice), str(args.slice), randomness)
    require_declared_job(config, job)
    return job

def main() -> int:
    args = build_parser().parse_args()
    config, paths, panels = inspect_inputs(args.config, args.manifest, args.input_dir)
    job = job_from_args(args, config)
    method = generation_method(config)
    parametric = method == 'simulate_local_references'
    final_dir = expected_job_path(args.output_dir, job)
    if final_dir.exists():
        raise FileExistsError(f'fresh-output contract forbids replacing {final_dir}')
    runtime = feast_runtime()
    if runtime['version'] != str(config['required_feast_version']):
        raise RuntimeError(f'imported FEAST version differs from {args.config}')
    if parametric and not runtime['source_revision']:
        raise RuntimeError('set FEAST_SOURCE_REVISION to the FEAST checkout revision')
    feast_version = runtime['version']
    from FEAST.de_novo import ReferenceFitConfig, SimulationBlueprint, SimulationConfig, fit_reference, simulate_from_reference

    run_root = args.output_dir.parent
    run_config = run_root / 'run_config.yaml'
    check_run_config(run_config, config)
    if parametric and not run_config.exists():
        run_root.mkdir(parents=True, exist_ok=True)
        with run_config.open('x') as handle:
            handle.write(args.config.read_text())

    prepared = prepare_job(config, paths, panels, job)
    reference = prepared.reference
    reference_name = reference.uns['reference_name']
    target = prepared.target_contract
    genes = prepared.genes
    support = prepared.support
    entry = dataset_config(config, job.dataset)
    annotation_key = str(entry['annotation_key'])
    spot_id_column = str(config['blueprint']['spot_id_column'])
    target_labels = target.obs[annotation_key].astype(str).to_numpy()
    blueprint_obs = pd.DataFrame({spot_id_column: target.obs_names.astype(str).to_numpy(), annotation_key: target_labels})
    blueprint = SimulationBlueprint(coordinates=np.asarray(target.obsm['spatial'], dtype=np.float64), domain_map=target_labels, obs=blueprint_obs, metadata={'artifact_id': input_artifact_id(config, job.dataset, job.target), 'expression_policy': config['target_expression_policy'], 'mode': job.mode, 'dataset': job.dataset})
    transport = config['transport']
    simulation_config = SimulationConfig(**transport, assignment_randomness=job.assignment_randomness, verbose=args.verbose)
    work_root = run_root / '.work'
    work_root.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix=f'{job_id(config, job)}-', dir=work_root))
    started_at = datetime.now(timezone.utc)
    started = time.monotonic()
    seed = int(config['public_seed'])
    generation_record = {'generation_method': method, 'reference_name': reference_name}
    if parametric:
        from FEAST.de_novo import simulate_local_references

        settings = config['generation']
        zero_policy = {}
        if 'zero_target_source' in settings:
            zero_policy['zero_target_source'] = settings['zero_target_source']
        generation_record.update(zero_policy)
        generated = simulate_local_references(
            [reference], blueprint, label_key=annotation_key,
            n_references=settings['n_references'], config=simulation_config,
            min_positions=settings['min_positions'], batch_sd=settings['batch_sd'],
            random_seed=seed, parameter_seed=seed,
            cache_path=run_root / 'reference_parameters.sqlite',
            **zero_policy,
        )
        if not generated.var_names.is_unique or set(generated.var_names) != set(genes):
            raise RuntimeError('local generation did not retain the complete unique gene panel')
        if list(generated.var_names) != genes:
            generated = generated[:, genes].copy()
        native_label_key = generated.uns['de_novo']['label_key']
        if native_label_key != '_feast_model_group':
            raise RuntimeError(f'unexpected FEAST modeling annotation {native_label_key!r}')
        np.testing.assert_array_equal(generated.obs[native_label_key].astype(str).to_numpy(), target_labels,
                                      err_msg='model groups differ from original target annotations')
        del generated.obs[native_label_key]
        generated.uns['de_novo']['label_key'] = annotation_key
        generation_record['native_label_key'] = native_label_key
    elif method == 'empirical_reference':
        generation_record['reference_counts_cache'] = cache_reference_counts_dense_float32(reference)
        fit_config = ReferenceFitConfig(**config['reference_fit'])
        model = fit_reference(reference, annotation_key, fit_config)
        if list(map(str, model.gene_names)) != genes:
            raise RuntimeError('reference fitting did not retain the exact frozen dataset panel')
        generated = simulate_from_reference(model, blueprint, config=simulation_config, random_seed=seed,
                                            marginal_model='empirical_reference')
    else:
        raise ValueError(f'unknown Study 05 generation method {method!r}')
    records = validate_generated(generated, target, genes, config, job.dataset, require_bound_obs_names=False)
    generated.obs_names = target.obs_names.copy()
    configuration_id = job_id(config, job)
    generation_record['decode_method'] = generated.uns['de_novo']['decode_method']
    generation_record['marginal_model'] = generated.uns['de_novo']['marginal_model']
    generation_record['effective_seeds'] = validate_generation_model(generated, config, job)
    generated.uns['feast_reproduce'] = {'configuration_id': configuration_id, 'study_configuration_id': str(config['configuration_id']), 'mode': job.mode, 'dataset': job.dataset, 'annotation_key': annotation_key, 'feast_version': str(feast_version), 'public_seed': seed, 'source_artifact_id': input_artifact_id(config, job.dataset, job.source), 'target_artifact_id': input_artifact_id(config, job.dataset, job.target), 'assignment_randomness': job.assignment_randomness, 'primary_setting': bool(np.isclose(job.assignment_randomness, float(config['primary_assignment_randomness']))), 'target_expression_policy': str(config['target_expression_policy']), 'target_expression_loaded_by_generation': False, 'identity_verified_before_obs_name_rebinding': True, 'positive_transport_records': int(len(records)), **generation_record}
    generated_path = work_dir / 'generated.h5ad'
    diagnostics_path = work_dir / 'transport_diagnostics.csv'
    generated.write_h5ad(generated_path, compression='gzip')
    pd.DataFrame(records).to_csv(diagnostics_path, index=False)
    restored = ad.read_h5ad(generated_path)
    validate_generated(restored, target, genes, config, job.dataset)
    validate_generation_model(restored, config, job)
    provenance = {'status': 'ok', 'configuration_id': configuration_id, 'study_configuration_id': config['configuration_id'], 'mode': job.mode, 'dataset': job.dataset, 'annotation_key': annotation_key, 'feast_version': str(feast_version), 'public_seed': seed, 'source': job.source, 'target': job.target, 'assignment_randomness': job.assignment_randomness, 'primary_setting': bool(np.isclose(job.assignment_randomness, float(config['primary_assignment_randomness']))), 'target_expression_policy': config['target_expression_policy'], 'target_expression_loaded_by_generation': False, 'identity_verified_before_obs_name_rebinding': True, 'input_artifacts': {'source': {'artifact_id': input_artifact_id(config, job.dataset, job.source)}, 'target': {'artifact_id': input_artifact_id(config, job.dataset, job.target)}}, 'ordered_gene_panel': {'n_genes': len(genes)}, 'support': support, 'sources': {}, 'transport': transport, 'positive_transport_records': len(records), 'runtime': runtime, 'started_at': started_at.isoformat(), 'completed_at': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': time.monotonic() - started, 'outputs': {'generated.h5ad': None, 'transport_diagnostics.csv': None}, **generation_record}
    if not parametric:
        provenance['numerical_change'] = {'field': 'sinkhorn_iter', 'historical': 200,
                                          'fresh': int(transport['sinkhorn_iter']),
                                          'classification': 'declared_solver_configuration_change'}
    provenance['argv'] = sys.argv
    provenance['simulation_config'] = asdict(simulation_config)
    (work_dir / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n', encoding='utf-8')
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    if final_dir.exists():
        raise FileExistsError(f'fresh-output contract forbids replacing {final_dir}')
    os.replace(work_dir, final_dir)
    print(json.dumps({'status': 'ok', 'output_dir': str(final_dir)}, indent=2))
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
