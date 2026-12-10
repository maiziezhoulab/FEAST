"""Shared input and execution helpers for clean Study 05 scripts."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable
import anndata as ad
from anndata.experimental import read_elem
import h5py
import numpy as np
import pandas as pd
import yaml
from scipy import sparse
STUDY_DIR = Path(__file__).resolve().parent
REQUIRED_MANIFEST_COLUMNS = {'dataset', 'slice_id', 'relative_path', 'artifact_id', 'n_obs', 'n_vars'}
TASK_IDENTITY = ['dataset', 'mode', 'direction', 'source', 'target', 'assignment_randomness']

@dataclass(frozen=True)
class Job:
    mode: str
    dataset: str
    source: str
    target: str
    assignment_randomness: float

@dataclass
class PreparedJob:
    reference: ad.AnnData
    target_contract: ad.AnnData
    genes: list[str]
    support: dict[str, Any]

def load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(config, dict):
        raise RuntimeError('Study 05 configuration must be a mapping')
    if generation_method(config) == 'simulate_local_references':
        settings = config['generation']
        # The 1.1.0 parametric archive predates explicit zero-target selection.
        requires_policy = config['required_feast_version'] != '1.1.0' or 'zero_target_source' in settings
        if requires_policy and settings.get('zero_target_source') not in {'modeled', 'observed'}:
            raise ValueError('Study 05 requires generation.zero_target_source to be modeled or observed')
    return config

def generation_method(config: dict[str, Any]) -> str:
    return config.get('generation', {}).get('method', 'empirical_reference')

def expected_decoder(config: dict[str, Any]) -> str:
    return {
        'empirical_reference': 'empirical_rank',
        'simulate_local_references': 'parameter_cloud_spatial_intensity',
    }[generation_method(config)]

def check_run_config(path: Path, config: dict[str, Any]) -> None:
    if path.exists() and load_config(path) != config:
        raise ValueError(f'Different Study 05 configuration in {path}')

def check_job_provenance(directory: Path, config: dict[str, Any], job: Job, revision: str | None) -> dict:
    record = json.loads((directory / 'provenance.json').read_text())
    if (record['status'], record['study_configuration_id'], record['configuration_id'],
            record['runtime']['source_revision']) != ('ok', config['configuration_id'], job_id(config, job), revision):
        raise ValueError(f'Different Study 05 job or FEAST revision in {directory}')
    decoder = record.get('decode_method')
    if decoder is None and generation_method(config) == 'empirical_reference':
        with h5py.File(directory / 'generated.h5ad', 'r') as handle:
            decoder = read_elem(handle['uns/de_novo/decode_method'])
    if decoder != expected_decoder(config):
        raise ValueError(f'Different Study 05 decoder in {directory}')
    if record.get('zero_target_source') != config.get('generation', {}).get('zero_target_source'):
        raise ValueError(f'Different Study 05 zero-target policy in {directory}')
    return record

def ar_token(value: float) -> str:
    return f'{float(value):.1f}'.replace('.', '_')

def direction_id(job: Job) -> str:
    if job.mode == 'cross_slice':
        return f'{job.source}_to_{job.target}'
    if job.mode == 'mask_half':
        return f'{job.source}_low_x_to_high_x'
    raise ValueError(f'unknown Study 05 mode: {job.mode}')

def job_id(config: dict[str, Any], job: Job) -> str:
    return f"{config['configuration_id']}-{job.mode}-{job.dataset}-{direction_id(job)}-ar-{job.assignment_randomness:.1f}"

def map_jobs(function, *iterables, workers):
    """Evaluate independent study jobs and yield results in their declared order."""
    if workers == 1:
        yield from map(function, *iterables)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            yield from pool.map(function, *iterables)


def declared_jobs(config: dict[str, Any]) -> list[Job]:
    jobs: list[Job] = []
    randomness_values = [float(value) for value in config['assignment_randomness']]
    for dataset, dataset_config in config['datasets'].items():
        for source, target in dataset_config['directions']:
            jobs.extend((Job('cross_slice', str(dataset), str(source), str(target), randomness) for randomness in randomness_values))
        if 'mask_half' in config:
            mask_randomness = float(config['mask_half']['assignment_randomness'])
            jobs.extend((Job('mask_half', str(dataset), str(slice_id), str(slice_id), mask_randomness) for slice_id in dataset_config['slices']))
    if len(jobs) != int(config['expected_jobs']) or len(set(jobs)) != len(jobs):
        raise RuntimeError('declared Study 05 job matrix differs from expected_jobs')
    cross_count = sum((job.mode == 'cross_slice' for job in jobs))
    mask_count = sum((job.mode == 'mask_half' for job in jobs))
    if cross_count != int(config['expected_cross_slice_jobs']) or mask_count != int(config['expected_mask_half_jobs']):
        raise RuntimeError('declared Study 05 mode counts differ from configuration')
    return jobs

def require_declared_job(config: dict[str, Any], job: Job) -> None:
    if job not in set(declared_jobs(config)):
        raise ValueError(f'undeclared Study 05 job: {job}')

def expected_job_path(output_root: Path, job: Job) -> Path:
    return output_root / job.mode / job.dataset / direction_id(job) / f'ar_{ar_token(job.assignment_randomness)}'

def dataset_config(config: dict[str, Any], dataset: str) -> dict[str, Any]:
    try:
        result = config['datasets'][dataset]
    except KeyError as exc:
        raise ValueError(f'undeclared Study 05 dataset: {dataset}') from exc
    if not isinstance(result, dict):
        raise RuntimeError(f'invalid dataset configuration: {dataset}')
    return result

def input_artifact_id(config: dict[str, Any], dataset: str, slice_id: str) -> str:
    prefix = str(dataset_config(config, dataset)['artifact_prefix'])
    return f'{prefix}_{slice_id}'

def _validate_count_matrix(matrix: Any, label: str) -> None:
    if sparse.issparse(matrix):
        values = np.asarray(matrix.data, dtype=np.float64)
    else:
        values = np.asarray(matrix, dtype=np.float64).reshape(-1)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise RuntimeError(f'{label} contains negative or non-finite values')
    if values.size and np.max(np.abs(values - np.rint(values))) > 1e-06:
        raise RuntimeError(f'{label} is not raw integer count data')

def read_slice_metadata(path: Path, annotation_key: str) -> tuple[ad.AnnData, list[str]]:
    """Read the generation inputs without opening X or any expression layer."""
    with h5py.File(path, 'r') as handle:
        obs_group, var_group = handle['obs'], handle['var']
        obs_index_key = obs_group.attrs['_index']
        obs_index = pd.Index(read_elem(obs_group[obs_index_key]), dtype=str,
                             name=None if obs_index_key == '_index' else obs_index_key)
        var_index = pd.Index(read_elem(var_group[var_group.attrs['_index']]), dtype=str)
        labels = read_elem(obs_group[annotation_key])
        coordinates = np.asarray(read_elem(handle['obsm/spatial']), dtype=np.float64)
        coordinate_keys = list(handle['obsm'])
    if not obs_index.is_unique or not var_index.is_unique:
        raise RuntimeError(f'{path} has non-unique observation or gene identifiers')
    if pd.isna(labels).any():
        raise RuntimeError(f'{path} lacks complete {annotation_key!r} labels')
    if coordinates.shape != (len(obs_index), 2) or not np.isfinite(coordinates).all():
        raise RuntimeError(f'{path} does not contain finite two-dimensional coordinates')
    return ad.AnnData(obs=pd.DataFrame({annotation_key: labels}, index=obs_index),
                      var=pd.DataFrame(index=var_index), obsm={'spatial': coordinates}), coordinate_keys

def read_count_rows(path: Path, rows: np.ndarray) -> sparse.csr_matrix:
    """Read the stored CSR values for sorted row indices, one slice per run."""
    with h5py.File(path, 'r') as handle:
        counts = handle['layers/counts']
        if counts.attrs['encoding-type'] != 'csr_matrix':
            raise ValueError(f'{path} does not store layers/counts as CSR')
        offsets = counts['indptr'][:]
        row_offsets = np.r_[0, np.cumsum(offsets[rows + 1] - offsets[rows])]
        data = np.empty(row_offsets[-1], dtype=counts['data'].dtype)
        indices = np.empty(row_offsets[-1], dtype=counts['indices'].dtype)
        run_limits = np.r_[0, np.flatnonzero(np.diff(rows) != 1) + 1, len(rows)]
        for start, stop in zip(run_limits[:-1], run_limits[1:]):
            stored = slice(offsets[rows[start]], offsets[rows[stop - 1] + 1])
            selected = slice(row_offsets[start], row_offsets[stop])
            data[selected] = counts['data'][stored]
            indices[selected] = counts['indices'][stored]
        return sparse.csr_matrix((data, indices, row_offsets), shape=(len(rows), int(counts.attrs['shape'][1])))

def inspect_inputs(config_path: Path, manifest_path: Path, input_dir: Path, *, check_counts: bool=False) -> tuple[dict[str, Any], dict[tuple[str, str], Path], dict[str, list[str]]]:
    config = load_config(config_path)
    manifest = pd.read_csv(manifest_path, dtype={'dataset': str, 'slice_id': str, 'artifact_id': str})
    if not REQUIRED_MANIFEST_COLUMNS.issubset(manifest.columns):
        raise RuntimeError('input manifest columns differ from the Study 05 contract')
    expected = {(str(dataset), str(slice_id)) for dataset, entry in config['datasets'].items() for slice_id in entry['slices']}
    observed = set(zip(manifest['dataset'], manifest['slice_id']))
    if len(manifest) != len(expected) or observed != expected:
        raise RuntimeError('input manifest does not contain the exact declared slices')
    if manifest[['dataset', 'slice_id']].duplicated().any():
        raise RuntimeError('input manifest contains duplicate slice identities')
    paths: dict[tuple[str, str], Path] = {}
    gene_sets: dict[str, list[set[str]]] = {dataset: [] for dataset in config['datasets']}
    rows = manifest.set_index(['dataset', 'slice_id'])
    for dataset, slice_id in sorted(expected):
        row = rows.loc[dataset, slice_id]
        path = input_dir / str(row['relative_path'])
        if not path.is_file():
            raise RuntimeError(f'missing input: {dataset}/{slice_id}')
        expected_artifact = input_artifact_id(config, dataset, slice_id)
        if str(row['artifact_id']) != expected_artifact:
            raise RuntimeError(f'input artifact ID mismatch: {dataset}/{slice_id}')
        annotation_key = str(dataset_config(config, dataset)['annotation_key'])
        adata, _ = read_slice_metadata(path, annotation_key)
        if adata.shape != (int(row['n_obs']), int(row['n_vars'])):
            raise RuntimeError(f'input shape mismatch: {dataset}/{slice_id}')
        if check_counts and generation_method(config) == 'empirical_reference':
            _validate_count_matrix(read_count_rows(path, np.arange(adata.n_obs)), str(path))
        gene_sets[dataset].append(set(adata.var_names))
        paths[dataset, slice_id] = path.resolve()
    panels: dict[str, list[str]] = {}
    for dataset, sets_for_dataset in gene_sets.items():
        genes = sorted(set.intersection(*sets_for_dataset))
        panel = dataset_config(config, dataset)['gene_panel']
        if len(genes) != int(panel['expected_genes']):
            raise RuntimeError(f'common-gene count differs for dataset {dataset}')
        panels[dataset] = genes
    declared_jobs(config)
    return (config, paths, panels)

def prepare_job(config: dict[str, Any], paths: dict[tuple[str, str], Path], panels: dict[str, list[str]], job: Job, *, check_counts: bool=False) -> PreparedJob:
    """Load source expression only and build an expression-free target contract."""
    require_declared_job(config, job)
    entry = dataset_config(config, job.dataset)
    annotation_key = str(entry['annotation_key'])
    panel = panels[job.dataset]
    source_path = paths[job.dataset, job.source]
    target_path = paths[job.dataset, job.target]
    source, source_coordinate_keys = read_slice_metadata(source_path, annotation_key)
    target = source if source_path == target_path else read_slice_metadata(target_path, annotation_key)[0]
    source_labels = source.obs[annotation_key].astype(str).to_numpy()
    target_labels = target.obs[annotation_key].astype(str).to_numpy()
    source_mask = np.ones(source.n_obs, dtype=bool)
    target_mask = np.ones(target.n_obs, dtype=bool)
    split_record: dict[str, Any] | None = None
    if job.mode == 'mask_half':
        mask_config = config['mask_half']
        axis = int(mask_config['split_axis'])
        quantile = float(mask_config['split_quantile'])
        coordinates = source.obsm['spatial'][:, axis]
        split = float(np.quantile(coordinates, quantile))
        source_mask = coordinates <= split
        target_mask = coordinates > split
        split_record = {'axis': axis, 'coordinate': 'x' if axis == 0 else 'y', 'quantile': quantile, 'threshold': split, 'observed_relation': str(mask_config['observed_relation']), 'masked_relation': str(mask_config['masked_relation']), 'direction': str(mask_config['direction'])}
    minimum = int(config['label_support']['min_source_spots'])
    source_counts = {label: int(np.sum(source_mask & (source_labels == label))) for label in sorted(set(source_labels))}
    eligible_labels = sorted(label for label, count in source_counts.items() if count >= minimum)
    source_retained = source_mask & np.isin(source_labels, eligible_labels)
    target_retained = target_mask & np.isin(target_labels, eligible_labels)
    if not source_retained.any() or not target_retained.any():
        raise RuntimeError(f'empty retained source or target support for {job}')

    counts = read_count_rows(source_path, np.flatnonzero(source_retained))
    if check_counts:
        _validate_count_matrix(counts, f'{job} retained source counts')
    counts = counts[:, source.var_names.get_indexer(panel)]
    nonzero = np.asarray((counts != 0).sum(axis=0)).ravel()
    zero_genes = [gene for gene, count in zip(panel, nonzero) if count == 0]
    observed_gene_count = len(panel) - len(zero_genes)
    if not observed_gene_count:
        raise RuntimeError(f'no expressed reference genes remain for {job}')

    reference = ad.AnnData(X=counts, obs=source.obs.loc[source_retained].copy(),
                           var=pd.DataFrame(index=pd.Index(panel)),
                           obsm={'spatial': source.obsm['spatial'][source_retained]},
                           layers={'counts': counts},
                           uns={'reference_name': f'{job.dataset}_{job.source}_{job.mode}'})
    target_contract = ad.AnnData(obs=target.obs.loc[target_retained].copy(),
                                 var=pd.DataFrame(index=pd.Index(panel)),
                                 obsm={'spatial': target.obsm['spatial'][target_retained]})
    coords = config['coordinates']
    removed_reference_keys = [key for key in coords['remove_reference_keys'] if key in source_coordinate_keys]
    excluded_target = target_mask & ~np.isin(target_labels, eligible_labels)
    excluded_counts = {label: int(np.sum(excluded_target & (target_labels == label))) for label in sorted(set(target_labels[excluded_target]))}
    support = {'policy': str(config['label_support']['policy']), 'min_source_spots_per_label': minimum, 'source_candidate_spots': int(source_mask.sum()), 'source_retained_spots': int(source_retained.sum()), 'target_candidate_spots': int(target_mask.sum()), 'target_retained_spots': int(target_retained.sum()), 'target_retained_fraction': float(target_retained.sum() / target_mask.sum()), 'eligible_labels': eligible_labels, 'source_label_counts': {label: source_counts[label] for label in eligible_labels}, 'excluded_target_label_counts': excluded_counts, 'dataset_gene_panel_count': len(panel), 'reference_observed_gene_count': observed_gene_count, 'reference_zero_gene_count': len(zero_genes), 'reference_zero_genes': zero_genes, 'coordinate_contract': {'reference_key': coords['reference_key'], 'target_key': coords['target_key'], 'dimensions': coords['dimensions'], 'removed_reference_keys': removed_reference_keys}, 'mask_split': split_record}
    return PreparedJob(reference, target_contract, list(panel), support)

def columnar_transport_records(adata: ad.AnnData) -> list[dict[str, Any]]:
    try:
        payload = adata.uns['de_novo']['transport_diagnostics']
    except (KeyError, TypeError) as exc:
        raise RuntimeError('missing FEAST conditional transport diagnostics') from exc
    if not isinstance(payload, dict):
        raise RuntimeError('transport diagnostics are not grouped by label')
    records: list[dict[str, Any]] = []
    for label, columns in payload.items():
        if not isinstance(columns, dict) or columns.get('format') != 'columnar_records_v1':
            raise RuntimeError(f'invalid transport diagnostics encoding for label {label}')
        n_records = int(columns.get('n_records', -1))
        if n_records < 1:
            raise RuntimeError(f'no transport diagnostics for label {label}')
        keys = [key for key in columns if key not in {'format', 'n_records'}]
        for index in range(n_records):
            record: dict[str, Any] = {'label': str(label)}
            for key in keys:
                values = np.asarray(columns[key]).reshape(-1)
                if len(values) != n_records:
                    raise RuntimeError(f'malformed transport diagnostics column {key}')
                value = values[index]
                record[str(key)] = value.item() if hasattr(value, 'item') else value
            records.append(record)
    return records

def _strict_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if str(value) in {'True', 'true'}:
        return True
    if str(value) in {'False', 'false'}:
        return False
    raise RuntimeError(f'invalid boolean solver diagnostic: {value!r}')

def validate_transport_evidence(records: list[dict[str, Any]], transport: dict[str, Any], expected_labels: Iterable[str]) -> None:
    expected = {str(value) for value in expected_labels}
    if len(records) != len(expected) or {row['label'] for row in records} != expected:
        raise RuntimeError('transport diagnostics do not cover each target label exactly once')
    tolerance = float(transport['sinkhorn_tol'])
    max_iterations = int(transport['sinkhorn_iter'])
    for row in records:
        final_error = float(row['transport_final_error'])
        mass = float(row['transport_mass'])
        iterations = int(row['transport_iterations'])
        stop_threshold = float(row['transport_stop_threshold'])
        if not _strict_bool(row['transport_converged']):
            raise RuntimeError(f"transport did not converge for label {row['label']}")
        if row['transport_nonconvergence_policy'] != 'raise':
            raise RuntimeError("transport nonconvergence policy was not 'raise'")
        if not np.isfinite(final_error) or final_error >= tolerance:
            raise RuntimeError(f"transport error exceeds tolerance for label {row['label']}")
        if not np.isfinite(mass) or mass <= 0.0:
            raise RuntimeError(f"transport mass is invalid for label {row['label']}")
        if iterations < 1 or iterations > max_iterations:
            raise RuntimeError(f"transport iteration evidence is invalid for label {row['label']}")
        if not np.isclose(stop_threshold, tolerance, rtol=0.0, atol=1e-15):
            raise RuntimeError('recorded transport tolerance differs from the configuration')
        if int(row['transport_max_iterations']) != max_iterations:
            raise RuntimeError('recorded transport iteration limit differs from the configuration')
        for field in ('transport_backend', 'transport_device', 'transport_dtype'):
            if field in transport and row[field] != transport[field]:
                raise RuntimeError(f'recorded {field} differs from the configuration')

def validate_generation_model(generated: ad.AnnData, config: dict[str, Any], job: Job) -> dict:
    de_novo = generated.uns['de_novo']
    method = generation_method(config)
    annotation_key = dataset_config(config, job.dataset)['annotation_key']
    marginal_model = 'core' if method == 'simulate_local_references' else 'empirical_reference'
    if (de_novo['marginal_model'], de_novo['decode_method'], de_novo['label_key']) != (
            marginal_model, expected_decoder(config), annotation_key):
        raise RuntimeError(f'FEAST generation metadata differs from the Study 05 method for {job}')
    seed = int(config['public_seed'])
    if method == 'empirical_reference':
        return {'spatial': seed}

    from FEAST.de_novo.local import local_seed

    local = json.loads(generated.uns['local_generation_json'])
    reference_name = f'{job.dataset}_{job.source}_{job.mode}'
    labels = sorted(set(generated.obs[annotation_key].astype(str)))
    if local['participating_references'] != [reference_name] or local['group_weights'] != {
            label: {reference_name: 1.0} for label in labels}:
        raise RuntimeError(f'invalid local reference weights for {job}')
    settings = config['generation']
    if 'zero_target_source' in settings and local['zero_target_source'] != settings['zero_target_source']:
        raise RuntimeError(f'invalid local zero-target policy for {job}')
    if (local['n_references'], local['min_positions'], local['batch']['sd'],
            local['random_seed'], local['parameter_seed']) != (
            settings['n_references'], settings['min_positions'], settings['batch_sd'], seed, seed):
        raise RuntimeError(f'invalid local generation settings for {job}')
    if local['batch']['D'] != [1, 1, 1] or local['batch']['b'] != [0, 0, 0]:
        raise RuntimeError(f'non-identity target deformation for {job}')
    spatial_seed = local_seed(seed, 'spatial')
    if de_novo['quantile_field']['random_seed'] != spatial_seed:
        raise RuntimeError(f'invalid effective spatial seed for {job}')
    return {'spatial': spatial_seed, 'counts': local_seed(seed, 'counts'), 'batch': local_seed(seed, 'batch'),
            'parameter': seed,
            'parameter_by_group': {label: local_seed(seed, 'parameters', json.dumps(
                [reference_name, local['merging']['members'][label]])) for label in labels},
            'conversion_by_group': {label: local_seed(seed, 'conversion', label) for label in labels}}

def validate_generated(generated: ad.AnnData, target: ad.AnnData, genes: list[str], config: dict[str, Any], dataset: str, *, require_bound_obs_names: bool=True) -> list[dict[str, Any]]:
    annotation_key = str(dataset_config(config, dataset)['annotation_key'])
    spot_id_column = str(config['blueprint']['spot_id_column'])
    allowed_columns = {spot_id_column, annotation_key, 'domain'}
    if generated.shape != (target.n_obs, len(genes)):
        raise RuntimeError('generated shape differs from the exact target/panel support')
    if require_bound_obs_names and list(map(str, generated.obs_names)) != list(map(str, target.obs_names)):
        raise RuntimeError('generated observation identity/order differs from the target')
    if list(map(str, generated.var_names)) != genes:
        raise RuntimeError('generated ordered gene panel differs from the contract')
    if set(map(str, generated.obs.columns)) != allowed_columns:
        raise RuntimeError('generated obs contains undeclared target covariates')
    np.testing.assert_array_equal(generated.obs[spot_id_column].astype(str).to_numpy(), target.obs_names.astype(str).to_numpy(), err_msg='blueprint target IDs differ from the target')
    np.testing.assert_array_equal(generated.obs[annotation_key].astype(str).to_numpy(), target.obs[annotation_key].astype(str).to_numpy(), err_msg='generated labels differ from the target')
    np.testing.assert_array_equal(generated.obs['domain'].astype(str).to_numpy(), target.obs[annotation_key].astype(str).to_numpy(), err_msg='generated domains differ from the target')
    np.testing.assert_array_equal(np.asarray(generated.obsm['spatial'], dtype=np.float64), np.asarray(target.obsm['spatial'], dtype=np.float64), err_msg='generated coordinates differ from the target')
    if 'counts' not in generated.layers:
        raise RuntimeError("generated H5AD lacks layers['counts']")
    for start in range(0, generated.n_obs, 256):
        stop = min(start + 256, generated.n_obs)
        left = generated.X[start:stop]
        right = generated.layers['counts'][start:stop]
        left = left.toarray() if sparse.issparse(left) else np.asarray(left)
        right = right.toarray() if sparse.issparse(right) else np.asarray(right)
        _validate_count_matrix(left, 'generated X')
        if not np.array_equal(left, right):
            raise RuntimeError('generated X and counts layer differ')
    records = columnar_transport_records(generated)
    validate_transport_evidence(records, config['transport'], target.obs[annotation_key].astype(str).unique())
    return records
