"""Compare Study 00 count matrices and calibration moments on matched support."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from score import gene_stats


def correlation(first, second, mask):
    if mask.sum() < 2 or np.ptp(first[mask]) == 0 or np.ptp(second[mask]) == 0:
        return np.nan
    return pearsonr(first[mask], second[mask]).statistic


def raw_summary(reference, versions, subset):
    mean_ref, variance_ref, zero_ref = reference
    mean_genes = subset & (mean_ref > 1e-10)
    variance_genes = subset & (variance_ref > 1e-10)
    shared_mean = mean_genes.copy()
    shared_variance = variance_genes.copy()
    for _, (mean, variance, _) in versions:
        shared_mean &= mean > 1e-10
        shared_variance &= variance > 1e-10
    for version, (mean, variance, zero) in versions:
        mean_error = np.abs(mean[mean_genes] - mean_ref[mean_genes]) / mean_ref[mean_genes]
        variance_ratio = variance[variance_genes] / variance_ref[variance_genes]
        variance_error = np.abs(variance_ratio - 1)
        yield {
            'feast_version': version,
            'n_genes': int(subset.sum()),
            'n_genes_mean_corr': int(shared_mean.sum()),
            'n_genes_variance_corr': int(shared_variance.sum()),
            'raw_mean_pearson': correlation(mean_ref, mean, shared_mean),
            'raw_variance_pearson': correlation(variance_ref, variance, shared_variance),
            'n_nonzero_reference_variance': int(variance_genes.sum()),
            'median_variance_retention': np.median(variance_ratio) if variance_ratio.size else np.nan,
            'median_absolute_relative_variance_error': np.median(variance_error) if variance_error.size else np.nan,
            'n_genes_variance_error_gt_20pct': int(np.count_nonzero(variance_error > 0.2)),
            'mean_absolute_relative_mean_error': np.mean(mean_error) if mean_error.size else np.nan,
            'n_genes_unequal_zero_count': int(np.count_nonzero(subset & (np.abs(zero_ref - zero) > 1e-9))),
        }


def compare_sample(sample, reference_dir, previous_dir, simulation_dir):
    with ExitStack() as stack:
        inputs = []
        for directory in (reference_dir, previous_dir, simulation_dir):
            data = ad.read_h5ad(directory / f'{sample}.h5ad', backed='r')
            stack.callback(data.file.close)
            inputs.append(data)
        reference, previous, current = inputs
        for simulated in (previous, current):
            if not simulated.obs_names.equals(reference.obs_names) or not simulated.var_names.equals(reference.var_names):
                raise ValueError(f'{sample}: observation or gene order differs')
            np.testing.assert_array_equal(simulated.obsm['spatial'], reference.obsm['spatial'])

        measured_x, previous_x, current_x = (data.X for data in inputs)
        ref_stats = None
        if hasattr(measured_x, 'to_memory'):
            measured_x = measured_x.to_memory().tocsc()
            ref_stats = gene_stats(measured_x)
        ref_blocks, old_blocks, new_blocks = [], [], []
        changed, changed_zeros, differing_reference_zeros = 0, 0, 0
        column_chunk = min(512, max(1, 8_000_000 // reference.n_obs))
        for start in range(0, reference.n_vars, column_chunk):
            columns = slice(start, start + column_chunk)
            old = previous_x[:, columns]
            new = current_x[:, columns]
            measured = measured_x[:, columns]
            if hasattr(measured, 'toarray'):
                measured = measured.toarray()
            if not np.isfinite(new).all() or np.any(new < 0) or np.any(new != np.rint(new)):
                raise ValueError(f'{sample}: invalid generated counts')
            changed += np.count_nonzero(old != new)
            changed_zeros += np.count_nonzero((old == 0) != (new == 0))
            differing_reference_zeros += np.count_nonzero((measured == 0) != (new == 0))
            if ref_stats is None:
                ref_blocks.append(gene_stats(measured))
            old_blocks.append(gene_stats(old))
            new_blocks.append(gene_stats(new))

        if ref_stats is None:
            ref_stats = tuple(np.concatenate(blocks) for blocks in zip(*ref_blocks))
        snapshots = [(data.uns['publication_provenance']['feast_version'], blocks)
                     for data, blocks in zip((previous, current), (old_blocks, new_blocks))]
        versions = [(version, tuple(np.concatenate(blocks) for blocks in zip(*stats)))
                    for version, stats in snapshots]
        rare = (ref_stats[2] > 0.99) & (ref_stats[2] < 1)
        rows = [{'sample': sample, 'gene_subset': label, **values}
                for label, mask in (('all_genes', np.ones(reference.n_vars, dtype=bool)),
                                    ('reference_detection_below_1pct', rare))
                for values in raw_summary(ref_stats, versions, mask)]
        changes = {'sample': sample, 'n_count_entries': reference.n_obs * reference.n_vars,
                   'n_changed_count_entries': changed, 'n_changed_zero_mask_entries': changed_zeros,
                   'n_new_zero_mask_differences_from_reference': differing_reference_zeros}
        moments = []
        for (version, _), simulated in zip(versions, (previous, current)):
            diagnostics = simulated.uns['simulation_diagnostics']
            ratios = {'sample': sample, 'feast_version': version}
            for stage in ('target', 'realized'):
                for moment, value in diagnostics[f'{stage}_stage_achieved_change'].items():
                    ratios[f'{stage}_{moment}_ratio'] = value
            if 'total_adjustment' in diagnostics:
                adjustment = np.asarray(diagnostics['total_adjustment'])
                ratios['n_lowered_totals'] = int(np.count_nonzero(adjustment < 0))
                ratios['n_increased_totals'] = int(np.count_nonzero(adjustment > 0))
                ratios['n_rare_adjusted_totals'] = int(np.count_nonzero(adjustment[rare] != 0))
            moments.append(ratios)
    return rows, changes, moments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-dir', type=Path, required=True)
    parser.add_argument('--previous-dir', type=Path, required=True)
    parser.add_argument('--simulation-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--sample', action='append', help='Compare only the named sample(s).')
    args = parser.parse_args()
    samples = args.sample or sorted(path.stem for path in args.reference_dir.glob('*.h5ad'))
    summary, changes, moments = [], [], []
    for sample in samples:
        rows, delta, stage = compare_sample(sample, args.reference_dir, args.previous_dir, args.simulation_dir)
        summary.extend(rows)
        changes.append(delta)
        moments.extend(stage)
        print(sample, delta, flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(args.output_dir / 'raw_gene_moments.csv', index=False)
    pd.DataFrame(changes).to_csv(args.output_dir / 'count_matrix_changes.csv', index=False)
    pd.DataFrame(moments).to_csv(args.output_dir / 'target_vs_realized_moments.csv', index=False)


if __name__ == '__main__':
    main()
