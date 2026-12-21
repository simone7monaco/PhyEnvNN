"""Explore the spatial spectral clustering used by the model without touching its caches.

Labels alone cannot be passed to the existing graph loader: species occurrence
edges and environmental aggregates must be rebuilt for every partition.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import SpectralClustering

from loader import PlantDataset


def cluster_sizes(text):
    try:
        values = sorted({int(part) for part in text.split(',')})
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Expected comma-separated integer cluster counts') from exc
    if len(values) < 2 or values[0] < 2:
        raise argparse.ArgumentTypeError('Provide at least two distinct cluster counts >= 2')
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raster', type=Path, default=Path('data/Ferns/Distribution layers/_all_species_distributions.tif'))
    parser.add_argument('--clusters', type=cluster_sizes, default=cluster_sizes('10,20,30,40,50,60,80,100'))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output-dir', type=Path, default=Path('spatial_knee_analysis'))
    args = parser.parse_args()
    raster = PlantDataset.load_raster(args.raster, aggregation='sum').isel(band=0)
    frame = raster.to_pandas().reset_index().melt(id_vars=['y']).rename(columns={'value': 'occurrence'})
    frame = frame.loc[frame.occurrence > 0, ['x', 'y']].astype(float).reset_index(drop=True)
    if max(args.clusters) >= len(frame):
        parser.error('Each cluster count must be smaller than the number of occupied cells')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in args.clusters:
        print(f'Clustering {len(frame)} occupied cells into {k} clusters', flush=True)
        labels = SpectralClustering(n_clusters=k, random_state=args.seed).fit_predict(frame[['x', 'y']])
        labelled = frame.assign(cluster=labels)
        counts = labelled.groupby('cluster').size()
        if len(counts) != k:
            raise RuntimeError(f'{k} requested clusters but {len(counts)} were populated')
        centres = labelled.groupby('cluster')[['x', 'y']].transform('mean')
        distances = np.sqrt(((labelled[['x', 'y']] - centres) ** 2).sum(axis=1))
        rows.append({'clusters': k, 'occupied_cells': len(frame), 'median_cluster_cells': counts.median(),
                     'min_cluster_cells': counts.min(), 'p10_cluster_cells': counts.quantile(.1),
                     'p90_cluster_cells': counts.quantile(.9), 'max_cluster_cells': counts.max(),
                     'mean_squared_distance_degrees2': np.mean(distances ** 2),
                     'median_distance_degrees': distances.median()})
        labelled.to_csv(args.output_dir / f'clusters_{k}.csv', index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(args.output_dir / 'cluster_summary.csv', index=False)
    (args.output_dir / 'settings.json').write_text(json.dumps({
        'raster': str(args.raster), 'seed': args.seed, 'clusters': args.clusters,
        'method': 'sklearn SpectralClustering defaults (RBF affinity)',
        'grid': 'PlantDataset.load_raster defaults, 0.1 degree, sum; occupied cells > 0',
        'distance': 'Euclidean in longitude/latitude degrees; descriptive, not geodesic',
        'interpretation': 'Diagnostic curves, not an automatic or validated knee selection. Run predictive sensitivity separately.'
    }, indent=2) + '\n')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    axes[0].plot(summary.clusters, summary.mean_squared_distance_degrees2, 'o-', color='#176799')
    axes[0].set(xlabel='Number of clusters', ylabel='Mean squared distance to centroid (degrees²)', title='Spatial compactness')
    axes[1].fill_between(summary.clusters.to_numpy(), summary.p10_cluster_cells.to_numpy(), summary.p90_cluster_cells.to_numpy(), alpha=.2, color='#b15b19', label='10th–90th percentile')
    axes[1].plot(summary.clusters, summary.median_cluster_cells, 'o-', color='#b15b19', label='Median')
    axes[1].set(xlabel='Number of clusters', ylabel='Occupied cells per cluster', title='Cluster size distribution')
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.grid(alpha=.25)
    fig.savefig(args.output_dir / 'spatial_knee.pdf')
    fig.savefig(args.output_dir / 'spatial_knee.png', dpi=200)
    print(f'Wrote labels, diagnostics and plots to {args.output_dir}')
    print('For prediction experiments, rebuild the graph, occurrence edges and environmental aggregates for each partition; do not reuse the 50-cluster caches.')


if __name__ == '__main__':
    main()
