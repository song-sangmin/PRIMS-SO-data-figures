"""Make data/clustering_results/GMM_class_mean_profiles_CTSA_<pcm>.csv for si_clusters_monthlydist_profiles.py
(panels d and e).

The class-mean CT and SA profiles are computed from the core Argo profiles the clustering
was fit on (interpolated to 5 dbar, 2014-2024, ~6.8 GB) and the fit's PCM_finder file
(profid -> class). Those two inputs are not part of this archive because of their size, so
the figure script reads the table written here. This script records how it was made and was
run once with the authors' files:

    python prep_class_mean_profiles.py \\
        --profiles .../core/L3-interp/coreDATA_byProfid_valid_interp_2014-2024_acc20261015.nc \\
        --finder .../P2-clustered/pc8_gmm6_dbar500/PCM_finder_pc8_gmm6_dbar500_acc20261016.parquet

Output columns: class, var (CT or SA), pressure (dbar), mean, std, n (profiles with a value).
"""
import argparse

import numpy as np
import pandas as pd
import xarray as xr

from figure_helper import data_path

pcm_params = 'pc8_gmm6_dbar500'   # the clustering in use
profile_pmax = 500                # dbar, the depth range of the clustering


def output_csv(pcm: str = pcm_params) -> str:
    return data_path(f'clustering_results/GMM_class_mean_profiles_CTSA_{pcm}.csv')


def class_mean_profiles(profiles_nc: str, finder_parquet: str, pmax: float = profile_pmax) -> pd.DataFrame:
    """Mean and std of CT and SA by class and pressure (0 to pmax dbar)."""
    finder = pd.read_parquet(finder_parquet, columns=['profid', 'class_assign'])
    classes = pd.Series(finder['class_assign'].to_numpy(), index=finder['profid'].to_numpy())
    with xr.open_dataset(profiles_nc) as ds:
        sub = ds[['CT', 'SA']].sel(pressure=slice(0, pmax))
        profile_class = classes.reindex(ds['profid'].to_numpy()).to_numpy()
        pressure = sub['pressure'].to_numpy()
        values = {var: sub[var].to_numpy() for var in ('CT', 'SA')}
    rows = []
    for k in np.unique(profile_class[np.isfinite(profile_class)]).astype(int):
        in_class = profile_class == k
        for var, a in values.items():
            a = a[in_class]
            rows.append(pd.DataFrame({'class': k, 'var': var, 'pressure': pressure,
                                      'mean': np.nanmean(a, axis=0), 'std': np.nanstd(a, axis=0),
                                      'n': np.isfinite(a).sum(axis=0)}))
    return pd.concat(rows, ignore_index=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--profiles', required=True, help='core Argo profiles netCDF (CT, SA by profid x pressure)')
    parser.add_argument('--finder', required=True, help='PCM_finder parquet (profid, class_assign)')
    parser.add_argument('--pcm', default=pcm_params, help='clustering name, used in the output file name')
    args = parser.parse_args()
    out = output_csv(args.pcm)
    class_mean_profiles(args.profiles, args.finder).to_csv(out, index=False)
    print(f'wrote {out}')
