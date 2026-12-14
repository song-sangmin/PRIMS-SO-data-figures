# Data and figures for PRIMS Southern Ocean pCO2 estimation

## Manuscript figures

Note: Figures are saved to `figures/` by default. Pass `--savepath DIR` to any script, or change `default_savepath` in `figure_helper.py`.

```
python main_DATA_2dhistmap.py
python main_DATA_pco2_distribution_seasonal.py
python main_RESULTS_clustering_scores_maps.py
python main_RESULTS_cverrors.py
python main_RESULTS_synthetic.py
python main_RESULTS_interpolated_realworld.py
python main_DISC_gcb_fco2_products.py --difference --dmax 30 --vmax 410
```

## Supporting information

```
python si_cluster_maps_variedK.py --pcm pc8_gmm4_dbar500
python si_clusters_monthlydist_profiles.py --ticklabels month
python si_synthetic_matchups.py
python main_DISC_gcb_fco2_products.py --difference --season winter --dmax 30 --vmax 420 --no-profiles
python main_DISC_gcb_fco2_products.py --difference --season summer --dmax 30 --vmax 420 --no-profiles
```

## Additional data used for figures

- Global Carbon Budget 2025 surface ocean fCO2 products retrieved from https://doi.org/10.5281/zenodo.21223061, accessed Nov 2026

Hauck, J., Landschützer, P., Sreeush, M., & Roobaert, A. (2026). Global Carbon Budget 2025, surface ocean fugacity of CO2 (fCO2) and air-sea CO2 flux of individual global ocean biogeochemical models and surface ocean fCO2-based data-products [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.21223061

- ERA5 SST DOI: 10.24381/cds.f17050d7 

Copernicus Climate Change Service (2023): ERA5 monthly averaged data on single levels from 1940 to present. Copernicus Climate Change Service (C3S) Climate Data Store (CDS). DOI: 10.24381/cds.f17050d7 (Accessed on 05-Nov-2026)

## Notes

Claude Opus 5.5 was used to assist PyGMT formatting of figures. 

