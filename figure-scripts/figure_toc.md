# Figure scripts

Run from this folder. Saved to `../figures` as .png by default or set `--savepath DIR`.

## Paper figures

```
python main_DATA_2dhistmap.py
python main_DATA_pco2_distribution_seasonal.py
python main_RESULTS_clustering_scores_maps.py
python main_RESULTS_cverrors.py
python main_RESULTS_synthetic.py
python main_RESULTS_interpolated_realworld.py
python main_DISC_gcb_fco2_products.py --difference --dmax 30 
```

## Supplementary figures

```bash
python si_cluster_maps_variedK.py --pcm pc8_gmm4_dbar500
python si_clusters_monthlydist_profiles.py
python si_synthetic_matchups.py
python main_DISC_gcb_fco2_products.py --difference --dmax 30 --season winter
python main_DISC_gcb_fco2_products.py --difference --dmax 30 --season summer
```