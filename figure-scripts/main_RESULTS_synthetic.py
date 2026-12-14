from figure_helper import plat_colors, data_path, output_args, output_path

import pygmt
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

# grid padding for grdimage and the sea ice zone outline, shared with the other map figures
from main_RESULTS_interpolated_realworld import padded_grid
from si_cluster_maps_variedK import sea_ice_zone_polygon, plot_sea_ice_zone, sie_path, label_parallels

# panels b and c: the same binned MedAE (median |error|) and median bias as the CV error figure
# (2.5 deg lat x 10 deg lon bins, at least 5 predictions per bin)
from main_RESULTS_cverror_spatiotemporal import error_map_grid, error_col, nodata_fill


predictions_csv = data_path('synthetic/synthetic_core_application_estimated.csv')
# synthetic SOCAT and BGC-Argo training samples (panel a locations)
trainval_csv = data_path('synthetic/synthetic_combined_trainval_max350km_regression.csv')


mapped_nc = data_path('synthetic/synthetic_mapped_pco2_ocean_2014-2023_1x1_v2_platformnoise.nc')
mapped_truth_nc = data_path('synthetic/synthetic_truth_mapped_pco2_ocean_2014-2023_1x1_v2_fittednoise.nc')

# model truth: E3SM SORRM monthly surface pCO2, 2014-2023, regridded to 1 deg cells
truth_nc = data_path('synthetic/E3SM_SORRM_2014_2023_monthly_timeMonthly_avg_ecosys_diag_pCO2surface_regridded.nc')
truth_var = 'timeMonthly_avg_ecosys_diag_pCO2surface'
out_name = 'RESULTS_synthetic'   # saved as <savepath>/<out_name>.<filetype>

pred_col = 'lincal_pred'
target_col = 'delta_pco2'

synthetic_platforms = [
    ('synSOCAT', 'Synthetic SOCAT', plat_colors['socat'], 's0.045c'),
    ('synBgcArgo', 'Synthetic BGC-Argo', plat_colors['bgc-dark'], 'c0.032c'),
]

mapping_error_max = 25    # panels f, g cpt (uatm): -25 to +25, arrows on both ends
pco2_series = [340, 460]   # panel d cpt (uatm), ~2nd-98th percentile of the synthetic mean

map_region = [-180, 180, -90, -35]
map_width = 3.6
map_step = 4.5     # between the maps' left edges (room for the 60E / 60W labels)
row_step = 5.7     # between the two rows' map bottoms 
map_annot_font = 7     # longitude and latitude labels
letter_font = 10       # panel letters
cbar_label_font = 7.5
cbar_annot_font = 7
cbar_length = 3.6
cbar_offset = 0.45     # map bottom to colorbar top
uatm = '@~m@~atm'


def main(out_pdf: str):
    preds = pd.read_csv(predictions_csv, usecols=['latitude', 'longitude', pred_col, target_col])
    preds[error_col] = preds[pred_col] - preds[target_col]
    preds['longitude'] = ((preds['longitude'] + 180) % 360) - 180
    # as in the CV error figure: drop the few predictions south of 70S (also the mapping's edge)
    preds = preds[preds['latitude'] > -70]
    mapped = xr.open_dataset(mapped_nc)
    mapped_truth = xr.open_dataset(mapped_truth_nc)
    sie_points = pd.read_csv(sie_path, sep=r'\s+', header=None)
    truth = truth_mean_on_mapped_grid(mapped['pco2_ocean_mean'])
    trainval = pd.read_csv(trainval_csv, usecols=['platform', 'latitude', 'longitude'])
    trainval['longitude'] = ((trainval['longitude'] + 180) % 360) - 180
    figure_synthetic(preds, trainval, mapped, mapped_truth, truth, sie_points, out_pdf=out_pdf)


# %% Model truth

def truth_mean_on_mapped_grid(mapped_mean: xr.DataArray) -> xr.DataArray:
    """2014-2023 mean model pCO2 at the mapped grid points
    """
    with xr.open_dataset(truth_nc, decode_times=False) as ds:
        truth = ds[truth_var].mean('time').load()
    lat, lon = mapped_mean.latitude.values, mapped_mean.longitude.values
    # cells on either side of each point: lat +-0.5; lon +-0.5, wrapped across the dateline
    cells = truth.sel(lat=np.append(lat - 0.5, lat[-1] + 0.5))
    cells = xr.concat([cells.isel(lon=-1), cells], 'lon').values   # prepend 179.5 as -180.5
    corners = np.stack([cells[:-1, :-1], cells[:-1, 1:], cells[1:, :-1], cells[1:, 1:]])
    with np.errstate(invalid='ignore'):
        mean = np.nanmean(corners, axis=0)
    return xr.DataArray(mean, coords={'latitude': lat, 'longitude': lon}, dims=('latitude', 'longitude'))


# %% Panels

def plot_polar_map(
    fig: pygmt.Figure,
    grid_path: Path | None,
    siz_polygon: np.ndarray,
    panel_label: str,
    cbar_frame: str,
    cbar_ends: str,
    white_fill: bool = False,
    colorbar: bool = True,
    cbar_length: float = cbar_length,
    cbar_x: float = 0,
) -> None:
    """Single polar map"""
    projection = f'S0/-90/{map_width}c'
    # MAP_ANNOT_OBLIQUE is set on the tick pass too (see common_plot_fixes.md)
    with pygmt.config(MAP_ANNOT_OBLIQUE='anywhere'):
        # light grey background (+g) behind the empty (NaN) cells, as the CV error maps
        fig.basemap(region=map_region, projection=projection, frame=[f'wsne+g{nodata_fill}', 'xa60g30', 'ya10g10'])
    if grid_path is not None:
        fig.grdimage(grid=str(grid_path), region=map_region, projection=projection,
                     cmap=True, interpolation='n', nan_transparent=True, dpi=600)
    plot_sea_ice_zone(fig, siz_polygon, white_fill)
    # gridlines, then the land over them, then the frame and labels
    fig.basemap(frame=['xg30', 'yg10'])
    fig.coast(region=map_region, projection=projection, shorelines='0.3p,black', land='gray55')
    with pygmt.config(
        FORMAT_GEO_MAP='dddF',
        MAP_ANNOT_OBLIQUE='anywhere',
        MAP_GRID_PEN_PRIMARY='0.2p,gray30',
        FONT_ANNOT_PRIMARY=f'{map_annot_font:g}p,Helvetica,gray30',
        MAP_ANNOT_OFFSET_PRIMARY='2p',
    ):
        fig.basemap(frame=['WSNE', 'xa60'])
        label_parallels(fig, map_annot_font)
    fig.text(position='TL', text=panel_label, offset='0c/0c', font=f'{letter_font:g}p,Helvetica-Bold,black')
    if grid_path is None or not colorbar:
        return

    # GMT colorbar shrinks fonts by sqrt(bar length / 15 cm); scale up to undo it
    font_scale = np.sqrt(15 / cbar_length)
    with pygmt.config(FONT_LABEL=f'{cbar_label_font * font_scale:.1f}p,Helvetica',
                      FONT_ANNOT_PRIMARY=f'{cbar_annot_font * font_scale:.1f}p,Helvetica',
                      MAP_LABEL_OFFSET='3p', MAP_ANNOT_OFFSET_PRIMARY='2p',
                      MAP_FRAME_PEN='0.5p,black', MAP_TICK_PEN_PRIMARY='0.4p,black'):
        fig.colorbar(position=f'JBC+w{cbar_length}c/0.2c+o{cbar_x}c/{cbar_offset}c+h{cbar_ends}', frame=[cbar_frame])


def plot_location_map(fig: pygmt.Figure, trainval: pd.DataFrame,
                      siz_polygon: np.ndarray) -> None:
    """(a) Synthetic SOCAT and BGC-Argo sample locations """
    projection = f'S0/-90/{map_width}c'
    with pygmt.config(MAP_ANNOT_OBLIQUE='anywhere'):
        fig.basemap(region=map_region, projection=projection, frame=['wsne', 'xa60', 'ya10'])
    plot_sea_ice_zone(fig, siz_polygon)
    fig.basemap(frame=['xg30', 'yg10'])
    for platform, label, color, marker in synthetic_platforms:
        obs = trainval[trainval['platform'] == platform]
        fig.plot(x=obs['longitude'].to_numpy(), y=obs['latitude'].to_numpy(), style=marker, fill=color)
    # land last, over the gridlines (and any points on the coast)
    fig.coast(region=map_region, projection=projection, shorelines='0.3p,black', land='gray55')
    with pygmt.config(
        FORMAT_GEO_MAP='dddF',
        MAP_ANNOT_OBLIQUE='anywhere',
        MAP_GRID_PEN_PRIMARY='0.2p,gray30',
        FONT_ANNOT_PRIMARY=f'{map_annot_font:g}p,Helvetica,gray30',
        MAP_ANNOT_OFFSET_PRIMARY='2p',
    ):
        fig.basemap(frame=['WSNE', 'xa60'])
        label_parallels(fig, map_annot_font)
    fig.text(position='TL', text='a.', offset='0c/0c', font=f'{letter_font:g}p,Helvetica-Bold,black')


# %% Figure

def figure_synthetic(
    preds: pd.DataFrame,
    trainval: pd.DataFrame,
    mapped: xr.Dataset,
    mapped_truth: xr.Dataset,
    truth: xr.DataArray,
    sie_points: pd.DataFrame,
    out_pdf: str = 'RESULTS_synthetic.pdf',
) -> pygmt.Figure:
    """Seven polar maps on a 4-column grid"""
    # bins start at 85S so 2.5 deg lat bins tile the region exactly (as the CV error figure)
    error_path, cmax = error_map_grid(preds, [-180, 180, -85, -35], stat='median_abs')
    cmax = max(10, 10 * np.ceil(cmax / 10))
    rmse = float(np.sqrt(np.mean(preds[error_col] ** 2)))
    bias_path, bmax = error_map_grid(preds, [-180, 180, -85, -35], stat='median_bias')
    bmax = max(5, 5 * np.ceil(bmax / 5))
    print(f'{len(preds)} predictions: RMSE {rmse:.1f} uatm; cpt 0-{cmax:g} (b), +-{bmax:g} (c)')

    mapped_path = padded_grid(mapped['pco2_ocean_mean'])
    uncertainty = mapped['pco2_ocean_mean_uncertainty']
    uncertainty_path = padded_grid(uncertainty)
    umax = max(0.5, 0.5 * np.ceil(float(uncertainty.quantile(0.98)) / 0.5))
    print(f'interpolation uncertainty: median {float(uncertainty.median()):.2f}, max {float(uncertainty.max()):.2f} uatm; '
          f'cpt 0-{umax:g} (e)')

    # mapping errors, on the mapped cells only: 
    # (f) the field mapped from the model truth - model truth
    # (g) the mapped synthetic estimate - model truth
    mapping_errors = {'f': mapped_truth['pco2_ocean_mean'] - truth, 'g': mapped['pco2_ocean_mean'] - truth}
    error_paths = {k: padded_grid(e) for k, e in mapping_errors.items()}
    dmax = mapping_error_max   # shared cpt (f, g), +-dmax; larger errors take the end colors
    for k, e in mapping_errors.items():
        print(f'mapping error ({k}): {int(e.notnull().sum())} cells, mean {float(e.mean()):.1f}, '
              f'RMSE {float(np.sqrt((e ** 2).mean())):.1f} uatm')
    print(f'cpt +-{dmax:g} (f, g)')
    siz_polygon = sea_ice_zone_polygon(sie_points)

    pygmt.config(
        MAP_FRAME_TYPE='plain',
        FONT_LABEL=f'{cbar_label_font:g}p,Helvetica',
        FONT_ANNOT_PRIMARY=f'{cbar_annot_font:g}p,Helvetica',
        MAP_GRID_PEN_PRIMARY='0.15p,gray75',
        MAP_TICK_PEN_PRIMARY='0.4p,black',
        MAP_FRAME_PEN='0.6p,black',
        MAP_POLAR_CAP='none',
    )
    pco2_text = '@%Helvetica-Oblique%p@%%CO@-2@-'

    fig = pygmt.Figure()
    fig.basemap(region=[0, 1, 0, 1], projection='X0.1c', frame='+n')

    # top row, centered over the four bottom columns
    fig.shift_origin(xshift=f'{map_step / 2}c', yshift=f'{row_step}c')

    # (a) synthetic SOCAT and BGC-Argo sample locations
    plot_location_map(fig, trainval, siz_polygon)

    # (b) MedAE (median |error|) of the synthetic predictions per lat x lon bin
    pygmt.makecpt(cmap='cmocean/amp', series=[0, cmax], background=True)  # bins above cmax get the top color
    fig.shift_origin(xshift=f'{map_step}c')
    plot_polar_map(fig, error_path, siz_polygon, 'b.',
                   cbar_frame=f'xa10f5+lMedAE ({uatm})', cbar_ends='+ef')

    # (c) median bias per lat x lon bin, diverging cpt centered on 0 (as the CV error figure)
    pygmt.makecpt(cmap='cmocean/balance', series=[-bmax, bmax], background=True)
    fig.shift_origin(xshift=f'{map_step}c')
    plot_polar_map(fig, bias_path, siz_polygon, 'c.',
                   cbar_frame=f'xa10f5+lMedian bias ({uatm})', cbar_ends='+e')

    # (d) 10-year mean of the mapped synthetic pCO2
    # bottom row: (d-g)
    pygmt.makecpt(cmap='cmocean/matter', series=pco2_series, background=True)
    fig.shift_origin(xshift=f'{-2.5 * map_step}c', yshift=f'{-row_step}c')
    plot_polar_map(fig, mapped_path, siz_polygon, 'd.',
                   cbar_frame=f'xa20f10+lMean ocean {pco2_text} ({uatm})', cbar_ends='+e',
                   white_fill=True)  # matter cpt

    # (e) uncertainty (1 std) of the mapped 10-year mean
    pygmt.makecpt(cmap='cmocean/amp', series=[0, umax], background=True)
    fig.shift_origin(xshift=f'{map_step}c')
    plot_polar_map(fig, uncertainty_path, siz_polygon, 'e.',
                   cbar_frame=f'xa0.5f0.25+lInterpolation uncertainty, 1@~s@~ ({uatm})', cbar_ends='+ef')

    # (f, g) mapping errors, one diverging cpt centered on 0
    pygmt.makecpt(cmap='cmocean/balance', series=[-dmax, dmax], background=True)
    fig.shift_origin(xshift=f'{map_step}c')
    plot_polar_map(fig, error_paths['f'], siz_polygon, 'f.', cbar_frame='', cbar_ends='',
                   white_fill=True, colorbar=False)  # dark reds/blues near the ice edge hide the grey lines
    fig.shift_origin(xshift=f'{map_step}c')
    plot_polar_map(fig, error_paths['g'], siz_polygon, 'g.',
                   cbar_frame=f'xa10f5+lMapped - model truth {pco2_text} ({uatm})', cbar_ends='+e',
                   white_fill=True, cbar_length=6, cbar_x=-map_step / 2)

    fig.savefig(out_pdf, dpi=600)

    for p in (error_path, bias_path, mapped_path, uncertainty_path, *error_paths.values()):
        p.unlink(missing_ok=True)
    return fig


if __name__ == '__main__':
    main(output_path(output_args(__doc__), out_name))
