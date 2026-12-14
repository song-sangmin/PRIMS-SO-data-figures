from figure_helper import output_args, output_path, data_path

import pygmt
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

from si_cluster_maps_variedK import label_parallels

errors_csv = data_path('crossval_results/prims_RFR_pHbias4pK014_max350km_outercvErrors_acc20261112.csv')
out_name = 'RESULTS_cverror_spatiotemporal'   # saved as <savepath>/<out_name>.<filetype>

error_col = 'calibrated_error'   # signed calibrated error, prediction - observation (uatm)
# error magnitude shown on the error map and the profiles: 'rmse' (sqrt(mean(err^2)))
# or 'median_abs' (median |err|, MedAE)
error_stat = 'median_abs'
error_stat_label = {'rmse': 'RMSE', 'median_abs': 'MedAE'}[error_stat]

# panels a-b: map bins; panel c: latitude bins
lat_binsize = 2.5
lon_binsize = 10
min_obs = 5                      # map bins with fewer observations are left blank
lat_profile_binsize = 2
profile_range = [-10, 40]

nodata_fill = 'gray80'   # map background behind bins with fewer than min_obs observations

month_labels = ['J', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D']
line_color = '#3B4CC0'
uatm = '@~m@~atm'


def main(out_pdf: str):
    figure_cverror_spatiotemporal(load_errors(), out_pdf=out_pdf)


def load_errors(path: str = errors_csv) -> pd.DataFrame:
    """Outer-CV errors north of 70S, longitudes -180..180."""
    errors = pd.read_csv(path)
    errors['longitude'] = ((errors['longitude'] + 180) % 360) - 180
    return errors[errors.latitude > -70]


# %% Binning
def median_abs_error(err: pd.Series) -> float:
    """Root-median-square error: sqrt(median(err^2)) == median(|err|)."""
    return float(np.median(np.sqrt(err.to_numpy() ** 2)))


def binned_error_stats(df: pd.DataFrame, by: pd.Series) -> pd.DataFrame:
    """RMSE, median |error| with its IQR, median signed error, and count per group."""
    grouped = df.groupby(by, observed=True)[error_col]
    return pd.DataFrame({
        'rmse': grouped.apply(lambda e: float(np.sqrt(np.mean(e.to_numpy() ** 2)))),
        'median_abs': grouped.apply(median_abs_error),
        'q25_abs': grouped.apply(lambda e: e.abs().quantile(0.25)),
        'q75_abs': grouped.apply(lambda e: e.abs().quantile(0.75)),
        'median_bias': grouped.median(),
        'n': grouped.size(),
    })


def error_map_grid(df: pd.DataFrame, region: list, stat: str = error_stat) -> tuple[Path, float]:
    """
    Save ``binned_error_stats`` on a lon x lat grid of cell centers as netCDF.
    """
    west, east, south, north = region
    lon_edges = np.arange(west, east + lon_binsize, lon_binsize)
    lat_edges = np.arange(south, north + lat_binsize, lat_binsize)

    lon_bin = pd.cut(df['longitude'], lon_edges, right=False, labels=False)
    lat_bin = pd.cut(df['latitude'], lat_edges, right=False, labels=False)
    stats = binned_error_stats(df, [lat_bin, lon_bin])
    stats = stats[stats['n'] >= min_obs]

    values = np.full((len(lat_edges) - 1, len(lon_edges) - 1), np.nan)
    rows, cols = zip(*stats.index)
    values[np.array(rows, dtype=int), np.array(cols, dtype=int)] = stats[stat].to_numpy()

    grid = xr.DataArray(
        values,
        dims=('y', 'x'),
        coords={'y': lat_edges[:-1] + lat_binsize / 2,
                'x': lon_edges[:-1] + lon_binsize / 2},
    )
    grid = grid.pad(x=1, mode='wrap').pad(y=1, mode='edge')
    grid = grid.assign_coords(
        x=np.arange(west - lon_binsize / 2, east + lon_binsize, lon_binsize),
        y=np.arange(south - lat_binsize / 2, north + lat_binsize, lat_binsize),
    )

    grid_path = Path(tempfile.mkstemp(suffix='_cverror.nc')[1])
    grid.to_netcdf(grid_path)
    return grid_path, float(np.nanpercentile(np.abs(values), 95))


# %% Figure

def plot_error_map(
    fig: pygmt.Figure,
    grid_path: Path,
    region: list,
    projection: str,
    panel_label: str,
    cbar_frame: str,
    cbar_ends: str,
    white_parallels: tuple = (),
) -> None:
    """Single binned-error polar map"""
    with pygmt.config(MAP_ANNOT_OBLIQUE='anywhere'):
        fig.basemap(region=region, projection=projection, frame=[f'wsne+g{nodata_fill}', 'xa60g30', 'ya10g10'])
    fig.grdimage(grid=str(grid_path), region=region, projection=projection,
                 cmap=True, interpolation='n', nan_transparent=True, dpi=600)
    
    fig.basemap(frame=['xg30', 'yg10'])  # meridians every 30 deg, parallels every 10 deg
    for lat in white_parallels:
        fig.plot(x=np.linspace(-180, 180, 721), y=np.full(721, lat), pen='0.8p,white')
    fig.coast(region=region, projection=projection, shorelines='0.5p,black', land='gray55')
    with pygmt.config(
        FORMAT_GEO_MAP='dddF',
        MAP_ANNOT_OBLIQUE='anywhere',
        MAP_GRID_PEN_PRIMARY='0.2p,gray30',
        FONT_ANNOT_PRIMARY='10p,Helvetica,gray30',
    ):
        fig.basemap(frame=['WSNE', 'xa60'])
        label_parallels(fig, 10)
    fig.text(position='TL', text=panel_label, offset='0.2c/-0.25c', font='12p,Helvetica-Bold,black')
    cbar_length = 6
    font_scale = np.sqrt(15 / cbar_length)
    with pygmt.config(FONT_LABEL=f'{10 * font_scale:.1f}p,Helvetica',
                      FONT_ANNOT_PRIMARY=f'{9 * font_scale:.1f}p,Helvetica'):
        fig.colorbar(position=f'JBC+w{cbar_length}c/0.3c+o0c/0.9c+h{cbar_ends}', frame=[cbar_frame])


def plot_error_profile(
    fig: pygmt.Figure,
    coord: np.ndarray,
    stats: pd.DataFrame,
    coord_is_y: bool,
    legend: bool = False,
) -> None:
    """Plot profile of median error with IQR band, either by latitude or by month."""
    def xy(c, v):
        return (v, c) if coord_is_y else (c, v)

    band_x, band_y = xy(np.concatenate([coord, coord[::-1]]),
                        np.concatenate([stats['q25_abs'], stats['q75_abs'][::-1]]))
    fig.plot(x=band_x, y=band_y, fill=line_color, transparency=80, close=True)

    zero_x, zero_y = xy(coord[[0, -1]], [0, 0])
    fig.plot(x=zero_x, y=zero_y, pen='0.4p,gray50')

    x, y = xy(coord, stats['median_bias'])
    fig.plot(x=x, y=y, pen=f'1p,{line_color},dotted', label='Median bias' if legend else None)
    fig.plot(x=x, y=y, style='c0.1c', fill=line_color)
    x, y = xy(coord, stats[error_stat])
    fig.plot(x=x, y=y, pen=f'1.4p,{line_color}', label=error_stat_label if legend else None)
    fig.plot(x=x, y=y, style='c0.1c', fill=line_color)


def plot_spatiotemporal_panels(fig: pygmt.Figure, errors: pd.DataFrame,
                               labels: tuple[str, str, str, str] = ('a.', 'b.', 'c.', 'd.'),
                               white_parallels: tuple = ()) -> None:
    """Four panels"""
    # map region ends at the data's northern edge (35S); bins start at 85S
    # so 2 deg lat bins tile it exactly (southernmost obs ~78S)
    map_region = [-180, 180, -90, -35]
    grid_region = [-180, 180, -85, -35]
    projection = 'S0/-90/8c'

    grid_path, cmax = error_map_grid(errors, grid_region, stat=error_stat)
    cmax = max(10, 10 * np.ceil(cmax / 10))
    bias_grid_path, bmax = error_map_grid(errors, grid_region, stat='median_bias')
    bmax = max(5, 5 * np.ceil(bmax / 5))

    lat_edges = np.arange(-80, -35 + lat_profile_binsize, lat_profile_binsize)
    lat_stats = binned_error_stats(
        errors, pd.cut(errors['latitude'], lat_edges, right=False, labels=False))
    lat_centers = lat_edges[:-1][lat_stats.index.to_numpy(dtype=int)] + lat_profile_binsize / 2

    month_stats = binned_error_stats(errors, errors['month']).reindex(range(1, 13))
    months = month_stats.index.to_numpy(dtype=float)

    bias_min, profile_max = profile_range

    # (a) map of median |error|
    pygmt.makecpt(cmap='cmocean/amp', series=[0, cmax], background=True)  # bins above cmax get the top color, not white
    plot_error_map(fig, grid_path, map_region, projection, labels[0],
                   cbar_frame=f'xa10f5+l{error_stat_label} ({uatm})', cbar_ends='+ef', white_parallels=white_parallels)

    # (b) map of median bias per lat x lon bin
    pygmt.makecpt(cmap='cmocean/balance', series=[-bmax, bmax], background=True)
    fig.shift_origin(xshift='9.8c')
    plot_error_map(fig, bias_grid_path, map_region, projection, labels[1],
                   cbar_frame=f'xa10f5+lMedian bias ({uatm})', cbar_ends='+e', white_parallels=white_parallels)

    # (c) median error by latitude, latitude on the y axis to read against the map
    lat_axis_path = Path(tempfile.mkstemp(suffix='_lataxis.txt')[1])
    lat_axis_path.write_text(''.join(f'{lat} ag {-lat}@.S\n' for lat in range(-70, -35, 10)))
    # second row: back under panel a, below the map colorbars
    fig.shift_origin(xshift='-8.5c', yshift='-8.8c')
    fig.basemap(region=[bias_min, profile_max, -70, -35], projection='X6.5c/6c',
                frame=['WSrt', f'xa10f5g10+l{error_stat_label} ({uatm})', f'yc{lat_axis_path}+lLatitude'])
    plot_error_profile(fig, lat_centers, lat_stats, coord_is_y=True)
    fig.text(position='TL', text=labels[2], offset='0.15c/-0.2c', font='12p,Helvetica-Bold,black')

    # (d) seasonal cycle of median error
    month_annot_path = Path(tempfile.mkstemp(suffix='_monthannot.txt')[1])
    month_annot_path.write_text(''.join(f'{m} a {lab}\n' for m, lab in enumerate(month_labels, 1)))
    fig.shift_origin(xshift='9.3c')
    fig.basemap(region=[0.5, 12.5, bias_min, profile_max], projection='X7.2c/6c',
                frame=['WSrt', f'xc{month_annot_path}+lMonth', f'ya10f5g10+l{error_stat_label} ({uatm})'])
    plot_error_profile(fig, months, month_stats, coord_is_y=False, legend=True)
    fig.text(position='TL', text=labels[3], offset='0.15c/-0.2c', font='12p,Helvetica-Bold,black')
    with pygmt.config(FONT_ANNOT_PRIMARY='8p,Helvetica'):
        fig.legend(position='JTR+jTR+o0.1c', box=False)
    fig.shift_origin(xshift='-10.6c', yshift='8.8c')   # back to the first map

    for p in (grid_path, bias_grid_path, lat_axis_path, month_annot_path):
        p.unlink(missing_ok=True)


def figure_cverror_spatiotemporal(
    errors: pd.DataFrame,
    out_pdf: str = 'RESULTS_cverror_spatiotemporal.pdf',
) -> pygmt.Figure:
    pygmt.config(
        MAP_FRAME_TYPE='plain',
        FONT_LABEL='10p,Helvetica',
        FONT_ANNOT_PRIMARY='9p,Helvetica',
        MAP_GRID_PEN_PRIMARY='0.2p,gray75',
        MAP_TICK_PEN_PRIMARY='0.6p,black',
        MAP_FRAME_PEN='0.8p,black',
    )

    fig = pygmt.Figure()
    plot_spatiotemporal_panels(fig, errors)
    fig.savefig(out_pdf, dpi=600)
    return fig


if __name__ == '__main__':
    main(output_path(output_args(__doc__), out_name))
