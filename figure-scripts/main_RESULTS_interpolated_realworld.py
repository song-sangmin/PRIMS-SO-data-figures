from figure_helper import add_output_args, output_path, data_path

import argparse
import pygmt
import tempfile
from pathlib import Path
import numpy as np
import xarray as xr
import pandas as pd

# Sea ice zone outline reused from the cluster map figure
from si_cluster_maps_variedK import sea_ice_zone_polygon, plot_sea_ice_zone, sie_path, label_parallels
from main_RESULTS_cverror_spatiotemporal import nodata_fill   # light grey map background, as there

mapped_nc = data_path('mapped_results/realworld_mapped_pco2_ocean_2014-2023_1x1_v2_fittednoise.nc')
# mapped_nc = data_path('mapped_results/realworld_mapped_pco2_ocean_2014-2023_1x1_v2_platformnoise.nc')
out_name = 'RESULTS_interpolated_real'   # saved as <savepath>/<out_name>.<filetype>

cpt_series = [340, 420]   # continuous (cmocean cpts can't be resampled to bands)
cpt_name = 'cmocean/matter'

# layout (cm)
mean_map_width = 8
mean_map_xgap = 1.6   # between panels a and b (room for their lon labels)
month_gap = 0.35
mean_map_gap = 2.8    # panels a and b's bottom to the top of panel c (room for a's colorbar)
month_cols = 4
month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
               'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
uatm = '@~m@~atm'

map_region = [-180, 180, -90, -35]


def main(out_pdf: str, ncols: int = month_cols, umax: float | None = None):
    mapped = xr.open_dataset(mapped_nc)
    sie_points = pd.read_csv(sie_path, sep=r'\s+', header=None)
    figure_interpolated_realworld(mapped, sie_points, out_pdf=out_pdf, ncols=ncols, umax=umax)


# %% Grids

def padded_grid(da: xr.DataArray) -> Path:
    """1 deg lat x lon field (cell-center coordinates) saved as netCDF for grdimage"""
    grid = da.rename(longitude='x', latitude='y').transpose('y', 'x')
    dlon = float(grid.x[1] - grid.x[0])
    dlat = float(grid.y[1] - grid.y[0])
    grid = grid.pad(x=1, mode='wrap').pad(y=1, mode='constant', constant_values=np.nan)
    grid = grid.assign_coords(
        x=np.concatenate([[float(da.longitude[0]) - dlon], da.longitude.values, [float(da.longitude[-1]) + dlon]]),
        y=np.concatenate([[float(da.latitude[0]) - dlat], da.latitude.values, [float(da.latitude[-1]) + dlat]]),
    )
    grid_path = Path(tempfile.mkstemp(suffix='_mapped.nc')[1])
    grid.astype('float32').to_netcdf(grid_path)
    return grid_path


# %% Panels

def plot_mean_map(fig: pygmt.Figure, grid_path: Path | None, siz_polygon: np.ndarray,
                  panel_label: str = 'a.',
                  cbar_frame: str = f'xa20f5+lOcean @%Helvetica-Oblique%p@%%CO@-2@- ({uatm})',
                  cbar_ends: str = '+e', white_fill: bool = True) -> None:
    """10-year field and uncertainty"""
    projection = f'S0/-90/{mean_map_width}c'
    
    with pygmt.config(MAP_ANNOT_OBLIQUE='anywhere'):
        fig.basemap(region=map_region, projection=projection, frame=[f'wsne+g{nodata_fill}', 'xa60g30', 'ya10g10'])
    if grid_path is not None:
        fig.grdimage(grid=str(grid_path), region=map_region, projection=projection,
                     cmap=True, interpolation='n', nan_transparent=True, dpi=600)
    plot_sea_ice_zone(fig, siz_polygon, white_fill=white_fill)

    fig.basemap(frame=['xg30', 'yg10'])
    fig.coast(region=map_region, projection=projection, shorelines='0.5p,black', land='gray55')
    with pygmt.config(
        FORMAT_GEO_MAP='dddF',
        MAP_ANNOT_OBLIQUE='anywhere',
        MAP_GRID_PEN_PRIMARY='0.2p,gray30',
        FONT_ANNOT_PRIMARY='10p,Helvetica,gray30',
    ):
        fig.basemap(frame=['WSNE', 'xa60'])
        label_parallels(fig, 10)
    fig.text(position='TL', text=panel_label, offset='0.2c/-0.25c', font='12p,Helvetica-Bold,black')
    if grid_path is None:
        return

    cbar_length = 6
    font_scale = np.sqrt(15 / cbar_length)
    with pygmt.config(FONT_LABEL=f'{10 * font_scale:.1f}p,Helvetica',
                      FONT_ANNOT_PRIMARY=f'{9 * font_scale:.1f}p,Helvetica'):
        fig.colorbar(position=f'JBC+w{cbar_length}c/0.3c+o0c/0.9c+h{cbar_ends}', frame=[cbar_frame])


def plot_monthly_maps(fig: pygmt.Figure, grid_paths: list[Path], siz_polygon: np.ndarray,
                      ncols: int, map_width: float) -> None:
    """(c) Monthly climatology"""
    nrows = len(grid_paths) // ncols
    step = map_width + month_gap
    projection = f'S0/-90/{map_width}c'
    for i, grid_path in enumerate(grid_paths):
        row, col = divmod(i, ncols)
        x, y = col * step, (nrows - 1 - row) * step
        fig.shift_origin(xshift=f'{x}c', yshift=f'{y}c')
        
        with pygmt.config(MAP_ANNOT_OBLIQUE='anywhere', MAP_TICK_LENGTH_PRIMARY='0p'):
            fig.basemap(region=map_region, projection=projection, frame=f'wsne+g{nodata_fill}')
        fig.grdimage(grid=str(grid_path), region=map_region, projection=projection,
                     cmap=True, interpolation='n', nan_transparent=True, dpi=600)
        plot_sea_ice_zone(fig, siz_polygon, white_fill=True)  # matter cpt
        
        with pygmt.config(MAP_TICK_LENGTH_PRIMARY='0p'):
            fig.basemap(frame=['xg30', 'yg10'])
        fig.coast(region=map_region, projection=projection, shorelines='0.3p,black', land='gray55')
        
        fig.text(position='TL', text=month_names[i], justify='TL',
                 offset='0c/0c', font='8p,Helvetica,black', no_clip=True)
        if i == 0:
            fig.text(position='TL', text='c.', justify='TR', offset='-0.15c/0c',
                     font='12p,Helvetica-Bold,black', no_clip=True)
        fig.shift_origin(xshift=f'{-x}c', yshift=f'{-y}c')


# %% Figure

def figure_interpolated_realworld(
    mapped: xr.Dataset,
    sie_points: pd.DataFrame,
    out_pdf: str = 'RESULTS_interpolated_real.pdf',
    ncols: int = month_cols,
    umax: float | None = None,
) -> pygmt.Figure:
    mean_grid = padded_grid(mapped['pco2_ocean_mean'])
    uncertainty = mapped['pco2_ocean_mean_uncertainty']
    uncertainty_grid = padded_grid(uncertainty)
    # panel b cpt: 0 to umax, by default the 98th percentile rounded up to 0.5
    if umax is None:
        umax = max(0.5, 0.5 * np.ceil(float(uncertainty.quantile(0.98)) / 0.5))
    print(f'interpolation uncertainty: median {float(uncertainty.median()):.2f}, max {float(uncertainty.max()):.2f} uatm; '
          f'cpt 0-{umax:g} (b)')
    month_grids = [padded_grid(mapped['pco2_ocean_climatology'].sel(month=m)) for m in range(1, 13)]
    siz_polygon = sea_ice_zone_polygon(sie_points)

    pygmt.config(
        MAP_FRAME_TYPE='plain',
        FONT_LABEL='10p,Helvetica',
        FONT_ANNOT_PRIMARY='9p,Helvetica',
        MAP_GRID_PEN_PRIMARY='0.2p,gray75',
        MAP_TICK_PEN_PRIMARY='0.6p,black',
        MAP_FRAME_PEN='0.8p,black',
        MAP_POLAR_CAP='none',
    )
    pygmt.makecpt(cmap=cpt_name, series=cpt_series, background=True)

    top_width = 2 * mean_map_width + mean_map_xgap
    month_map_width = (top_width - (ncols - 1) * month_gap) / ncols
    nrows = len(month_grids) // ncols
    monthly_height = nrows * month_map_width + (nrows - 1) * month_gap

    fig = pygmt.Figure()

    fig.basemap(region=[0, 1, 0, 1], projection='X0.1c', frame='+n')

    # bottom: (c) the monthly climatology
    plot_monthly_maps(fig, month_grids, siz_polygon, ncols, month_map_width)

    # top row: (a) the 10-year mean and (b) its interpolation uncertainty
    fig.shift_origin(yshift=f'{monthly_height + mean_map_gap}c')
    plot_mean_map(fig, mean_grid, siz_polygon)

    # (b) uncertainty (1 std) of the mapped 10-year mean, as panel e of RESULTS_synthetic;
    # drawn last, as it replaces the shared pCO2 cpt
    pygmt.makecpt(cmap='cmocean/amp', series=[0, umax], background=True)
    fig.shift_origin(xshift=f'{mean_map_width + mean_map_xgap}c')
    plot_mean_map(fig, uncertainty_grid, siz_polygon, panel_label='b.',
                  cbar_frame=f'xa0.5f0.25+lInterpolation uncertainty, 1@~s@~ ({uatm})', cbar_ends='+ef',
                  white_fill=False)

    fig.savefig(out_pdf, dpi=600)

    for p in (mean_grid, uncertainty_grid, *month_grids):
        p.unlink(missing_ok=True)
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--month-cols', type=int, choices=[3, 4], default=month_cols,
                        help=f'panel c: monthly maps per row, 4 (3 rows) or 3 (4 rows); default {month_cols}')
    parser.add_argument('--umax', type=float, default=None,
                        help='panel b colorbar top (uatm); default the 98th percentile rounded up to 0.5. '
                             'Saves to a file name ending in _umax<value>')
    args = add_output_args(parser).parse_args()
    name = out_name + (f'_umax{args.umax:g}' if args.umax is not None else '')
    main(output_path(args, name), args.month_cols, args.umax)
