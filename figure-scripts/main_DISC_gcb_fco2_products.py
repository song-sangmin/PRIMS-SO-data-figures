"""
GCB products are ``*dataprod_<ALGORITHM>_<yearstart>-<yearend>[_v2].nc``
from https://zenodo.org/records/21223061

PRSM pCO2 product converted to fCO2 using 2014-2023 mean ERA5 SST.

Options: 
``--no-profiles`` leaves a and b out.
``--season``
``--difference`` sets GCB plots as PRSIM-algorithm, set``--dmax``.
``--min-months`` masks cells with fewer valid months

Usage:
    python main_DISC_gcb_fco2_products.py
    python main_DISC_gcb_fco2_products.py --years 2014 2023 --vmin 320 --vmax 420 --min-months 120
    python main_DISC_gcb_fco2_products.py --season winter --difference --dmax 30
    python main_DISC_gcb_fco2_products.py --difference --dmax 30
"""
import argparse
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pygmt
import PyCO2SYS as pyco2
import xarray as xr
from scipy.spatial import cKDTree

from figure_helper import add_output_args, output_path, data_path
from main_RESULTS_interpolated_realworld import mapped_nc
from si_cluster_maps_variedK import plot_sea_ice_zone, label_parallels

default_data_dir = data_path('globalcarbonbudget')
sie_path = data_path('SIZ.dat')
out_name = 'DATA_gcb_fco2_products_{y0}-{y1}{suffix}'   # saved as <savepath>/<out_name>.<filetype>
# fCO2 in GMT text: italic f (Helvetica-Oblique), subscript 2
fco2_text = '@%Helvetica-Oblique%f@%%CO@-2@-'
file_pattern = re.compile(r'dataprod_(?P<algorithm>.+?)_(?P<start>\d{4})-(?P<end>\d{4})(?:_v\d+)?\.nc$')
max_latitude = -35

# panel a: PRIMS 
mapped_title = 'PRIMS'
mapped_years = [2014, 2023]
sst_source = 'era5'
era5_sst_nc = data_path('additional/era5_sst_monthly_2014-2023_1x1.nc')
argo_sst_parquet = data_path('regression_inputs/P2_coreArgo_application_2014-2023.parquet')

# austral seasons for --season: (months, label)
seasons = {
    'summer': ([12, 1, 2], 'DJF'),
    'autumn': ([3, 4, 5], 'MAM'),
    'winter': ([6, 7, 8], 'JJA'),
    'spring': ([9, 10, 11], 'SON'),
}

map_width = 4.2   # cm, each polar map
profile_a_width, profile_b_x, profile_b_width, profile_height = 7, 9.6, 11, 5
profile_x_offset = 1.1
profile_letter_x = -(profile_x_offset + 0.1)
profile_gap = 2.6
# line colors of the GCB products in a and b (PRIMS is black)
product_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
                  '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
annot_font = 7   # pt, lon/lat labels on the maps
gcb_mean_color = 'gray40'
gcb_mean_pen = f'1.5p,{gcb_mean_color},6_3:0p'   # dashed grey: mean of the GCB products in a and b
uatm = '@~m@~atm'


def find_products(data_dir):
    products = {}
    for path in sorted(Path(data_dir).glob('*dataprod_*.nc')):
        match = file_pattern.search(path.name)
        if match and not path.name.startswith('._'):  # skip macOS AppleDouble files
            products[match['algorithm']] = path
    return products


def decadal_mean(path, years, min_months, months=None):
    """Mean over the monthly maps in ``years``, or only those in ``months`` (e.g. [6, 7, 8])."""
    with xr.open_dataset(path) as ds:
        sfco2 = ds['sfco2'].sel(time=slice(str(years[0]), str(years[1])), lat=slice(-90, max_latitude))
        if months is not None:
            sfco2 = sfco2.sel(time=sfco2.time.dt.month.isin(months))
        sfco2 = sfco2.load()
        area = ds['area'].sel(lat=slice(-90, max_latitude)).load()
    n_months = sfco2.notnull().sum('time')
    mean = sfco2.mean('time').where(n_months >= max(min_months, 1))
    mean.attrs = {'units': 'uatm', 'long_name': f'mean sfco2 {years[0]}-{years[1]}'}
    return mean, area, n_months, sfco2.time.size


def monthly_climatology(path, years):
    """Mean of each calendar month over ``years`` (month x lat x lon), south of max_latitude."""
    with xr.open_dataset(path) as ds:
        sfco2 = ds['sfco2'].sel(time=slice(str(years[0]), str(years[1])), lat=slice(-90, max_latitude)).load()
    return sfco2.groupby('time.month').mean('time')


def profile_means(products, years, months=None):
    """Zonal mean fCO2 by latitude and cos(lat)-weighted mean fCO2 by month
    For common cells only
    """
    # the PRSMO climatology as fCO2, one month at a time (each at that month's SST)
    month_index = pd.Index(range(1, 13), name='month')
    clims = {mapped_title: xr.concat([mapped_fco2_mean([m]).isel(lat=slice(1, None)) for m in month_index],
                                     month_index)}
    grid = clims[mapped_title].isel(month=0, drop=True)
    for alg, path in products.items():
        clim = monthly_climatology(path, years)
        clims[alg] = xr.concat([on_mapped_grid(clim.sel(month=m), grid) for m in month_index], month_index)

    common = np.logical_and.reduce([c.notnull().all('month') for c in clims.values()])
    common = xr.DataArray(common, coords=grid.coords, dims=grid.dims)
    print(f'{int(common.sum())} common cells for the zonal and seasonal means')
    weights = np.cos(np.radians(grid.lat)).broadcast_like(grid).where(common, 0)
    zonal = {alg: c.sel(month=months or list(month_index)).where(common).mean(['month', 'lon'])
             for alg, c in clims.items()}
    seasonal = {alg: c.where(common).weighted(weights).mean(['lat', 'lon']) for alg, c in clims.items()}
    return zonal, seasonal


def fill_nearest(grid):
    """Fill NaN cells of a lat x lon grid with the nearest valid cell's value."""
    valid = grid.to_series().dropna()
    yy, xx = np.meshgrid(grid.lat.values, grid.lon.values, indexing='ij')
    # nearest on the sphere (unit vectors), so it works across the dateline
    def xyz(la, lo):
        la, lo = np.radians(la), np.radians(lo)
        return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    tree = cKDTree(xyz(valid.index.get_level_values('lat'), valid.index.get_level_values('lon')))
    nearest = tree.query(xyz(yy.ravel(), xx.ravel()))[1]
    return grid.copy(data=valid.to_numpy()[nearest].reshape(yy.shape))


def era5_sst_grid(lat, lon, months=None):
    """2014-2023 mean ERA5 SST (degC) at the mapped grid points 
    Land cells take the nearest ocean cell's value (45 coastal cells)"""
    with xr.open_dataset(era5_sst_nc) as ds:
        sst = ds['sst'].sel(valid_time=slice(f'{mapped_years[0]}', f'{mapped_years[1]}'))
        if months is not None:
            sst = sst.sel(valid_time=sst.valid_time.dt.month.isin(months))
        sst = (sst.mean('valid_time') - 273.15).load()
    sst = sst.rename(latitude='lat', longitude='lon').drop_vars(['number', 'expver'], errors='ignore')
    return fill_nearest(sst.sortby('lat').reindex(lat=lat, lon=lon))


def mean_sst_grid(lat, lon, months=None):
    """2014-2023 mean SST on the mapped 1 deg grid from core-Argo profiles"""
    argo = pd.read_parquet(argo_sst_parquet, columns=['latitude', 'longitude', 'month', 'sst'])
    if months is not None:
        argo = argo[argo['month'].isin(months)]
    argo['lat'] = argo['latitude'].round()
    argo['lon'] = ((argo['longitude'].round() + 180) % 360) - 180
    binned = argo.groupby(['lat', 'lon'])['sst'].mean()

    return fill_nearest(binned.to_xarray().reindex(lat=lat, lon=lon))


def mapped_fco2_mean(months=None):
    """10-year mean of the mapped pCO2 as fCO2 (uatm), on cell centres 
    With ``months``, the mean of those months of the climatology, weighted by the number
    of 10-day fields in each month, converted at the SST of those months.

    Inverse of the SOCAT fCO2 -> pCO2 step in PKG-argo-clare 
    (add_socat_pco2:pyco2.sys at the in situ SST, 1 atm),
    Applied to each cell at its mean SST (ERA5, or core-Argo; sst_source) 
    """
    with xr.open_dataset(mapped_nc) as ds:
        if months is None:
            pco2 = ds['pco2_ocean_mean']
        else:
            clim = ds['pco2_ocean_climatology'].sel(month=months)
            pco2 = clim.weighted(ds['n_maptimes'].sel(month=months)).mean('month')
            pco2 = pco2.where(clim.notnull().all('month'))
        pco2 = pco2.rename(latitude='lat', longitude='lon').load()
    sst_grid = era5_sst_grid if sst_source == 'era5' else mean_sst_grid
    sst = sst_grid(pco2.lat.values, pco2.lon.values, months)

    fco2 = pco2.copy(data=pyco2.sys(par1=pco2.values, par1_type=4, temperature=sst.values, pressure=0)['fCO2'])
    # NaN row below the southern edge, so to_gmt_grid's edge padding doesn't extend the map past 70S
    fco2 = fco2.reindex(lat=np.concatenate([[fco2.lat.values[0] - 1], fco2.lat.values]))
    fco2.attrs = {'units': 'uatm', 'long_name': 'mean fco2 2014-2023, mapped'}
    return fco2


def on_mapped_grid(product, mapped):
    """A product's mean (cell centres on half degrees) at the mapped grid points (whole degrees).

    Each mapped point is the shared corner of four product cells; its value is the mean of
    those four, skipping NaN cells (as truth_mean_on_mapped_grid in main_RESULTS_synthetic).
    The products are loaded to 35.5S, so the northern edge row (35S) uses its two southern cells.
    """
    product = product.assign_coords(lon=((product.lon + 180) % 360) - 180).sortby('lon')
    lat, lon = mapped.lat.values, mapped.lon.values
    # cells on either side of each point: lat +-0.5; lon +-0.5, wrapped across the dateline
    cells = product.reindex(lat=np.append(lat - 0.5, lat[-1] + 0.5), lon=lon + 0.5,
                            method='nearest', tolerance=0.01)
    cells = xr.concat([cells.isel(lon=-1), cells], 'lon').values   # prepend 179.5 as -180.5
    corners = np.stack([cells[:-1, :-1], cells[:-1, 1:], cells[1:, :-1], cells[1:, 1:]])
    with np.errstate(invalid='ignore'):
        mean = np.nanmean(corners, axis=0)
    return xr.DataArray(mean, coords={'lat': lat, 'lon': lon}, dims=('lat', 'lon'))


def summarize_differences(diffs):
    """Area-weighted (cos lat) mean and RMS of CRUSOE - product over the cells both cover."""
    rows = {}
    for alg, diff in diffs.items():
        w = np.cos(np.radians(diff.lat)).broadcast_like(diff).where(diff.notnull())
        rows[alg] = {
            'cells': int(diff.notnull().sum()),
            'area_weighted_mean': float((diff * w).sum() / w.sum()),
            'area_weighted_rms': float(np.sqrt((diff ** 2 * w).sum() / w.sum())),
            'p5': float(diff.quantile(0.05)), 'p95': float(diff.quantile(0.95)),
        }
    return pd.DataFrame(rows).T


def to_gmt_grid(da):
    """Grid of cell centers in -180..180 longitude, saved as netCDF.
    Nearest-neighbor resampling in grdimage leaves no NaN seams
    """
    grid = da.assign_coords(lon=((da.lon + 180) % 360) - 180).sortby('lon')
    grid = grid.rename({'lon': 'x', 'lat': 'y'}).transpose('y', 'x').astype('float32')
    dx, dy = float(grid.x[1] - grid.x[0]), float(grid.y[1] - grid.y[0])
    x, y = grid.x.to_numpy(), grid.y.to_numpy()
    grid = grid.pad(x=1, mode='wrap').pad(y=1, mode='edge')
    grid = grid.assign_coords(x=np.concatenate([[x[0] - dx], x, [x[-1] + dx]]),
                              y=np.concatenate([[y[0] - dy], y, [y[-1] + dy]]))
    grid.attrs = {}
    grid_path = Path(tempfile.mkstemp(suffix='_sfco2.nc')[1])
    grid.to_netcdf(grid_path)
    return grid_path


def summarize(means, areas, n_months, n_times, vmin):
    rows = {}
    for alg, mean in means.items():
        w = areas[alg].where(mean.notnull())
        rows[alg] = {
            'months_in_period': n_times[alg],
            'cells': int(mean.notnull().sum()),
            'cells_partial_record': int(((n_months[alg] > 0) & (n_months[alg] < n_times[alg])).sum()),
            f'cells_below_{vmin:g}': int((mean < vmin).sum()),
            'area_weighted_mean': float((mean * w).sum() / w.sum()),
            'min': float(mean.min()), 'max': float(mean.max()),
        }
    return pd.DataFrame(rows).T


def sea_ice_zone_polygon(sie_points: pd.DataFrame) -> np.ndarray:
    """Coordinates of the sea-ice zone polygon
    """
    lonlat = sie_points.iloc[:, :2].to_numpy()
    jump = np.argmax(np.abs(np.diff(lonlat[:, 0]))) + 1
    lonlat = np.roll(lonlat, -jump, axis=0)
    start_lon, end_lon = lonlat[0, 0], lonlat[-1, 0]
    return np.vstack([lonlat, [[end_lon, -90], [start_lon, -90]]])


def plot_sfco2_map(fig, grid_path, region, projection, panel_label, title, siz_polygon,
                   cmap=True):
    """fCO2 polar map"""
    # MAP_ANNOT_OBLIQUE is set on every map: leaving a config block restores GMT's
    # default (with tick_extend), which lengthens ticks on later maps (figures/common_plot_fixes.md)
    with pygmt.config(MAP_ANNOT_OBLIQUE='anywhere'):
        fig.basemap(region=region, projection=projection, frame=['wsne', 'xa60g30', 'ya10g10'])
    fig.grdimage(grid=str(grid_path), region=region, projection=projection,
                 cmap=cmap, interpolation='n', nan_transparent=True, dpi=600)
    plot_sea_ice_zone(fig, siz_polygon, white_fill=True)  # matter cpt
    # gridlines, then the land over them, then the frame and labels
    fig.basemap(frame=['xg30', 'yg10'])  # meridians every 30 deg, parallels every 10 deg
    fig.coast(region=region, projection=projection, shorelines='0.5p,black', land='gray55')
    with pygmt.config(
        FORMAT_GEO_MAP='dddF',
        MAP_ANNOT_OBLIQUE='anywhere',
        MAP_GRID_PEN_PRIMARY='0.2p,gray30',
        FONT_ANNOT_PRIMARY=f'{annot_font}p,Helvetica,gray30',
    ):
        fig.basemap(frame=['WSNE', 'xa60'])
        label_parallels(fig, annot_font)
    fig.text(position='TL', text=panel_label, offset='-0.1c/0.1c', no_clip=True,
             font='10p,Helvetica-Bold,black')
    fig.text(position='TC', text=title, offset='0c/0.85c', no_clip=True, font='9p,Helvetica-Bold,black')


def axis_range(curves, step=5):
    """Data range of the curves, widened to multiples of ``step``."""
    values = np.concatenate([c.to_numpy() for c in curves])
    return [step * np.floor(np.nanmin(values) / step), step * np.ceil(np.nanmax(values) / step)]


def plot_profiles(fig, zonal, seasonal, season_label=''):
    """(a) zonal mean fCO2 by latitude and (b) mean fCO2 by month, by product
    """
    # the products, then their mean (dashed grey), then PRIMS on top
    products = [alg for alg in zonal if alg != mapped_title]
    def pen(alg, i):
        return '2p,black' if alg == mapped_title else f'1p,{product_colors[i % len(product_colors)]}'
    def gcb_mean(curves):
        """Mean of the GCB products' curves (PRIMS excluded)."""
        return np.mean([curves[alg].to_numpy() for alg in products], axis=0)
    gcb_mean_label = f'GCB mean ({len(products)} products)'

    lat_axis_path = Path(tempfile.mkstemp(suffix='_lataxis.txt')[1])
    lat_axis_path.write_text(''.join(f'{lat} ag {-lat}@.S\n' for lat in range(-70, -30, 10)))
    month_axis_path = Path(tempfile.mkstemp(suffix='_monthaxis.txt')[1])
    month_axis_path.write_text(''.join(f'{m} a {lab}\n' for m, lab in enumerate('JFMAMJJASOND', start=1)))

    # (a) zonal mean by latitude; an invisible frame at the origin first, as GMT misplaces
    # the page (cropping the figure) when the first command of a figure is an origin shift
    fig.basemap(region=[0, 1, 0, 1], projection='X0.1c', frame='+n')
    fig.shift_origin(xshift=f'{profile_x_offset}c')
    lat = next(iter(zonal.values())).lat.to_numpy()
    zonal_label = f'Zonal mean {season_label + " " if season_label else ""}{fco2_text} ({uatm})'
    fig.basemap(region=[*axis_range(zonal.values()), lat.min(), max_latitude],
                projection=f'X{profile_a_width}c/{profile_height}c',
                frame=['WSrt', f'xa10f5g10+l{zonal_label}', f'yc{lat_axis_path}+lLatitude'])
    for i, alg in enumerate(products):
        fig.plot(x=zonal[alg].to_numpy(), y=lat, pen=pen(alg, i))
    fig.plot(x=gcb_mean(zonal), y=lat, pen=gcb_mean_pen)
    fig.plot(x=zonal[mapped_title].to_numpy(), y=lat, pen=pen(mapped_title, 0))
    fig.text(position='TL', text='a.', offset=f'{profile_letter_x}c/0.1c', justify='BL', no_clip=True,
             font='10p,Helvetica-Bold,black')

    # (b) seasonal cycle, with the legend for both panels
    fig.shift_origin(xshift=f'{profile_b_x}c')
    fig.basemap(region=[0.5, 12.5, *axis_range(seasonal.values())],
                projection=f'X{profile_b_width}c/{profile_height}c',
                frame=['WSrt', f'xc{month_axis_path}+lMonth', f'ya5f1g5+lMean {fco2_text} ({uatm})'])
    months = np.arange(1, 13)
    def monthly_line(y, line_pen, dot_color, dot_size, label):
        fig.plot(x=months, y=y, pen=line_pen, label=label)
        fig.plot(x=months, y=y, style=f'c{dot_size}c', fill=dot_color)   # dots: monthly means
    for i, alg in enumerate(products):
        monthly_line(seasonal[alg].to_numpy(), pen(alg, i), product_colors[i % len(product_colors)], 0.08, alg)
    monthly_line(gcb_mean(seasonal), gcb_mean_pen, gcb_mean_color, 0.06, gcb_mean_label)
    monthly_line(seasonal[mapped_title].to_numpy(), pen(mapped_title, 0), 'black', 0.13, mapped_title)
    fig.text(position='TL', text='b.', offset=f'{profile_letter_x}c/0.1c', justify='BL', no_clip=True,
             font='10p,Helvetica-Bold,black')
    with pygmt.config(FONT_ANNOT_PRIMARY='8p,Helvetica'):
        fig.legend(position='JMR+jML+o0.4c/0c', box=False)
    fig.shift_origin(xshift=f'{-(profile_b_x + profile_x_offset)}c')

    for p in (lat_axis_path, month_axis_path):
        p.unlink(missing_ok=True)


def plot_panels(means, years, out, vmin, vmax, ncols=5, season_label='', dmax=None, profiles=None):
    """Plot polar maps for each fCO2 product"""
    region = [-180, 180, -90, max_latitude]
    projection = f'S0/-90/{map_width}c'
    dx, dy = map_width + 0.9, map_width + 1.9  # panel spacing, room for the lon labels and titles

    pygmt.config(
        MAP_FRAME_TYPE='plain',
        FONT_LABEL='10p,Helvetica',
        FONT_ANNOT_PRIMARY='9p,Helvetica',
        MAP_GRID_PEN_PRIMARY='0.2p,gray75',
        MAP_TICK_PEN_PRIMARY='0.6p,black',
        MAP_FRAME_PEN='0.8p,black',
    )
    fig = pygmt.Figure()
    first = 0   # index of the first map's panel letter
    if profiles is not None:
        plot_profiles(fig, *profiles, season_label=season_label)
        fig.shift_origin(yshift=f'{-(map_width + profile_gap)}c')   # down to the first map row
        first = 2
    def letter(i):
        return chr(ord('a') + first + i)
    # out-of-range cells get the end colors
    fco2_cpt = Path(tempfile.mkstemp(suffix='_fco2.cpt')[1])
    pygmt.makecpt(cmap='cmocean/matter', series=[vmin, vmax], background=True, output=str(fco2_cpt))
    diff_cpt = Path(tempfile.mkstemp(suffix='_diff.cpt')[1])
    if dmax is not None:
        pygmt.makecpt(cmap='cmocean/balance', series=[-dmax, dmax], background=True, output=str(diff_cpt))

    siz_polygon = sea_ice_zone_polygon(pd.read_csv(sie_path, sep=r'\s+', header=None))
    grid_paths = []

    for i, (alg, mean) in enumerate(means.items()):
        row, col = divmod(i, ncols)
        if i > 0:  # move to this panel's position relative to the previous one
            prev_row, prev_col = divmod(i - 1, ncols)
            fig.shift_origin(xshift=f'{(col - prev_col) * dx}c', yshift=f'{-(row - prev_row) * dy}c')
        grid_paths.append(to_gmt_grid(mean))
        is_diff = dmax is not None and i > 0
        plot_sfco2_map(fig, grid_paths[-1], region, projection,
                       f'{letter(i)}.', alg, siz_polygon,
                       cmap=str(diff_cpt if is_diff else fco2_cpt))

    fco2_label = f'Mean {season_label + " " if season_label else ""}{fco2_text} {years[0]}-{years[1]} ({uatm})'
    fco2_annot = 10 if vmax - vmin <= 50 else 20
    full_rows = not len(means) % ncols
    if dmax is not None:
        cbar_length = 1.6 * map_width
        font_scale = np.sqrt(15 / cbar_length)
        last_col = (len(means) - 1) % ncols
        with pygmt.config(FONT_LABEL=f'{10 * font_scale:.1f}p,Helvetica',
                          FONT_ANNOT_PRIMARY=f'{9 * font_scale:.1f}p,Helvetica'):
            fig.shift_origin(xshift=f'{(0.5 - last_col) * dx}c')   # between columns 1 and 2
            fig.colorbar(cmap=str(fco2_cpt), position=f'JBC+w{cbar_length}c/0.3c+o0c/0.9c+h+e',
                         frame=[f'xa{fco2_annot}f{fco2_annot / 2:g}+l{letter(0)}. {fco2_label}'])
            fig.shift_origin(xshift=f'{(ncols - 2) * dx}c')         # between the last two columns
            fig.colorbar(cmap=str(diff_cpt), position=f'JBC+w{cbar_length}c/0.3c+o0c/0.9c+h+e',
                         frame=[f'xa10f5+l{letter(1)}-{letter(len(means) - 1)}. '
                                f'{next(iter(means))} - product {fco2_text} ({uatm})'])
    else:
        cbar_length = 2 * map_width if full_rows else map_width
        font_scale = np.sqrt(15 / cbar_length)
        if not full_rows:
            fig.shift_origin(xshift=f'{dx}c')
            position = f'jMC+w{cbar_length}c/0.3c+h+e'
        else:
            fig.shift_origin(xshift=f'{-(ncols - 1) / 2 * dx}c')
            position = f'JBC+w{cbar_length}c/0.3c+o0c/0.9c+h+e'
        with pygmt.config(FONT_LABEL=f'{10 * font_scale:.1f}p,Helvetica',
                          FONT_ANNOT_PRIMARY=f'{9 * font_scale:.1f}p,Helvetica'):
            fig.colorbar(cmap=str(fco2_cpt), position=position,
                         frame=[f'xa{fco2_annot}f{fco2_annot / 2:g}+l{fco2_label}'])

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=600)
    for p in (*grid_paths, fco2_cpt, diff_cpt):
        p.unlink(missing_ok=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', default=default_data_dir)
    parser.add_argument('--years', nargs=2, type=int, default=[2014, 2023])
    parser.add_argument('--vmin', type=float, default=None,
                        help='fCO2 cpt minimum (default 320; 350 with --difference)')
    parser.add_argument('--vmax', type=float, default=None,
                        help='fCO2 cpt maximum (default 420; 400 with --difference)')
    parser.add_argument('--min-months', type=int, default=1,
                        help='mask cells with fewer valid months in the period (default 1, no masking)')
    parser.add_argument('--season', choices=seasons, default=None,
                        help='only the months of one austral season (e.g. winter = Jun-Aug); '
                             'saves to a file name ending in _<season>')
    parser.add_argument('--difference', action='store_true',
                        help=f'the maps after the {mapped_title} map as {mapped_title} minus each product; '
                             'saves to a file name ending in _diff')
    parser.add_argument('--dmax', type=float, default=30,
                        help='difference cpt range, +-dmax uatm (default 30)')
    parser.add_argument('--no-profiles', action='store_true',
                        help=f'leave out panels a and b (zonal and seasonal means of {mapped_title} and the products)')
    parser.add_argument('--out', default=None,
                        help='output figure (.png or .pdf), overriding --savepath and -filetype')
    args = add_output_args(parser).parse_args()
    # all products share the fCO2 cpt by default; with --difference it is panel a's alone,
    # so it is narrowed to the CRUSOE mean (2nd-98th percentile 362-398 uatm)
    default_range = (350, 400) if args.difference else (320, 420)
    args.vmin = default_range[0] if args.vmin is None else args.vmin
    args.vmax = default_range[1] if args.vmax is None else args.vmax

    products = find_products(args.data_dir)
    if not products:
        raise FileNotFoundError(f'No *dataprod_<ALGORITHM>_<start>-<end>.nc files in {args.data_dir}')
    print(f'{len(products)} products: {", ".join(products)}')

    months, season_label = seasons[args.season] if args.season else (None, '')
    months_per_year = len(months) if months else 12

    means, areas, n_months, n_times = {}, {}, {}, {}
    for alg, path in products.items():
        means[alg], areas[alg], n_months[alg], n_times[alg] = decadal_mean(path, args.years, args.min_months, months)
        if n_times[alg] < months_per_year * (args.years[1] - args.years[0] + 1):
            print(f'warning: {alg} has only {n_times[alg]} months in {args.years[0]}-{args.years[1]}')

    with pd.option_context('display.width', 200, 'display.max_columns', None):
        print(summarize(means, areas, n_months, n_times, args.vmin).round(1))
        
    profiles = None
    if args.years == mapped_years and not args.no_profiles:
        profiles = profile_means(products, args.years, months)
    if args.years == mapped_years:
        mapped = mapped_fco2_mean(months)
        if args.difference:
            diffs = {alg: mapped - on_mapped_grid(mean, mapped) for alg, mean in means.items()}
            with pd.option_context('display.width', 200, 'display.max_columns', None):
                print(f'{mapped_title} - product (uatm):')
                print(summarize_differences(diffs).round(1))
            means = diffs   # titled by product; the colorbar label says CRUSOE - product
        means = {mapped_title: mapped, **means}
    elif args.difference:
        raise ValueError(f'--difference needs the {mapped_title} map, which covers '
                         f'{mapped_years[0]}-{mapped_years[1]} only')
    else:
        print(f'{mapped_title} map not added: it covers {mapped_years[0]}-{mapped_years[1]} only')

    suffix = (f'_{args.season}' if args.season else '') + ('_diff' if args.difference else '')
    out = args.out or output_path(args, out_name.format(y0=args.years[0], y1=args.years[1], suffix=suffix))
    print(f'Saved {plot_panels(means, args.years, out, args.vmin, args.vmax, season_label=season_label, dmax=args.dmax if args.difference else None, profiles=profiles)}')


if __name__ == '__main__':
    main()
