"""Supplement: real vs synthetic trainval sample locations on south polar maps.

    a. SOCAT (real, purple) and synthetic SOCAT (crimson)
    b. BGC-Argo (real, yellow) and synthetic BGC-Argo (crimson)

"""
from figure_helper import plat_colors, output_args, output_path

import pygmt
import pandas as pd

from si_cluster_maps_variedK import sea_ice_zone_polygon, plot_sea_ice_zone, sie_path, label_parallels
from main_DATA_pco2_distribution_seasonal import trainval_csv as real_trainval_csv
from main_RESULTS_synthetic import trainval_csv as synthetic_trainval_csv


out_name = 'si_synthetic_matchups'   # saved as <savepath>/<out_name>.<filetype>

synthetic_color = '#DC143C'   # crimson (GMT has no 'crimson' color name)
panels = [
    ('a.', ('socatv2025', 'SOCAT-daily', plat_colors['socat']), ('synSOCAT', 'Synthetic SOCAT'), 's0.07c'),
    ('b.', ('bgcArgo', 'BGC-Argo', plat_colors['bgc-dark']), ('synBgcArgo', 'Synthetic BGC-Argo'), 'c0.05c'),
]

map_region = [-180, 180, -90, -35]
map_width = 8
map_step = 9.8   # cm between the maps' left edges


def main(out_pdf: str):
    cols = ['platform', 'latitude', 'longitude']
    samples = pd.concat([pd.read_csv(real_trainval_csv, usecols=cols),
                         pd.read_csv(synthetic_trainval_csv, usecols=cols)], ignore_index=True)
    samples['longitude'] = ((samples['longitude'] + 180) % 360) - 180
    sie_points = pd.read_csv(sie_path, sep=r'\s+', header=None)
    figure_synthetic_matchups(samples, sie_points, out_pdf=out_pdf)


def plot_matchup_map(fig: pygmt.Figure, samples: pd.DataFrame, siz_polygon, letter: str,
                     real: tuple, synthetic: tuple, marker: str) -> None:
    """Real and synthetic locations of one platform on a labeled polar map, legend below."""
    projection = f'S0/-90/{map_width}c'
    # MAP_ANNOT_OBLIQUE is set on the tick pass too (see common_plot_fixes.md)
    with pygmt.config(MAP_ANNOT_OBLIQUE='anywhere'):
        fig.basemap(region=map_region, projection=projection, frame=['wsne', 'xa60', 'ya10'])
    plot_sea_ice_zone(fig, siz_polygon)
    fig.basemap(frame=['xg30', 'yg10'])
    entries = [(real[0], real[1], real[2]), (synthetic[0], synthetic[1], synthetic_color)]
    for platform, _, color in entries:
        obs = samples[samples['platform'] == platform]
        fig.plot(x=obs['longitude'].to_numpy(), y=obs['latitude'].to_numpy(), style=marker, fill=color)
    # land last, over the gridlines (and any points on the coast)
    fig.coast(region=map_region, projection=projection, shorelines='0.5p,black', land='gray55')
    with pygmt.config(
        FORMAT_GEO_MAP='dddF',
        MAP_ANNOT_OBLIQUE='anywhere',
        MAP_GRID_PEN_PRIMARY='0.2p,gray30',
        FONT_ANNOT_PRIMARY='10p,Helvetica,gray30',
    ):
        fig.basemap(frame=['WSNE', 'xa60'])
        label_parallels(fig, 10)
    fig.text(position='TL', text=letter, offset='0.2c/-0.25c', font='12p,Helvetica-Bold,black')

    # legend below the map, with larger markers than on the map; the plotted points are outside
    # the region, so they draw only the legend entries
    for platform, label, color in entries:
        n = int((samples['platform'] == platform).sum())
        fig.plot(x=0, y=0, style=marker[0] + '0.2c', fill=color, label=f'{label} (n = {n})')
    with pygmt.config(FONT_ANNOT_PRIMARY='9p,Helvetica'):
        fig.legend(position=f'JBC+jTC+o0c/0.8c+w{map_width}c', box=False)


def figure_synthetic_matchups(samples: pd.DataFrame, sie_points: pd.DataFrame,
                              out_pdf: str = 'si_synthetic_matchups.png') -> pygmt.Figure:
    pygmt.config(
        MAP_FRAME_TYPE='plain',
        FONT_LABEL='10p,Helvetica',
        FONT_ANNOT_PRIMARY='9p,Helvetica',
        MAP_GRID_PEN_PRIMARY='0.2p,gray75',
        MAP_TICK_PEN_PRIMARY='0.6p,black',
        MAP_FRAME_PEN='0.8p,black',
        MAP_POLAR_CAP='none',
    )
    siz_polygon = sea_ice_zone_polygon(sie_points)

    fig = pygmt.Figure()
    for i, (letter, real, synthetic, marker) in enumerate(panels):
        if i > 0:
            fig.shift_origin(xshift=f'{map_step}c')
        plot_matchup_map(fig, samples, siz_polygon, letter, real, synthetic, marker)

    fig.savefig(out_pdf, dpi=600)
    return fig


if __name__ == '__main__':
    main(output_path(output_args(__doc__), out_name))
