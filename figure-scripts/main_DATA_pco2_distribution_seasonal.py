from figure_helper import plat_colors, data_path, output_args, output_path

import pygmt
import numpy as np
import pandas as pd

# Sea ice zone outline reused from the cluster map figure
from si_cluster_maps_variedK import sea_ice_zone_polygon, plot_sea_ice_zone, sie_path, label_parallels

trainval_csv = data_path('clustering_results/P2_combined_trainval_pc8_gmm6_dbar500.csv')
out_name = 'DATA_pco2_distribution_seasonal'   # saved as <savepath>/<out_name>.<filetype>

map_order = [
    ('socatv2025', 'SOCAT-daily', plat_colors['socat']),
    ('bgcArgo', 'BGC-Argo', plat_colors['bgc-dark']),
]
hist_order = map_order[::-1]
map_markers = {'socatv2025': 's0.07c', 'bgcArgo': 'c0.05c'}
hist_transparency = 30
map_width = 7
monthly_height = 10.2     # panel c height
map_gap = 0.9             # map bottom to top of panel b (room for the 0° label)

pco2_bins = np.arange(150, 500 + 10, 10)       # pco2_ocean (uatm)
delta_bins = np.arange(-100, 100 + 10, 10)     # delta_pco2 (uatm)
uatm = '@~m@~atm'

seasons = [
    ('Summer (DJF)', [12, 1, 2]),
    ('Autumn (MAM)', [3, 4, 5]),
    ('Winter (JJA)', [6, 7, 8]),
    ('Spring (SON)', [9, 10, 11]),
]

font_scale = 1.25
panel_c_x = 9.4


# %% Panels a and b
def plot_location_map(fig: pygmt.Figure, trainval: pd.DataFrame, sie_points: pd.DataFrame,
                      font_scale: float = 1) -> None:
    """(a) Observation locations by platform on a south polar map; ``font_scale`` scales its text."""
    region = [-180, 180, -90, -35]
    projection = f'S0/-90/{map_width}c'

    with pygmt.config(MAP_ANNOT_OBLIQUE='anywhere'):
        fig.basemap(region=region, projection=projection, frame=['wsne', 'xa60', 'ya10'])
    plot_sea_ice_zone(fig, sea_ice_zone_polygon(sie_points))
    fig.basemap(frame=['xg30', 'yg10'])
    for platform, _, color in map_order:
        obs = trainval[trainval['platform'] == platform]
        fig.plot(x=obs['longitude'].to_numpy(), y=obs['latitude'].to_numpy(),
                 style=map_markers[platform], fill=color)
    fig.coast(region=region, projection=projection, shorelines='0.5p,black', land='gray55')

    with pygmt.config(
        FORMAT_GEO_MAP='dddF',
        MAP_ANNOT_OBLIQUE='anywhere',
        MAP_GRID_PEN_PRIMARY='0.2p,gray30',
        FONT_ANNOT_PRIMARY=f'{10 * font_scale:g}p,Helvetica,gray30',
    ):
        fig.basemap(frame=['WSNE', 'xa60'])
        label_parallels(fig, 10 * font_scale)
    fig.text(position='TL', text='a.', offset='0.2c/-0.25c', font=f'{12 * font_scale:g}p,Helvetica-Bold,black')


def plot_platform_histograms(
    fig: pygmt.Figure,
    values_by_platform: list[np.ndarray],
    bins: np.ndarray,
    legend: bool = False,
) -> None:
    """Overlaid histograms ``hist_order``)"""
    for (_, label, color), values in zip(hist_order, values_by_platform):
        fig.histogram(data=values, series=[bins[0], bins[-1], bins[1] - bins[0]],
                      fill=color, pen='0.4p,black', transparency=hist_transparency,
                      label=label if legend else None)


def count_ymax(values_by_platform: list[np.ndarray], bins: np.ndarray, step: float) -> float:
    """Tallest bar"""
    tallest = max(np.histogram(v, bins=bins)[0].max() for v in values_by_platform)
    return step * np.ceil(1.1 * tallest / step)


def plot_pco2_histogram(fig: pygmt.Figure, trainval: pd.DataFrame, height: float = 4,
                        font_scale: float = 1) -> None:
    """(b) pco2_ocean histogram by platform """
    short = height < 2.5
    values = [trainval.loc[trainval['platform'] == p, 'pco2_ocean'].to_numpy() for p, _, _ in hist_order]
    ymax = count_ymax(values, pco2_bins, step=500)
    yaxis = 'ya1000f500g1000+lCount' if short else 'ya500f250g500+lCount'
    fig.basemap(region=[pco2_bins[0], pco2_bins[-1], 0, ymax], projection=f'X{map_width}c/{height}c',
                frame=['WSrt', f'xa50f10g50+lOcean @%Helvetica-Oblique%p@%%CO@-2@- ({uatm})', yaxis])
    plot_platform_histograms(fig, values, pco2_bins, legend=True)
    fig.text(position='TL', text='b.', offset='0.15c/-0.2c', font=f'{12 * font_scale:g}p,Helvetica-Bold,black')
    legend_pos = 'JTL+jTL+o0.75c/0.05c' if short else 'JTL+jTL+o0.15c/0.7c'
    with pygmt.config(FONT_ANNOT_PRIMARY=f'{9 * font_scale:g}p,Helvetica'):
        fig.legend(position=legend_pos, box=False)



def main(out_pdf: str):
    trainval = pd.read_csv(trainval_csv)
    trainval['longitude'] = ((trainval['longitude'] + 180) % 360) - 180
    sie_points = pd.read_csv(sie_path, sep=r'\s+', header=None)
    figure_pco2_distribution_seasonal(trainval, sie_points, out_pdf=out_pdf)


# %% Panel c

def plot_seasonal_delta_histograms(fig: pygmt.Figure, trainval: pd.DataFrame) -> None:
    """(c) delta_pco2 histograms by platform and season 2x2"""
    def season_values(months):
        seasonal = trainval[trainval['month'].isin(months)]
        return [seasonal.loc[seasonal['platform'] == p, 'delta_pco2'].to_numpy() for p, _, _ in hist_order]

    values_by_season = [season_values(months) for _, months in seasons]
    row_ymax = [max(count_ymax(values_by_season[i], delta_bins, step=100) for i in (2 * r, 2 * r + 1))
                for r in range(2)]

    with pygmt.config(
        FONT_ANNOT_PRIMARY=f'{8 * font_scale:g}p,Helvetica',
        FONT_LABEL=f'{9 * font_scale:g}p,Helvetica',
        FONT_TITLE=f'{10 * font_scale:g}p,Helvetica',
        MAP_TITLE_OFFSET='4p',
    ):
        with fig.subplot(nrows=2, ncols=2, figsize=('15c', f'{monthly_height}c'), margins=['0.25c', '0.2c']):
            for i, ((title, _), values) in enumerate(zip(seasons, values_by_season)):
                row, col = divmod(i, 2)
                ymax = row_ymax[row]

                left, bottom = col == 0, row == 1
                xaxis = f'xa50f10g50+l@~D@~@%Helvetica-Oblique%p@%%CO@-2@- ({uatm})' if bottom else 'xa50f10g50'
                yaxis = 'ya100f50g100+lCount' if left else 'ya100f50g100'
                sides = ('W' if left else 'w') + ('S' if bottom else 's') + 'rt'

                with fig.set_panel(panel=[row, col]):
                    fig.basemap(region=[delta_bins[0], delta_bins[-1], 0, ymax], projection='X?',
                                frame=[f'{sides}+t{title}', xaxis, yaxis])
                    plot_platform_histograms(fig, values, delta_bins)
                    fig.plot(x=[0, 0], y=[0, ymax], pen='0.8p,red3,dashed')
                    if i == 0:
                        fig.text(position='TL', text='c.', offset='-1.5c/0.6c',
                                 font=f'{12 * font_scale:g}p,Helvetica-Bold,black', no_clip=True)


# %% Figure

def figure_pco2_distribution_seasonal(
    trainval: pd.DataFrame,
    sie_points: pd.DataFrame,
    out_pdf: str = 'DATA_pco2_distribution_seasonal.pdf',
) -> pygmt.Figure:
    """Same as the compact monthly figure, with panel c grouped by austral season."""
    hist_height = monthly_height - map_width - map_gap
    map_y = hist_height + map_gap

    pygmt.config(
        MAP_FRAME_TYPE='plain',
        FONT_LABEL=f'{10 * font_scale:g}p,Helvetica',
        FONT_ANNOT_PRIMARY=f'{9 * font_scale:g}p,Helvetica',
        MAP_GRID_PEN_PRIMARY='0.2p,gray75',
        MAP_TICK_PEN_PRIMARY='0.6p,black',
        MAP_FRAME_PEN='0.8p,black',
        MAP_POLAR_CAP='none',
    )

    fig = pygmt.Figure()

    # start above the page bottom so the lowest axis labels aren't clipped
    fig.shift_origin(yshift='1.5c')

    # left column: map (a) above the pco2 histogram (b)
    fig.shift_origin(yshift=f'{map_y}c')
    plot_location_map(fig, trainval, sie_points, font_scale)
    fig.shift_origin(yshift=f'{-map_y}c')
    plot_pco2_histogram(fig, trainval, height=hist_height, font_scale=font_scale)

    # right: 2 x 2 seasonal delta_pco2 histograms (c)
    fig.shift_origin(xshift=f'{panel_c_x}c', yshift='0c')
    plot_seasonal_delta_histograms(fig, trainval)

    fig.savefig(out_pdf, dpi=600)
    return fig


if __name__ == '__main__':
    main(output_path(output_args(__doc__), out_name))
