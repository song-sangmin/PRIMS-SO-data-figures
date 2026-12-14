"""
Clustering scores (a-c, stacked) beside the trainval points of each class (d, polar maps).
Maps reuse si_cluster_maps_variedK.
Options:
    --layout compact, wide, or full
"""
from figure_helper import add_output_args, output_path, data_path

import argparse
from dataclasses import dataclass
import pygmt
import numpy as np
import pandas as pd

from si_cluster_maps_variedK import (
    load_combined_trainval, class_count, gmm_palette, sie_path, sea_ice_zone_polygon, plot_sea_ice_zone, label_parallels,
)


pcm_params = 'pc8_gmm6_dbar500'
scores_csv = data_path(f'clustering_results/GMM_selection_scores_{pcm_params}.csv')
out_name = 'RESULTS_clustering_scores_maps'   # saved as <savepath>/<out_name>[_<layout>].<filetype>


# %% Score panels (a-c)

line_color = '#3B4CC0'

# (panel label, score column prefix, y-axis label, shade the std?)
panels = [
    ('a.', 'bic', 'BIC', True),
    ('b.', 'aic', 'AIC', True),
    ('c.', 'silhouette', 'Silhouette score', False),
]


def nice_range(lo: float, hi: float, pad_lo: float = 0.08, pad_hi: float = 0.08) -> tuple[float, float, float]:
    """Padded axis range and a round annotation step; returns (lo, hi, step).
    Limits snap to half-steps (the minor ticks) to avoid large empty margins."""
    span = hi - lo
    lo, hi = lo - span * pad_lo, hi + span * pad_hi
    raw_step = (hi - lo) / 4
    mag = 10 ** np.floor(np.log10(raw_step))
    step = min((m * mag for m in (1, 2, 5, 10) if m * mag >= raw_step))
    snap = step / 2
    return np.floor(lo / snap) * snap, np.ceil(hi / snap) * snap, step


def plot_score_panel(
    fig: pygmt.Figure,
    scores: pd.DataFrame,
    prefix: str,
    ylabel: str,
    shade_std: bool,
    panel_label: str,
    bottom: bool,
    size: tuple[float, float] = (8, 3.5),
    letter_size: float = 12,
    line_width: float = 1.4,
    marker_size: float = 0.12,
) -> None:
    """Mean score vs number of classes"""
    n = scores['n_classes'].to_numpy(dtype=float)
    mean = scores[f'{prefix}_mean'].to_numpy()
    std = scores[f'{prefix}_std'].to_numpy()

    # extra headroom so the top-left panel label clears the n=2 point
    if shade_std:
        ylo, yhi, ystep = nice_range((mean - std).min(), (mean + std).max(), pad_hi=0.3)
    else:
        ylo, yhi, ystep = nice_range(mean.min(), mean.max(), pad_hi=0.3)
    region = [n.min() - 0.5, n.max() + 0.5, ylo, yhi]

    xframe = ['WSrt', 'xa1g1+lNumber of classes'] if bottom else ['Wsrt', 'xa1g1']
    fig.basemap(region=region, projection=f'X{size[0]}c/{size[1]}c',
                frame=[*xframe, f'ya{ystep:g}f{ystep / 2:g}g{ystep:g}+l{ylabel}'])

    if shade_std:
        fig.plot(x=np.concatenate([n, n[::-1]]),
                 y=np.concatenate([mean - std, (mean + std)[::-1]]),
                 fill=line_color, transparency=80, close=True)
    fig.plot(x=n, y=mean, pen=f'{line_width}p,{line_color}')
    fig.plot(x=n, y=mean, style=f'c{marker_size}c', fill=line_color)

    fig.text(position='TL', text=panel_label, offset='0.15c/-0.2c', font=f'{letter_size}p,Helvetica-Bold,black')


# %% Layout and figure


@dataclass(frozen=True)
class Layout:
    """Layout helper"""
    score_width: float
    score_height: float
    gap: float              # between score panels
    map_width: float
    class_pad: float        # top of a score panel's row to the top of the map beside it
    class_x: float          # class label's left end, relative to the map's left frame
    map_xgap: float         # score panel right edge to the left map's frame (W labels, d.)
    map_col_gap: float      # between map columns (E and W labels)
    label_font: float       # axis labels
    annot_font: float       # axis annotations
    letter_font: float      # panel letters
    class_font: float       # "Class k" over each map
    map_annot_font: float   # longitude and latitude labels on the maps
    line_width: float       # score line (points)
    marker_size: float      # score markers
    point_size: float       # trainval points on the maps
    map_cols: int = 2

    @property
    def row_step(self) -> float:
        return self.score_height + self.gap

    def stack_height(self, nrows: int) -> float:
        """Height of the score panel stack, top of a to bottom of c."""
        return nrows * self.score_height + (nrows - 1) * self.gap


full = Layout(score_width=8, score_height=3.5, gap=0.4,
              map_width=2.9, class_pad=0.45, class_x=-0.3, map_xgap=1.35, map_col_gap=1.2,
              label_font=10, annot_font=9, letter_font=12, class_font=8, map_annot_font=6,
              line_width=1.4, marker_size=0.12, point_size=0.09)

compact = Layout(score_width=6, score_height=2.6, gap=0.3,
                 map_width=2.15, class_pad=0.35, class_x=-0.25, map_xgap=1.05, map_col_gap=0.95,
                 label_font=8, annot_font=7, letter_font=10, class_font=7, map_annot_font=5,
                 line_width=1.1, marker_size=0.09, point_size=0.065)

wide = Layout(score_width=5, score_height=2.1, gap=0.3,
              map_width=2.7, class_pad=0.35, class_x=-0.25, map_xgap=1.05, map_col_gap=0.95,
              label_font=8, annot_font=7, letter_font=10, class_font=7, map_annot_font=5,
              line_width=1.1, marker_size=0.09, point_size=0.07, map_cols=3)
layouts = {'compact': compact, 'wide': wide, 'full': full}


def main(out_pdf: str, layout: Layout = compact):
    scores = pd.read_csv(scores_csv)
    combined_trainval = load_combined_trainval()
    sie_points = pd.read_csv(sie_path, sep=r'\s+', header=None)
    figure_clustering_scores_maps(scores, combined_trainval, sie_points, out_pdf=out_pdf, layout=layout)


map_region = [-180, 180, -90, -35]


def plot_class_map(fig: pygmt.Figure, points: pd.DataFrame, color: str, layout: Layout,
                   siz_polygon) -> None:
    """One class's trainval points on a polar map, in the style of panel a of
    main_DATA_pco2_distribution_seasonal: 30/10 deg gridlines, longitudes labeled
    around the edge, 40S and 60S labeled on their parallels."""
    projection = f'S0/-90/{layout.map_width}c'
    # MAP_ANNOT_OBLIQUE is set on the tick pass too (see common_plot_fixes.md)
    with pygmt.config(MAP_ANNOT_OBLIQUE='anywhere'):
        fig.basemap(region=map_region, projection=projection, frame=['wsne', 'xa60', 'ya10'])
    plot_sea_ice_zone(fig, siz_polygon)
    fig.basemap(frame=['xg30', 'yg10'])
    fig.plot(x=points['longitude'].to_numpy(), y=points['latitude'].to_numpy(),
             style=f'c{layout.point_size:g}c', fill=color)
    # land last, over the gridlines (and any points on the coast)
    fig.coast(region=map_region, projection=projection, shorelines='0.4p,black', land='gray55')
    with pygmt.config(
        FORMAT_GEO_MAP='dddF',
        MAP_ANNOT_OBLIQUE='anywhere',
        FONT_ANNOT_PRIMARY=f'{layout.map_annot_font:g}p,Helvetica,gray30',
    ):
        fig.basemap(frame=['WSNE', 'xa60'])
    label_parallels(fig, layout.map_annot_font)


def plot_class_maps(fig: pygmt.Figure, combined_trainval: pd.DataFrame, sie_points: pd.DataFrame,
                    stack_height: float, layout: Layout) -> None:
    """(d) One polar map per class, in rows of ``layout.map_cols`` from the top left. The
    rows are spread over ``stack_height`` (the score panels'): the top map sits class_pad
    below its top, the bottom maps end at its bottom. The origin starts at, and returns
    to, the bottom of the score stack (x at the left map)."""
    n_clusters = class_count(combined_trainval)
    map_cols = layout.map_cols
    map_rows = -(-n_clusters // map_cols)
    siz_polygon = sea_ice_zone_polygon(sie_points)
    col_step = layout.map_width + layout.map_col_gap
    top_y = stack_height - layout.class_pad - layout.map_width   # top row's map bottom
    row_step = top_y / (map_rows - 1) if map_rows > 1 else 0

    with pygmt.config(MAP_POLAR_CAP='none'):
        for k in range(1, n_clusters + 1):
            row, col = divmod(k - 1, map_cols)
            x, y = col * col_step, top_y - row * row_step
            fig.shift_origin(xshift=f'{x}c', yshift=f'{y}c')
            plot_class_map(fig, combined_trainval[combined_trainval['cluster'] == k],
                           gmm_palette[k - 1], layout, siz_polygon)
            # class label above the map's top-left corner, left of the 0 deg label
            fig.text(x=layout.class_x, y=layout.map_width + layout.class_pad / 2, text=f'Class {k}', justify='LM',
                     region=[0, layout.map_width, 0, layout.map_width], projection=f'X{layout.map_width}c',
                     font=f'{layout.class_font:g}p,Helvetica-Bold,{gmm_palette[k - 1]}', no_clip=True)
            if k == 1:
                fig.text(x=layout.class_x, y=layout.map_width + layout.class_pad / 2, text='d.', justify='RM',
                         offset='-0.2c/0c',
                         font=f'{layout.letter_font:g}p,Helvetica-Bold,black', no_clip=True)
            fig.shift_origin(xshift=f'{-x}c', yshift=f'{-y}c')


def figure_clustering_scores_maps(
    scores: pd.DataFrame,
    combined_trainval: pd.DataFrame,
    sie_points: pd.DataFrame,
    out_pdf: str = 'RESULTS_clustering_scores_maps.pdf',
    layout: Layout = compact,
) -> pygmt.Figure:
    pygmt.config(
        MAP_FRAME_TYPE='plain',
        FONT_LABEL=f'{layout.label_font:g}p,Helvetica',
        FONT_ANNOT_PRIMARY=f'{layout.annot_font:g}p,Helvetica',
        MAP_GRID_PEN_PRIMARY='0.2p,gray75',
        MAP_TICK_PEN_PRIMARY='0.6p,black',
        MAP_FRAME_PEN='0.8p,black',
    )
    nrows = len(panels)

    fig = pygmt.Figure()
    fig.basemap(region=[0, 1, 0, 1], projection='X0.1c', frame='+n')

    # left: (a-c) scores
    for i, (panel_label, prefix, ylabel, shade_std) in enumerate(panels):
        y = (nrows - 1 - i) * layout.row_step
        fig.shift_origin(yshift=f'{y}c')
        plot_score_panel(fig, scores, prefix, ylabel, shade_std, panel_label, bottom=i == nrows - 1,
                         size=(layout.score_width, layout.score_height), letter_size=layout.letter_font,
                         line_width=layout.line_width, marker_size=layout.marker_size)
        fig.shift_origin(yshift=f'{-y}c')

    # right: (d) class maps, spread over the height of the score stack
    map_x = layout.score_width + layout.map_xgap
    fig.shift_origin(xshift=f'{map_x}c')
    plot_class_maps(fig, combined_trainval, sie_points, layout.stack_height(nrows), layout)

    fig.savefig(out_pdf, dpi=600)
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--layout', choices=layouts, default='compact',
                        help='compact (default; maps 3 x 2), wide (maps 2 x 3) or full (larger); '
                             'other than compact, saved with a _<layout> suffix')
    parser.add_argument('--full', action='store_true', help='same as --layout full')
    args = add_output_args(parser).parse_args()
    layout_name = 'full' if args.full else args.layout
    name = out_name + ('' if layout_name == 'compact' else f'_{layout_name}')
    main(output_path(args, name), layouts[layout_name])
