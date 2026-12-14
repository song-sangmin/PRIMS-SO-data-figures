from figure_helper import add_output_args, output_path, data_path

import argparse

import pygmt
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

pcm_params = 'pc8_gmm6_dbar500'   # the clustering in use
sie_path = data_path('SIZ.dat')
out_name = 'si_cluster_maps_variedK'   # saved as <savepath>/<out_name>.<filetype>

gmm_palette = [
    "#0072B2",  # blue
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#D55E00",  # vermillion
    "#009E73",  # bluish green
    "#56B4E9",  # sky blue
]

# To use P2, need to change "cluster" to "class_assign"
# Using "cluster" assumes data is from regression-input

def trainval_path(pcm: str = pcm_params) -> str:
    """Return parquet file path of the SOCAT + BGC-Argo trainval samples with their class."""
    if pcm == pcm_params:
        return data_path('regression_inputs/P2_combined_trainval_socat_soccom_2014-2023.parquet')
    return data_path(f'clustering_results/P2_combined_trainval_socat_soccom_{pcm}.parquet')


def load_combined_trainval(pcm: str = pcm_params) -> pd.DataFrame:
    """SOCAT + BGC-Argo trainval samples with their class; longitudes are already -180..180."""
    path = Path(trainval_path(pcm))
    if not path.exists():
        raise FileNotFoundError(f'{path} not found; for a new fit, run PKG-argo-clare '
                                'regression/regression-input-prep.py with the same --n-gmm etc.')
    trainval = pd.read_parquet(path)
    # P2 files name the class column class_assign; the plotting code uses 'cluster'
    if 'cluster' not in trainval and 'class_assign' in trainval:
        trainval['cluster'] = trainval['class_assign']
    return trainval


def class_count(combined_trainval: pd.DataFrame) -> int:
    """Number of classes in the data (classes are numbered 1..n)."""
    return int(combined_trainval['cluster'].max())


def sea_ice_zone_polygon(sie_points: pd.DataFrame) -> np.ndarray:
    """Return the sea ice zone polygon 
    """
    lonlat = sie_points.iloc[:, :2].to_numpy()
    jump = np.argmax(np.abs(np.diff(lonlat[:, 0]))) + 1
    lonlat = np.roll(lonlat, -jump, axis=0)
    start_lon, end_lon = lonlat[0, 0], lonlat[-1, 0]
    return np.vstack([lonlat, [[end_lon, -90], [start_lon, -90]]])


# sea ice zone hatching: GMT bit pattern 8 (/ diagonals) in grey on a transparent
# background (+b-); +r is the pattern dpi, so a lower value spaces the lines wider
siz_hatch = 'p8+fgray40+b-+r200'
siz_edge_pen = '0.8p,gray20'   # sea ice edge outline around the hatching
# set True to draw the sea ice zone (hatching, white wash, edge line) on all map figures
show_sea_ice_zone = False


def plot_sea_ice_zone(fig: pygmt.Figure, siz_polygon: np.ndarray, white_fill: bool = False) -> None:
    """Hatch the sea ice zone and outline"""
    if not show_sea_ice_zone:
        return
    if white_fill:
        fig.plot(data=siz_polygon, fill='white', transparency=70, close=True)
    fig.plot(data=siz_polygon, fill=siz_hatch, close=True)
    # the edge alone: the polygon without its two closing points at the pole, joined
    # back to its start across the dateline
    edge = siz_polygon[:-2]
    fig.plot(x=np.append(edge[:, 0], edge[0, 0]), y=np.append(edge[:, 1], edge[0, 1]), pen=siz_edge_pen)


def plot_clustered_6panel(
    combined_trainval: pd.DataFrame,
    sie_points: pd.DataFrame,
    fig: pygmt.Figure | None = None,
    autolabel: str | bool = "a.",
    col_margin: str = "0.3c",
    label_first_only: bool = False,
) -> pygmt.Figure:
    """Draw one cluster map per class"""
    n_clusters = class_count(combined_trainval)
    if n_clusters > len(gmm_palette):
        raise ValueError(f'{n_clusters} classes but only {len(gmm_palette)} colors in gmm_palette')
    clusterpal = {k:v for k,v in zip(range(1, n_clusters+1), gmm_palette[:n_clusters])}

    projection = "S0/-90/?"
    siz_polygon = sea_ice_zone_polygon(sie_points)
    lat_intervals = lat_intervals_file()

    pygmt.config(
        MAP_FRAME_TYPE="plain",
        MAP_POLAR_CAP="none",
        FONT_ANNOT_PRIMARY="5p,Helvetica,gray30",
    )
    if fig is None:
        fig = pygmt.Figure()

    with fig.subplot(nrows=1,ncols=n_clusters,
        figsize=("18c", "4c"),
        margins=[col_margin, "0.1c"],
        autolabel=False if label_first_only else autolabel,
    ):

        for ind in range(n_clusters):
            with fig.set_panel(panel=ind):
                plot_cluster_map(fig, combined_trainval[combined_trainval['cluster'] == ind+1],
                                 clusterpal[ind+1], projection, lat_intervals, siz_polygon)
                if label_first_only and autolabel and ind == 0:

                    fig.text(position="TL", text=autolabel, justify="TL", offset="2.56p/13.64p",
                             font="20p,Helvetica,black", no_clip=True)

    lat_intervals.unlink(missing_ok=True)
    return fig


# map region and parallels shared by the cluster maps
cluster_map_parallels = [-60, -50, -40]
cluster_map_labeled_parallels = [-60, -40]


def label_parallels(fig: pygmt.Figure, font_size: float, color: str = "gray30",
                    lats: list[int] = cluster_map_labeled_parallels) -> None:
    """Label parallels (60S, 40S) beside the 0 deg meridian of the current polar map.
    Used instead of GMT's interior annotations (frame +i0 with a "yc" file), which mark
    each label with a "+" that no setting removes. Offsets scale with the font so the
    labels sit where GMT put them."""
    for lat in lats:
        fig.text(x=0, y=lat, text=f"{abs(lat)}\260S", justify="TL",
                 offset=f"{0.17 * font_size:.2f}p/{-0.11 * font_size:.2f}p",
                 font=f"{font_size:g}p,Helvetica,{color}")


def lat_intervals_file() -> Path:
    """GMT custom-interval file: gridlines only at the chosen parallels
    (native latitude annotations don't show on a full polar circle). Caller deletes it."""
    path = Path(tempfile.mkstemp(suffix="_lat_intervals.txt")[1])
    path.write_text("".join(f"{lat} g\n" for lat in cluster_map_parallels))
    return path


def plot_cluster_map(
    fig: pygmt.Figure,
    points: pd.DataFrame,
    color: str,
    projection: str,
    lat_intervals: Path,
    siz_polygon: np.ndarray,
    point_size: str = "0.08c",
    label_font: str = "5p,Helvetica,gray30",
    lon_annot: bool = True,
) -> None:
    """One class's trainval points on a polar map, with labeled parallels.
    ``lon_annot=False`` keeps the meridians but drops their labels (for tightly packed maps)."""
    fig.basemap(projection=projection,
        region=[-180, 180, -90, -35],
        frame=["WSNE", "xa60g60" if lon_annot else "xg60", f"yc{lat_intervals}"])

    plot_sea_ice_zone(fig, siz_polygon) # SIZ
    fig.coast(region=[-180, 180, -90, -36], projection=projection, shorelines="0.5p,black", land="gray55")

    fig.plot(x=points["longitude"].to_numpy(), y=points["latitude"].to_numpy(),
        style=f"c{point_size}", fill=color)

    # Latitude labels last so the points don't cover them
    for lat in cluster_map_labeled_parallels:
        fig.text(x=0, y=lat, text=f"{abs(lat)}\u00b0S",
            font=label_font, justify="LM", offset="0.1c/0")


def main(out_pdf: str, pcm: str = pcm_params, first_label: str = "a.", label_first_only: bool = False):
    combined_trainval = load_combined_trainval(pcm)
    sie_points = pd.read_csv(sie_path, sep=r'\s+', header=None)

    fig = plot_clustered_6panel(combined_trainval, sie_points, autolabel=first_label,
                                label_first_only=label_first_only)
    fig.savefig(out_pdf, dpi=600)
    print(f"Saved figure to: {out_pdf}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pcm', default=pcm_params,
                        help=f'clustering tag, e.g. pc8_gmm5_dbar500 (default: {pcm_params}); '
                             'other fits save to a file name ending in _<pcm>')
    parser.add_argument('--first-label', default='a.',
                        help='label of the first panel; the rest count up from it (default: a.). '
                             'Other values save to a file name ending in _from<letter>')
    parser.add_argument('--label-first-only', action='store_true',
                        help='label only the leftmost panel (file name gets _onelabel)')
    args = add_output_args(parser).parse_args()
    name = out_name if args.pcm == pcm_params else f'{out_name}_{args.pcm}'
    if args.first_label != 'a.':
        name += f"_from{args.first_label.rstrip('.)')}"
    if args.label_first_only:
        name += '_onelabel'
    main(output_path(args, name), args.pcm, args.first_label, args.label_first_only)
