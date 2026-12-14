from figure_helper import add_output_args, output_path, data_dir

import argparse
import pygmt
from pathlib import Path
import numpy as np
import pandas as pd


run_dir = data_dir / 'crossval_results'   # prims_<ALG>_*outercvErrors*.csv
out_name = 'RESULTS_cverror_algorithms'   # saved as <savepath>/<out_name>.<filetype>

error_col = 'calibrated_error'   # calibrated error, prediction - observation (uatm)
min_latitude = -70

# (algorithm tag in the file name, color)
algorithms = [
    ('RFR', "#3366CB"),
    ('ERT', "#65DBCD"),
    ('XGB', "#FB5A5F"),
]
n_clusters = 6

overall_bins = np.arange(-100, 100 + 5, 5)     # panel a (uatm)
outlier_ylim = 300
uatm = '@~m@~atm'


def main(args, outliers: bool = False):
    errors = load_errors(run_dir)
    name = out_name + ('_outliers' if outliers else '')
    figure_cverror_algorithms(errors, out_pdf=output_path(args, name), show_outliers=outliers)


def load_errors(run_dir: Path) -> dict[str, pd.DataFrame]:
    """Outer-CV errors per algorithm, keyed by algorithm tag."""
    return {alg: load_run(run_dir, alg) for alg, _ in algorithms}


def load_run(run_dir: Path, alg: str) -> pd.DataFrame:
    """Outer-CV errors of one algorithm tag."""
    matches = sorted(run_dir.glob(f'prims_{alg}_*outercvErrors*.csv'))
    if len(matches) != 1:
        raise FileNotFoundError(f'expected one outercvErrors file for {alg}, found {matches}')
    errors = pd.read_csv(matches[0], usecols=['latitude', 'cluster', error_col])
    return errors[errors['latitude'] > min_latitude]


def rmse(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(values ** 2)))


# %% Panels

def plot_overall_histograms(
    fig: pygmt.Figure,
    errors: dict[str, pd.DataFrame],
    size: tuple[float, float] = (8, 6.5),
    panel_label: str = 'a.',
    headroom: float = 1.1,
) -> None:
    """Error histograms of all algorithms overlaid as step outlines"""
    counts = {alg: np.histogram(errors[alg][error_col], bins=overall_bins)[0] for alg, _ in algorithms}
    ymax = 500 * np.ceil(headroom * max(c.max() for c in counts.values()) / 500)

    fig.basemap(region=[overall_bins[0], overall_bins[-1], 0, ymax], projection=f'X{size[0]}c/{size[1]}c',
                frame=['WSrt', f'xa50f10g50+lCalibrated error ({uatm})', 'ya500f250g500+lCount'])
    fig.plot(x=[0, 0], y=[0, ymax], pen='0.6p,gray30,dashed')
    # step outline: each bin's count held across the bin
    x = np.repeat(overall_bins, 2)[1:-1]
    # first pass in list order sets the legend order; second pass in reverse
    # redraws the lines so the first algorithm (RFR) ends up on top
    for alg, color in algorithms:
        fig.plot(x=x, y=np.repeat(counts[alg], 2), pen=f'1.2p,{color}',
                 label=f'{alg} (RMSE {rmse(errors[alg][error_col]):.1f})')
    for alg, color in algorithms[::-1]:
        fig.plot(x=x, y=np.repeat(counts[alg], 2), pen=f'1.2p,{color}')

    fig.text(position='TL', text=panel_label, offset='0.15c/-0.2c', font='12p,Helvetica-Bold,black')
    with pygmt.config(FONT_ANNOT_PRIMARY='9p,Helvetica'):
        fig.legend(position='JTR+jTR+o0.15c/0.15c', box=False)


def box_stats(values: np.ndarray) -> dict[str, float]:
    """Median, quartiles and whisker ends (furthest data within 1.5 IQR of the box)."""
    q25, med, q75 = np.percentile(values, [25, 50, 75])
    iqr = q75 - q25
    inside = values[(values >= q25 - 1.5 * iqr) & (values <= q75 + 1.5 * iqr)]
    return dict(q25=q25, med=med, q75=q75, lo=inside.min(), hi=inside.max())


def plot_cluster_boxplots(
    fig: pygmt.Figure,
    errors: dict[str, pd.DataFrame],
    box_algorithms: list[tuple[str, str]] = algorithms,
    show_outliers: bool = False,
    size: tuple[float, float] = (9, 6.5),
    panel_label: str = 'b.',
) -> None:
    """(b) Box plots of error by cluster"""
    box_width = 0.78 / len(box_algorithms)   # the boxes fill 0.78 of each cluster's slot
    cap_width = 0.45 * box_width
    values = {(c, alg): errors[alg].loc[errors[alg]['cluster'] == c, error_col].to_numpy()
              for c in range(1, n_clusters + 1) for alg, _ in box_algorithms}
    stats = {key: box_stats(v) for key, v in values.items()}
    if show_outliers:
        ylim, yframe = outlier_ylim, 'ya100f50g50'
    else:
        ylim = 20 * np.ceil(1.1 * max(max(abs(s['lo']), abs(s['hi'])) for s in stats.values()) / 20)
        yframe = 'ya20f10g20'

    fig.basemap(region=[0.5, n_clusters + 0.5, -ylim, ylim], projection=f'X{size[0]}c/{size[1]}c',
                frame=['WSrt', 'xa1+lCluster', f'{yframe}+lCalibrated error ({uatm})'])

    for k, (alg, color) in enumerate(box_algorithms):
        offset = (k - (len(box_algorithms) - 1) / 2) * box_width
        for c in range(1, n_clusters + 1):
            s = stats[c, alg]
            x = c + offset
            x0, x1 = x - box_width / 2, x + box_width / 2
            if show_outliers:
                v = values[c, alg]
                out = v[(v < s['lo']) | (v > s['hi'])]
                inside = out[np.abs(out) <= ylim]
                fig.plot(x=np.full(inside.size, x), y=inside, style='c0.07c', fill=color, pen='0.2p,gray20')
                # off-scale points: one triangle at the axis edge per direction
                if (out < -ylim).any():
                    fig.plot(x=[x], y=[-ylim], style='i0.18c', fill=color, pen='0.4p,gray20', no_clip=True)
                if (out > ylim).any():
                    fig.plot(x=[x], y=[ylim], style='t0.18c', fill=color, pen='0.4p,gray20', no_clip=True)
            # whiskers with caps, then the box on top so its fill hides the whisker inside
            fig.plot(x=[x, x], y=[s['lo'], s['q25']], pen='0.6p,gray20')
            fig.plot(x=[x, x], y=[s['q75'], s['hi']], pen='0.6p,gray20')
            for end in (s['lo'], s['hi']):
                fig.plot(x=[x - cap_width / 2, x + cap_width / 2], y=[end, end], pen='0.6p,gray20')
            fig.plot(x=[x0, x1, x1, x0], y=[s['q25'], s['q25'], s['q75'], s['q75']],
                     fill=color, pen='0.6p,gray20', close=True,
                     label=(f'{alg}+S0.3c' + (f'+N{len(box_algorithms)}' if k == 0 else '')) if c == 1 else None)
            fig.plot(x=[x0, x1], y=[s['med'], s['med']], pen='1p,gray20')

    with pygmt.config(PS_LINE_CAP='round'):
        fig.plot(x=[0.5, n_clusters + 0.5], y=[0, 0], pen='1p,gray85,0_2.5:0')

    fig.text(position='TL', text=panel_label, offset='0.15c/-0.2c', font='12p,Helvetica-Bold,black')
    with pygmt.config(FONT_ANNOT_PRIMARY='9p,Helvetica'):
        if show_outliers:
            fig.legend(position=f'JTL+jBL+o0c/0.1c+w{1.7 * len(box_algorithms):g}c/0.55c')
        else:
            fig.legend(position=f'JBL+jBL+o0.15c/0.15c+w{1.7 * len(box_algorithms):g}c/0.55c',
                       box='+gwhite+p0.5p,gray50')


# %% Figure

def figure_cverror_algorithms(
    errors: dict[str, pd.DataFrame],
    out_pdf: str = 'RESULTS_cverror_algorithms.pdf',
    show_outliers: bool = False,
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
    fig.shift_origin(yshift='1.5c')   # room for the lowest axis labels

    plot_overall_histograms(fig, errors)
    fig.shift_origin(xshift='10.3c')
    plot_cluster_boxplots(fig, errors, show_outliers=show_outliers)

    fig.savefig(out_pdf, dpi=600)
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--outliers', action='store_true',
                        help='draw the outliers in panel b; saves to a file name ending in _outliers')
    args = add_output_args(parser).parse_args()
    main(args, args.outliers)
