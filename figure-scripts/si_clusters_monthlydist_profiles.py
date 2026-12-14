from figure_helper import plat_colors, add_output_args, output_path, import_trainval, data_path

import argparse
import pygmt
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

# Row 1 reuses the 6-panel cluster map figure as-is
from si_cluster_maps_variedK import (
    load_combined_trainval, # for testing different gmm's. For final fig use figure_helper.import_trainval
    plot_clustered_6panel,
    class_count,
    pcm_params,
    gmm_palette,
    sie_path,
)


def out_name(pcm: str = pcm_params) -> str:
    """The clustering in use keeps the plain file name; other fits get theirs appended."""
    suffix = '' if pcm == pcm_params else f'_{pcm}'
    return f'RESULTS_clusters_monthly_distribution_CTSA_{suffix}'   # saved as <savepath>/<name>.<filetype>


def profiles_csv(pcm: str = pcm_params) -> str:
    """Class-mean CT and SA profiles written by prep_class_mean_profiles.py."""
    return data_path(f'clustering_results/GMM_class_mean_profiles_CTSA_{pcm}.csv')


profile_pmax = 500           # dbar, the depth range of the clustering (pc8_gmm6_dbar500)
profile_rows_height = 8.2    # cm, the d and e rows' subplot (as the 4.4 cm of the histogram rows)
profile_y_gap = 1.0          # cm from the histograms' bottom frame to the top of row d

ymax_min = 360   

# Season ticks at months
season_ticks = {1: 'SUM', 4: 'FALL', 7: 'WIN', 10: 'SPR'}
# --ticklabels month: every month, by initial
month_ticks = dict(enumerate('JFMAMJJASOND', start=1))
tick_options = {'season': (season_ticks, 40), 'month': (month_ticks, 0)}
default_ticklabels = 'month'

histogram_rows = [
    ('b.', 'socatv2025', plat_colors['socat'], 20),
    ('c.', 'bgcArgo', plat_colors['bgc-dark'], 40),
]

label_font = "8p,Helvetica-Bold,black"
label_offset = "-0.7c/0"
map_col_margin = "0.1c"
hist_col_margin = "0c"


def monthly_counts(cluster_df: pd.DataFrame, platform: str) -> pd.Series:
    """Observations per month (1-12) for one platform in one cluster."""
    months = cluster_df.loc[cluster_df['platform'] == platform, 'month']
    return months.value_counts().reindex(range(1, 13), fill_value=0)


def plot_monthly_distributions(
    fig: pygmt.Figure,
    combined_trainval: pd.DataFrame,
    ticklabels: str = default_ticklabels,
) -> None:
    """Monthly count bar charts """
    soClasses = {int(k): df for k, df in combined_trainval.groupby('cluster')}
    tallest = max(monthly_counts(df, platform).max()
                  for df in soClasses.values() for _, platform, _, _ in histogram_rows)
    ymax = ymax_min if 1.05 * tallest <= ymax_min else 100 * np.ceil(1.05 * tallest / 100)

    # GMT custom-interval files: x ticks, annotated on the bottom row only
    ticks, angle = tick_options[ticklabels]
    season_annot = Path(tempfile.mkstemp(suffix="_season_annot.txt")[1])
    season_annot.write_text("".join(f"{m} a {lab}\n" for m, lab in ticks.items()))
    season_ticks_only = Path(tempfile.mkstemp(suffix="_season_ticks.txt")[1])
    season_ticks_only.write_text("".join(f"{m} f\n" for m in ticks))

    with pygmt.config(
        FONT_ANNOT_PRIMARY="6p,Helvetica,black",
        FONT_LABEL="7p,Helvetica,black",
        MAP_GRID_PEN_PRIMARY="0.25p,gray80",
        MAP_FRAME_PEN="0.5p,black",
        MAP_TICK_LENGTH_PRIMARY="0.08c",
    ):
        with fig.subplot(
            nrows=2,
            ncols=class_count(combined_trainval),
            figsize=("18c", "4.4c"),
            margins=[hist_col_margin, "0.2c"],
            sharex="b",
            sharey="l",
        ):
            for row, (row_label, platform, color, transparency) in enumerate(histogram_rows):
                bottom_row = row == len(histogram_rows) - 1
                for col, cluster in enumerate(soClasses):
                    counts = monthly_counts(soClasses[cluster], platform)

                    # y annotations and "Count" label on the first column only
                    yaxis = "ya100g100+lCount" if col == 0 else "yf100g100"
                    xaxis = (f"xc{season_annot}+a{angle}" if bottom_row
                             else f"xc{season_ticks_only}")
                    sides = "WSrt" if col == 0 else "wSrt"

                    with fig.set_panel(panel=[row, col]):
                        fig.basemap(region=[0.5, 12.5, 0, ymax], projection="X?",
                                    frame=[sides, xaxis, yaxis])
                        fig.plot(x=counts.index.to_numpy(), y=counts.to_numpy(),
                                 style="b0.8u", fill=color, transparency=transparency)

                        if col == 0:
                            fig.text(position="TL", text=row_label, justify="TR",
                                     offset=label_offset, no_clip=True, font=label_font)

    season_annot.unlink(missing_ok=True)
    season_ticks_only.unlink(missing_ok=True)


def class_mean_profiles(pcm: str = pcm_params) -> pd.DataFrame:
    """Mean and std of CT and SA by class and pressure"""
    path = Path(profiles_csv(pcm))
    if not path.exists():
        raise FileNotFoundError(f'{path} not found; it is made by prep_class_mean_profiles.py')
    profiles = pd.read_csv(path)
    return profiles[profiles['pressure'] <= profile_pmax].reset_index(drop=True)


def profile_axis(lo: float, hi: float) -> tuple[float, float, str]:
    """Axis range and x ticks for one profile panel"""
    pad = 0.1 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    span = hi - lo
    raw = span / 3.5
    mag = 10 ** np.floor(np.log10(raw))
    step = min(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    # same decimals on every annotation (35.0 beside 34.5, not 35)
    decimals = next(d for d in range(6) if abs(round(step, d) - step) < 1e-9)
    lines = []
    for i in range(int(np.ceil(lo / (step / 2))), int(np.floor(hi / (step / 2))) + 1):
        v = round(i * step / 2, 10)
        if i % 2:
            lines.append(f'{v:g} f')
        elif lo + 0.08 * span < v < hi - 0.08 * span:
            lines.append(f'{v:g} ag {v:.{decimals}f}')
        else:
            lines.append(f'{v:g} fg')
    return lo, hi, '\n'.join(lines) + '\n'


def plot_class_profiles(fig: pygmt.Figure, profiles: pd.DataFrame) -> None:
    """(d) CT and (e) SA class-mean profiles against pressure"""
    rows = [('d.', 'CT', 'CT (@.C)'), ('e.', 'SA', 'SA (g kg@+-1@+)')]
    classes = sorted(profiles['class'].unique())
    xticks_path = Path(tempfile.mkstemp(suffix='_profile_xticks.txt')[1])   # rewritten per panel
    with pygmt.config(
        FONT_ANNOT_PRIMARY="6p,Helvetica,black",
        FONT_LABEL="7p,Helvetica,black",
        MAP_GRID_PEN_PRIMARY="0.25p,gray80",
        MAP_FRAME_PEN="0.5p,black",
        MAP_TICK_LENGTH_PRIMARY="0.08c",
        MAP_LABEL_OFFSET="2p",
    ):
        with fig.subplot(
            nrows=len(rows),
            ncols=len(classes),
            figsize=("18c", f"{profile_rows_height}c"),
            margins=[hist_col_margin, "0.2c"],
            sharey="l",
        ):
            for row, (row_label, var, xlabel) in enumerate(rows):
                for col, k in enumerate(classes):
                    df = profiles[(profiles['var'] == var) & (profiles['class'] == k)]
                    mean, std, p = df['mean'].to_numpy(), df['std'].to_numpy(), df['pressure'].to_numpy()
                    lo, hi, xticks = profile_axis(np.nanmin(mean - std), np.nanmax(mean + std))
                    xticks_path.write_text(xticks)
                    color = gmm_palette[k - 1]
                    yaxis = "ya100f50g100+lPressure (dbar)" if col == 0 else "yf50g100"
                    with fig.set_panel(panel=[row, col]):
                        # -? height: pressure increases downward
                        fig.basemap(region=[lo, hi, 0, profile_pmax], projection="X?/-?",
                                    frame=["WSrt" if col == 0 else "wSrt",
                                           f"xc{xticks_path}+l{xlabel}", yaxis])
                        fig.plot(x=np.concatenate([mean - std, (mean + std)[::-1]]),
                                 y=np.concatenate([p, p[::-1]]), fill=color, transparency=75, close=True)
                        fig.plot(x=mean, y=p, pen=f'1.2p,{color}')
                        if col == 0:
                            fig.text(position="TL", text=row_label, justify="TR",
                                     offset=label_offset, no_clip=True, font=label_font)
    xticks_path.unlink(missing_ok=True)


def main(out_pdf: str, pcm: str = pcm_params, ticklabels: str = default_ticklabels):
    # combined_trainval = load_combined_trainval(pcm)
    combined_trainval = import_trainval()
    sie_points = pd.read_csv(sie_path, sep=r'\s+', header=None)

    fig = pygmt.Figure()
    plot_clustered_6panel(combined_trainval, sie_points, fig=fig, autolabel=False, col_margin=map_col_margin)
    # one "a." for the whole map row: an invisible frame over the 18c x 4c map subplot
    fig.basemap(region=[0, 1, 0, 1], projection="X18c/4c", frame="+n")
    fig.text(position="TL", text="a.", justify="TR", offset=label_offset, no_clip=True, font=label_font)
    fig.shift_origin(yshift="-4.6c")
    plot_monthly_distributions(fig, combined_trainval, ticklabels)
    # (d, e) below the histograms (the origin is now the bottom left of their subplot)
    fig.shift_origin(yshift=f'{-(profile_y_gap + profile_rows_height)}c')
    plot_class_profiles(fig, class_mean_profiles(pcm))

    fig.savefig(out_pdf, dpi=600)
    print(f"Saved figure to: {out_pdf}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pcm', default=pcm_params,
                        help=f'clustering tag, e.g. pc8_gmm5_dbar500 (default: {pcm_params}); '
                             'other fits save to a file name ending in _<pcm>')
    parser.add_argument('--ticklabels', choices=tick_options, default=default_ticklabels,
                        help='x tick labels of the histograms: month (J, F, M, ...; default) '
                             'or season (SUM, FALL, WIN, SPR)')
    args = add_output_args(parser).parse_args()
    main(output_path(args, out_name(args.pcm)), args.pcm, args.ticklabels)
