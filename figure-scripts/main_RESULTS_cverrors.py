"""Outer-CV errors in one figure, 3 rows x 2 columns:

    a. error histograms by algorithm      b. error by cluster and algorithm (box plots)
    c. map of MedAE                       d. map of median bias
    e. MedAE by latitude                  f. MedAE by month

Panels a-b come from main_RESULTS_cverror_algorithms and c-f from
main_RESULTS_cverror_spatiotemporal (the RFR run), with their data paths. Panel a starts
above panel e and runs up to panel b's y-axis labels; b is sized and placed as f.
"""
from figure_helper import output_args, output_path

import pygmt

import main_RESULTS_cverror_algorithms as algs
import main_RESULTS_cverror_spatiotemporal as st


out_name = 'RESULTS_cverrors'   # saved as <savepath>/<out_name>.<filetype>
top_left_x = 1.3       
top_right_x = 10.6     
top_sizes = [(7.7, 6), (7.2, 6)]
map_height = 8
top_gap = 1.9         
hist_headroom = 1.2


def main(out_pdf: str):
    figure_cverrors(algs.load_errors(algs.run_dir), st.load_errors(), out_pdf=out_pdf)

def figure_cverrors(algorithm_errors, rfr_errors, out_pdf: str = 'RESULTS_cverrors.pdf') -> pygmt.Figure:
    pygmt.config(
        MAP_FRAME_TYPE='plain',
        FONT_LABEL='10p,Helvetica',
        FONT_ANNOT_PRIMARY='9p,Helvetica',
        MAP_GRID_PEN_PRIMARY='0.2p,gray75',
        MAP_TICK_PEN_PRIMARY='0.6p,black',
        MAP_FRAME_PEN='0.8p,black',
    )

    fig = pygmt.Figure()
    
    fig.basemap(region=[0, 1, 0, 1], projection='X0.1c', frame='+n')

    # rows 2-3: (c, d) maps and (e, f) latitude and month profiles
    # 40S and 60S in white on the maps (this figure only), to stand out over the bins
    st.plot_spatiotemporal_panels(fig, rfr_errors, labels=('c.', 'd.', 'e.', 'f.'), white_parallels=(-40, -60))

    # row 1: (a) histograms and (b) box plots
    fig.shift_origin(xshift=f'{top_left_x}c', yshift=f'{map_height + top_gap}c')
    algs.plot_overall_histograms(fig, algorithm_errors, size=top_sizes[0], panel_label='a.',
                                 headroom=hist_headroom)
    fig.shift_origin(xshift=f'{top_right_x - top_left_x}c')
    algs.plot_cluster_boxplots(fig, algorithm_errors, size=top_sizes[1], panel_label='b.')

    fig.savefig(out_pdf, dpi=600)
    return fig


if __name__ == '__main__':
    main(output_path(output_args(__doc__), out_name))
