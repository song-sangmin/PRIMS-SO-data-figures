"""
Paths, small helpers and output options shared by the figure scripts.
Input data are read from ../data and figures are saved to ../figures

Output options added to each figure script:

    --savepath DIR      save into DIR (absolute, or relative to the current directory)
                        instead of the archive's figures folder; created if missing
    -filetype {pdf,png} output file type (default png, 600 dpi; --filetype also works)
"""
import argparse
from pathlib import Path
import pandas as pd

archive_dir = Path(__file__).resolve().parent.parent
data_dir = archive_dir / 'data'
figures_dir = archive_dir / 'figures'

# platform colors (from crplot.figtools)
plat_colors = {'bgc': "#FAEC73",
               'bgc-dark': "#F2A900",
               'socat': "#4B5BD6",
               'core': "#FF4343"}


def data_path(name: str) -> str:
    """Absolute path of a file in the data folder."""
    return str(data_dir / name)


def set_longitude_range(df, end_type='360'):
    """Switch longitudes to -180..180 (end_type '180') or 0..360 ('360'), from crusoe.oceantools."""
    df = df.copy()
    if end_type == '180':
        inds = df['longitude'] > 180
        df.loc[inds, 'longitude'] = df.loc[inds, 'longitude'] - 360
    elif end_type == '360':
        inds = df['longitude'] < 0
        df.loc[inds, 'longitude'] = df.loc[inds, 'longitude'] + 360
    return df


def import_trainval(type='combined'):
    """Training/validation data: 'combined', 'bgcArgo', or anything else for 'socatv2025'."""
    combined_trainval = pd.read_csv(data_path('clustering_results/P2_combined_trainval_pc8_gmm6_dbar500.csv'))

    if type == 'combined':
        output = combined_trainval.copy()
    elif type == 'bgcArgo':
        output = combined_trainval[combined_trainval.platform == 'bgcArgo']
    else:
        output = combined_trainval[combined_trainval.platform == 'socatv2025']
    return output


# --- output options ---

default_savepath = str(figures_dir)
filetypes = ('pdf', 'png')


def add_output_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add --savepath and -filetype to a script's parser."""
    parser.add_argument('--savepath', default=default_savepath,
                        help=f'output directory, absolute or relative (default: {default_savepath})')
    parser.add_argument('-filetype', '--filetype', choices=filetypes, default='png',
                        help='output file type (default: png)')
    return parser


def output_args(description: str | None = None) -> argparse.Namespace:
    """Parse the command line of a script that has no options besides the output ones."""
    return add_output_args(argparse.ArgumentParser(description=description)).parse_args()


def output_path(args: argparse.Namespace, name: str) -> str:
    """<savepath>/<name>.<filetype>; ``name`` has no extension."""
    directory = Path(args.savepath).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    return str(directory / f'{name}.{args.filetype}')
