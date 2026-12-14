
from figure_helper import output_args, output_path, data_path, set_longitude_range, import_trainval

import pygmt
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import importlib
from si_cluster_maps_variedK import label_parallels

out_name = 'DATA_2dhistmap_2x2bins'   # saved as <savepath>/<out_name>.<filetype>
pcm_params = 'pc8_gmm6_dbar500'

# (c) Core-Argo: the 2014-2023 samples the mapping is applied to
core_argo_path = data_path('regression_inputs/P2_coreArgo_application_2014-2023.parquet')
# Core-Argo has ~100 samples per 2 deg cell (median), so panel c gets its own cpt:
# bands of core_step up to core_max, more than that in the top band (colorbar arrow)
core_step, core_max = 25, 250

bgcArgo_trainval = import_trainval('bgcArgo')
socat_trainval = import_trainval('socatv2025')
coreArgo = pd.read_parquet(core_argo_path, columns=['latitude', 'longitude'])

socat_trainval = set_longitude_range(socat_trainval, end_type='180')
bgcArgo_trainval = set_longitude_range(bgcArgo_trainval, end_type='180')
coreArgo = set_longitude_range(coreArgo, end_type='180')

map_width = 5.5   # cm, each of the three maps
map_step = 6.3    # cm between the maps' left edges (room for the 60E / 60W labels)

# %% 

def main(out_pdf: str):
    figure_data_distribution_2dhist(
        socat_trainval=socat_trainval,
        bgcArgo_trainval=bgcArgo_trainval,
        coreArgo=coreArgo,
        out_pdf = out_pdf,
        binsize=2,
        obsmax=10)
    

def histogram_grid(
    df: pd.DataFrame,
    region: list,
    binsize: int,
    obsmax: int,
) -> Path:
    """Bin observation counts onto a pixel-registered grid and save as netCDF.
    """
    grid = pygmt.xyz2grd(
        x=df["longitude"].to_numpy(),
        y=df["latitude"].to_numpy(),
        z=np.zeros(len(df)),
        region=region,
        spacing=binsize,
        registration="p",   # pixel node = center of grid cell 
        duplicate="n",      # make count 
    )
    grid = grid.clip(max=obsmax)
    grid = grid.pad(x=1, mode="wrap").pad(y=(0, 1), mode="edge")

    west, east, south, north = region
    half = binsize / 2

    # coordinates are cell centers, so GMT reads them as gridline nodes
    grid = grid.assign_coords(
        x=np.arange(west - half, east + binsize, binsize),
        y=np.arange(south + half, north + binsize, binsize),
    )

    grid_path = Path(tempfile.mkstemp(suffix="_2dhist.nc")[1])
    grid.to_netcdf(grid_path)

    return grid_path

def figure_data_distribution_2dhist(
    socat_trainval: pd.DataFrame,
    bgcArgo_trainval: pd.DataFrame,
    coreArgo: pd.DataFrame,
    out_pdf: str = "DATA_2dhistmap.pdf",
    binsize: int = 2,
    obsmax: int = 10,
) -> pygmt.Figure:
    """Observation counts per bin"""
    # outer edge -36° keeps a whole number of 2° cells from the pole
    region = [-180, 180, -90, -36]
    projection = f"S0/-90/{map_width}c"

    grids = [histogram_grid(socat_trainval, region, binsize, obsmax),
             histogram_grid(bgcArgo_trainval, region, binsize, obsmax),
             histogram_grid(coreArgo, region, binsize, core_max + 1)]

    pygmt.config(
        MAP_FRAME_TYPE="plain",
        FONT_LABEL="9p,Helvetica",
        FONT_ANNOT_PRIMARY="8p,Helvetica",
        MAP_GRID_PEN_PRIMARY="0.2p,gray75",
        MAP_TICK_PEN_PRIMARY="0.6p,black",
        MAP_FRAME_PEN="0.8p,black",
    )

    # Discrete CPTs
    trainval_cpt = Path(tempfile.mkstemp(suffix="_trainval.cpt")[1])
    core_cpt = Path(tempfile.mkstemp(suffix="_core.cpt")[1])
    pygmt.grd2cpt(grid=str(grids[1]), cmap="cmocean/amp", series=[0.5, obsmax + 0.5, 1],
                  continuous=False, background=True, output=str(trainval_cpt))
    pygmt.grd2cpt(grid=str(grids[2]), cmap="cmocean/amp", series=[0, core_max, core_step],
                  continuous=False, background=True, output=str(core_cpt))
    cpts = [trainval_cpt, trainval_cpt, core_cpt]

    annot_config = dict(
        FORMAT_GEO_MAP="dddF",
        MAP_ANNOT_OBLIQUE="anywhere",
        MAP_GRID_PEN_PRIMARY="0.2p,gray30",
        FONT_ANNOT_PRIMARY="8p,Helvetica,gray30",
    )
    annot_frame = ["WSNE", "xa60"]

    fig = pygmt.Figure()

    for i, (grid_path, cpt, label) in enumerate(zip(grids, cpts, ["a.", "b.", "c."])):
        if i > 0:
            fig.shift_origin(xshift=f"{map_step}c")
        with pygmt.config(MAP_ANNOT_OBLIQUE="anywhere"):
            fig.basemap(region=region, projection=projection, frame=["wsne+ggray80", "xa60g60", "ya10g10"])
        fig.grdimage(grid=str(grid_path),
                     region=region, projection=projection,
                     cmap=str(cpt),
                     interpolation="n", # nearest neighbor
                     nan_transparent=True,  # empty cells show the background
                     dpi=600)
        fig.basemap(frame='g')
        fig.coast(region=region, projection=projection, shorelines="0.5p,black", land="gray55")
        with pygmt.config(**annot_config):
            fig.basemap(frame=annot_frame)
        label_parallels(fig, 8)
        fig.text(position="TL", text=label, offset="0.1c/-0.1c", font="11p,Helvetica-Bold,black")

        if i in (1, 2):
            cbar_length = 4.5
            font_scale = np.sqrt(15 / cbar_length)
            x_offset = -map_step / 2 if i == 1 else 0
            frame = ["xa2f1+lObservations"] if i == 1 else [f"xa{2 * core_step}f{core_step}+lObservations"]
            with pygmt.config(FONT_LABEL=f"{9 * font_scale:.1f}p,Helvetica",
                              FONT_ANNOT_PRIMARY=f"{8 * font_scale:.1f}p,Helvetica"):
                # +ef: arrow on the right end, since higher counts are clipped into the top band
                fig.colorbar(cmap=str(cpt), position=f"JBC+w{cbar_length}c/0.3c+o{x_offset}c/0.8c+h+ef",
                             frame=frame)

    fig.savefig(out_pdf, dpi=600)

    for p in (*grids, trainval_cpt, core_cpt):
        p.unlink(missing_ok=True)

    return fig


if __name__ == "__main__":
    main(output_path(output_args(__doc__), out_name))
