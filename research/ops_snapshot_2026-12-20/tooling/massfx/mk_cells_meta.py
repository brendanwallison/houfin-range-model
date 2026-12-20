"""Step 1 feasibility: early CBC lists (production aux cbc_presence_early_w) and breeding specimen presence lists
(specimens_v2) by decade x CEC Level I on the FIELD54 land grid; also writes cells_meta.npz (lon/lat/CEC L1 per land cell)
for the later steps. Read-only on all inputs."""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, '/mnt/e/Datasets/houfin/localprod_mirror/research/field54/code_bc')
from src.data.preprocess.bbs import load_grid_reference, MASK_PATH
from src.config_utils import load_data_config
import rasterio, geopandas as gpd
from pyproj import Transformer

EA = Path('/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/noinv/joint')
PROD = Path('/work/07980/bwa386/ls6/houfin/research/field54/runs/field54_prod')
SPEC = Path('/work/07980/bwa386/ls6/houfin/research/field54/nomgmt/specimens_v2/specimen_presence_breeding.npz')

land, *_ = load_grid_reference(MASK_PATH)
land = np.asarray(land, bool)
cells = np.argwhere(land)
cid = -np.ones(land.shape, int); cid[cells[:, 0], cells[:, 1]] = np.arange(len(cells))
with rasterio.open(load_data_config()['grid']['ref_raster']) as ds:
    x, y = rasterio.transform.xy(ds.transform, cells[:, 0], cells[:, 1]); crs = ds.crs
x, y = np.asarray(x), np.asarray(y)
lon, lat = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True).transform(x, y)
g = gpd.read_file('/mnt/e/Datasets/houfin/external/cec_ecoregions_l1/unz/NA_CEC_Eco_Level1.shp')
pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon, lat), crs='EPSG:4326').to_crs(g.crs)
j = gpd.sjoin(pts, g[['NA_L1CODE', 'NA_L1NAME', 'geometry']], how='left', predicate='within')
j = j[~j.index.duplicated()]
import pandas as pd
num = lambda s: pd.to_numeric(s, errors='coerce').fillna(0).astype(int).to_numpy()
l1 = num(j['NA_L1CODE'])
names = dict(zip(num(g['NA_L1CODE']), g['NA_L1NAME']))
# nearest land polygon for unassigned / water-coded coastal centres
g = g[num(g['NA_L1CODE']) > 0]
miss = l1 == 0
if miss.any():
    nn = gpd.sjoin_nearest(pts[miss], g[['NA_L1CODE', 'geometry']], how='left')
    nn = nn[~nn.index.duplicated()]
    l1[miss] = num(nn['NA_L1CODE'])
np.savez(EA/'cells_meta.npz', rows=cells[:, 0], cols=cells[:, 1], lon=lon, lat=lat, l1=l1, x_km=x/1000., y_km=y/1000.)

