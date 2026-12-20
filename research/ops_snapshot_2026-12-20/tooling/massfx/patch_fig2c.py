import sys
p = sys.argv[1]; s = open(p).read()
def R(o, n):
    global s
    assert s.count(o) == 1, o[:70]; s = s.replace(o, n)
R("axD.scatter(cx_(mcN), cy_(mcN), s=2.2, marker='o', color='#8d8b83', lw=0, zorder=6)",
"""import pandas as pd
from pyproj import Transformer
_cy = pd.read_parquet('/mnt/e/Datasets/houfin/joint_observations_20261102/cbc_1902_1966/circle_years.parquet')
_cy = _cy[_cy['year_end'] <= 1950]; _cy = _cy.assign(c0=_cy['count'].fillna(0))
_cz = _cy.groupby('abbrev').agg(lat=('latitude', 'first'), lon=('longitude', 'first'), tot=('c0', 'sum'), n=('c0', 'size'))
_cz = _cz[_cz['tot'] == 0]                                               # circles that recorded no House Finch in any count to 1950
_px, _py = Transformer.from_crs('EPSG:4326', 'ESRI:102003', always_xy=True).transform(_cz['lon'].values, _cz['lat'].values)
axD.scatter(_px, _py, s=1.6, marker='o', color='#8d8b83', lw=0, zorder=6)
cbc_none_circles = int(len(_cz)); cbc_none_circles_east95 = int((_cz['lon'] > -95).sum()); cbc_none_circle_years = int(_cz['n'].sum())""")
R("cbc_none_cells=int(len(mcN))", "cbc_none_cells=int(len(mcN)), cbc_none_circles=cbc_none_circles, cbc_none_circles_east_of_95W=cbc_none_circles_east95, cbc_none_circle_years=cbc_none_circle_years")
R("grey dots, cells whose Christmas Bird Count circles recorded no House Finch in any count to 1950.",
  "grey dots, Christmas Bird Count circles that recorded no House Finch in any count to 1950 ({cbc_none_circles} circles, {cbc_none_circle_years} circle-years, {cbc_none_circles_east95} east of 95° W; from the full 1902–1966 count table, most eastern circles are not scored in the fit).")
open(p, 'w').write(s); print('patched')
