# Ram Setu: topo-bathymetric map and crest profile

A reproducible map of **Ram Setu** (Rama's Bridge / Adam's Bridge), the chain of shoals and sandbars between
Pamban (Rameswaram) Island, India, and Mannar Island, Sri Lanka. Land elevation (Copernicus GLO-30) is merged
with sea-floor depth (GEBCO 2026) on one UTM 44N grid. The script traces the shoal chain, maps it in a
manuscript-style chart, and extracts the crest elevation along the traced path.

![Ram Setu map](out/200m/ramsetu_map.png)

![Crest profile along the traced path](out/200m/ramsetu_profile.png)

## What it does

1. Reprojects GEBCO (cubic) and GLO-30 (area average) onto a common UTM 44N (EPSG:32644) grid.
2. Uses GLO-30 only where it is above 0 m (it reports open water as 0 m) and GEBCO everywhere else.
3. Traces the **path**: for each station between A and B, the cross-axis centroid of the shoal band
   (shallower than -4 m), smoothed over 1.5 km.
4. Draws the map: hillshaded sea floor (multi-directional light, 250x vertical exaggeration by default),
   hillshaded land, smoothed depth contours, the shoal band in its own colour ramp, the traced path with 5 km
   chainage, a lon/lat graticule, a 10 km UTM grid, legend, scale bar, locator inset and a details footer.
5. Takes the **crest profile**: the maximum elevation across +-2.5 km perpendicular to the path, with the big
   landmasses (Mannar, the Dhanushkodi spit) masked out.

Result at 200 m: path length 30.4 km; crest median -0.9 m, maximum +0.9 m, deepest saddle -1.9 m.

## Repository layout

```
ramsetu.py            the whole pipeline
requirements.txt
data/
  gebco_clip.tif                                  GEBCO 2026 clip, 77-83.6E, 7-12.4N (15 arc-second)
  Copernicus_DSM_COG_10_N09_00_E079_00_DEM.tif    GLO-30 tile
  Copernicus_DSM_COG_10_N09_00_E080_00_DEM.tif    GLO-30 tile
  GEBCO_docs/                                     GEBCO terms of use and grid documentation
out/
  200m/   and   100m/
    ramsetu_map.png | .pdf | .jpg                 map (PNG screen, PDF vector print, JPEG 300 dpi)
    ramsetu_profile.png                           crest profile
    ramsetu_crest.csv                             distance_m, crest_m
    ramsetu_path_utm44n.csv                       traced path, x_m, y_m (EPSG:32644)
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python ramsetu.py                                     # 200 m grid -> out/200m/
python ramsetu.py --res 100                           # 100 m grid -> out/100m/
```

Useful options (`python ramsetu.py --help` lists all):

| Option | Default | Meaning |
|---|---|---|
| `--res` | 200 | grid resolution, m |
| `--start LON LAT` / `--end LON LAT` | 79.437 9.160 / 79.685 9.081 | ends of the search axis (Dhanushkodi spit tip to Mannar's west tip) |
| `--half-w` | 2500 | profile half-width either side of the path, m |
| `--bathy-exag` | 250 | vertical exaggeration of the sea-floor hillshade |
| `--map-pad` | 18 | map margin around the axis, km |
| `--author` | Pratyush Dhungana | credit line printed on the map |
| `--out` | `out/<res>m` | output folder |

Outputs: the map as PNG, PDF and 300 dpi JPEG, plus the profile and the CSVs listed above.

**Windows / PostGIS note:** a PostgreSQL or PostGIS install can set a system-wide `PROJ_LIB` or `GDAL_DATA`
that breaks rasterio's CRS handling. The script clears those variables for its own process, so nothing needs
changing on your machine.

## Data sources and licences

| Data | Use | Citation / licence |
|---|---|---|
| **GEBCO 2026 Grid** | sea-floor depth | GEBCO Compilation Group (2026) GEBCO 2026 Grid, doi: [10.5285/4f68d5c7-45eb-f999-e063-7086abc036fa](https://doi.org/10.5285/4f68d5c7-45eb-f999-e063-7086abc036fa). Public domain; copying and redistribution allowed with attribution. **Not for navigation or safety at sea.** See `data/GEBCO_docs/`. |
| **Copernicus DEM GLO-30** | land elevation | Contains Copernicus DEM data: (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA; all rights reserved. Tiles are the public COG release (AWS Open Data). Check the [Copernicus DEM licence](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM) before redistributing beyond this repository. |

The code is MIT-licensed (see `LICENSE`). The maps are derived from the data above and carry its attribution.

## Caveats

- GEBCO is about 450 m native. Resampling to 200 m or 100 m adds no real seabed detail, and in shallow areas
  the grid is largely interpolated. The relief shading shows large-scale shape only.
- Vertical datums are not harmonised (GEBCO is relative to sea level, GLO-30 to EGM2008), so crest elevations
  are relative and a metre-level difference is not meaningful.
- The traced path and the shoal band depend on the -4 m threshold, the 3.5 km corridor and the smoothing length
  (all set in `ridge_path` and `plot_map`). It is a data-derived centreline, not a surveyed alignment.
- Place names on the map are positioned approximately.
- The Ramayana reference in the map footer describes the name's tradition. This project maps shoals from
  elevation data and makes no claim about their origin.

## Author

Pratyush Dhungana
