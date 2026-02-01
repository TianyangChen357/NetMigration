#!/usr/bin/env python3
"""
Export two GDP stacks (2000–2019) from yearly GDP GeoTIFFs:

1) RAW STACK (no spatial transformation):
   - Stacks GDP2000.tif ... GDP2019.tif exactly as they are.
   - Requires all GDP rasters share identical CRS/transform/shape.

2) ALIGNED + SUM-PRESERVING STACK (to match net migration raster grid):
   - Matches CRS/resolution/extent/transform (cell alignment) of:
       data/raster_netMgr_2000_2019_annual.tif
   - Uses sum-preserving areal redistribution for GDP totals:
       fine_value = coarse_total * (fine_cell_area / coarse_cell_area)
     where coarse_total and coarse_cell_area are mapped to fine grid by nearest-neighbor reproject.

Inputs:
  - Template (net migration): data/raster_netMgr_2000_2019_annual.tif
  - GDP yearly files:        data/025d/GDP{year}.tif   for year=2000..2019

Outputs (edit if you want different names/locations):
  - data/025d/GDP_2000_2019_stacked_raw.tif
  - data/025d/GDP_2000_2019_aligned_sum_preserving.tif
"""

from pathlib import Path
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling


# ----------------------------
# User-configurable paths
# ----------------------------
TEMPLATE_PATH = Path(r"data\raster_netMgr_2000_2019_annual.tif")
GDP_DIR = Path(r"data\025d")

OUT_RAW = "GDP_2000_2019_stacked_raw.tif"
OUT_ALIGNED = "GDP_2000_2019_aligned_sum_preserving.tif"

YEARS = list(range(2000, 2020))  # 2000–2019 inclusive


def cell_area_weights_geographic(transform, height, width):
    """
    Compute per-cell relative area weights for a geographic lon/lat grid (e.g., EPSG:4326).
    Area on a sphere is proportional to:
        dlon_rad * (sin(lat_n) - sin(lat_s))
    Returns (height, width) float64 array with relative areas (constant scale factor omitted).
    """
    dlon = transform.a
    # transform.e is typically negative for north-up rasters
    rows = np.arange(height, dtype=np.float64)

    lat_n = transform.f + rows * transform.e
    lat_s = lat_n + transform.e

    deg2rad = np.pi / 180.0
    dlon_rad = abs(dlon) * deg2rad
    lat_n_rad = lat_n * deg2rad
    lat_s_rad = lat_s * deg2rad

    row_area = dlon_rad * (np.sin(lat_n_rad) - np.sin(lat_s_rad))
    row_area = np.abs(row_area)

    return np.repeat(row_area[:, None], width, axis=1).astype(np.float64)


def main():
    # ----------------------------
    # Locate GDP files
    # ----------------------------
    year_to_path = {}
    for y in YEARS:
        p = GDP_DIR / f"GDP{y}.tif"
        if not p.exists():
            raise FileNotFoundError(f"Missing GDP file: {p}")
        year_to_path[y] = p

    # ----------------------------
    # 1) RAW STACK (no transform)
    # ----------------------------
    ref_path = year_to_path[YEARS[0]]
    with rasterio.open(ref_path) as ref:
        ref_profile = ref.profile.copy()
        ref_crs = ref.crs
        ref_transform = ref.transform
        ref_w, ref_h = ref.width, ref.height
        ref_count = len(YEARS)
        ref_profile.update(count=ref_count)

    # Validate all GDP rasters match exactly (required for raw stack)
    for y in YEARS[1:]:
        with rasterio.open(year_to_path[y]) as src:
            if src.crs != ref_crs:
                raise ValueError(f"[RAW STACK] CRS mismatch vs {ref_path.name}: {year_to_path[y]}")
            if src.transform != ref_transform:
                raise ValueError(f"[RAW STACK] Transform/cell alignment mismatch vs {ref_path.name}: {year_to_path[y]}")
            if src.width != ref_w or src.height != ref_h:
                raise ValueError(f"[RAW STACK] Shape mismatch vs {ref_path.name}: {year_to_path[y]}")

    
    with rasterio.open(OUT_RAW, "w", **ref_profile) as dst:
        for band_idx, y in enumerate(YEARS, start=1):
            with rasterio.open(year_to_path[y]) as src:
                arr = src.read(1)
            dst.write(arr, band_idx)
            dst.set_band_description(band_idx, f"GDP_{y}")

    print(f"RAW stack written:\n  {OUT_RAW}")

    # ----------------------------
    # 2) ALIGNED + SUM-PRESERVING STACK
    # ----------------------------
    with rasterio.open(TEMPLATE_PATH) as tpl:
        tpl_crs = tpl.crs
        tpl_transform = tpl.transform
        tpl_w, tpl_h = tpl.width, tpl.height
        tpl_nodata = tpl.nodata

    dst_nodata = tpl_nodata if tpl_nodata is not None else -9999.0

    out_profile = {
        "driver": "GTiff",
        "width": tpl_w,
        "height": tpl_h,
        "count": len(YEARS),
        "crs": tpl_crs,
        "transform": tpl_transform,
        "dtype": "float32",
        "nodata": float(dst_nodata),
        "tiled": True,
        "compress": "deflate",
        "predictor": 2,
        "bigtiff": "if_safer",
        "blockxsize": 256,
        "blockysize": 256,
    }

    tpl_is_geo = bool(getattr(tpl_crs, "is_geographic", False))
    fine_area = cell_area_weights_geographic(tpl_transform, tpl_h, tpl_w) if tpl_is_geo else None


    with rasterio.open(OUT_ALIGNED, "w", **out_profile) as dst:
        for band_idx, y in enumerate(YEARS, start=1):
            src_path = year_to_path[y]
            print(f"[{band_idx}/{len(YEARS)}] Align + sum-preserve: {src_path.name}")

            with rasterio.open(src_path) as src:
                src_arr = src.read(1).astype(np.float64)
                src_crs = src.crs
                src_transform = src.transform
                src_nodata = src.nodata
                src_is_geo = bool(getattr(src_crs, "is_geographic", False))

                coarse_total_on_fine = np.full((tpl_h, tpl_w), np.nan, dtype=np.float64)
                coarse_area_on_fine = np.full((tpl_h, tpl_w), np.nan, dtype=np.float64)

                if tpl_is_geo and src_is_geo:
                    # Compute coarse cell areas (relative) on source grid
                    src_area = cell_area_weights_geographic(src_transform, src.height, src.width)

                    # Map coarse totals to fine grid by nearest parent assignment
                    reproject(
                        source=src_arr,
                        destination=coarse_total_on_fine,
                        src_transform=src_transform,
                        src_crs=src_crs,
                        src_nodata=src_nodata,
                        dst_transform=tpl_transform,
                        dst_crs=tpl_crs,
                        dst_nodata=np.nan,
                        resampling=Resampling.nearest,
                    )

                    # Map coarse areas to fine grid by nearest parent assignment
                    reproject(
                        source=src_area,
                        destination=coarse_area_on_fine,
                        src_transform=src_transform,
                        src_crs=src_crs,
                        src_nodata=None,
                        dst_transform=tpl_transform,
                        dst_crs=tpl_crs,
                        dst_nodata=np.nan,
                        resampling=Resampling.nearest,
                    )

                    out = np.full((tpl_h, tpl_w), float(dst_nodata), dtype=np.float64)

                    valid = np.isfinite(coarse_total_on_fine) & np.isfinite(coarse_area_on_fine) & (coarse_area_on_fine > 0)
                    if src_nodata is not None:
                        valid &= (coarse_total_on_fine != src_nodata)

                    # Sum-preserving areal redistribution
                    out[valid] = coarse_total_on_fine[valid] * (fine_area[valid] / coarse_area_on_fine[valid])

                else:
                    # Fallback (non-geographic CRS): uniform split by integer scale ratio if possible
                    out = np.full((tpl_h, tpl_w), float(dst_nodata), dtype=np.float64)

                    reproject(
                        source=src_arr,
                        destination=coarse_total_on_fine,
                        src_transform=src_transform,
                        src_crs=src_crs,
                        src_nodata=src_nodata,
                        dst_transform=tpl_transform,
                        dst_crs=tpl_crs,
                        dst_nodata=np.nan,
                        resampling=Resampling.nearest,
                    )

                    try:
                        src_dx = abs(src_transform.a)
                        src_dy = abs(src_transform.e)
                        tpl_dx = abs(tpl_transform.a)
                        tpl_dy = abs(tpl_transform.e)
                        rx = round(src_dx / tpl_dx)
                        ry = round(src_dy / tpl_dy)
                        split = float(rx * ry) if (rx > 0 and ry > 0) else 1.0
                    except Exception:
                        split = 1.0

                    valid = np.isfinite(coarse_total_on_fine)
                    if src_nodata is not None:
                        valid &= (coarse_total_on_fine != src_nodata)

                    out[valid] = coarse_total_on_fine[valid] / split

                dst.write(out.astype(np.float32), band_idx)
                dst.set_band_description(band_idx, f"GDP_{y}")

        dst.update_tags(
            TEMPLATE=str(TEMPLATE_PATH.resolve()),
            METHOD="sum_preserving_areal_nearest_parent",
        )

    print(f"Aligned sum-preserving stack written:\n  {OUT_ALIGNED}")


if __name__ == "__main__":
    main()
