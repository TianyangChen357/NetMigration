# 1-extract_raster_match_netmgr_lag30_lag50_loop.py
#
# REVISED: compute lag means/slopes AFTER warping annual series to NetMGR grid.
#
# For each variable in {"pre","tmp"}:
#   1) Annual series 1950..2019:
#        a) RAW4326 (native CRU grid)
#        b) MATCH_NETMGR (warped to template)
#   2) For each lag in {30,50} on MATCH_NETMGR annual series:
#        a) Lag-L mean for target years 2000..2019 (band y uses y-L..y-1)
#        b) Lag-L slope for target years 2000..2019 (linear trend over y-L..y-1)
#
# NOTE on resampling:
#   - tmp: bilinear is appropriate
#   - pre: if you keep units as mm/year (an intensive depth), bilinear/average are common.
#          "sum-preserving" is not well-defined for mm unless you convert to volume (mm * cell area).
#
# Usage:
#   python 1-extract_raster_match_netmgr_lag30_lag50_loop.py

import os
import numpy as np
import xarray as xr
import rasterio
from rasterio.transform import from_origin
from rasterio.enums import Resampling
from rasterio.warp import reproject
from datetime import datetime


# Force PROJ to use the conda environment's proj.db, not PostGIS's
if "CONDA_PREFIX" in os.environ:
    os.environ["PROJ_LIB"] = os.path.join(os.environ["CONDA_PREFIX"], "Library", "share", "proj")
    os.environ.pop("PROJ_DATA", None)  # avoid conflicts if set
    os.environ.pop("PROJ_NETWORK", None)

# -----------------------
# User configuration
# -----------------------
INFILES = {
    "tmp": r"./data/tmp.dat.nc",
    "pre": r"./data/pre.dat.nc",
}

START, END = 1950, 2019
TARGET_START, TARGET_END = 2000, 2019
LAGS = [30, 50]

TEMPLATE_TIF = r"./data/raster_netMgr_2000_2019_annual.tif"

NODATA_OUT = -9999.0

# Resampling for warping annual series to template grid (BEFORE trend estimation)
WARP_RESAMPLING = {
    "tmp": Resampling.bilinear,
    "pre": Resampling.bilinear,  # consider Resampling.average if you prefer
}

# Overviews resampling (metadata / pyramids only)
OVERVIEW_RESAMPLING = Resampling.average


# -----------------------
# Helpers
# -----------------------
def annualize(ds: xr.Dataset, var: str, start: int, end: int) -> xr.DataArray:
    da = ds[var].sel(time=slice(f"{start}-01-01", f"{end}-12-31"))
    if var == "pre":
        out = da.resample(time="YE").sum(skipna=True)
    elif var == "tmp":
        out = da.resample(time="YE").mean(skipna=True)
    else:
        raise ValueError("var must be 'pre' or 'tmp'.")

    years = out["time"].dt.year.values.tolist()
    if not (years and years[0] == start and years[-1] == end):
        raise ValueError(f"Year slice mismatch: got {years[:3]}...{years[-3:]}, expected {start}..{end}")
    return out


def build_cru_transform(lat: np.ndarray, lon: np.ndarray):
    if lat.ndim != 1 or lon.ndim != 1 or len(lat) < 2 or len(lon) < 2:
        raise ValueError("Expected regular 1D lat/lon coordinates.")
    xres = float(np.diff(lon).mean())
    yres = float(np.diff(lat).mean())
    if xres <= 0 or yres == 0:
        raise ValueError("Invalid resolution from lon/lat.")
    yres_abs = abs(yres)

    west = float(lon.min() - xres / 2.0)
    north = float(lat.max() + yres_abs / 2.0)
    return from_origin(west, north, xres, yres_abs)


def write_multiband_geotiff_raw4326(
    out_tif: str,
    da_time_lat_lon: xr.DataArray,
    nodata: float,
    units: str,
    title: str,
    note: str,
    band_prefix: str,
):
    """
    Write a multiband GeoTIFF on the native CRU grid (EPSG:4326), using lat/lon coords.
    """
    lats = da_time_lat_lon["lat"].values
    lons = da_time_lat_lon["lon"].values
    transform = build_cru_transform(lats, lons)
    crs = "EPSG:4326"

    years = da_time_lat_lon["time"].dt.year.values.tolist()
    height, width = len(lats), len(lons)
    nbands = len(years)

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": nbands,
        "dtype": "float32",
        "crs": crs,
        "transform": transform,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "compress": "LZW",
        "predictor": 2,
        "nodata": nodata,
        "BIGTIFF": "IF_SAFER",
    }

    with rasterio.open(out_tif, "w", **profile) as dst:
        for bidx, y in enumerate(years, start=1):
            arr = da_time_lat_lon.sel(time=str(y)).squeeze(drop=True).values.astype("float32")

            # North-up: flip if lats ascend south->north
            if lats[0] < lats[-1]:
                arr = arr[::-1, :]

            arr = np.where(np.isfinite(arr), arr, nodata).astype("float32")
            dst.write(arr, bidx)

            dst.set_band_description(bidx, f"{band_prefix}_{y}")
            dst.update_tags(bidx, YEAR=str(y), UNITS=units)

        dst.build_overviews([2, 4, 8, 16], OVERVIEW_RESAMPLING)
        dst.update_tags(ns="rio_overview", resampling=str(OVERVIEW_RESAMPLING))

        dst.update_tags(
            TITLE=title,
            VARIABLE=band_prefix,
            YEARS=f"{years[0]}-{years[-1]}",
            UNITS=units,
            GENERATED=datetime.utcnow().isoformat(timespec="seconds") + "Z",
            NOTE=note,
        )

    return years


def warp_to_template(src_tif: str, template_tif: str, out_tif: str, resampling: Resampling, nodata_out: float):
    """
    Warp a multiband GeoTIFF to match template CRS/transform/shape exactly.
    """
    with rasterio.open(template_tif) as tmpl, rasterio.open(src_tif) as src:
        dst_profile = tmpl.profile.copy()
        dst_profile.update(
            driver="GTiff",
            count=src.count,
            dtype="float32",
            nodata=nodata_out,
            compress="LZW",
            predictor=2,
            tiled=True,
            BIGTIFF="IF_SAFER",
        )

        # Clamp blocks for small rasters
        if dst_profile.get("tiled", False):
            dst_profile["blockxsize"] = min(256, dst_profile["width"])
            dst_profile["blockysize"] = min(256, dst_profile["height"])

        with rasterio.open(out_tif, "w", **dst_profile) as dst:
            for b in range(1, src.count + 1):
                dst_arr = np.full((tmpl.height, tmpl.width), nodata_out, dtype="float32")

                reproject(
                    source=rasterio.band(src, b),
                    destination=dst_arr,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    src_nodata=src.nodata,
                    dst_transform=tmpl.transform,
                    dst_crs=tmpl.crs,
                    dst_nodata=nodata_out,
                    resampling=resampling,
                )

                dst.write(dst_arr, b)

                desc = src.descriptions[b - 1]
                if desc:
                    dst.set_band_description(b, desc)

                tags = src.tags(b)
                if tags:
                    dst.update_tags(b, **tags)

            dst.update_tags(**src.tags())
            dst.update_tags(
                TEMPLATE=os.path.basename(template_tif),
                NOTE2="Warped to match TEMPLATE grid exactly (CRS/resolution/alignment/extent/shape).",
                WARP_RESAMPLING=str(resampling),
                WARPED=datetime.utcnow().isoformat(timespec="seconds") + "Z",
            )

            dst.build_overviews([2, 4, 8, 16], OVERVIEW_RESAMPLING)
            dst.update_tags(ns="rio_overview", resampling=str(OVERVIEW_RESAMPLING))


def verify_same_grid(template_tif: str, candidate_tif: str):
    """Hard-verify CRS, transform, width/height, and resolution match exactly."""
    with rasterio.open(template_tif) as t, rasterio.open(candidate_tif) as c:
        checks = {
            "crs": (t.crs == c.crs, t.crs, c.crs),
            "transform": (t.transform == c.transform, t.transform, c.transform),
            "shape": ((t.width, t.height) == (c.width, c.height), (t.width, t.height), (c.width, c.height)),
            "res": (t.res == c.res, t.res, c.res),
        }
        bad = [k for k, v in checks.items() if not v[0]]
        if bad:
            msg = ["Spatial configuration mismatch:"]
            for k in bad:
                ok, a, b = checks[k]
                msg.append(f"  - {k} differs\n    template:  {a}\n    output:    {b}")
            raise AssertionError("\n".join(msg))
        print(f"VERIFY OK: {os.path.basename(candidate_tif)} matches template grid exactly.")


def read_multiband_as_time_cube(tif_path: str, nodata: float):
    """
    Read a multiband GeoTIFF (already on template grid) into:
      data: float32 array of shape (T, H, W)
      years: list[int] parsed from band descriptions or YEAR tags
      profile: rasterio profile (transform/crs/shape)
      band_descriptions: list[str]
    """
    with rasterio.open(tif_path) as src:
        data = src.read().astype("float32")  # (bands, H, W)
        profile = src.profile.copy()
        descs = list(src.descriptions)

        years = []
        for b in range(1, src.count + 1):
            tags = src.tags(b)
            y = tags.get("YEAR")
            if y is None and descs[b - 1]:
                # Try parse suffix after last underscore
                try:
                    y = str(int(descs[b - 1].split("_")[-1]))
                except Exception:
                    y = None
            if y is None:
                raise ValueError(f"Cannot determine YEAR for band {b} in {tif_path}.")
            years.append(int(y))

        # Convert nodata to NaN for computation
        data = np.where(data == nodata, np.nan, data)

    return data, years, profile, descs


def compute_lag_mean_and_slope_from_cube(
    data: np.ndarray,
    years: list,
    lag: int,
    target_start: int,
    target_end: int,
):
    """
    Compute lagged mean and slope on an already-aligned cube.
    data: (T, H, W) float32 with NaNs for missing
    years: length T list of ints
    Returns:
      out_mean: (T_out, H, W)
      out_slope: (T_out, H, W)
      out_years: list[int] for target years
    Strict window: requires all lag years finite for each pixel within the window.
    Window for year y uses years [y-lag, ..., y-1].
    """
    year_to_idx = {y: i for i, y in enumerate(years)}

    out_years = list(range(target_start, target_end + 1))
    H, W = data.shape[1], data.shape[2]
    out_mean = np.full((len(out_years), H, W), np.nan, dtype="float32")
    out_slope = np.full((len(out_years), H, W), np.nan, dtype="float32")

    x = np.arange(lag, dtype="float32")
    xc = x - x.mean()
    denom = np.sum(xc * xc).astype("float32")  # scalar

    for oy, y in enumerate(out_years):
        # We need indices for y-lag .. y-1
        needed = list(range(y - lag, y))
        if any(yy not in year_to_idx for yy in needed):
            # not enough history in the time cube
            continue

        idxs = [year_to_idx[yy] for yy in needed]
        win = data[idxs, :, :]  # (lag, H, W)

        finite = np.isfinite(win).all(axis=0)  # (H,W)
        if not finite.any():
            continue

        m = np.nanmean(win, axis=0).astype("float32")
        # slope = sum(win * xc) / denom, computed along lag axis
        s = (np.sum(win * xc[:, None, None], axis=0) / denom).astype("float32")

        out_mean[oy, :, :] = np.where(finite, m, np.nan)
        out_slope[oy, :, :] = np.where(finite, s, np.nan)

    return out_mean, out_slope, out_years


def write_template_multiband(
    out_tif: str,
    cube: np.ndarray,           # (T, H, W), values may be NaN
    years: list,                # length T
    template_profile: dict,
    nodata: float,
    units: str,
    title: str,
    note: str,
    band_prefix: str,
):
    """
    Write a multiband GeoTIFF using the TEMPLATE grid profile (CRS/transform/shape).
    """
    if cube.ndim != 3:
        raise ValueError("cube must be (T,H,W).")

    prof = template_profile.copy()
    prof.update(
        driver="GTiff",
        count=cube.shape[0],
        dtype="float32",
        nodata=nodata,
        compress="LZW",
        predictor=2,
        tiled=True,
        BIGTIFF="IF_SAFER",
    )

    if prof.get("tiled", False):
        prof["blockxsize"] = min(256, prof["width"])
        prof["blockysize"] = min(256, prof["height"])

    with rasterio.open(out_tif, "w", **prof) as dst:
        for bidx, y in enumerate(years, start=1):
            arr = cube[bidx - 1, :, :].astype("float32")
            arr = np.where(np.isfinite(arr), arr, nodata).astype("float32")
            dst.write(arr, bidx)
            dst.set_band_description(bidx, f"{band_prefix}_{y}")
            dst.update_tags(bidx, YEAR=str(y), UNITS=units)

        dst.build_overviews([2, 4, 8, 16], OVERVIEW_RESAMPLING)
        dst.update_tags(ns="rio_overview", resampling=str(OVERVIEW_RESAMPLING))

        dst.update_tags(
            TITLE=title,
            VARIABLE=band_prefix,
            YEARS=f"{years[0]}-{years[-1]}",
            UNITS=units,
            GENERATED=datetime.utcnow().isoformat(timespec="seconds") + "Z",
            NOTE=note,
            TEMPLATE=os.path.basename(TEMPLATE_TIF),
        )


def main():
    # Template info
    with rasterio.open(TEMPLATE_TIF) as tmpl:
        print("Template grid:")
        print(f"  CRS:       {tmpl.crs}")
        print(f"  Res:       {tmpl.res}")
        print(f"  Shape:     {tmpl.height} x {tmpl.width}")
        print(f"  Transform: {tmpl.transform}")

    for var in ["tmp", "pre"]:
        if var not in INFILES:
            raise KeyError(f"Missing INFILE path for var={var}. Update INFILES dict.")
        infile = INFILES[var]
        if not os.path.exists(infile):
            raise FileNotFoundError(f"NetCDF not found: {infile}")

        print(f"\n=== Processing {var.upper()} from {infile} ===")

        ds = xr.open_dataset(infile)
        if var not in ds.variables:
            raise KeyError(f"Variable '{var}' not found in {infile}")

        units_annual = "degC" if var == "tmp" else "mm/year"
        units_slope = "degC/year" if var == "tmp" else "(mm/year)/year"
        resampling = WARP_RESAMPLING[var]

        # 1) Annualize (CRU grid)
        annual_da = annualize(ds, var, START, END)

        # 2) Write annual RAW4326 (QA)
        raw_annual = f"{var}_annual_{START}_{END}_RAW4326.tif"
        write_multiband_geotiff_raw4326(
            raw_annual,
            annual_da,
            NODATA_OUT,
            units_annual,
            title=f"CRU TS4.09 {var} annual",
            note="Annualized from monthly; written on native CRU grid (EPSG:4326).",
            band_prefix=var,
        )

        # 3) Warp annual series to template grid (this is the series used for lags/slopes)
        match_annual = f"{var}_annual_{START}_{END}_MATCH_NETMGR.tif"
        warp_to_template(raw_annual, TEMPLATE_TIF, match_annual, resampling, NODATA_OUT)
        verify_same_grid(TEMPLATE_TIF, match_annual)

        # 4) Read annual MATCH_NETMGR as cube and compute lags/slopes on template grid
        annual_cube, annual_years, tmpl_profile, _ = read_multiband_as_time_cube(match_annual, NODATA_OUT)

        for lag in LAGS:
            print(f"  Computing lag-{lag} stats on TEMPLATE grid for {var}...")

            mean_cube, slope_cube, out_years = compute_lag_mean_and_slope_from_cube(
                annual_cube, annual_years, lag, TARGET_START, TARGET_END
            )

            # Write lag mean (already on template grid; no warping needed)
            out_mean = f"{var}_lag{lag}mean_{TARGET_START}_{TARGET_END}_MATCH_NETMGR.tif"
            write_template_multiband(
                out_mean,
                mean_cube,
                out_years,
                tmpl_profile,
                NODATA_OUT,
                units_annual,
                title=f"CRU TS4.09 {var} lag-{lag} mean (on NetMGR grid)",
                note=f"Computed AFTER warping annual series to template grid. Each band year y is mean over [y-{lag}, ..., y-1].",
                band_prefix=f"{var}_lag{lag}mean",
            )
            verify_same_grid(TEMPLATE_TIF, out_mean)

            # Write lag slope (already on template grid; no warping needed)
            out_slope = f"{var}_lag{lag}slope_{TARGET_START}_{TARGET_END}_MATCH_NETMGR.tif"
            write_template_multiband(
                out_slope,
                slope_cube,
                out_years,
                tmpl_profile,
                NODATA_OUT,
                units_slope,
                title=f"CRU TS4.09 {var} lag-{lag} slope (on NetMGR grid)",
                note=f"Computed AFTER warping annual series to template grid. Each band year y is OLS slope over [y-{lag}, ..., y-1] (units per year).",
                band_prefix=f"{var}_lag{lag}slope",
            )
            verify_same_grid(TEMPLATE_TIF, out_slope)

        print(f"Completed {var.upper()} (annual + lag {LAGS}) on template grid.")

    print("\nAll outputs created and verified against the template grid.")


if __name__ == "__main__":
    main()
