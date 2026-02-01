import os
import sys
import csv
import math
from typing import Dict, Tuple, Optional, List

import numpy as np
import rasterio
from rasterio.windows import Window

# ============================================================
# USER CONFIG (edit these paths)
# ============================================================

DATA_DIR = r"data"  # change if needed

FILES = {
    "netmigration": os.path.join(DATA_DIR, r"raster_netMgr_2000_2019_annual.tif"),
    "GDP": os.path.join(DATA_DIR, r"GDP_2000_2019_aligned_sum_preserving.tif"),

    "pre_lag30slope": os.path.join(DATA_DIR, r"pre_lag30slope_2000_2019_MATCH_NETMGR.tif"),
    "pre_lag30mean":  os.path.join(DATA_DIR, r"pre_lag30mean_2000_2019_MATCH_NETMGR.tif"),
    "pre_lag50slope": os.path.join(DATA_DIR, r"pre_lag50slope_2000_2019_MATCH_NETMGR.tif"),
    "pre_lag50mean":  os.path.join(DATA_DIR, r"pre_lag50mean_2000_2019_MATCH_NETMGR.tif"),

    "tmp_lag30slope": os.path.join(DATA_DIR, r"tmp_lag30slope_2000_2019_MATCH_NETMGR.tif"),
    "tmp_lag30mean":  os.path.join(DATA_DIR, r"tmp_lag30mean_2000_2019_MATCH_NETMGR.tif"),
    "tmp_lag50slope": os.path.join(DATA_DIR, r"tmp_lag50slope_2000_2019_MATCH_NETMGR.tif"),
    "tmp_lag50mean":  os.path.join(DATA_DIR, r"tmp_lag50mean_2000_2019_MATCH_NETMGR.tif"),
}

OUT_CSV = os.path.join(DATA_DIR, "panel_2000_2019_cellwise.csv")
OUT_PARQUET = os.path.join(DATA_DIR, "panel_2000_2019_cellwise.parquet")

YEAR_START = 2000
YEAR_END = 2019

# If True, skip rows where netmigration is nodata/NaN (recommended).
SKIP_IF_NETMIGRATION_NODATA = True

# If True, also skip if ALL covariates are nodata for that pixel-year
SKIP_IF_ALL_COVARIATES_NODATA = False

# Window/block size (tradeoff: larger is faster but uses more RAM)
BLOCK_H = 256
BLOCK_W = 256

# Numeric tolerance for transform/resolution comparison
TRANSFORM_TOL = 1e-12

# Parquet batch size (number of rows buffered before writing)
PARQUET_BATCH_ROWS = 200_000

# ============================================================
# INTERNALS
# ============================================================

EXPECTED_BANDS = (YEAR_END - YEAR_START + 1)

CSV_COLUMNS = [
    "year", "row", "column", "x", "y",
    "netmigration", "GDP",
    "pre_lag30slope", "pre_lag30mean", "pre_lag50slope", "pre_lag50mean",
    "tmp_lag30slope", "tmp_lag30mean", "tmp_lag50slope", "tmp_lag50mean",
]


def _almost_equal(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


def _transform_close(t1, t2, tol=TRANSFORM_TOL) -> bool:
    return (
        _almost_equal(t1.a, t2.a, tol) and
        _almost_equal(t1.b, t2.b, tol) and
        _almost_equal(t1.c, t2.c, tol) and
        _almost_equal(t1.d, t2.d, tol) and
        _almost_equal(t1.e, t2.e, tol) and
        _almost_equal(t1.f, t2.f, tol)
    )


def check_alignment(ref_path: str, paths: Dict[str, str]) -> None:
    print("=== Alignment check (reference: netmigration) ===")

    if not os.path.exists(ref_path):
        raise SystemExit(f"Reference raster not found: {ref_path}")

    with rasterio.open(ref_path) as ref:
        ref_crs = ref.crs
        ref_transform = ref.transform
        ref_width = ref.width
        ref_height = ref.height
        ref_res = ref.res
        ref_count = ref.count
        print(f"[ref] {os.path.basename(ref_path)}")
        print(f"      CRS: {ref_crs}")
        print(f"      size (H,W): ({ref_height},{ref_width})  bands: {ref_count}")
        print(f"      res: {ref_res}")
        print(f"      transform: {ref_transform}")

        if ref_count != EXPECTED_BANDS:
            print(f"WARNING: Reference has {ref_count} bands; expected {EXPECTED_BANDS} "
                  f"for years {YEAR_START}-{YEAR_END}.")

    any_errors = False

    for key, path in paths.items():
        if not os.path.exists(path):
            print(f"[ERROR] Missing file for '{key}': {path}")
            any_errors = True
            continue

        with rasterio.open(path) as ds:
            errs = []
            if ds.crs != ref_crs:
                errs.append(f"CRS mismatch: {ds.crs} != {ref_crs}")
            if ds.width != ref_width or ds.height != ref_height:
                errs.append(f"shape mismatch: (H,W)=({ds.height},{ds.width}) != ({ref_height},{ref_width})")
            if not _transform_close(ds.transform, ref_transform):
                errs.append(f"transform mismatch: {ds.transform} != {ref_transform}")
            if ds.res != ref_res:
                errs.append(f"resolution mismatch: {ds.res} != {ref_res}")
            if ds.count != EXPECTED_BANDS:
                errs.append(f"band count mismatch: {ds.count} != {EXPECTED_BANDS} (years {YEAR_START}-{YEAR_END})")

            if errs:
                any_errors = True
                print(f"[FAIL] {key}: {os.path.basename(path)}")
                for e in errs:
                    print(f"       - {e}")
            else:
                print(f"[OK]   {key}: {os.path.basename(path)}")

    if any_errors:
        raise SystemExit(
            "\nAlignment check failed for one or more rasters.\n"
            "Fix alignment/band order first, then rerun."
        )

    print("=== Alignment check passed for all rasters ===\n")


def _read_band_window(ds: rasterio.io.DatasetReader, band_index_1based: int, window: Window) -> np.ndarray:
    arr = ds.read(band_index_1based, window=window, masked=False)

    # Ensure float for consistent NaN handling
    if np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.float32)
    else:
        arr = arr.astype(np.float32, copy=False)

    nodata = ds.nodata
    if nodata is not None and not (isinstance(nodata, float) and math.isnan(nodata)):
        arr[arr == nodata] = np.nan

    return arr


def _window_xy(transform, row0: int, col0: int, h: int, w: int) -> Tuple[np.ndarray, np.ndarray]:
    a = transform.a
    e = transform.e
    c = transform.c
    f = transform.f
    b = transform.b
    d = transform.d

    if abs(b) > 0 or abs(d) > 0:
        rows = np.arange(row0, row0 + h, dtype=np.int64)
        cols = np.arange(col0, col0 + w, dtype=np.int64)
        rr, cc = np.meshgrid(rows, cols, indexing="ij")
        xs, ys = rasterio.transform.xy(transform, rr, cc, offset="center")
        return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)

    cols = np.arange(col0, col0 + w, dtype=np.float64)
    rows = np.arange(row0, row0 + h, dtype=np.float64)
    x = c + (cols + 0.5) * a
    y = f + (rows + 0.5) * e
    xx, yy = np.meshgrid(x, y, indexing="xy")  # shapes: (h,w)
    return xx, yy


def _nan_to_none(x: float) -> Optional[float]:
    return None if (x is None or (isinstance(x, float) and math.isnan(x))) else float(x)


class ParquetBatchWriter:
    """
    Streaming Parquet writer using pyarrow.
    Buffers rows in columnar lists and flushes to Parquet in batches.
    """
    def __init__(self, out_path: str, columns: List[str], batch_rows: int):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except Exception as e:
            raise SystemExit(
                "Parquet export requires 'pyarrow'. Install it with:\n"
                "  pip install pyarrow\n"
                f"Original import error: {e}"
            )

        self.pa = pa
        self.pq = pq
        self.out_path = out_path
        self.columns = columns
        self.batch_rows = batch_rows

        # Define schema explicitly (stable types; nulls allowed)
        self.schema = pa.schema([
            ("year", pa.int32()),
            ("row", pa.int32()),
            ("column", pa.int32()),
            ("x", pa.float64()),
            ("y", pa.float64()),
            ("netmigration", pa.float64()),
            ("GDP", pa.float64()),
            ("pre_lag30slope", pa.float64()),
            ("pre_lag30mean", pa.float64()),
            ("pre_lag50slope", pa.float64()),
            ("pre_lag50mean", pa.float64()),
            ("tmp_lag30slope", pa.float64()),
            ("tmp_lag30mean", pa.float64()),
            ("tmp_lag50slope", pa.float64()),
            ("tmp_lag50mean", pa.float64()),
        ])

        # Ensure output dir exists
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        self.writer = pq.ParquetWriter(out_path, self.schema, compression="snappy")
        self._buf = {c: [] for c in columns}
        self._n = 0

    def append_row(self, row_dict: Dict[str, object]) -> None:
        for c in self.columns:
            self._buf[c].append(row_dict.get(c))
        self._n += 1
        if self._n >= self.batch_rows:
            self.flush()

    def flush(self) -> None:
        if self._n == 0:
            return
        arrays = [self.pa.array(self._buf[c], type=self.schema.field(c).type) for c in self.columns]
        table = self.pa.Table.from_arrays(arrays, schema=self.schema)
        self.writer.write_table(table)

        # reset buffer
        self._buf = {c: [] for c in self.columns}
        self._n = 0

    def close(self) -> None:
        self.flush()
        self.writer.close()


def extract_to_csv_and_parquet(files: Dict[str, str], out_csv: str, out_parquet: str) -> None:
    ref_path = files["netmigration"]

    datasets = {}
    parquet_writer = None

    try:
        for k, p in files.items():
            datasets[k] = rasterio.open(p)

        ref = datasets["netmigration"]
        H, W = ref.height, ref.width
        transform = ref.transform

        parquet_writer = ParquetBatchWriter(out_parquet, CSV_COLUMNS, PARQUET_BATCH_ROWS)

        with open(out_csv, "w", newline="", encoding="utf-8") as fcsv:
            csv_writer = csv.DictWriter(fcsv, fieldnames=CSV_COLUMNS)
            csv_writer.writeheader()

            for year in range(YEAR_START, YEAR_END + 1):
                band = (year - YEAR_START) + 1  # 1-based
                print(f"--- Processing year {year} (band {band}) ---")

                for row0 in range(0, H, BLOCK_H):
                    h = min(BLOCK_H, H - row0)
                    for col0 in range(0, W, BLOCK_W):
                        w = min(BLOCK_W, W - col0)
                        window = Window(col0, row0, w, h)

                        xs, ys = _window_xy(transform, row0, col0, h, w)

                        vals = {}
                        for k, ds in datasets.items():
                            vals[k] = _read_band_window(ds, band, window)

                        net = vals["netmigration"]

                        if SKIP_IF_NETMIGRATION_NODATA:
                            valid_mask = ~np.isnan(net)
                        else:
                            valid_mask = np.ones(net.shape, dtype=bool)

                        if SKIP_IF_ALL_COVARIATES_NODATA:
                            cov_keys = [k for k in vals.keys() if k != "netmigration"]
                            all_cov_nan = np.ones(net.shape, dtype=bool)
                            for ck in cov_keys:
                                all_cov_nan &= np.isnan(vals[ck])
                            valid_mask &= ~all_cov_nan

                        if not np.any(valid_mask):
                            continue

                        rr, cc = np.where(valid_mask)
                        g_rows = rr + row0
                        g_cols = cc + col0

                        for i in range(len(g_rows)):
                            r = int(g_rows[i])
                            c_ = int(g_cols[i])
                            rr_i = int(rr[i])
                            cc_i = int(cc[i])

                            row_dict = {
                                "year": int(year),
                                "row": r,
                                "column": c_,
                                "x": float(xs[rr_i, cc_i]),
                                "y": float(ys[rr_i, cc_i]),

                                "netmigration": _nan_to_none(vals["netmigration"][rr_i, cc_i]),
                                "GDP": _nan_to_none(vals["GDP"][rr_i, cc_i]),

                                "pre_lag30slope": _nan_to_none(vals["pre_lag30slope"][rr_i, cc_i]),
                                "pre_lag30mean":  _nan_to_none(vals["pre_lag30mean"][rr_i, cc_i]),
                                "pre_lag50slope": _nan_to_none(vals["pre_lag50slope"][rr_i, cc_i]),
                                "pre_lag50mean":  _nan_to_none(vals["pre_lag50mean"][rr_i, cc_i]),

                                "tmp_lag30slope": _nan_to_none(vals["tmp_lag30slope"][rr_i, cc_i]),
                                "tmp_lag30mean":  _nan_to_none(vals["tmp_lag30mean"][rr_i, cc_i]),
                                "tmp_lag50slope": _nan_to_none(vals["tmp_lag50slope"][rr_i, cc_i]),
                                "tmp_lag50mean":  _nan_to_none(vals["tmp_lag50mean"][rr_i, cc_i]),
                            }

                            # CSV
                            csv_writer.writerow(row_dict)

                            # Parquet
                            parquet_writer.append_row(row_dict)

        parquet_writer.close()
        parquet_writer = None

    finally:
        if parquet_writer is not None:
            try:
                parquet_writer.close()
            except Exception:
                pass
        for ds in datasets.values():
            try:
                ds.close()
            except Exception:
                pass

    print("\nDone.")
    print(f"CSV written to:\n  {out_csv}")
    print(f"Parquet written to:\n  {out_parquet}")


def main():
    check_alignment(FILES["netmigration"], FILES)
    extract_to_csv_and_parquet(FILES, OUT_CSV, OUT_PARQUET)


if __name__ == "__main__":
    main()
