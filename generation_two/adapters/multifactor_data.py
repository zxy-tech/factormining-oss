"""Data loader bridging zxy-tech/multifactor-research datasets into PanelDataset.

Supports the exact file conventions of ``multifactor-research/data/``:
- ``closepricehfq.parquet``: wide table (index=date, columns=asset)
- ``daily_data.parquet``: 2-level MultiIndex (date, asset) with OHLCV/cap/l1_indus
- ``examples/price_data.csv`` (+ optional ``examples/factor_data.csv``): CSV fallback
  usable with Python standard library only (zero pandas/pyarrow requirement).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .local import Matrix, PanelDataset


def load_multifactor_csv(
    price_csv: Path | str,
    *,
    factor_csv: Optional[Path | str] = None,
    max_dates: Optional[int] = None,
    max_assets: Optional[int] = None,
) -> PanelDataset:
    """Load ``multifactor-research/data/examples/*.csv`` using stdlib only."""
    price_path = Path(price_csv).expanduser().resolve()
    if not price_path.is_file():
        raise FileNotFoundError(f"Price CSV not found: {price_path}")

    dates_set = set()
    assets_set = set()
    # raw[(date, asset)][col] = float
    raw: Dict[tuple[str, str], Dict[str, float]] = {}
    numeric_cols: List[str] = []

    def _ingest_csv(path: Path) -> None:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                return
            cols = [c for c in reader.fieldnames if c not in ("date", "instrument", "asset", "code")]
            for c in cols:
                if c not in numeric_cols:
                    numeric_cols.append(c)
            for row in reader:
                d = (row.get("date") or "").strip()
                a = (row.get("instrument") or row.get("asset") or row.get("code") or "").strip()
                if not d or not a:
                    continue
                dates_set.add(d)
                assets_set.add(a)
                bucket = raw.setdefault((d, a), {})
                for c in cols:
                    val = (row.get(c) or "").strip()
                    if val != "":
                        try:
                            bucket[c] = float(val)
                        except ValueError:
                            pass

    _ingest_csv(price_path)
    if factor_csv is not None and Path(factor_csv).is_file():
        _ingest_csv(Path(factor_csv))

    dates = sorted(dates_set)
    assets = sorted(assets_set)
    if max_dates is not None and max_dates > 0:
        dates = dates[-max_dates:]
    if max_assets is not None and max_assets > 0:
        assets = assets[:max_assets]

    fields: Dict[str, Matrix] = {}
    for col in numeric_cols:
        mat: Matrix = []
        for d in dates:
            row_vals = []
            for a in assets:
                v = raw.get((d, a), {}).get(col, math.nan)
                row_vals.append(v)
            mat.append(row_vals)
        fields[col] = mat

    if "close" not in fields and "price" in fields:
        fields["close"] = fields["price"]

    return PanelDataset(dates=dates, assets=assets, fields=fields)


def load_multifactor_dir(
    data_dir: Path | str,
    *,
    fields: Optional[Sequence[str]] = None,
    max_dates: Optional[int] = 252,
    max_assets: Optional[int] = None,
) -> PanelDataset:
    """Load a ``multifactor-research/data`` directory (Parquet preferred, CSV fallback).

    Parquet loading uses ``pandas`` (when installed) and aligns ``closepricehfq.parquet``
    with ``daily_data.parquet`` (including ``l1_indus`` group labels). If Parquet
    files are absent, falls back to ``examples/price_data.csv``.
    """
    root = Path(data_dir).expanduser().resolve()
    close_pq = root / "closepricehfq.parquet"
    daily_pq = root / "daily_data.parquet"
    example_price = root / "examples" / "price_data.csv"
    example_factor = root / "examples" / "factor_data.csv"

    if close_pq.is_file() or daily_pq.is_file():
        try:
            import pandas as pd
        except ImportError as exc:
            raise RuntimeError(
                "Loading multifactor-research .parquet files requires pandas + pyarrow. "
                "Install them or use examples/*.csv."
            ) from exc

        panel_fields: Dict[str, Matrix] = {}
        panel_groups: Dict[str, List[List[str]]] = {}

        close_df = None
        if close_pq.is_file():
            close_df = pd.read_parquet(close_pq)
            close_df.index = pd.to_datetime(close_df.index)
            close_df.columns = pd.Index([str(c) for c in close_df.columns])
            close_df = close_df[~close_df.index.duplicated(keep="last")].sort_index()

        long_df = None
        if daily_pq.is_file():
            long_df = pd.read_parquet(daily_pq)
            if long_df.index.nlevels == 2:
                d_idx = pd.to_datetime(long_df.index.get_level_values(0))
                a_idx = pd.Index(long_df.index.get_level_values(1)).astype(str)
                long_df.index = pd.MultiIndex.from_arrays([d_idx, a_idx], names=["date", "asset"])
                long_df = long_df.sort_index()

        if close_df is None and long_df is not None and "close" in long_df.columns:
            close_df = long_df["close"].unstack().sort_index()
            close_df.columns = pd.Index([str(c) for c in close_df.columns])
        if close_df is None:
            raise ValueError(f"No close price panel found in {root}")

        if max_dates is not None and max_dates > 0:
            close_df = close_df.iloc[-max_dates:]
        if max_assets is not None and max_assets > 0:
            close_df = close_df.iloc[:, :max_assets]

        dates = [d.strftime("%Y-%m-%d") for d in close_df.index]
        assets = list(close_df.columns)
        panel_fields["close"] = close_df.to_numpy(dtype="float64").tolist()

        if long_df is not None:
            wanted = list(fields) if fields is not None else [
                c for c in ("open", "high", "low", "volume", "amount", "float_cap", "total_cap")
                if c in long_df.columns
            ]
            for col in wanted:
                if col in long_df.columns and col != "close":
                    w = long_df[col].unstack().reindex(index=close_df.index, columns=close_df.columns)
                    panel_fields[col] = w.to_numpy(dtype="float64").tolist()
            if "l1_indus" in long_df.columns:
                g = long_df["l1_indus"].unstack().reindex(index=close_df.index, columns=close_df.columns)
                panel_groups["industry"] = [
                    ["" if (v is None or (isinstance(v, float) and math.isnan(v))) else str(v) for v in row]
                    for row in g.to_numpy().tolist()
                ]

        return PanelDataset(dates=dates, assets=assets, fields=panel_fields, groups=panel_groups)

    if example_price.is_file():
        return load_multifactor_csv(
            example_price,
            factor_csv=example_factor if example_factor.is_file() else None,
            max_dates=max_dates,
            max_assets=max_assets,
        )

    raise FileNotFoundError(
        f"No multifactor-research dataset found in {root} "
        "(expected closepricehfq.parquet, daily_data.parquet, or examples/price_data.csv)."
    )


def build_demo_multifactor_panel(n_dates: int = 90, n_assets: int = 30) -> PanelDataset:
    """Deterministic A-share-style synthetic panel matching multifactor-research schema."""
    dates = [f"2026-{(i // 22) + 1:02d}-{(i % 22) + 1:02d}" for i in range(n_dates)]
    assets = [f"{600000 + i:06d}.SH" for i in range(n_assets)]
    industries = ["TECH", "FIN", "CONS", "IND", "HEALTH"]

    close: Matrix = []
    volume: Matrix = []
    amount: Matrix = []
    total_cap: Matrix = []
    ind_rows: List[List[str]] = []

    for t in range(n_dates):
        c_row, v_row, a_row, cap_row, g_row = [], [], [], [], []
        for i in range(n_assets):
            drift = 0.0025 * ((i % 7) - 3)
            wave = 0.015 * math.sin(0.25 * t + i * 0.4)
            px = max(2.0, (10.0 + i * 1.5) * math.exp(drift * t + wave))
            vol = 1e5 * (1.0 + 0.3 * math.cos(0.2 * t + i)) * (1.0 + (i % 5) * 0.2)
            c_row.append(round(px, 4))
            v_row.append(round(vol, 2))
            a_row.append(round(px * vol, 2))
            cap_row.append(round(px * 1e7 * (1 + i % 4), 2))
            g_row.append(industries[i % len(industries)])
        close.append(c_row)
        volume.append(v_row)
        amount.append(a_row)
        total_cap.append(cap_row)
        ind_rows.append(g_row)

    return PanelDataset(
        dates=dates,
        assets=assets,
        fields={
            "close": close,
            "volume": volume,
            "amount": amount,
            "total_cap": total_cap,
        },
        groups={"industry": ind_rows},
    )
