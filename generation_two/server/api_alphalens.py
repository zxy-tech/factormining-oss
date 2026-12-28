"""Versioned /api/v1/alphalens/* router backed by multifactor-research data & AlphaLensModifyAdapter.

Zero WorldQuant dependency — powers the standalone ``frontend/alphalens/`` tear-sheet console.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Optional

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from ..adapters.alphalens_modify_adapter import AlphaLensModifyAdapter
from ..adapters.multifactor_data import build_demo_multifactor_panel, load_multifactor_dir
from ..ir.template_ir import LogicalTemplate, UnsupportedSemanticError, parse_fastexpr_to_ir

ALPHALENS_PRESETS = [
    {
        "id": "mom_5",
        "name": "5日均价动量排名",
        "expression": "rank(ts_mean(close, 5))",
        "description": "短周期价格均值截面百分位排名",
    },
    {
        "id": "rev_5",
        "name": "5日短期反转",
        "expression": "-rank(ts_delta(close, 5))",
        "description": "5日价格变动反向排名",
    },
    {
        "id": "vol_corr_10",
        "name": "10日量价相关性",
        "expression": "rank(ts_corr(close, volume, 10))",
        "description": "收盘价与成交量10日滚动相关性排名",
    },
    {
        "id": "ind_neutral_mom",
        "name": "行业中性化动量",
        "expression": "group_neutralize(zscore(ts_delta(close, 10)), industry)",
        "description": "按行业中性化的10日动量 Z-Score",
    },
]


def default_alphalens_adapter() -> AlphaLensModifyAdapter:
    """Resolve multifactor-research dataset from env or fall back to deterministic demo panel."""
    data_dir = os.environ.get("FACTORMINING_MULTIFACTOR_DATA_DIR", "").strip()
    if data_dir and Path(data_dir).expanduser().exists():
        ds = load_multifactor_dir(data_dir)
        adapter = AlphaLensModifyAdapter(ds)
        adapter._data_source = str(Path(data_dir).expanduser().resolve())
        return adapter
    ds = build_demo_multifactor_panel()
    adapter = AlphaLensModifyAdapter(ds)
    adapter._data_source = "demo_multifactor_panel"
    return adapter


def create_alphalens_router(
    get_adapter: Callable[[], AlphaLensModifyAdapter],
) -> APIRouter:
    router = APIRouter(prefix="/api/v1/alphalens", tags=["alphalens"])

    @router.get("/meta")
    def alphalens_meta():
        adapter = get_adapter()
        caps = adapter.capabilities()
        return {
            "ok": True,
            "adapter": adapter.name,
            "data_source": getattr(adapter, "_data_source", "injected"),
            "date_start": adapter.dataset.dates[0] if adapter.dataset.dates else "",
            "date_end": adapter.dataset.dates[-1] if adapter.dataset.dates else "",
            **caps,
        }

    @router.get("/presets")
    def alphalens_presets():
        return {"presets": ALPHALENS_PRESETS}

    @router.post("/evaluate")
    def alphalens_evaluate(payload: dict):
        payload = payload or {}
        adapter = get_adapter()
        try:
            if payload.get("template_ir"):
                tpl = LogicalTemplate.from_dict(payload["template_ir"])
                expr_label = str(payload.get("expression") or tpl.name or "ir_template")
            else:
                expr = str(payload.get("expression") or "").strip()
                if not expr:
                    return JSONResponse(status_code=400, content={"ok": False, "error": "expression is required"})
                tpl = parse_fastexpr_to_ir(expr, name=expr)
                expr_label = expr

            periods = payload.get("periods") or [1, 5, 10, 20]
            quantiles = int(payload.get("quantiles") or 5)
            delay = int(payload.get("delay") if payload.get("delay") is not None else 1)
            truncation = float(payload.get("truncation") if payload.get("truncation") is not None else 0.08)

            sheet = adapter.evaluate_tearsheet(
                tpl,
                expression=expr_label,
                periods=periods,
                quantiles=quantiles,
                delay=delay,
                truncation=truncation,
            )
            return {"ok": True, "tearsheet": sheet.to_dict()}
        except UnsupportedSemanticError as exc:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "code": exc.code, "error": str(exc), "detail": exc.detail},
            )
        except (ValueError, KeyError, TypeError) as exc:
            return JSONResponse(status_code=400, content={"ok": False, "error": str(exc)})

    return router
