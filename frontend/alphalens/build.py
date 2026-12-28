"""Standalone builder for the AlphaLens Modified frontend (zero WorldQuant UI)."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Dict

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SRC_DIR = Path(__file__).resolve().parent


def build_alphalens_frontend(
    out_dir: Path,
    *,
    api_base: str = "",
    auth_token: str = "",
    mock: bool = False,
) -> Dict[str, object]:
    from generation_two.adapters.alphalens_modify_adapter import AlphaLensModifyAdapter
    from generation_two.adapters.multifactor_data import build_demo_multifactor_panel
    from generation_two.ir.template_ir import parse_fastexpr_to_ir
    from generation_two.server.api_alphalens import ALPHALENS_PRESETS

    out_dir = Path(out_dir).resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for fname in ("index.html", "style.css", "app.js"):
        shutil.copy2(SRC_DIR / fname, out_dir / fname)

    cfg = {"apiBase": api_base, "authToken": auth_token, "mock": bool(mock)}
    (out_dir / "config.js").write_text(
        f"window.ALPHALENS_CONFIG = {json.dumps(cfg, ensure_ascii=False, indent=2)};\n",
        encoding="utf-8",
    )

    # Export deterministic offline tear-sheet fixture using multifactor demo panel
    ds = build_demo_multifactor_panel()
    adapter = AlphaLensModifyAdapter(ds)
    tpl = parse_fastexpr_to_ir("rank(ts_mean(close, 5))", name="rank(ts_mean(close, 5))")
    sheet = adapter.evaluate_tearsheet(tpl, expression="rank(ts_mean(close, 5))")
    caps = adapter.capabilities()
    fixture = {
        "meta": {
            "ok": True,
            "adapter": adapter.name,
            "data_source": "demo_multifactor_panel",
            "date_start": ds.dates[0],
            "date_end": ds.dates[-1],
            **caps,
        },
        "presets": {"presets": ALPHALENS_PRESETS},
        "evaluate": {"ok": True, "tearsheet": sheet.to_dict()},
    }
    (out_dir / "mock_tearsheet.json").write_text(
        json.dumps(fixture, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    files = {}
    for p in sorted(out_dir.iterdir()):
        if p.is_file():
            files[p.name] = {
                "bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest()[:16],
            }
    manifest = {"frontend": "alphalens-modified", "config": cfg, "files": files}
    (out_dir / "build-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build standalone AlphaLens Modified frontend")
    parser.add_argument("--out", default=str(SRC_DIR / "dist"))
    parser.add_argument("--api-base", default="")
    parser.add_argument("--auth-token", default="")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()
    manifest = build_alphalens_frontend(
        Path(args.out),
        api_base=args.api_base,
        auth_token=args.auth_token,
        mock=args.mock,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
