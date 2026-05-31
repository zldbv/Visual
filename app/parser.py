# -*- coding: utf-8 -*-
"""Parse Ultralytics/YOLO training logs into JSON-friendly structures."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def _clean_text(text: str) -> str:
    text = ANSI_RE.sub("", text)
    text = text.replace("\r", "\n")
    text = text.replace("\x08", "")
    return text


def _to_seconds(raw: Optional[str]) -> Optional[float]:
    if not raw:
        return None
    raw = str(raw).strip()
    try:
        if raw.endswith("s"):
            return float(raw[:-1])
        if ":" in raw:
            parts = [float(x) for x in raw.split(":")]
            if len(parts) == 2:
                return parts[0] * 60 + parts[1]
            if len(parts) == 3:
                return parts[0] * 3600 + parts[1] * 60 + parts[2]
        return float(raw)
    except Exception:
        return None


def _round(v: Any, ndigits: int = 6) -> Any:
    if isinstance(v, float):
        return round(v, ndigits)
    return v


def _safe_float(raw: str) -> Optional[float]:
    try:
        return float(raw)
    except Exception:
        return None


def _safe_int(raw: str) -> Optional[int]:
    try:
        return int(raw.replace(",", ""))
    except Exception:
        return None


def parse_yolo_log_text(text: str, filename: str = "uploaded.log") -> Dict[str, Any]:
    """Parse a YOLO/Ultralytics training log.

    Returns:
        {
          "summary": {...},
          "epochMetrics": [...],
          "classMetrics": [...],
          "warnings": [...]
        }
    """
    cleaned = _clean_text(text)
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]

    model_name = Path(filename).stem
    summary: Dict[str, Any] = {
        "sourceFile": filename,
        "model": model_name,
        "layers": None,
        "params": None,
        "paramsM": None,
        "gflops": None,
        "epochsCompleted": None,
        "trainHours": None,
        "avgEpochTimeS": None,
        "weightMB": None,
        "preprocessMs": None,
        "inferenceMs": None,
        "postprocessMs": None,
        "totalMs": None,
        "precision": None,
        "recall": None,
        "mAP50": None,
        "mAP50_95": None,
        "bestMap50": None,
        "bestMap50Epoch": None,
        "bestMap50_95": None,
        "bestMap50_95Epoch": None,
        "resultPath": None,
    }

    warnings: List[str] = []

    # Example: YOLO11s-tgua summary (fused): 101 layers, 9,413,574 parameters, 0 gradients, 21.6 GFLOPs
    summary_re = re.compile(
        r"([A-Za-z0-9_.\-]+)\s+summary(?:\s+\(fused\))?:\s*(\d+)\s+layers,\s*([\d,]+)\s+parameters,\s*(\d+)\s+gradients(?:,\s*([\d.]+)\s*GFLOPs)?",
        re.I,
    )
    matches = list(summary_re.finditer(cleaned))
    if matches:
        m = matches[-1]
        summary["model"] = m.group(1)
        summary["layers"] = _safe_int(m.group(2))
        params = _safe_int(m.group(3))
        summary["params"] = params
        summary["paramsM"] = params / 1_000_000 if params is not None else None
        summary["gflops"] = _safe_float(m.group(5)) if m.group(5) else None
    else:
        warnings.append("没有在日志中解析到模型 summary，模型名称使用文件名代替。")

    m = re.search(r"(\d+)\s+epochs completed in\s+([\d.]+)\s+hours", cleaned, re.I)
    if m:
        summary["epochsCompleted"] = _safe_int(m.group(1))
        summary["trainHours"] = _safe_float(m.group(2))

    weights = re.findall(r"Optimizer stripped from\s+([^,\n]+),\s*([\d.]+)\s*MB", cleaned, flags=re.I)
    if weights:
        summary["weightMB"] = _safe_float(weights[-1][1])

    m = re.search(
        r"Speed:\s*([\d.]+)ms preprocess,\s*([\d.]+)ms inference,\s*[\d.]+ms loss,\s*([\d.]+)ms postprocess per image",
        cleaned,
        flags=re.I,
    )
    if m:
        summary["preprocessMs"] = _safe_float(m.group(1))
        summary["inferenceMs"] = _safe_float(m.group(2))
        summary["postprocessMs"] = _safe_float(m.group(3))
        if None not in (summary["preprocessMs"], summary["inferenceMs"], summary["postprocessMs"]):
            summary["totalMs"] = summary["preprocessMs"] + summary["inferenceMs"] + summary["postprocessMs"]

    m = re.search(r"Results saved to\s+([^\n]+)", cleaned, re.I)
    if m:
        summary["resultPath"] = m.group(1).strip()

    # Training loss. Keep the last 100% record for each epoch.
    train_by_epoch: Dict[int, Dict[str, Any]] = {}
    train_re = re.compile(
        r"(?P<epoch>\d+)/(?P<total>\d+)\s+"
        r"(?P<gpu>[\d.]+)G\s+"
        r"(?P<box>[\d.]+)\s+(?P<cls>[\d.]+)\s+(?P<dfl>[\d.]+)\s+"
        r"(?P<instances>\d+)\s+(?P<size>\d+):\s*100%.*?"
        r"(?P<done>\d+)/(?P<iters>\d+).*?(?P<time>\d+:\d+|\d+(?:\.\d+)?s)",
        re.I,
    )
    for line in lines:
        if "100%" not in line:
            continue
        for m in train_re.finditer(line):
            if m.group("done") != m.group("iters"):
                continue
            ep = int(m.group("epoch"))
            train_by_epoch[ep] = {
                "epoch": ep,
                "totalEpochs": int(m.group("total")),
                "gpuMemGB": float(m.group("gpu")),
                "trainBoxLoss": float(m.group("box")),
                "trainClsLoss": float(m.group("cls")),
                "trainDflLoss": float(m.group("dfl")),
                "instances": int(m.group("instances")),
                "imgsz": int(m.group("size")),
                "trainIterTotal": int(m.group("iters")),
                "trainEpochTimeS": _to_seconds(m.group("time")),
            }

    # Validation rows. Example:
    # 22635.2s 182 all       3094       3917      0.805      0.728      0.789      0.468
    val_all_rows: List[Dict[str, Any]] = []
    val_all_indices: List[int] = []
    val_re = re.compile(
        r"^(?:(?:\d+(?:\.\d+)?)s\s+\d+\s+)?all\s+"
        r"(?P<images>\d+)\s+(?P<instances>\d+)\s+"
        r"(?P<p>[\d.]+)\s+(?P<r>[\d.]+)\s+(?P<map50>[\d.]+)\s+(?P<map95>[\d.]+)$",
        re.I,
    )
    for idx, line in enumerate(lines):
        m = val_re.search(line)
        if not m:
            continue
        val_all_indices.append(idx)
        val_all_rows.append(
            {
                "images": int(m.group("images")),
                "valInstances": int(m.group("instances")),
                "precision": float(m.group("p")),
                "recall": float(m.group("r")),
                "mAP50": float(m.group("map50")),
                "mAP50_95": float(m.group("map95")),
            }
        )

    train_epochs = sorted(train_by_epoch)
    epoch_metrics: List[Dict[str, Any]] = []
    if val_all_rows:
        # Usually the last all-row belongs to the final best.pt validation.
        epoch_val_rows = val_all_rows[:-1] if len(val_all_rows) > 1 else val_all_rows
        if train_epochs:
            max_epoch = max(train_epochs)
            start_epoch = max_epoch - len(epoch_val_rows) + 1
            assigned_epochs = list(range(start_epoch, max_epoch + 1))
        else:
            assigned_epochs = list(range(1, len(epoch_val_rows) + 1))

        for ep, val_row in zip(assigned_epochs, epoch_val_rows):
            row = {"epoch": ep, **val_row}
            if ep in train_by_epoch:
                row.update(train_by_epoch[ep])
            epoch_metrics.append(row)

    # When no validation rows are found, still show loss curves if possible.
    if not epoch_metrics and train_by_epoch:
        epoch_metrics = [train_by_epoch[ep] for ep in train_epochs]

    # Final class rows after the last all row.
    class_metrics: List[Dict[str, Any]] = []
    class_re = re.compile(
        r"^(?:(?:\d+(?:\.\d+)?)s\s+\d+\s+)?(?P<class>[A-Za-z0-9_.\-]+)\s+"
        r"(?P<images>\d+)\s+(?P<instances>\d+)\s+"
        r"(?P<p>[\d.]+)\s+(?P<r>[\d.]+)\s+(?P<map50>[\d.]+)\s+(?P<map95>[\d.]+)$"
    )
    if val_all_indices:
        start = val_all_indices[-1]
        for line in lines[start : min(len(lines), start + 30)]:
            m = class_re.search(line)
            if not m:
                continue
            class_metrics.append(
                {
                    "class": m.group("class"),
                    "images": int(m.group("images")),
                    "instances": int(m.group("instances")),
                    "precision": float(m.group("p")),
                    "recall": float(m.group("r")),
                    "mAP50": float(m.group("map50")),
                    "mAP50_95": float(m.group("map95")),
                }
            )

    # Final metrics: prefer final class all row, otherwise final val_all row.
    all_class = [r for r in class_metrics if r.get("class") == "all"]
    final_row = all_class[-1] if all_class else (val_all_rows[-1] if val_all_rows else None)
    if final_row:
        summary["precision"] = final_row.get("precision")
        summary["recall"] = final_row.get("recall")
        summary["mAP50"] = final_row.get("mAP50")
        summary["mAP50_95"] = final_row.get("mAP50_95")

    if epoch_metrics:
        maps50 = [r for r in epoch_metrics if isinstance(r.get("mAP50"), (int, float))]
        maps95 = [r for r in epoch_metrics if isinstance(r.get("mAP50_95"), (int, float))]
        if maps50:
            best = max(maps50, key=lambda r: r["mAP50"])
            summary["bestMap50"] = best["mAP50"]
            summary["bestMap50Epoch"] = best["epoch"]
        if maps95:
            best = max(maps95, key=lambda r: r["mAP50_95"])
            summary["bestMap50_95"] = best["mAP50_95"]
            summary["bestMap50_95Epoch"] = best["epoch"]

    epoch_times = [r.get("trainEpochTimeS") for r in train_by_epoch.values() if isinstance(r.get("trainEpochTimeS"), (int, float))]
    if epoch_times:
        summary["avgEpochTimeS"] = sum(epoch_times) / len(epoch_times)

    if summary["gflops"] is None:
        warnings.append("日志中没有 GFLOPs，网页会显示为 N/A；可用 model.info() 或训练日志完整 summary 补充。")
    if not epoch_metrics:
        warnings.append("没有解析到逐 epoch 曲线数据，只能显示最终指标。")
    if not class_metrics:
        warnings.append("没有解析到类别级指标，类别柱状图不会显示。")

    # Round floats for compact JSON.
    for key, val in list(summary.items()):
        summary[key] = _round(val)
    for row in epoch_metrics:
        for key, val in list(row.items()):
            row[key] = _round(val)
    for row in class_metrics:
        for key, val in list(row.items()):
            row[key] = _round(val)

    return {
        "summary": summary,
        "epochMetrics": epoch_metrics,
        "classMetrics": class_metrics,
        "warnings": warnings,
    }
