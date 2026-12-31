#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""三端 ONNX 导出与图算子体检工具（CPU 动态 INT8 + WebGPU 动态 FP16 + NPU 静态 FP32）。

严格落实 Issue #1 端侧实测反馈的 4 条导出规范：
1. 同一份训练权重同时产出 3 份产物：
   - CPU 版：动态 `[batch, seq_len]`，`MatMul + Gemm + Gather` 按通道动态 INT8；
   - WebGPU 版：动态 `[batch, seq_len]`，IO 保持 `int64/fp32`、内部纯 FP16（无 DynamicQuantizeLinear）；
   - NPU / 静态桶版：干净静态 FP32 图（供高通 QNN HTP `enable_htp_fp16_precision=1` 或离线编译 Context Binary）。
2. 纯浮点 `attention_mask` 算术，零 `Equal / Where` 节点。
3. 所有 `LayerNorm.eps >= 1e-5`，杜绝 FP16 下溢 NaN。
4. 所有 `GELU` 替换为 `nn.GELU(approximate="tanh")`，零 `Erf` 节点。
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


def patch_model_for_edge(model: nn.Module, min_ln_eps: float = 1e-5) -> dict:
    """训练前/导出前统一修补 LayerNorm.eps 与 GELU(tanh)，确保 FP16 与 NPU 友好。"""
    ln_patched = 0
    gelu_patched = 0

    for m in model.modules():
        if isinstance(m, nn.LayerNorm):
            if m.eps < min_ln_eps:
                m.eps = min_ln_eps
                ln_patched += 1

    def _replace_gelu(parent: nn.Module) -> None:
        nonlocal gelu_patched
        for attr in ("intermediate_act_fn", "transform_act_fn", "act_fn"):
            if hasattr(parent, attr):
                val = getattr(parent, attr)
                name_str = getattr(val, "__name__", val.__class__.__name__).lower()
                if "gelu" in name_str:
                    setattr(parent, attr, nn.GELU(approximate="tanh"))
                    gelu_patched += 1
        for name, child in list(parent.named_children()):
            cls_name = child.__class__.__name__.lower()
            if isinstance(child, nn.GELU) or "gelu" in cls_name:
                setattr(parent, name, nn.GELU(approximate="tanh"))
                gelu_patched += 1
            else:
                _replace_gelu(child)

    _replace_gelu(model)
    return {"ln_eps_patched": ln_patched, "gelu_tanh_patched": gelu_patched}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_onnx_graph(onnx_path: Path) -> dict:
    """检查导出的 ONNX 图是否包含禁止/低效算子（Erf / Where / Equal）并输出 IO 形状。"""
    import onnx

    m = onnx.load(str(onnx_path))
    op_counts: Dict[str, int] = {}
    for node in m.graph.node:
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1

    def _dims(vi) -> list:
        return [d.dim_param or d.dim_value for d in vi.type.tensor_type.shape.dim]

    return {
        "file": onnx_path.name,
        "mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "sha256": sha256_file(onnx_path),
        "erf_nodes": op_counts.get("Erf", 0),
        "where_nodes": op_counts.get("Where", 0),
        "equal_nodes": op_counts.get("Equal", 0),
        "dq_nodes": op_counts.get("DynamicQuantizeLinear", 0),
        "inputs": {i.name: _dims(i) for i in m.graph.input},
        "outputs": {o.name: _dims(o) for o in m.graph.output},
    }


def export_three_backends(
    model: nn.Module,
    out_dir: Path,
    stem: str,
    dummy_fn,
    input_names: Sequence[str],
    output_names: Sequence[str],
    dynamic_axes: Dict[str, Dict[int, str]],
    static_buckets: Sequence[Tuple[int, int]],
    opset_version: int = 14,
) -> dict:
    """从同一份权重导出 CPU INT8、WebGPU FP16 及若干静态 NPU FP32 模型并做数值与算子体检。"""
    import onnx
    import onnxruntime as ort
    from onnxconverter_common import float16
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out_dir.mkdir(parents=True, exist_ok=True)
    model.cpu().eval()
    patch_info = patch_model_for_edge(model)

    fp32_dyn_path = out_dir / f"{stem}-dyn.fp32.onnx"
    cpu_int8_path = out_dir / f"{stem}-cpu.int8.onnx"
    webgpu_fp16_path = out_dir / f"{stem}-webgpu.fp16.onnx"

    # 1. 动态 [batch, seq_len] FP32 中间图
    dyn_inputs = dummy_fn(2, 16)
    torch.onnx.export(
        model,
        dyn_inputs,
        str(fp32_dyn_path),
        input_names=list(input_names),
        output_names=list(output_names),
        dynamic_axes=dynamic_axes,
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
    )

    # 2. CPU 动态 INT8（MatMul + Gemm + Gather 按通道）
    quantize_dynamic(
        model_input=str(fp32_dyn_path),
        model_output=str(cpu_int8_path),
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["MatMul", "Gemm", "Gather"],
    )

    # 3. WebGPU 动态 FP16（IO 保持 int64/fp32，内部纯 FP16，不带量化算子）
    fp32_proto = onnx.load(str(fp32_dyn_path))
    fp16_proto = float16.convert_float_to_float16(
        fp32_proto,
        keep_io_types=True,
        min_positive_val=1e-4,
        max_finite_val=1e4,
    )
    onnx.save(fp16_proto, str(webgpu_fp16_path))

    # 4. NPU / 静态桶 FP32（零动态维，供 QNN HTP enable_htp_fp16_precision=1）
    static_audits: Dict[str, dict] = {}
    for b, t in static_buckets:
        st_path = out_dir / f"{stem}-npu-{b}x{t}.fp32.onnx"
        st_inputs = dummy_fn(b, t)
        torch.onnx.export(
            model,
            st_inputs,
            str(st_path),
            input_names=list(input_names),
            output_names=list(output_names),
            opset_version=opset_version,
            do_constant_folding=True,
            dynamo=False,
        )
        static_audits[f"{b}x{t}"] = audit_onnx_graph(st_path)

    # 5. ORT 数值一致性抽检（FP32 vs FP16 vs INT8，不同动态 seq_len）
    def _to_feed(tensors) -> Dict[str, np.ndarray]:
        return {k: v.cpu().numpy() for k, v in zip(input_names, tensors)}

    test_feed = _to_feed(dummy_fn(2, 20))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    s_fp32 = ort.InferenceSession(str(fp32_dyn_path), sess_options=opts, providers=["CPUExecutionProvider"])
    s_fp16 = ort.InferenceSession(str(webgpu_fp16_path), sess_options=opts, providers=["CPUExecutionProvider"])
    s_int8 = ort.InferenceSession(str(cpu_int8_path), sess_options=opts, providers=["CPUExecutionProvider"])

    y_fp32 = s_fp32.run(list(output_names), test_feed)[0].astype(np.float64).ravel()
    y_fp16 = s_fp16.run(list(output_names), test_feed)[0].astype(np.float64).ravel()
    y_int8 = s_int8.run(list(output_names), test_feed)[0].astype(np.float64).ravel()

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
        return round(float(np.dot(a, b) / denom), 6)

    parity = {
        "fp16_has_nan": bool(np.isnan(y_fp16).any()),
        "int8_has_nan": bool(np.isnan(y_int8).any()),
        "fp32_vs_fp16_cos": _cos(y_fp32, y_fp16),
        "fp32_vs_fp16_max_abs": round(float(np.max(np.abs(y_fp32 - y_fp16))), 5),
        "fp32_vs_int8_cos": _cos(y_fp32, y_int8),
        "fp32_vs_int8_max_abs": round(float(np.max(np.abs(y_fp32 - y_int8))), 5),
    }

    # 删除中间动态 FP32 文件以控制产物包体积（保留静态 NPU FP32）
    fp32_dyn_path.unlink(missing_ok=True)

    return {
        "edge_patch": patch_info,
        "cpu_int8": audit_onnx_graph(cpu_int8_path),
        "webgpu_fp16": audit_onnx_graph(webgpu_fp16_path),
        "npu_static_fp32": static_audits,
        "parity_check": parity,
    }
