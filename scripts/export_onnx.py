from __future__ import annotations

import shutil
from pathlib import Path

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process
from torch import nn
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from engine.config import get_settings
from engine.telemetry.logging import get_logger, set_request_id, setup_logging


class _EmbeddingWrapper(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        return outputs.last_hidden_state  # type: ignore[no-any-return]


class _RerankerWrapper(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        return outputs.logits  # type: ignore[no-any-return]


def _copy_tokenizer_artifacts(src_dir: Path, dst_dir: Path) -> None:
    for filename in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src_file = src_dir / filename
        if src_file.exists():
            shutil.copy2(src_file, dst_dir / filename)


def _export_and_quantize(
    wrapper: nn.Module,
    src_dir: Path,
    out_dir: Path,
    output_name: str,
    dummy_texts: tuple[str, ...],
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / "model_fp32.onnx"
    prepped_path = out_dir / "model_prepped.onnx"
    int8_path = out_dir / "model_int8.onnx"

    tokenizer = AutoTokenizer.from_pretrained(src_dir)
    if tokenizer is None:
        raise RuntimeError(f"Failed to load tokenizer from {src_dir}")
    if len(dummy_texts) == 2:
        encoded = tokenizer(
            dummy_texts[0],
            dummy_texts[1],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
        )
    else:
        encoded = tokenizer(
            list(dummy_texts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
        )

    input_ids: torch.Tensor = encoded["input_ids"]
    attention_mask: torch.Tensor = encoded["attention_mask"]
    token_type_ids: torch.Tensor = encoded.get("token_type_ids", torch.zeros_like(input_ids))

    wrapper.eval()
    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            (input_ids, attention_mask, token_type_ids),
            str(fp32_path),
            input_names=["input_ids", "attention_mask", "token_type_ids"],
            output_names=[output_name],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "token_type_ids": {0: "batch_size", 1: "sequence_length"},
                output_name: {0: "batch_size", 1: "sequence_length"}
                if output_name == "last_hidden_state"
                else {0: "batch_size"},
            },
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    try:
        quant_pre_process(
            input_model_path=str(fp32_path),
            output_model_path=str(prepped_path),
            skip_symbolic_shape=False,
        )
    except Exception:
        quant_pre_process(
            input_model_path=str(fp32_path),
            output_model_path=str(prepped_path),
            skip_symbolic_shape=True,
        )

    quantize_dynamic(
        model_input=str(prepped_path),
        model_output=str(int8_path),
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QUInt8,
    )
    if prepped_path.exists():
        prepped_path.unlink()

    _copy_tokenizer_artifacts(src_dir, out_dir)
    return fp32_path, int8_path


def main() -> None:
    settings = get_settings()
    setup_logging(settings.log_level)
    set_request_id("export-onnx")
    logger = get_logger("engine.export")

    models_root = settings.paths.models_dir

    # 1. Export & quantize Embedding model (bge-small-en-v1.5)
    emb_src = models_root / "bge-small-en-v1.5"
    emb_out = settings.inference.embedder_onnx_dir
    emb_model = AutoModel.from_pretrained(emb_src, attn_implementation="eager")
    emb_fp32, emb_int8 = _export_and_quantize(
        wrapper=_EmbeddingWrapper(emb_model),
        src_dir=emb_src,
        out_dir=emb_out,
        output_name="last_hidden_state",
        dummy_texts=("How does FastAPI validate query parameters?",),
    )
    logger.info(
        "exported embedder",
        extra={
            "fp32_mb": round(emb_fp32.stat().st_size / (1024 * 1024), 2),
            "int8_mb": round(emb_int8.stat().st_size / (1024 * 1024), 2),
        },
    )

    # 2. Export & quantize Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2)
    rr_src = models_root / "ms-marco-MiniLM-L-6-v2"
    rr_out = settings.inference.reranker_onnx_dir
    rr_model = AutoModelForSequenceClassification.from_pretrained(
        rr_src, attn_implementation="eager"
    )
    rr_fp32, rr_int8 = _export_and_quantize(
        wrapper=_RerankerWrapper(rr_model),
        src_dir=rr_src,
        out_dir=rr_out,
        output_name="logits",
        dummy_texts=(
            "How does FastAPI validate query parameters?",
            "FastAPI uses Pydantic and Query() to validate query parameters.",
        ),
    )
    logger.info(
        "exported reranker",
        extra={
            "fp32_mb": round(rr_fp32.stat().st_size / (1024 * 1024), 2),
            "int8_mb": round(rr_int8.stat().st_size / (1024 * 1024), 2),
        },
    )


if __name__ == "__main__":
    main()
