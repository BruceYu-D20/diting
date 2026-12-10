#!/usr/bin/python
# -*- coding: utf-8 -*-
"""对比 Whisper LoRA checkpoint 的自由生成行为，定位 CER 暴涨原因。"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from datasets import load_from_disk
from peft import PeftModel
from transformers import BitsAndBytesConfig, WhisperForConditionalGeneration, WhisperProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from util.utils import remove_arabic_diacritics

'''
Whisper 自由生成诊断套件。

修改 BASE/DATASET/RUN/OUT 四个路径和 MODEL_1/MODEL_2 两个 checkpoint 名称，
然后把整个 shell 代码块复制到服务器项目根目录执行。命令在一个临时 train 容器中顺序运行。

MODEL_1：正常 checkpoint；
MODEL_2：异常 checkpoint，用于对照。
两个名称均使用 checkpoint-128 这种标准形式，完整路径由 $RUN/$MODEL_x 拼接。

默认实验矩阵：
1. MODEL_2：全量 LoRA，FP16 + 8-bit，validation 500 条。
2. MODEL_2：全量 LoRA，FP32 非量化，validation 500 条。
3. MODEL_2：仅 encoder LoRA，validation 500 条。
4. MODEL_2：仅 decoder self + cross LoRA，validation 500 条。
5. MODEL_2：encoder + decoder self LoRA，validation 500 条。
6. MODEL_2：encoder + decoder cross LoRA，validation 500 条。
7. MODEL_2：全量 LoRA，train 前 500 条，用于 train/val 过拟合对照。
8. MODEL_1：全量 LoRA，validation 500 条。
9. MODEL_1：全量 LoRA，train 前 500 条。

每个实验单独保存 predictions.jsonl 和 summary.json；某项失败后继续执行其余实验。
decoder_self/decoder_cross 都会保留 encoder。

BASE=/data1/whisper-model/whisper-large-v3
DATASET=/data1/diting/offline_ds/offline_ds_20261210.6034
RUN=/data1/diting/model_out/ft_model/20261210.6034
OUT=/data1/diting/log_dir/generation_debug/20261210.6034
MODEL_1=checkpoint-256
MODEL_2=checkpoint-384

docker compose run --rm \
  -e BASE="$BASE" -e DATASET="$DATASET" -e RUN="$RUN" -e OUT="$OUT" \
  -e MODEL_1="$MODEL_1" -e MODEL_2="$MODEL_2" \
  train bash -lc '
source /home/conda/etc/profile.d/conda.sh && conda activate ftenv

model_1="$RUN/$MODEL_1"
model_2="$RUN/$MODEL_2"
for checkpoint in "$model_1" "$model_2"; do
  if [ ! -d "$checkpoint" ]; then
    echo "checkpoint 目录不存在: $checkpoint" >&2
    exit 1
  fi
done

failures=0
run_case() {
  local name="$1"
  local checkpoint="$2"
  local split="$3"
  local scope="$4"
  local dtype="$5"
  local load_in_8bit="$6"
  local args=(
    --base-model "$BASE"
    --checkpoint "$checkpoint"
    --dataset "$DATASET"
    --output-dir "$OUT/$name"
    --split "$split"
    --start 0
    --sample-count 500
    --dtype "$dtype"
    --device cuda:3
    --lora-scope "$scope"
    --language ar
    --task transcribe
    --max-length 448
  )
  if [ "$load_in_8bit" = "1" ]; then
    args+=(--load-in-8bit)
  fi
  echo "========== $name =========="
  python test/diagnose_whisper_generation.py "${args[@]}"
}

model_1_step="${MODEL_1#checkpoint-}"
model_2_step="${MODEL_2#checkpoint-}"
run_case "ckpt${model_2_step}_all_fp16_8bit_validation500" "$model_2" validation all fp16 1 || failures=$((failures + 1))
run_case "ckpt${model_2_step}_all_fp32_validation500" "$model_2" validation all fp32 0 || failures=$((failures + 1))
run_case "ckpt${model_2_step}_encoder_fp16_8bit_validation500" "$model_2" validation encoder fp16 1 || failures=$((failures + 1))
run_case "ckpt${model_2_step}_decoder_fp16_8bit_validation500" "$model_2" validation decoder fp16 1 || failures=$((failures + 1))
run_case "ckpt${model_2_step}_encoder_plus_decoder_self_fp16_8bit_validation500" "$model_2" validation decoder_self fp16 1 || failures=$((failures + 1))
run_case "ckpt${model_2_step}_encoder_plus_decoder_cross_fp16_8bit_validation500" "$model_2" validation decoder_cross fp16 1 || failures=$((failures + 1))
run_case "ckpt${model_2_step}_all_fp16_8bit_train500" "$model_2" train all fp16 1 || failures=$((failures + 1))
run_case "ckpt${model_1_step}_all_fp16_8bit_validation500" "$model_1" validation all fp16 1 || failures=$((failures + 1))
run_case "ckpt${model_1_step}_all_fp16_8bit_train500" "$model_1" train all fp16 1 || failures=$((failures + 1))

echo "========== 诊断套件结束，失败数: $failures =========="
exit "$failures"
'
'''

def parse_args():
    parser = argparse.ArgumentParser(
        description="固定验证样本，保存 Whisper checkpoint 的原始生成、长度、EOS、重复指标和 CER。"
    )
    parser.add_argument("--base-model", required=True, help="Whisper 基础模型目录")
    parser.add_argument("--checkpoint", required=True, help="LoRA checkpoint 目录")
    parser.add_argument("--dataset", required=True, help="离线预处理 DatasetDict 目录")
    parser.add_argument("--output-dir", required=True, help="诊断结果输出目录")
    parser.add_argument("--split", default="validation", help="数据集 split，默认 validation")
    parser.add_argument("--start", type=int, default=0, help="起始样本下标，默认 0")
    parser.add_argument("--sample-count", type=int, default=50, help="诊断样本数，默认 50")
    parser.add_argument("--dtype", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument(
        "--load-in-8bit",
        action="store_true",
        help="使用 bitsandbytes 8-bit 加载基础模型；FP32 对照实验不要传此参数",
    )
    parser.add_argument("--device", default="cuda:0", help="推理设备，默认 cuda:0")
    parser.add_argument(
        "--lora-scope",
        choices=("all", "encoder", "decoder", "decoder_self", "decoder_cross"),
        default="all",
        help="保留的 LoRA 范围；decoder_self/decoder_cross 均保留 encoder，并仅启用对应 decoder attention",
    )
    parser.add_argument("--language", default="ar", help="生成语言，默认 ar")
    parser.add_argument("--task", default="transcribe", choices=("transcribe", "translate"))
    parser.add_argument("--max-length", type=int, default=448, help="最大生成长度，默认 448")
    return parser.parse_args()


def levenshtein_distance(reference, prediction):
    """计算两个字符串之间的字符级编辑距离。"""
    if len(reference) < len(prediction):
        reference, prediction = prediction, reference

    previous = list(range(len(prediction) + 1))
    for i, ref_char in enumerate(reference, start=1):
        current = [i]
        for j, pred_char in enumerate(prediction, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (ref_char != pred_char),
                )
            )
        previous = current
    return previous[-1]


def max_ngram_repetition(token_ids, n=8):
    """返回生成序列中任一 n-gram 的最大出现次数。"""
    if len(token_ids) < n:
        return 0
    counts = Counter(tuple(token_ids[i:i + n]) for i in range(len(token_ids) - n + 1))
    return max(counts.values())


def apply_lora_scope(model, scope):
    """通过将禁用模块的 LoRA scaling 设为 0，保留指定范围的适配器。"""
    counts = {"encoder": 0, "decoder": 0, "decoder_self": 0, "decoder_cross": 0}
    disabled = 0
    for name, module in model.named_modules():
        if not all(hasattr(module, attr) for attr in ("lora_A", "lora_B", "scaling")):
            continue
        normalized_name = f".{name}"
        side = next(
            (part for part in ("encoder", "decoder") if f".{part}." in normalized_name),
            None,
        )
        if side is None:
            continue
        counts[side] += 1
        is_self = ".self_attn." in normalized_name
        is_cross = ".encoder_attn." in normalized_name
        if side == "decoder" and is_self:
            counts["decoder_self"] += 1
        if side == "decoder" and is_cross:
            counts["decoder_cross"] += 1

        should_disable = False
        if scope == "encoder":
            should_disable = side == "decoder"
        elif scope == "decoder":
            should_disable = side == "encoder"
        elif scope == "decoder_self":
            should_disable = side == "decoder" and not is_self
        elif scope == "decoder_cross":
            should_disable = side == "decoder" and not is_cross

        if should_disable:
            for adapter_name in module.scaling:
                module.scaling[adapter_name] = 0.0
            disabled += 1

    if scope != "all" and (counts["encoder"] == 0 or counts["decoder"] == 0):
        raise RuntimeError(f"未找到足够的 encoder/decoder LoRA 模块执行 scope={scope}: {counts}")
    if scope in ("decoder_self", "decoder_cross") and (
        counts["decoder_self"] == 0 or counts["decoder_cross"] == 0
    ):
        raise RuntimeError(f"未找到 decoder self/cross attention LoRA 模块: {counts}")
    print(f"LoRA scope={scope}, modules={counts}, disabled={disabled}", flush=True)


def load_model_and_processor(args, device, dtype):
    model_kwargs = {"torch_dtype": dtype}
    if args.load_in_8bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        device_index = device.index if device.index is not None else torch.cuda.current_device()
        model_kwargs["device_map"] = {"": device_index}

    model = WhisperForConditionalGeneration.from_pretrained(args.base_model, **model_kwargs)
    if not args.load_in_8bit:
        model = model.to(device)

    model = PeftModel.from_pretrained(model, args.checkpoint)
    apply_lora_scope(model, args.lora_scope)
    model.eval()
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.config.use_cache = True
    model.generation_config.language = args.language
    model.generation_config.task = args.task
    model.generation_config.no_timestamps = True
    model.generation_config.forced_decoder_ids = None

    processor = WhisperProcessor.from_pretrained(
        args.base_model,
        language=args.language,
        task=args.task,
    )
    return model, processor


def main():
    args = parse_args()
    if args.start < 0 or args.sample_count <= 0:
        raise ValueError("start 必须 >= 0，sample-count 必须 > 0")

    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("请求使用 CUDA，但当前环境不可用")
        torch.cuda.set_device(device)

    dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    dataset = load_from_disk(args.dataset)[args.split]
    end = min(args.start + args.sample_count, len(dataset))
    if args.start >= end:
        raise ValueError(f"起始下标 {args.start} 超出 split={args.split} 的样本范围 {len(dataset)}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    summary_path = output_dir / "summary.json"

    model, processor = load_model_and_processor(args, device, dtype)
    eos_token_id = processor.tokenizer.eos_token_id
    decoder_prompt_length = 1 + len(processor.tokenizer.get_decoder_prompt_ids(
        language=args.language,
        task=args.task,
        no_timestamps=True,
    ))

    total_edit_distance = 0
    total_reference_chars = 0
    total_runtime = 0.0
    records = []

    with predictions_path.open("w", encoding="utf-8") as writer:
        for index in range(args.start, end):
            sample = dataset[index]
            input_features = torch.tensor(
                sample["input_features"], dtype=dtype, device=device
            ).unsqueeze(0)

            started = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(
                    input_features=input_features,
                    num_beams=1,
                    do_sample=False,
                    max_length=args.max_length,
                    language=args.language,
                    task=args.task,
                    no_timestamps=True,
                    return_dict_in_generate=True,
                )
            runtime = time.perf_counter() - started

            generated_ids = generated.sequences[0].detach().cpu().tolist()
            generated_content_ids = generated_ids[decoder_prompt_length:]
            label_ids = [int(token_id) for token_id in sample["labels"] if token_id != -100]
            reference = processor.tokenizer.decode(label_ids, skip_special_tokens=True)
            prediction = processor.tokenizer.decode(generated_ids, skip_special_tokens=True)
            reference = remove_arabic_diacritics(reference)
            prediction = remove_arabic_diacritics(prediction)

            edit_distance = levenshtein_distance(reference, prediction)
            reference_length = len(reference)
            prediction_length = len(prediction)
            generated_token_count = len(generated_content_ids)
            repetition = max_ngram_repetition(generated_content_ids, n=8)
            sample_cer = edit_distance / max(reference_length, 1)

            record = {
                "index": index,
                "reference": reference,
                "prediction": prediction,
                "reference_char_length": reference_length,
                "prediction_char_length": prediction_length,
                "prediction_reference_length_ratio": prediction_length / max(reference_length, 1),
                "generated_token_count": generated_token_count,
                "ends_with_eos": generated_ids[-1] == eos_token_id,
                "hit_max_length": len(generated_ids) >= args.max_length,
                "max_8gram_repetition": repetition,
                "edit_distance": edit_distance,
                "cer": sample_cer,
                "runtime_seconds": runtime,
            }
            writer.write(json.dumps(record, ensure_ascii=False) + "\n")
            writer.flush()
            records.append(record)

            total_edit_distance += edit_distance
            total_reference_chars += reference_length
            total_runtime += runtime
            print(
                f"[{index + 1}/{end}] CER={sample_cer:.4f} "
                f"chars={prediction_length}/{reference_length} "
                f"tokens={generated_token_count} eos={record['ends_with_eos']} "
                f"repeat8={repetition} time={runtime:.2f}s",
                flush=True,
            )

    sample_count = len(records)
    summary = {
        "config": {
            **vars(args),
            "num_beams": 1,
            "do_sample": False,
        },
        "dataset_size": len(dataset),
        "evaluated_sample_count": sample_count,
        "corpus_cer": total_edit_distance / max(total_reference_chars, 1),
        "total_edit_distance": total_edit_distance,
        "total_reference_characters": total_reference_chars,
        "average_prediction_char_length": sum(r["prediction_char_length"] for r in records) / sample_count,
        "average_reference_char_length": sum(r["reference_char_length"] for r in records) / sample_count,
        "average_generated_token_count": sum(r["generated_token_count"] for r in records) / sample_count,
        "max_generated_token_count": max(r["generated_token_count"] for r in records),
        "eos_finished_ratio": sum(r["ends_with_eos"] for r in records) / sample_count,
        "max_length_hit_ratio": sum(r["hit_max_length"] for r in records) / sample_count,
        "length_ratio_over_3_ratio": sum(r["prediction_reference_length_ratio"] > 3 for r in records) / sample_count,
        "high_repetition_ratio": sum(r["max_8gram_repetition"] >= 3 for r in records) / sample_count,
        "average_runtime_seconds": total_runtime / sample_count,
        "total_runtime_seconds": total_runtime,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n========== 诊断汇总 ==========", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"逐样本结果: {predictions_path}", flush=True)
    print(f"汇总结果: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
