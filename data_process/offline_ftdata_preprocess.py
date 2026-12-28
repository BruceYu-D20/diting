#!/usr/bin/python
# -*- coding: utf-8 -*-
from datasets import load_from_disk, concatenate_datasets, DatasetDict, Audio
from api.data_process import data_process
from util.utils import (
    parse_core_config, _dir_sufix, check_exists_sign, create_sign_begin, format_print,
    check_exists_dp_ready_flag, create_dp_ready_flag, normalize_arabic_text,
    sanitize_and_quantize_segments, parse_whisper_timestamp_text,
)
from transformers import WhisperProcessor
import os
import logging
import shutil
from contextlib import contextmanager
from pathlib import Path
import api.data_process as dp
from data_process.concatenate_data_process import concatenate_data_process
from util.utils import path_with_datesuffix
from util.features import logger, setup_logging
'''
此类用 ft.py ft_multi_gpu.py调用
用于读取core/core.yaml中配置的数据集路径和子集，
并最终返回数据集
'''
    
_current_file_name = os.path.basename(__file__)

# ===== 离线预处理脚本 =====
def encode_whisper_labels(batch: dict, tokenizer) -> tuple[list[int], bool]:
    locale = batch.get("locale")
    lang_id = (
        tokenizer.convert_tokens_to_ids(f"<|{locale}|>")
        if isinstance(locale, str) and locale
        else None
    )
    if (
        not isinstance(locale, str)
        or not locale
        or lang_id is None
        or lang_id == getattr(tokenizer, "unk_token_id", None)
    ):
        raise ValueError(f"非法语种标签 locale={locale!r}，无法映射为 Whisper 语种 token")

    has_ts = bool(batch.get("has_timestamps", False))
    sot_id = tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
    transcribe_id = tokenizer.convert_tokens_to_ids("<|transcribe|>")
    notimestamps_id = tokenizer.convert_tokens_to_ids("<|notimestamps|>")
    eos_id = tokenizer.eos_token_id

    if has_ts:
        cleaned = sanitize_and_quantize_segments(batch.get("segments"))
        raw_sentence = batch.get("sentence") or ""
        if not cleaned and "<|" in raw_sentence:
            cleaned = sanitize_and_quantize_segments(
                parse_whisper_timestamp_text(raw_sentence)
            )
        if cleaned:
            ts_begin = tokenizer.convert_tokens_to_ids("<|0.00|>")
            label_ids = [sot_id, lang_id, transcribe_id]
            for seg in cleaned:
                start_id = ts_begin + int(round(seg["start"] / 0.02))
                end_id = ts_begin + int(round(seg["end"] / 0.02))
                text_ids = tokenizer.encode(seg["text"], add_special_tokens=False)
                label_ids.extend([start_id] + text_ids + [end_id])
            label_ids.append(eos_id)
            return label_ids, True

    sentence = normalize_arabic_text(batch.get("sentence", ""))
    text_ids = tokenizer.encode(sentence, add_special_tokens=False)
    label_ids = [sot_id, lang_id, transcribe_id, notimestamps_id] + text_ids + [eos_id]
    return label_ids, False


def _decode_labels_for_log(tokenizer, label_ids):
    try:
        return tokenizer.decode(label_ids, skip_special_tokens=False, decode_with_timestamps=True)
    except TypeError:
        return tokenizer.decode(label_ids, skip_special_tokens=False)


def _prepare_dataset(batch, processor, index, logged_flags=None):
    audio = batch["audio"]

    batch["input_features"] = processor.feature_extractor(
        audio["array"],
        sampling_rate=audio["sampling_rate"]
    ).input_features[0]

    batch["labels"], used_ts = encode_whisper_labels(batch, processor.tokenizer)
    sentence = normalize_arabic_text(batch.get("sentence", ""))

    if index == 0:
        logger.info(
            "\n========== 第一条预处理样本 ==========\n"
            f"locale: {batch['locale']}\n"
            f"原始 sentence: {batch.get('sentence', '')}\n"
            f"has_timestamps: {used_ts}\n"
            f"归一化 sentence: {sentence}\n"
            f"音频采样率: {audio['sampling_rate']}\n"
            f"音频采样点数: {len(audio['array'])}\n"
            f"input_features 形状: {len(batch['input_features'])} x "
            f"{len(batch['input_features'][0])}\n"
            f"label IDs: {batch['labels']}\n"
            f"label tokens: {processor.tokenizer.convert_ids_to_tokens(batch['labels'])}\n"
            f"labels 解码（保留特殊 token）: "
            f"{_decode_labels_for_log(processor.tokenizer, batch['labels'])}\n"
            f"labels 解码（去掉特殊 token）: "
            f"{processor.tokenizer.decode(batch['labels'], skip_special_tokens=True)}\n"
            "======================================\n"
        )

    if used_ts and (logged_flags is None or not logged_flags.get("ts_logged", False)):
        logger.info(
            "\n========== 第一条带时间戳预处理样本 ==========\n"
            f"label IDs: {batch['labels']}\n"
            f"labels 解码（保留特殊 token）: "
            f"{_decode_labels_for_log(processor.tokenizer, batch['labels'])}\n"
            "============================================\n"
        )
        if logged_flags is not None:
            logged_flags["ts_logged"] = True

    return batch

_WORKER_PROCESSOR_CACHE = {}


def resolve_preprocess_num_proc(dataset_len: int, batch_size: int = 64) -> int | None:
    requested = int(os.getenv("FT_PREPROCESS_NUM_PROC", "8"))
    if requested <= 1 or dataset_len < max(2, batch_size):
        return None
    resolved = min(
        requested,
        max(1, dataset_len // max(1, batch_size)),
        os.cpu_count() or requested,
    )
    return resolved if resolved > 1 else None


@contextmanager
def _single_thread_blas_env():
    keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    previous = {k: os.environ.get(k) for k in keys}
    try:
        for k in keys:
            os.environ[k] = "1"
        yield
    finally:
        for k, value in previous.items():
            if value is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = value


def _get_worker_processor(model_path: str):
    if model_path not in _WORKER_PROCESSOR_CACHE:
        _WORKER_PROCESSOR_CACHE[model_path] = WhisperProcessor.from_pretrained(
            model_path, task="transcribe"
        )
        try:
            import torch
            torch.set_num_threads(1)
        except ImportError:
            pass
    return _WORKER_PROCESSOR_CACHE[model_path]


def _prepare_batch(batch: dict, model_path: str = None, max_label_length: int = 448, processor=None) -> dict:
    proc = processor if processor is not None else _get_worker_processor(model_path)
    kept_audios = []
    kept_labels = []
    for i, audio in enumerate(batch["audio"]):
        item = {k: v[i] for k, v in batch.items()}
        label_ids, _ = encode_whisper_labels(item, proc.tokenizer)
        if len(label_ids) > max_label_length:
            continue
        kept_audios.append(audio)
        kept_labels.append(label_ids)

    if not kept_labels:
        return {"input_features": [], "labels": []}

    features_out = None
    sampling_rates = {a["sampling_rate"] for a in kept_audios}
    if len(sampling_rates) == 1:
        sr = next(iter(sampling_rates))
        batched_features = proc.feature_extractor(
            [a["array"] for a in kept_audios], sampling_rate=sr
        ).input_features
        if len(batched_features) == len(kept_audios):
            features_out = batched_features

    if features_out is None:
        features_out = [
            proc.feature_extractor(a["array"], sampling_rate=a["sampling_rate"]).input_features[0]
            for a in kept_audios
        ]

    return {"input_features": features_out, "labels": kept_labels}


def _log_sample_preview(raw_split, processor, max_label_length):
    if len(raw_split) == 0:
        return
    first_logged = False
    ts_logged = False
    for index in range(min(len(raw_split), 512)):
        item = raw_split[index]
        label_ids, used_ts = encode_whisper_labels(item, processor.tokenizer)
        if len(label_ids) > max_label_length:
            continue

        if not first_logged:
            audio = item["audio"]
            features = processor.feature_extractor(
                audio["array"], sampling_rate=audio["sampling_rate"]
            ).input_features[0]
            sentence = normalize_arabic_text(item.get("sentence", ""))
            logger.info(
                "\n========== 第一条预处理样本 ==========\n"
                f"locale: {item['locale']}\n"
                f"原始 sentence: {item.get('sentence', '')}\n"
                f"has_timestamps: {used_ts}\n"
                f"归一化 sentence: {sentence}\n"
                f"音频采样率: {audio['sampling_rate']}\n"
                f"音频采样点数: {len(audio['array'])}\n"
                f"input_features 形状: {len(features)} x {len(features[0])}\n"
                f"label IDs: {label_ids}\n"
                f"label tokens: {processor.tokenizer.convert_ids_to_tokens(label_ids)}\n"
                f"labels 解码（保留特殊 token）: "
                f"{_decode_labels_for_log(processor.tokenizer, label_ids)}\n"
                f"labels 解码（去掉特殊 token）: "
                f"{processor.tokenizer.decode(label_ids, skip_special_tokens=True)}\n"
                "======================================\n"
            )
            first_logged = True

        if used_ts and not ts_logged:
            logger.info(
                "\n========== 第一条带时间戳预处理样本 ==========\n"
                f"label IDs: {label_ids}\n"
                f"labels 解码（保留特殊 token）: "
                f"{_decode_labels_for_log(processor.tokenizer, label_ids)}\n"
                "============================================\n"
            )
            ts_logged = True

        if first_logged and ts_logged:
            break


def _save_dataset_to_disk(dataset_dict, save_path, num_proc=None):
    if isinstance(num_proc, int) and num_proc > 1:
        try:
            dataset_dict.save_to_disk(save_path, num_proc=num_proc)
            return
        except TypeError:
            pass
    dataset_dict.save_to_disk(save_path)


def main(paths):

    format_print(_current_file_name, f"离线预处理模块,接收到路径参数: \n {paths} ")
    model_path = paths["MODEL_PATH"]
    save_path = paths["OFFLINE_DATA_PREPROCESS_PATH"]
    setup_logging(paths["FT_LOG_PATH"])

    try:
        processor = WhisperProcessor.from_pretrained(
            model_path,
            task="transcribe",
        )
        format_print(_current_file_name, f"加载模型，模型路径: {model_path}")
        dp_instance = concatenate_data_process()
        format_print(_current_file_name, f"开始合并core.yaml中配置的数据集和split...")
        common_voice = dp.fetch_ftdata(dp_instance)

        format_print(_current_file_name, f"离线数据处理模块,开始处理数据...")
        batch_size = max(1, int(os.getenv("FT_PREPROCESS_BATCH_SIZE", "64")))
        writer_batch_size = max(
            batch_size, int(os.getenv("FT_PREPROCESS_WRITER_BATCH_SIZE", "128"))
        )
        max_label_length = int(os.getenv("FT_MAX_LABEL_LENGTH", "448"))

        with _single_thread_blas_env():
            for split in list(common_voice.keys()):
                before_count = len(common_voice[split])
                _log_sample_preview(common_voice[split], processor, max_label_length)
                effective_num_proc = resolve_preprocess_num_proc(
                    before_count, batch_size=batch_size
                )
                if effective_num_proc is None:
                    fn_kwargs = {
                        "processor": processor,
                        "max_label_length": max_label_length,
                    }
                else:
                    fn_kwargs = {
                        "model_path": model_path,
                        "max_label_length": max_label_length,
                    }
                common_voice[split] = common_voice[split].map(
                    _prepare_batch,
                    fn_kwargs=fn_kwargs,
                    batched=True,
                    batch_size=batch_size,
                    writer_batch_size=writer_batch_size,
                    num_proc=effective_num_proc,
                    remove_columns=common_voice[split].column_names,
                    load_from_cache_file=False,
                    desc=f"offline prepare whisper features ({split})",
                )
                after_count = len(common_voice[split])
                logger.info(
                    "离线预处理超长标签过滤 split=%s max_label_length=%d before=%d after=%d removed=%d",
                    split, max_label_length, before_count, after_count, before_count - after_count,
                )

        format_print(_current_file_name, f"离线数据处理模块,数据处理完成，开始保存: {save_path}")
        save_num_proc = resolve_preprocess_num_proc(
            max(len(common_voice[s]) for s in common_voice.keys()),
            batch_size=batch_size,
        )
        _save_dataset_to_disk(common_voice, save_path, num_proc=save_num_proc)
        format_print(_current_file_name, f"离线数据处理模块,保存数据完成，路径: {save_path}")
        return save_path
    finally:
        for handler in logger.handlers[:]:
            if isinstance(handler, logging.FileHandler):
                logger.removeHandler(handler)
                handler.close()


def ensure_offline_dataset(paths):
    save_path = paths['OFFLINE_DATA_PREPROCESS_PATH']
    if check_exists_dp_ready_flag() and os.path.isfile(os.path.join(save_path, 'dataset_dict.json')):
        format_print(_current_file_name, f'复用完整预处理缓存: {save_path}')
        return save_path
    if os.path.exists(save_path):
        format_print(_current_file_name, f'清理不完整预处理缓存: {save_path}')
        shutil.rmtree(save_path)
    main(paths)
    create_dp_ready_flag()
    return save_path


if __name__ == '__main__':
    if not check_exists_sign():
        create_sign_begin()
    paths = path_with_datesuffix()
    print(f'offline_ft_data_process.py: paths: \n {paths} ')
    main(paths)
