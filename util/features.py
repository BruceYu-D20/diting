#!/usr/bin/python
# -*- coding: utf-8 -*-
import torch
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Union
from torch.utils.tensorboard import SummaryWriter
from transformers import TrainingArguments, TrainerState, TrainerControl, TrainerCallback
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
from accelerate import Accelerator
from peft import PeftModel
from safetensors.torch import load_file
import datetime
import logging
import pathlib

# 日志记录器（独立 logger，不劫持全局 logging，避免干扰 transformers/accelerate 原生日志）
logger = logging.getLogger('ft_task')
start_time = None
end_time = None
log_file_handler = None

'''
工具类：包含了data_collator和call_back
'''
@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # split inputs and labels since they have to be of different lengths and need different padding methods
        # first treat the audio inputs by simply returning torch tensors
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        # get the tokenized label sequences
        label_features = [{"input_ids": feature["labels"]} for feature in features]
        # pad the labels to max length
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # replace padding with -100 to ignore loss correctly
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        # if bos token is appended in previous tokenization step,
        # cut bos token here as it's append later anyways
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch

class SavePeftModelCallback_mgpu(TrainerCallback):
    def __init__(self, accelerator: Accelerator):
        self.accelerator = accelerator
        self.PREFIX_CHECKPOINT_DIR = "checkpoint"

    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        if self.accelerator.is_main_process:
            checkpoint_folder = os.path.join(args.output_dir, f"{self.PREFIX_CHECKPOINT_DIR}-{state.global_step}")
            self.accelerator.print(f"Saving checkpoint to {checkpoint_folder}")

            # peft_model_path = os.path.join(checkpoint_folder, "adapter_model")
            peft_model_path = checkpoint_folder
            model = kwargs["model"]
            model = self.accelerator.unwrap_model(model)
            # 确保模型是 PeftModel 并保存适配器权重
            if isinstance(model, PeftModel):
                model.save_pretrained(
                    peft_model_path,
                    is_main_process=self.accelerator.is_main_process, 
                    save_function = self.accelerator.save, 
                )
                self.accelerator.print(f"成功保存 PEFT Adaptor到 {peft_model_path}")
            else:
                self.accelerator.print(f"警告：模型不是 PeftModel 实例，无法保存 PEFT 适配器到 {peft_model_path}")

            pytorch_model_path = os.path.join(checkpoint_folder, "pytorch_model.bin")
            if os.path.exists(pytorch_model_path):
                os.remove(pytorch_model_path)
        else:
            # 非主进程不执行任何保存，仅等待主进程保存完成后继续
            pass

        self.accelerator.wait_for_everyone()
        return control

'''
在每次eval后，输出wer到tensorboard
用于观察loss和wer的关系
'''
class TensorBoardWerCallback(TrainerCallback):
    def __init__(self, tb_writer: SummaryWriter):
        self.tb_writer = tb_writer

    def on_evaluate(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        # 获取wer值
        metrics = kwargs['metrics']
        eval_wer = metrics['eval_wer']
        eval_cer = metrics['eval_cer']
        # 写道tensorboard上
        self.tb_writer.add_scalar('train/wer', eval_wer, state.global_step)
        self.tb_writer.add_scalar('train/cer', eval_cer, state.global_step)

def format_log_line(state, tag: str, detail: str) -> str:
    ts = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    epoch = float(state.epoch) if state.epoch is not None else 0.0
    step = int(state.global_step or 0)
    total = int(state.max_steps or 0)
    width = max(5, len(str(total))) if total > 0 else 5
    if total > 0:
        pct = (step / total) * 100.0
        step_col = f"Step {step:0{width}d}/{total:0{width}d} ({pct:6.2f}%)"
    else:
        step_col = f"Step {step:0{width}d}/?"
    tag_col = f"[{tag}]".ljust(7)
    return f"{ts} | Ep {epoch:.2f} | {step_col} | {tag_col} {detail}"


def _extract_group_lrs(optimizer, profile_cfg=None):
    if optimizer is None or not hasattr(optimizer, "param_groups"):
        return []
    is_turbo = isinstance(profile_cfg, dict) and profile_cfg.get("profile") == "turbo"
    tier_lrs = {}
    for group in optimizer.param_groups:
        lr = group.get("lr")
        if lr is None:
            continue
        group_name = str(group.get("group_name", ""))
        if group_name.startswith("encoder"):
            tier_lrs.setdefault("lr_enc", lr)
        elif group_name.startswith("decoder_top"):
            tier_lrs.setdefault("lr_dec" if is_turbo else "lr_dec_top", lr)
        elif group_name.startswith("decoder_low"):
            tier_lrs.setdefault("lr_dec_low", lr)
    order = ("lr_enc", "lr_dec", "lr_dec_top", "lr_dec_low")
    return [(key, tier_lrs[key]) for key in order if key in tier_lrs]


def _format_eta(elapsed_seconds: float, current_step: int, total_steps: int):
    if current_step <= 0 or total_steps <= current_step or elapsed_seconds <= 0:
        return None
    remaining = int(elapsed_seconds * (total_steps - current_step) / current_step)
    hours, rem = divmod(remaining, 3600)
    minutes, seconds = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h{minutes:02d}m"
    if minutes > 0:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"


class TrainingProgressCallback(TrainerCallback):
    def __init__(self):
        self.start_time = None
        self.last_log_time = None
        self.best_wer = None
        self.best_step = None

    def _get_profile_cfg(self, kwargs):
        model = kwargs.get("model")
        if model is None:
            return None
        profile_cfg = getattr(model, "ft_profile_config", None)
        return profile_cfg if isinstance(profile_cfg, dict) else None

    def on_train_begin(self, args, state, control, **kwargs):
        global start_time
        start_time = datetime.datetime.now()
        self.start_time = start_time
        self.last_log_time = start_time
        if not state.is_local_process_zero:
            return

        profile_cfg = self._get_profile_cfg(kwargs)
        parts = []
        if profile_cfg:
            parts.append(f"profile={profile_cfg['profile']}")
        parts.append(f"epochs={args.num_train_epochs}")
        if state.max_steps and state.max_steps > 0:
            parts.append(f"max_steps={state.max_steps}")
        if profile_cfg:
            parts.append(f"lr_enc={profile_cfg['lr_encoder']:.2e}")
            if profile_cfg["profile"] == "turbo":
                parts.append(f"lr_dec={profile_cfg['lr_decoder_top']:.2e}")
            else:
                parts.append(f"lr_dec_top={profile_cfg['lr_decoder_top']:.2e}")
                parts.append(f"lr_dec_low={profile_cfg['lr_decoder_low']:.2e}")
        else:
            parts.append(f"lr={args.learning_rate:.2e}")
        load_in_8bit = os.getenv("FT_LOAD_IN_8BIT", "false").strip().lower() in (
            "1", "true", "yes", "on"
        )
        parts.append(f"load_in_8bit={load_in_8bit}")
        logger.info(format_log_line(state, "START", " ".join(parts)))

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not (state.is_local_process_zero and logs):
            return

        now = datetime.datetime.now()
        profile_cfg = self._get_profile_cfg(kwargs)
        optimizer = kwargs.get("optimizer")

        # 1) Eval 日志
        if "eval_loss" in logs or "eval_wer" in logs or "eval_cer" in logs:
            parts = []
            if "eval_loss" in logs:
                parts.append(f"loss={float(logs['eval_loss']):.4f}")
            best_tag = None
            if "eval_wer" in logs:
                wer = float(logs["eval_wer"])
                parts.append(f"wer={wer * 100:.2f}%")
                is_new_best = self.best_wer is None or wer < self.best_wer
                if is_new_best:
                    self.best_wer = wer
                    self.best_step = state.global_step
                best_tag = f"best={self.best_wer * 100:.2f}%@{self.best_step}"
                if is_new_best:
                    best_tag += " ★NEW"
            if "eval_cer" in logs:
                parts.append(f"cer={float(logs['eval_cer']) * 100:.2f}%")
            if best_tag is not None:
                parts.append(best_tag)
            if "eval_runtime" in logs:
                parts.append(f"time={float(logs['eval_runtime']):.1f}s")
            logger.info(format_log_line(state, "EVAL", " ".join(parts)))
            self.last_log_time = now
            return

        # 2) Train 单步/周期日志
        if "loss" in logs:
            parts = [f"loss={float(logs['loss']):.4f}"]
            if "grad_norm" in logs:
                parts.append(f"grad={float(logs['grad_norm']):.3f}")

            group_lrs = _extract_group_lrs(optimizer, profile_cfg)
            if group_lrs:
                for label, lr_val in group_lrs:
                    parts.append(f"{label}={float(lr_val):.2e}")
            elif "learning_rate" in logs:
                parts.append(f"lr={float(logs['learning_rate']):.2e}")

            if self.last_log_time is not None:
                step_dt = (now - self.last_log_time).total_seconds()
                if step_dt >= 0:
                    parts.append(f"step_time={step_dt:.1f}s")
            if self.start_time is not None and state.max_steps and state.max_steps > 0:
                elapsed = (now - self.start_time).total_seconds()
                eta = _format_eta(elapsed, state.global_step, state.max_steps)
                if eta:
                    parts.append(f"eta={eta}")

            logger.info(format_log_line(state, "TRAIN", " ".join(parts)))
            self.last_log_time = now

    def on_save(self, args, state, control, **kwargs):
        if state.is_local_process_zero:
            logger.info(format_log_line(state, "SAVE", f"checkpoint-{state.global_step}"))

    def on_train_end(self, args, state, control, **kwargs):
        global end_time
        end_time = datetime.datetime.now()
        if not state.is_local_process_zero:
            return
        total_duration = str(end_time - self.start_time).split(".")[0] if self.start_time else "unknown"
        parts = [f"total={total_duration}"]
        if self.best_wer is not None:
            parts.append(f"best={self.best_wer * 100:.2f}%")
        if self.best_step is not None:
            parts.append(f"best_ckpt=checkpoint-{self.best_step}")
        elif getattr(state, "best_model_checkpoint", None):
            parts.append(f"best_ckpt={os.path.basename(str(state.best_model_checkpoint))}")
        logger.info(format_log_line(state, "END", " ".join(parts)))

def setup_logging(ft_log_path):
    global log_file_handler

    # 确保日志目录存在
    pathlib.Path(ft_log_path).parent.mkdir(parents=True, exist_ok=True)

    # 配置日志记录器（只配置本项目自己的 logger，不劫持全局 logging）
    logger.setLevel(logging.INFO)

    # 清除现有的处理器，避免重复记录
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    # 创建文件处理器
    log_file_handler = logging.FileHandler(ft_log_path, encoding='utf-8')
    log_file_handler.setLevel(logging.INFO)

    # 创建控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    # 创建格式化器（行格式已包含服务器时间与分栏，避免重复时间戳前缀）
    formatter = logging.Formatter('%(message)s')
    log_file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    # 添加处理器到日志记录器
    logger.addHandler(log_file_handler)
    logger.addHandler(console_handler)

    return ft_log_path

