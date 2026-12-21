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

class TrainingProgressCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.is_local_process_zero:
            current_step = state.global_step
            total_steps = state.max_steps
            epoch = state.epoch
            if total_steps > 0:
                progress_percentage = (current_step / total_steps) * 100
                logger.info(f"FINETUNE PROCESS: Epoch: {epoch}  Step: {current_step}/{total_steps} ({progress_percentage:.2f}%)")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_local_process_zero and logs:
            if 'loss' in logs and 'learning_rate' in logs:
                logger.info(f"STEP {state.global_step}: 损失 = {logs['loss']} 学习率 = {logs['learning_rate']}")
            elif 'loss' in logs:
                logger.info(f"STEP {state.global_step}: 损失 = {logs['loss']}")
            elif 'learning_rate' in logs:
                logger.info(f"STEP {state.global_step}: 学习率 = {logs['learning_rate']}")

    def on_train_begin(self, args, state, control, **kwargs):
        global start_time
        start_time = datetime.datetime.now()
        if state.is_local_process_zero:
            logger.info(f"FINETUNE PROCESS START: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

    def on_train_end(self, args, state, control, **kwargs):
        global end_time
        end_time = datetime.datetime.now()
        if state.is_local_process_zero:
            logger.info(f"FINETUNE PROCESS END: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
            duration = end_time - start_time
            logger.info(f"FINETUNE PROCESS TOTAL DURATION: {str(duration)}")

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

    # 创建格式化器
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    log_file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    # 添加处理器到日志记录器
    logger.addHandler(log_file_handler)
    logger.addHandler(console_handler)

    return ft_log_path

