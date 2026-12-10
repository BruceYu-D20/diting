#!/usr/bin/python
# -*- coding: utf-8 -*-
import os.path
import torch
import evaluate
from transformers import BitsAndBytesConfig, WhisperProcessor, WhisperForConditionalGeneration, Seq2SeqTrainer
from peft import prepare_model_for_kbit_training
from peft import LoraConfig, get_peft_model
from util.features import *
from torch.utils.tensorboard import SummaryWriter
from util.utils import path_with_datesuffix,_dir_sufix
from transformers import Seq2SeqTrainingArguments
import api.data_process as dp
from accelerate import Accelerator
import datetime
from util.features import TensorBoardWerCallback, SavePeftModelCallback_mgpu
from datasets import load_from_disk
from time import time
from util.features import setup_logging
from accelerate.utils import broadcast_object_list
from util.utils import remove_arabic_diacritics
from util.utils import log_docker_compose

device_map = {'': torch.cuda.current_device()}

def _env_int(name, default):
    return int(os.getenv(name, default))

def _env_bool(name, default):
    value = os.getenv(name)
    return default if value is None else value.lower() in ('1', 'true', 'yes', 'on')

def _env_float(name, default):
    return float(os.getenv(name, default))

def _env_str_list(name, default):
    value = os.getenv(name, default)
    return [item.strip() for item in value.split(",") if item.strip()]

def _lora_layer_names(model):
    return [
        name for name, module in model.named_modules()
        if hasattr(module, 'lora_A') and hasattr(module, 'lora_B')
    ]

def log_lora_layers(model):
    layer_names = _lora_layer_names(model)
    decoder_self_count = sum(
        '.decoder.' in f'.{name}' and '.self_attn.' in f'.{name}'
        for name in layer_names
    )
    logger.info(
        "LORA_MODIFIED_LAYERS_BEGIN count=%d decoder_self_attention=%d",
        len(layer_names),
        decoder_self_count,
    )
    for index, name in enumerate(layer_names, 1):
        logger.info("LORA_LAYER %04d %s", index, name)
    logger.info("LORA_MODIFIED_LAYERS_END")


def create_model(paths, log_layers=False):
    # 创建模型+peft lora
    load_in_8bit = _env_bool('FT_LOAD_IN_8BIT', True)
    model_kwargs = {}
    if load_in_8bit:
        model_kwargs['quantization_config'] = BitsAndBytesConfig(load_in_8bit=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        paths['MODEL_PATH'],
        **model_kwargs,
    )
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    if load_in_8bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
    # Lora配置
    config = LoraConfig(
        r=_env_int('FT_LORA_R', 32),
        lora_alpha=_env_int('FT_LORA_ALPHA', 32),
        target_modules=_env_str_list(
            'FT_LORA_TARGET_MODULES',
            'q_proj,k_proj,v_proj,out_proj'
        ),
        exclude_modules=(
            os.getenv(
                'FT_LORA_EXCLUDE_MODULES',
                r'.*decoder\.layers\.\d+\.self_attn\..*'
            )
            or None
        ),
        lora_dropout=_env_float('FT_LORA_DROPOUT', 0.05),
        bias="none")
    model = get_peft_model(model, config)
    if log_layers:
        log_lora_layers(model)
    model.print_trainable_parameters()

    # 分词器等
    processor = WhisperProcessor.from_pretrained(paths['MODEL_PATH'], task="transcribe",)
    return model, processor

def prepare_data(accelerator: Accelerator, paths):
    # 第一阶段：只有主进程做一次重型 map，目的是生成 datasets cache
    start_prepare_time = time()
    save_path = paths["OFFLINE_DATA_PREPROCESS_PATH"]
    if accelerator.is_main_process:
        if not os.path.exists(save_path):
            raise FileNotFoundError(
                f"未找到离线预处理数据集: {save_path}\n"
                f"请先运行: python preprocess_ft_data.py"
            )
    common_voice = load_from_disk(save_path)
    end_prepare_time = time()
    duration = end_prepare_time - start_prepare_time
    print(f"[Rank {accelerator.process_index}] 已加载预处理数据: {save_path}")
    print(f"[Rank {accelerator.process_index}] 数据加载耗时: {duration:.2f} 秒")
    return common_voice


def create_metrics_methods(paths):
    # 加载wer metrics
    metric_wer = evaluate.load(os.path.join(paths['METRICS_PATH'], "wer"))
    # 加载cer metrics
    metric_cer = evaluate.load(os.path.join(paths['METRICS_PATH'], "cer"))
    return metric_wer, metric_cer

def _compute_metrics(pred, processor, metric_wer, metric_cer):
    # 预测值和真实值
    pred_ids = pred.predictions
    label_ids = pred.label_ids
    # replace -100 with the pad_token_id
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
    # 解码预测值和真实值
    # pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True, normalize=True)
    # label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True, normalize=True)
    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True,)
    label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True,)
    pred_str = [remove_arabic_diacritics(text) for text in pred_str]
    label_str = [remove_arabic_diacritics(text) for text in label_str]
    # wer
    wer = 1 * metric_wer.compute(predictions=pred_str, references=label_str)
    # cer
    cer = 1 * metric_cer.compute(predictions=pred_str, references=label_str)
    return {"wer": wer, "cer": cer}

def create_trainer(model, processor, accelerator, common_voice, paths, data_collator, metric_wer, metric_cer):
    # log日志文件夹按时间存
    # 定义Seq2Seq训练参数
    training_args = Seq2SeqTrainingArguments(
        output_dir=paths['MODEL_OUT_DIR'],  # 设置模型输出目录，可以根据需要更改
        logging_dir=paths['TENSORBOARD_LOGDIR'],  # 设置日志目录
        logging_steps=_env_int('FT_LOGGING_STEPS', 10),
        num_train_epochs=float(os.getenv('FT_NUM_TRAIN_EPOCHS', '2')),
        max_steps=_env_int('FT_MAX_STEPS', -1), # 最大step数为1000
        per_device_train_batch_size=_env_int('FT_TRAIN_BATCH_SIZE', 20),
        gradient_accumulation_steps=_env_int('FT_GRADIENT_ACCUMULATION_STEPS', 5),
        dataloader_num_workers=4,
        dataloader_persistent_workers=True,
        dataloader_prefetch_factor=2,
        eval_strategy="steps",
        eval_steps=_env_int("FT_EVAL_STEPS", 128), # 每个step评估一次
        per_device_eval_batch_size=_env_int("FT_EVAL_BATCH_SIZE", 8), # 每个设备的评估批次大小为64
        eval_accumulation_steps=1, # 每两个step评估一次
        learning_rate=_env_float('FT_TRAIN_LEARNING_RATE', 6e-5),  # LoRA 更新的相对幅度 ∝ (lora_alpha / r) × learning_rate
        warmup_ratio=0.1,  # warm up占总step的比例
        # eval_delay=1, # 第一轮有warn up，不eval
        # gradient_checkpointing=True,  # 开启梯度检查点，在peft中已经开启，所以这里关闭
        fp16=_env_bool('FT_FP16', True),
        save_strategy="steps",
        save_steps=_env_int('FT_SAVE_STEPS', 128),
        save_total_limit=None,
        # batch_eval_metrics=,
        predict_with_generate=True,
        # generation_max_length=512,  # 不用显式设置，直接使用模型最大的`max_length` value of the model configuration.
        report_to=["tensorboard"],  # 使用tensorboard进行报告
        # 下面四个参数配合使用
        # 逻辑：当load_best_model_at_end=True，save_total_limit会存储最优的3个checkpoint，评价标准是metric_for_best_model="wer"，且
        # 根据greater_is_better=False，wer的值越小越好
        # 注意：load_best_model_at_end=True时，eval_strategy和save_strategy必须同时是epoch或steps。且save_strategy必须是eval_strategy的倍数
        #      但我并不希望每个epoch才存一次模型的checkpoint，所以设置为steps。此时启用max_steps？
        #      我希望在loss收敛后可以手动停止训练，所以必须要把save_strategy设置为steps
        #      但eval耗时，如何平衡eval和save mode的平衡？
        # load_best_model_at_end=True, # 加载最优模型
        # metric_for_best_model="wer", # 评价最优模型的指标为wer
        greater_is_better=False,  # metric_for_best_model默认会认为metrics越大越好，wer是越小越好，所以wer要把greater_is_better设置为false
        # 下面两个参数不开是因为：认为loss最小，eval结果最优
        # save_total_limit=3, # 保存最优的3个checkpoint
        label_names=['labels'],  # 标签名称
        # weight_decay=0.01, # 权重衰减为0.01
        max_grad_norm=1,  # 限制grad_norm的最大值为1
        remove_unused_columns=False,
        generation_num_beams=_env_int("FT_GENERATION_NUM_BEAMS", 1),
        # required as the PeftModel forward doesn't have the signature of the wrapped model's forward
    )

    # 将wer值写入tensorboard，创建writer
    tb_writer = SummaryWriter(training_args.logging_dir)
    tensor_write_callback = TensorBoardWerCallback(tb_writer)
    save_model_callback = SavePeftModelCallback_mgpu(accelerator)
    training_progress_callback = TrainingProgressCallback()
    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=common_voice["train"],
        eval_dataset=common_voice["validation"],
        data_collator=data_collator,
        compute_metrics=lambda pred: _compute_metrics(
            pred, processor, metric_wer, metric_cer
        ),
        processing_class=processor,
        callbacks=[tensor_write_callback, save_model_callback, training_progress_callback],  # callbacks函数允许在一定阶段被回调
    )
    return trainer

def save_final_checkpoint(trainer):
    trainer._save_checkpoint(model=None, trial=None)
    trainer.control = trainer.callback_handler.on_save(
        trainer.args, trainer.state, trainer.control
    )
    final_checkpoint = os.path.join(
        trainer.args.output_dir, f'checkpoint-{trainer.state.global_step}'
    )
    if not os.path.isfile(os.path.join(final_checkpoint, 'trainer_state.json')):
        raise RuntimeError(f'最终checkpoint缺少trainer_state.json: {final_checkpoint}')
    return final_checkpoint


def main(accelerator: Accelerator, paths: dict, resume_from_checkpoint: str = None):
    # 设置日志记录
    if accelerator.is_main_process:
        ft_log_path = paths['FT_LOG_PATH']
        setup_logging(ft_log_path)
        # 记录docker-compose.yaml的内容，用于问题跟踪
        log_docker_compose(logger)
    accelerator.wait_for_everyone()

    # 获取模型
    # accelerator = Accelerator()
    model, processor = create_model(paths, log_layers=accelerator.is_main_process)
    model.generation_config.language = os.getenv("FT_LANGUAGE", "ar")
    model.generation_config.task = "transcribe"
    model.generation_config.no_timestamps = True
    model.generation_config.forced_decoder_ids = None
    # 获取数据集，不同的继承类型，只需要更换fetch_data_process即可
    train_datasets = prepare_data(accelerator, paths)
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)
    metric_wer, metric_cer = create_metrics_methods(paths)
    trainer = create_trainer(model, processor, accelerator, 
                             train_datasets, paths, data_collator, 
                             metric_wer, metric_cer,)
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    final_checkpoint = save_final_checkpoint(trainer)
    if accelerator.is_main_process:
        print(f"[Rank {accelerator.process_index}] 最终checkpoint: {final_checkpoint}")
    return final_checkpoint


