#!/usr/bin/python
# -*- coding: utf-8 -*-
import inspect
import os.path
import re
import shutil
import sys
import torch

# sys.modules 被外部上下文快照回滚后，datasets 重导入会重复注册全局 Arrow 扩展类型
if "datasets.features.features" not in sys.modules:
    import pyarrow as pa
    for _ext_name in (
        "Array2DExtensionType",
        "Array3DExtensionType",
        "Array4DExtensionType",
        "Array5DExtensionType",
    ):
        try:
            pa.unregister_extension_type(f"datasets.features.features.{_ext_name}")
        except Exception:
            pass

from transformers import BitsAndBytesConfig, WhisperProcessor, WhisperForConditionalGeneration, Seq2SeqTrainer
from peft import prepare_model_for_kbit_training
from peft import LoraConfig, get_peft_model
from util.features import *
from torch.utils.tensorboard import SummaryWriter
from util.utils import path_with_datesuffix,_dir_sufix
from transformers import Seq2SeqTrainingArguments
from accelerate import Accelerator
import datetime
from util.features import TensorBoardWerCallback, SavePeftModelCallback_mgpu
from time import time
from util.features import setup_logging
from accelerate.utils import broadcast_object_list
from util.utils import (
    normalize_arabic_for_eval,
    filter_nonempty_references,
    log_docker_compose,
)

device_map = {'': torch.cuda.current_device()}

def _env_int(name, default):
    return int(os.getenv(name, default))

def _env_bool(name, default):
    value = os.getenv(name)
    return default if value is None else value.lower() in ('1', 'true', 'yes', 'on')

def _env_float(name, default):
    return float(os.getenv(name, default))

def _env_optional_float(name):
    value = os.getenv(name)
    if value is None or value.strip().lower() in ("", "auto"):
        return None
    return float(value)


def _env_optional_int(name, default=None):
    value = os.getenv(name)
    if value is None or value.strip().lower() == "auto":
        return default
    normalized = value.strip().lower()
    if normalized in ("", "0", "none"):
        return None
    return int(value)


def resolve_ft_profile(decoder_layers: int) -> dict:
    profile = os.getenv("FT_PROFILE", "auto").strip().lower()
    if profile not in ("auto", "turbo", "deep_decoder"):
        raise ValueError(f"非法的 FT_PROFILE: {profile}")

    if profile == "auto":
        profile = "turbo" if decoder_layers <= 8 else "deep_decoder"

    top_layers = max(0, min(_env_int("FT_DECODER_TOP_LAYERS", 4), decoder_layers))
    decoder_split_layer = 0 if profile == "turbo" else decoder_layers - top_layers

    raw_exclude = os.getenv("FT_LORA_EXCLUDE_MODULES", "auto").strip()
    if raw_exclude.lower() == "auto":
        if profile == "turbo" or decoder_split_layer <= 0:
            exclude_modules = None
        else:
            low_ids = "|".join(str(i) for i in range(decoder_split_layer))
            exclude_modules = rf".*decoder\.layers\.({low_ids})\.self_attn\..*"
    elif raw_exclude == "" or raw_exclude.lower() == "none":
        exclude_modules = None
    else:
        exclude_modules = raw_exclude

    global_lr = _env_optional_float("FT_TRAIN_LEARNING_RATE")
    if profile == "turbo":
        lr_encoder = _env_optional_float("FT_LR_ENCODER") or global_lr or 2e-4
        lr_decoder_top = _env_optional_float("FT_LR_DECODER_TOP") or global_lr or 1.5e-4
        lr_decoder_low = _env_optional_float("FT_LR_DECODER_LOW") or lr_decoder_top
        num_train_epochs = _env_optional_float("FT_NUM_TRAIN_EPOCHS") or 5.0
    else:
        lr_encoder = _env_optional_float("FT_LR_ENCODER") or global_lr or 1e-4
        lr_decoder_top = _env_optional_float("FT_LR_DECODER_TOP") or (
            global_lr if global_lr is not None else 1.5e-5
        )
        lr_decoder_low = _env_optional_float("FT_LR_DECODER_LOW") or (
            global_lr if global_lr is not None else 5e-6
        )
        num_train_epochs = _env_optional_float("FT_NUM_TRAIN_EPOCHS") or 3.0

    return {
        "profile": profile,
        "decoder_layers": decoder_layers,
        "top_layers": top_layers,
        "decoder_split_layer": decoder_split_layer,
        "exclude_modules": exclude_modules,
        "lr_encoder": lr_encoder,
        "lr_decoder_top": lr_decoder_top,
        "lr_decoder_low": lr_decoder_low,
        "num_train_epochs": num_train_epochs,
    }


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
    load_in_8bit = _env_bool('FT_LOAD_IN_8BIT', False)
    model_kwargs = {}
    if load_in_8bit:
        model_kwargs['quantization_config'] = BitsAndBytesConfig(load_in_8bit=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        paths['MODEL_PATH'],
        **model_kwargs,
    )
    model.config.forced_decoder_ids = None
    if load_in_8bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False

    raw_layers = getattr(getattr(model, "config", None), "decoder_layers", None)
    decoder_layers = (
        raw_layers
        if isinstance(raw_layers, int) and not isinstance(raw_layers, bool)
        else 32
    )
    profile_cfg = resolve_ft_profile(decoder_layers)

    # Lora配置
    lora_kwargs = dict(
        r=_env_int('FT_LORA_R', 32),
        lora_alpha=_env_int('FT_LORA_ALPHA', 32),
        target_modules=_env_str_list(
            'FT_LORA_TARGET_MODULES',
            'q_proj,k_proj,v_proj,out_proj'
        ),
        lora_dropout=_env_float('FT_LORA_DROPOUT', 0.05),
        bias="none",
    )
    if "exclude_modules" in inspect.signature(LoraConfig.__init__).parameters:
        lora_kwargs["exclude_modules"] = profile_cfg["exclude_modules"]
    elif profile_cfg["exclude_modules"]:
        exclude_re = re.compile(profile_cfg["exclude_modules"])
        target_names = set(lora_kwargs["target_modules"])
        lora_kwargs["target_modules"] = [
            name for name, _ in model.named_modules()
            if name.split(".")[-1] in target_names and not exclude_re.fullmatch(name)
        ]
    config = LoraConfig(**lora_kwargs)
    model = get_peft_model(model, config)
    model.ft_profile_config = profile_cfg
    if log_layers:
        log_lora_layers(model)
        logger.info(
            "FT_PROFILE_RESOLVED profile=%s decoder_layers=%d split_layer=%d "
            "lr_enc=%.2e lr_dec_top=%.2e lr_dec_low=%.2e epochs=%.1f load_in_8bit=%s",
            profile_cfg["profile"],
            profile_cfg["decoder_layers"],
            profile_cfg["decoder_split_layer"],
            profile_cfg["lr_encoder"],
            profile_cfg["lr_decoder_top"],
            profile_cfg["lr_decoder_low"],
            profile_cfg["num_train_epochs"],
            load_in_8bit,
        )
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
    from datasets import load_from_disk
    common_voice = load_from_disk(save_path)
    end_prepare_time = time()
    duration = end_prepare_time - start_prepare_time
    print(f"[Rank {accelerator.process_index}] 已加载预处理数据: {save_path}")
    print(f"[Rank {accelerator.process_index}] 数据加载耗时: {duration:.2f} 秒")
    return common_voice


def create_metrics_methods(paths):
    import evaluate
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
    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True,)
    label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True,)
    pred_str = [normalize_arabic_for_eval(text) for text in pred_str]
    label_str = [normalize_arabic_for_eval(text) for text in label_str]
    pred_str, label_str = filter_nonempty_references(pred_str, label_str)
    if not label_str:
        return {"wer": 0.0, "cer": 0.0}
    wer = 1 * metric_wer.compute(predictions=pred_str, references=label_str)
    cer = 1 * metric_cer.compute(predictions=pred_str, references=label_str)
    return {"wer": wer, "cer": cer}


def build_optimizer_param_groups(model, profile_cfg: dict, weight_decay: float) -> list[dict]:
    buckets = {
        "encoder": {"decay": [], "no_decay": []},
        "decoder_top": {"decay": [], "no_decay": []},
        "decoder_low": {"decay": [], "no_decay": []},
    }
    trainable_count = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        trainable_count += 1
        if ".decoder." in f".{name}":
            match = re.search(r"\.decoder\.layers\.(\d+)\.", f".{name}")
            if profile_cfg["profile"] == "turbo" or (
                match and int(match.group(1)) >= profile_cfg["decoder_split_layer"]
            ):
                tier = "decoder_top"
            else:
                tier = "decoder_low"
        else:
            tier = "encoder"

        lower_name = name.lower()
        no_decay = (
            param.ndim < 2
            or "bias" in lower_name
            or "layer_norm" in lower_name
            or "layernorm" in lower_name
        )
        buckets[tier]["no_decay" if no_decay else "decay"].append(param)

    groups = []
    tier_lrs = {
        "encoder": profile_cfg["lr_encoder"],
        "decoder_top": profile_cfg["lr_decoder_top"],
        "decoder_low": profile_cfg["lr_decoder_low"],
    }
    for tier in ("encoder", "decoder_top", "decoder_low"):
        for decay_tag in ("decay", "no_decay"):
            params = buckets[tier][decay_tag]
            if not params:
                continue
            groups.append({
                "params": params,
                "lr": tier_lrs[tier],
                "weight_decay": weight_decay if decay_tag == "decay" else 0.0,
                "group_name": f"{tier}_{decay_tag}",
            })

    assert sum(len(group["params"]) for group in groups) == trainable_count
    return groups


class AdaptiveWhisperTrainer(Seq2SeqTrainer):
    def __init__(self, *args, profile_cfg=None, **kwargs):
        self.profile_cfg = profile_cfg
        super().__init__(*args, **kwargs)

    def create_optimizer(self):
        if self.optimizer is None:
            has_trainable = any(param.requires_grad for param in self.model.parameters())
            if self.profile_cfg and has_trainable:
                param_groups = build_optimizer_param_groups(
                    self.model, self.profile_cfg, self.args.weight_decay
                )
                try:
                    optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(
                        self.args, self.model
                    )
                except TypeError:
                    optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args)
                optimizer_kwargs = dict(optimizer_kwargs or {})
                optimizer_kwargs.pop("params", None)
                self.optimizer = optimizer_cls(param_groups, **optimizer_kwargs)
                if self.is_local_process_zero():
                    for group in param_groups:
                        logger.info(
                            "ADAPTIVE_PARAM_GROUP group_name=%s tensors=%d lr=%.3e weight_decay=%.4f",
                            group["group_name"],
                            len(group["params"]),
                            group["lr"],
                            group["weight_decay"],
                        )
            else:
                return super().create_optimizer()
        return self.optimizer

    def _rotate_checkpoints(self, use_mtime=False, output_dir=None):
        limit = self.args.save_total_limit
        if limit is not None and limit > 0 and self.args.metric_for_best_model == "wer":
            out_dir = output_dir if output_dir is not None else self.args.output_dir
            if not os.path.isdir(out_dir):
                return

            ckpt_dirs = []
            for entry in os.scandir(out_dir):
                if not entry.is_dir():
                    continue
                match = re.fullmatch(r"checkpoint-(\d+)", entry.name)
                if match:
                    ckpt_dirs.append((int(match.group(1)), entry.path))
            if len(ckpt_dirs) <= limit:
                return

            wer_by_step = {}
            for item in (self.state.log_history or []):
                if "step" in item and "eval_wer" in item and item["eval_wer"] is not None:
                    try:
                        wer_by_step[int(item["step"])] = float(item["eval_wer"])
                    except (TypeError, ValueError):
                        continue

            def _norm_path(path):
                return os.path.normcase(os.path.abspath(os.path.normpath(path)))

            best_path = (
                _norm_path(self.state.best_model_checkpoint)
                if self.state.best_model_checkpoint
                else None
            )
            max_step = max(step for step, _ in ckpt_dirs)

            evictable = []
            for step, path in ckpt_dirs:
                if step == max_step or (best_path is not None and _norm_path(path) == best_path):
                    continue
                has_wer = step in wer_by_step
                # 降序时先淘汰无 eval_wer 的，再按 WER 从高到低（最差优先）淘汰
                priority_key = (
                    0 if has_wer else 1,
                    wer_by_step[step] if has_wer else 0.0,
                    -step,
                )
                evictable.append((priority_key, path))

            excess = len(ckpt_dirs) - limit
            evictable.sort(key=lambda item: item[0], reverse=True)
            for _, path in evictable[:excess]:
                shutil.rmtree(path)
            return

        return super()._rotate_checkpoints(use_mtime=use_mtime, output_dir=output_dir)


def create_trainer(model, processor, accelerator, common_voice, paths, data_collator, metric_wer=None, metric_cer=None):
    profile_cfg = getattr(model, "ft_profile_config", None)
    if not isinstance(profile_cfg, dict):
        raw_layers = getattr(getattr(model, "config", None), "decoder_layers", None)
        decoder_layers = (
            raw_layers
            if isinstance(raw_layers, int) and not isinstance(raw_layers, bool)
            else 32
        )
        profile_cfg = resolve_ft_profile(decoder_layers)

    has_val = (
        isinstance(common_voice, dict)
        and ("validation" in common_voice)
        and (common_voice["validation"] is not None)
    )
    raw_eval_strategy = os.getenv("FT_EVAL_STRATEGY", "steps").strip().lower()
    eval_steps = _env_int("FT_EVAL_STEPS", 128)
    save_steps = _env_int("FT_SAVE_STEPS", 128)
    if has_val and raw_eval_strategy != "no":
        eval_strategy = raw_eval_strategy
        predict_with_generate = True
        load_best = _env_bool("FT_LOAD_BEST_MODEL_AT_END", True) and (
            eval_strategy == "steps" and save_steps % eval_steps == 0
        )
        metric_for_best = "wer" if load_best else None
        save_total_limit = _env_optional_int("FT_SAVE_TOTAL_LIMIT", default=10)
        eval_dataset = common_voice["validation"]
    else:
        eval_strategy = "no"
        predict_with_generate = False
        load_best = False
        metric_for_best = None
        save_total_limit = _env_optional_int("FT_SAVE_TOTAL_LIMIT", default=None)
        eval_dataset = None

    training_args = Seq2SeqTrainingArguments(
        output_dir=paths['MODEL_OUT_DIR'],
        logging_dir=paths['TENSORBOARD_LOGDIR'],
        logging_steps=_env_int('FT_LOGGING_STEPS', 1),
        disable_tqdm=True,
        num_train_epochs=float(profile_cfg["num_train_epochs"]),
        max_steps=_env_int('FT_MAX_STEPS', -1),
        per_device_train_batch_size=_env_int('FT_TRAIN_BATCH_SIZE', 20),
        gradient_accumulation_steps=_env_int('FT_GRADIENT_ACCUMULATION_STEPS', 5),
        dataloader_num_workers=4,
        dataloader_persistent_workers=True,
        dataloader_prefetch_factor=2,
        eval_strategy=eval_strategy,
        eval_steps=eval_steps,
        per_device_eval_batch_size=_env_int("FT_EVAL_BATCH_SIZE", 8),
        eval_accumulation_steps=1,
        learning_rate=profile_cfg["lr_encoder"],
        warmup_ratio=0.1,
        fp16=_env_bool('FT_FP16', True),
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=save_total_limit,
        predict_with_generate=predict_with_generate,
        report_to=["tensorboard"],
        load_best_model_at_end=load_best,
        metric_for_best_model=metric_for_best,
        weight_decay=_env_float("FT_WEIGHT_DECAY", 0.01),
        greater_is_better=False,
        label_names=['labels'],
        max_grad_norm=1,
        remove_unused_columns=False,
        generation_num_beams=_env_int("FT_GENERATION_NUM_BEAMS", 1),
    )

    use_compute_metrics = eval_strategy != "no" and metric_wer is not None
    compute_metrics = (
        (lambda pred: _compute_metrics(pred, processor, metric_wer, metric_cer))
        if use_compute_metrics
        else None
    )
    tb_writer = SummaryWriter(training_args.logging_dir)
    callbacks = []
    if use_compute_metrics and metric_cer is not None:
        callbacks.append(TensorBoardWerCallback(tb_writer))
    callbacks.extend([
        SavePeftModelCallback_mgpu(accelerator),
        TrainingProgressCallback(),
    ])
    trainer = AdaptiveWhisperTrainer(
        args=training_args,
        model=model,
        train_dataset=common_voice["train"],
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        processing_class=processor,
        callbacks=callbacks,
        profile_cfg=profile_cfg,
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
    model.generation_config.language = None
    model.generation_config.task = "transcribe"
    model.generation_config.no_timestamps = _env_bool("FT_NO_TIMESTAMPS", True)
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


