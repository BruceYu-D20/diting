#!/usr/bin/python
# -*- coding: utf-8 -*-
import core.ft
import core.merge_model
import core.ct2_whisper
from util.utils import (
    create_sign_begin,check_exists_sign,
    path_with_datesuffix, 
    del_sign_last, 
    parse_core_config,
    check_exists_dp_ready_flag, create_dp_ready_flag, remove_dp_ready_flag,
    remove_incomplete_dp_ready_flag,
    read_training_success, write_training_success, validate_resume_checkpoint,
    format_print
)
import argparse
from accelerate import Accelerator
from core import ft_multi_gpu
from accelerate.utils import broadcast_object_list
import time
import torch
from data_process import offline_ftdata_preprocess
import os

_current_file_name = os.path.basename(__file__)

def parse_args():
    parser = argparse.ArgumentParser(description='接受--run和--model_id参数')
    parser.add_argument(
        '--run',
        choices=['ft', 'sign', 'eval', 'trans', 'clear', 'trans_only'],
        required=True,
        help='参数值只能为ft或sign。ft表示执行整个微调步骤；sign表示只创建sign.txt；eval标识执行验证过程。'
             '当run的值是ft或sign时，不允许传入--model_id参数；当run的值是eval时，必须传入--model_id参数。')
    parser.add_argument('--model_id', help="值是0或ctranslate后模型的id，0代表验证基座模型，依赖--run eval参数")
    parser.add_argument(
        '--resume_from_checkpoint',
        help='人工指定当前任务目录下的checkpoint路径续训；传0表示复用当前任务数据并从基座模型重新训练'
    )
    args = parser.parse_args()

    # 如果传入--run eval 但没传入model_id，不执行
    if args.run == 'eval' and not args.model_id:
        raise ValueError("--run eval 需要传入--model_id参数")
    # 如果传入--run是ft或sign，同时传入了model_id，报错。传入--run in [ft,sign]时，不允许传入--model_id
    if args.run in ['ft', 'sign'] and args.model_id:
        raise ValueError("--run in [ft,sign]时，不允许传入--model_id参数")

    if args.run != 'ft' and args.resume_from_checkpoint:
        raise ValueError('--resume_from_checkpoint只允许与--run ft一起使用')

    if args.run == 'trans_only':
        return (args.run, None, None)
    
    if args.run in ['ft', 'sign', 'clear', 'trans']:
        return (args.run, None, args.resume_from_checkpoint)
    elif args.run == 'eval':
        return (args.run, args.model_id, None)
    else:
        raise ValueError("--run 的值必须是ft/sign/eval，--model_id依赖--run eval")
    
    

def main(run_arg, model_id, resume_from_checkpoint=None):
    '''
    接收参数
    --run ft
    --run sign
    --run eval --model_id 20240101.1234567
    '''
    format_print(_current_file_name, f'run_arg: {run_arg}, model_id: {model_id}')
    if run_arg == 'ft':
        accelerator = Accelerator()
        if accelerator.is_main_process:
            core_config = parse_core_config()
            sign_exists = check_exists_sign()
            restart_from_scratch = resume_from_checkpoint == '0'
            if resume_from_checkpoint:
                if not sign_exists:
                    raise FileNotFoundError('续训或重新微调需要保留原任务的sign.txt，请先确认原任务model_id')
            else:
                if sign_exists:
                    raise FileExistsError(
                        f"检测到训练标志文件 {core_config['sign_path']} 存在，请核对当前是否有微调任务正在执行"
                    )
                if check_exists_dp_ready_flag():
                    raise FileExistsError(
                        f"检测到数据预处理标志文件 {core_config['data_process_path']} 存在，说明当前数据预处理正在执行，请稍后再试。"
                    )
                create_sign_begin()
            paths = [path_with_datesuffix()]
            # 在其他 Rank 开始轮询前清理无效 ready，避免误判预处理已完成
            remove_incomplete_dp_ready_flag(paths[0])
            if resume_from_checkpoint and not restart_from_scratch:
                resume_path = [validate_resume_checkpoint(paths[0], resume_from_checkpoint)]
            else:
                resume_path = [None]
            if resume_from_checkpoint:
                success_path = os.path.join(paths[0]['MODEL_OUT_DIR'], 'training_success.json')
                if os.path.exists(success_path):
                    os.remove(success_path)
        else:
            paths = [None]
            resume_path = [None]

        paths = broadcast_object_list(paths, from_process=0)[0]
        resume_from_checkpoint = broadcast_object_list(resume_path, from_process=0)[0]
        format_print(_current_file_name, f"当前rank: {accelerator.process_index}, paths: {paths}")

        if accelerator.is_main_process:
            format_print(_current_file_name, f"Rank {accelerator.process_index} 开始检查数据预处理...")
            # 预处理失败时直接退出，由 accelerate/torchrun 终止其他 Rank
            offline_ftdata_preprocess.ensure_offline_dataset(paths)
        else:
            while not check_exists_dp_ready_flag():
                format_print(_current_file_name, f"Rank {accelerator.process_index} 等待main process数据处理...")
                time.sleep(5)
        accelerator.wait_for_everyone()

        final_checkpoint = ft_multi_gpu.main(
            accelerator, paths, resume_from_checkpoint=resume_from_checkpoint
        )
        torch.cuda.synchronize()
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            state = write_training_success(paths, final_checkpoint)
            format_print(_current_file_name, f"训练成功状态已写入: {state}")
    elif run_arg == 'trans':
        if check_exists_sign():
            paths = path_with_datesuffix()
            read_training_success(paths)
            format_print(_current_file_name, " 开始合并所有checkpoint...")
            core.merge_model.main(paths)
            format_print(_current_file_name, " 开始转换所有合并模型...")
            core.ct2_whisper.main(paths)
            format_print(_current_file_name, f" 开始删除sign.txt文件...")
            del_sign_last()
            format_print(_current_file_name, f" 开始删除数据预处理ready文件...")
            remove_dp_ready_flag()
        else:
            raise RuntimeError("未检测到训练标志文件，无法执行转换，请确认是否已经完成训练并生成sign.txt文件")
    elif run_arg == 'trans_only':
        if check_exists_sign():
            paths = path_with_datesuffix()
            format_print(_current_file_name, " 开始合并所有checkpoint...")
            core.merge_model.main(paths)
            format_print(_current_file_name, " 开始转换所有合并模型...")
            core.ct2_whisper.main(paths)
    elif run_arg == 'sign':
        # 创建训练的标志，当sign.txt存在时，说明当前有训练在执行
        create_sign_begin()
    elif run_arg == 'eval' and model_id is not None:
        from eval import fasterwhisper_eval
        fasterwhisper_eval.main(model_id)
    elif run_arg == 'clear':
        del_sign_last()
        remove_dp_ready_flag()
    else:
        raise ValueError("传值错误，查看python diting.py --help")
    
if __name__ == '__main__':
    run_arg, model_id, resume_from_checkpoint = parse_args()
    print(run_arg, model_id, resume_from_checkpoint)
    main(run_arg, model_id, resume_from_checkpoint)
