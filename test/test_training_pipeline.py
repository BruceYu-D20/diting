import ast
import importlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from util import utils


def load_merge_model_with_runtime_stubs():
    stubs = {
        "peft": MagicMock(),
        "transformers": MagicMock(),
        "torch": MagicMock(),
    }
    with patch.dict(sys.modules, stubs):
        return importlib.import_module("core.merge_model")


def load_diting_with_runtime_stubs():
    spec = importlib.util.spec_from_file_location(
        "diting_coordination_test",
        Path(__file__).resolve().parent.parent / "diting.py",
    )
    module = importlib.util.module_from_spec(spec)
    stubs = {
        "core.merge_model": MagicMock(),
        "core.ct2_whisper": MagicMock(),
        "core.ft_multi_gpu": MagicMock(),
        "accelerate": MagicMock(),
        "accelerate.utils": MagicMock(),
        "torch": MagicMock(),
        "data_process.offline_ftdata_preprocess": MagicMock(),
    }
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


class TrainingStateTest(unittest.TestCase):
    def test_training_success_round_trip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "ft_model" / "task-1"
            checkpoint = output_dir / "checkpoint-1"
            checkpoint.mkdir(parents=True)
            (checkpoint / "adapter_model.safetensors").touch()
            (checkpoint / "trainer_state.json").write_text("{}", encoding="utf-8")
            paths = {"MODEL_ID": "task-1", "MODEL_OUT_DIR": str(output_dir)}

            utils.write_training_success(paths, str(checkpoint))
            state = utils.read_training_success(paths)

            self.assertEqual(state["model_id"], "task-1")
            self.assertEqual(Path(state["final_checkpoint"]), checkpoint)

    def test_training_success_requires_a_complete_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = {"MODEL_ID": "task-1", "MODEL_OUT_DIR": tmpdir}
            with self.assertRaises(FileNotFoundError):
                utils.read_training_success(paths)

    def test_resume_checkpoint_must_belong_to_current_task(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "task-1"
            valid = output_dir / "checkpoint-2"
            valid.mkdir(parents=True)
            (valid / "trainer_state.json").write_text("{}", encoding="utf-8")
            other = Path(tmpdir) / "task-2" / "checkpoint-2"
            other.mkdir(parents=True)
            (other / "trainer_state.json").write_text("{}", encoding="utf-8")
            paths = {"MODEL_OUT_DIR": str(output_dir)}

            self.assertEqual(
                Path(utils.validate_resume_checkpoint(paths, str(valid))), valid
            )
            with self.assertRaises(ValueError):
                utils.validate_resume_checkpoint(paths, str(other))

    def test_incomplete_offline_ready_flag_is_removed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = {"OFFLINE_DATA_PREPROCESS_PATH": tmpdir}
            self.assertTrue(
                hasattr(utils, "remove_incomplete_dp_ready_flag"),
                "缺少无效 ready 清理函数",
            )
            with patch.object(
                utils, "check_exists_dp_ready_flag", return_value=True
            ), patch.object(utils, "remove_dp_ready_flag") as remove_ready:
                utils.remove_incomplete_dp_ready_flag(paths)

            remove_ready.assert_called_once_with()

    def test_complete_offline_ready_flag_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "dataset_dict.json").write_text("{}", encoding="utf-8")
            paths = {"OFFLINE_DATA_PREPROCESS_PATH": tmpdir}
            self.assertTrue(
                hasattr(utils, "remove_incomplete_dp_ready_flag"),
                "缺少无效 ready 清理函数",
            )
            with patch.object(
                utils, "check_exists_dp_ready_flag", return_value=True
            ), patch.object(utils, "remove_dp_ready_flag") as remove_ready:
                utils.remove_incomplete_dp_ready_flag(paths)

            remove_ready.assert_not_called()


class ConfigurationTest(unittest.TestCase):
    def test_model_metrics_and_datasets_come_only_from_core_yaml(self):
        configured_datasets = [
            {
                "name": "/data1/diting/fleurs_hf",
                "train_split": ["train"],
                "val_split": ["validation"],
            }
        ]
        with patch.dict(
            os.environ,
            {
                "DITING_MODEL_PATH": "/tmp/override-model",
                "DITING_METRICS_PATH": "/tmp/override-metrics",
                "DITING_DATASET_PATH": "/tmp/override-dataset",
                "DITING_DATASET_SPLITS": "train",
            },
            clear=False,
        ), patch.object(
            utils,
            "read_yaml",
            return_value={
                "dataset_paths": configured_datasets,
                "model_path": "/data1/diting/whisper-large-v3-turbo",
                "metrics_path": "/data1/metrics",
            },
        ):
            utils.parse_core_config.cache_clear()
            try:
                config = utils.parse_core_config()
                self.assertEqual(config["dataset_paths"], configured_datasets)
                self.assertEqual(
                    config["model_path"], "/data1/diting/whisper-large-v3-turbo"
                )
                self.assertEqual(config["metrics_path"], "/data1/metrics")
            finally:
                utils.parse_core_config.cache_clear()

    def test_fleurs_columns_are_normalized_for_preprocessing(self):
        from data_process.concatenate_data_process import concatenate_data_process

        class FakeSplit:
            def __init__(self):
                self.columns = ["audio", "transcription", "lang_id"]
                self.locale = None
                self.features = {
                    "lang_id": type(
                        "LangIdFeature",
                        (),
                        {"int2str": lambda self, ids: ["ar"] * len(ids)},
                    )()
                }

            @property
            def column_names(self):
                return self.columns

            def __len__(self):
                return 2

            def __getitem__(self, key):
                if key == "lang_id":
                    return [0, 0]
                if isinstance(key, int):
                    return {"sentence": "مرحبا", "locale": self.locale}
                return None

            def rename_column(self, old_name, new_name):
                self.columns = [
                    new_name if name == old_name else name for name in self.columns
                ]
                return self

            def add_column(self, name, values):
                self.columns.append(name)
                self.locale = values[0]
                return self

            def cast_column(self, *args, **kwargs):
                return self

            def select_columns(self, columns):
                self.columns = list(columns)
                return self

        fake_split = FakeSplit()
        dataset_path = Path(__file__).resolve().parent.parent / "fleurs_hf"
        config = {
            "dataset_paths": [
                {
                    "name": str(dataset_path),
                    "train_split": ["train"],
                    "val_split": ["validation"],
                }
            ]
        }
        with patch(
            "data_process.concatenate_data_process.parse_core_config",
            return_value=config,
        ), patch(
            "data_process.concatenate_data_process.load_from_disk",
            return_value={"train": fake_split, "validation": fake_split},
        ), patch(
            "data_process.concatenate_data_process.concatenate_datasets",
            side_effect=lambda items: items[0],
        ):
            dataset = concatenate_data_process().fetch_data()["train"]

        self.assertEqual(len(dataset), 2)
        self.assertEqual(dataset.column_names, ["audio", "sentence", "locale"])
        self.assertEqual(dataset[0]["sentence"], "مرحبا")
        self.assertEqual(dataset[0]["locale"], "ar")


class TrainingConfigurationTest(unittest.TestCase):
    def test_step_checkpoints_and_no_eval_are_configurable(self):
        from core import ft_multi_gpu

        trainer_instance = MagicMock()
        processor = MagicMock()
        with patch.dict(
            os.environ,
            {
                "FT_SAVE_STEPS": "17",
                "FT_MAX_STEPS": "3",
                "FT_NUM_TRAIN_EPOCHS": "7",
            },
            clear=False,
        ), patch.object(ft_multi_gpu, "AdaptiveWhisperTrainer", return_value=trainer_instance) as trainer_cls, patch.object(
            ft_multi_gpu, "SummaryWriter"
        ):
            result = ft_multi_gpu.create_trainer(
                MagicMock(),
                processor,
                MagicMock(),
                {"train": []},
                {"MODEL_OUT_DIR": "/tmp/ft", "TENSORBOARD_LOGDIR": "/tmp/tb"},
                MagicMock(),
            )

        args = trainer_cls.call_args.kwargs["args"]
        self.assertIs(trainer_cls.call_args.kwargs["processing_class"], processor)
        self.assertNotIn("tokenizer", trainer_cls.call_args.kwargs)
        self.assertIs(result, trainer_instance)
        self.assertEqual(args.save_strategy, "steps")
        self.assertEqual(args.save_steps, 17)
        self.assertIsNone(args.save_total_limit)
        self.assertEqual(args.max_steps, 3)
        self.assertEqual(args.num_train_epochs, 7)
        self.assertEqual(args.eval_strategy, "no")
        self.assertFalse(args.predict_with_generate)

    def test_dataloader_parallel_prefetch_is_configured(self):
        source_path = Path(__file__).resolve().parent.parent / "core" / "ft_multi_gpu.py"
        module = ast.parse(source_path.read_text(encoding="utf-8"))
        calls = [
            node for node in ast.walk(module)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "Seq2SeqTrainingArguments"
        ]
        self.assertEqual(len(calls), 1)
        keywords = {keyword.arg: keyword.value for keyword in calls[0].keywords}
        expected = {
            "dataloader_num_workers": 4,
            "dataloader_persistent_workers": True,
            "dataloader_prefetch_factor": 2,
        }
        for name, value in expected.items():
            self.assertIn(name, keywords)
            self.assertEqual(ast.literal_eval(keywords[name]), value)

    def test_final_checkpoint_contains_trainer_state_and_adapter(self):
        from core import ft_multi_gpu

        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = MagicMock()
            trainer.args.output_dir = tmpdir
            trainer.state.global_step = 3
            checkpoint = Path(tmpdir) / "checkpoint-3"

            def save_checkpoint(model=None, trial=None):
                checkpoint.mkdir()
                (checkpoint / "trainer_state.json").write_text("{}", encoding="utf-8")

            def save_adapter(args, state, control):
                (checkpoint / "adapter_model.safetensors").touch()
                return control

            trainer._save_checkpoint.side_effect = save_checkpoint
            trainer.callback_handler.on_save.side_effect = save_adapter
            result = ft_multi_gpu.save_final_checkpoint(trainer)

            self.assertEqual(Path(result), checkpoint)
            self.assertTrue((checkpoint / "trainer_state.json").is_file())
            self.assertTrue((checkpoint / "adapter_model.safetensors").is_file())

    def test_valid_offline_cache_is_reused(self):
        from data_process import offline_ftdata_preprocess

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "offline"
            save_path.mkdir()
            (save_path / "dataset_dict.json").write_text("{}", encoding="utf-8")
            with patch.object(
                offline_ftdata_preprocess, "check_exists_dp_ready_flag", return_value=True
            ), patch.object(offline_ftdata_preprocess, "main") as preprocess:
                result = offline_ftdata_preprocess.ensure_offline_dataset(
                    {"OFFLINE_DATA_PREPROCESS_PATH": str(save_path)}
                )

            self.assertEqual(Path(result), save_path)
            preprocess.assert_not_called()

    def test_resume_cli_value_is_passed_to_main(self):
        import diting

        with patch.object(
            sys,
            "argv",
            ["diting.py", "--run", "ft", "--resume_from_checkpoint", "/tmp/checkpoint-2"],
        ):
            parsed = diting.parse_args()
        self.assertEqual(parsed[2], "/tmp/checkpoint-2")

    def test_zero_resume_uses_existing_task_and_starts_from_base(self):
        diting = load_diting_with_runtime_stubs()

        accelerator = MagicMock()
        accelerator.is_main_process = True
        accelerator.process_index = 0
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "ft"
            offline_dir = Path(tmpdir) / "offline_ds_task-1"
            output_dir.mkdir()
            offline_dir.mkdir()
            (offline_dir / "dataset_dict.json").write_text("{}", encoding="utf-8")
            success_path = output_dir / "training_success.json"
            success_path.write_text("{}", encoding="utf-8")
            paths = {
                "MODEL_ID": "task-1",
                "MODEL_OUT_DIR": str(output_dir),
                "OFFLINE_DATA_PREPROCESS_PATH": str(offline_dir),
            }

            with patch.object(diting, "Accelerator", return_value=accelerator), patch.object(
                diting, "parse_core_config", return_value={"sign_path": "/tmp/sign"}
            ), patch.object(diting, "check_exists_sign", return_value=True), patch.object(
                diting, "create_sign_begin"
            ) as create_sign, patch.object(
                diting, "path_with_datesuffix", return_value=paths
            ), patch.object(diting, "remove_incomplete_dp_ready_flag"), patch.object(
                diting, "broadcast_object_list", side_effect=lambda values, from_process=0: values
            ), patch.object(
                diting, "validate_resume_checkpoint", return_value="/tmp/checkpoint-2"
            ) as validate_resume, patch.object(
                diting.offline_ftdata_preprocess, "ensure_offline_dataset"
            ) as prepare_data, patch.object(
                diting.ft_multi_gpu, "main", return_value="/tmp/checkpoint-1"
            ) as train, patch.object(diting.torch.cuda, "synchronize"), patch.object(
                diting, "write_training_success"
            ), patch.object(diting, "format_print"):
                diting.main("ft", None, "0")

            create_sign.assert_not_called()
            validate_resume.assert_not_called()
            prepare_data.assert_called_once_with(paths)
            train.assert_called_once_with(
                accelerator, paths, resume_from_checkpoint=None
            )
            self.assertFalse(success_path.exists())

    def test_zero_resume_requires_existing_task_sign(self):
        diting = load_diting_with_runtime_stubs()

        accelerator = MagicMock()
        accelerator.is_main_process = True
        with patch.object(diting, "Accelerator", return_value=accelerator), patch.object(
            diting, "parse_core_config", return_value={"sign_path": "/tmp/sign"}
        ), patch.object(diting, "check_exists_sign", return_value=False), patch.object(
            diting, "create_sign_begin"
        ) as create_sign:
            with self.assertRaises(FileNotFoundError):
                diting.main("ft", None, "0")

        create_sign.assert_not_called()

    def test_main_preprocess_failure_propagates_without_result_broadcast(self):
        diting = load_diting_with_runtime_stubs()

        accelerator = MagicMock()
        accelerator.is_main_process = True
        accelerator.process_index = 0
        paths = {
            "MODEL_OUT_DIR": "/tmp/ft",
            "OFFLINE_DATA_PREPROCESS_PATH": "/tmp/offline",
        }
        events = []

        def broadcast(values, from_process=0):
            events.append("broadcast")
            return values

        with patch.object(diting, "Accelerator", return_value=accelerator), patch.object(
            diting, "parse_core_config", return_value={"sign_path": "/tmp/sign"}
        ), patch.object(diting, "check_exists_sign", return_value=False), patch.object(
            diting, "check_exists_dp_ready_flag", return_value=False
        ), patch.object(diting, "create_sign_begin"), patch.object(
            diting, "path_with_datesuffix", return_value=paths
        ), patch.object(
            diting, "remove_incomplete_dp_ready_flag", create=True
        ) as clear_ready, patch.object(
            diting, "broadcast_object_list", side_effect=broadcast
        ) as broadcast_result, patch.object(
            diting.offline_ftdata_preprocess,
            "ensure_offline_dataset",
            side_effect=ValueError("broken preprocessing"),
        ), patch.object(diting, "format_print"):
            clear_ready.side_effect = lambda value: events.append("clear")
            with self.assertRaises(Exception) as raised:
                diting.main("ft", None, None)

        self.assertIsInstance(raised.exception, ValueError)
        self.assertIn("broken preprocessing", str(raised.exception))
        clear_ready.assert_called_once_with(paths)
        self.assertEqual(events[:2], ["clear", "broadcast"])
        self.assertEqual(broadcast_result.call_count, 2)

    def test_non_main_rank_polls_ready_instead_of_result_broadcast(self):
        diting = load_diting_with_runtime_stubs()

        accelerator = MagicMock()
        accelerator.is_main_process = False
        accelerator.process_index = 1
        paths = {
            "MODEL_OUT_DIR": "/tmp/ft",
            "OFFLINE_DATA_PREPROCESS_PATH": "/tmp/offline",
        }
        broadcast_calls = {"count": 0}

        def broadcast(values, from_process=0):
            broadcast_calls["count"] += 1
            if broadcast_calls["count"] == 1:
                return [paths]
            return [None]

        with patch.object(diting, "Accelerator", return_value=accelerator), patch.object(
            diting, "broadcast_object_list", side_effect=broadcast
        ) as broadcast_result, patch.object(
            diting, "check_exists_dp_ready_flag", side_effect=[False, False, True]
        ) as check_ready, patch.object(diting.time, "sleep") as sleep, patch.object(
            diting.offline_ftdata_preprocess, "ensure_offline_dataset"
        ) as preprocess, patch.object(
            diting.ft_multi_gpu, "main", return_value="/tmp/checkpoint-1"
        ), patch.object(diting.torch.cuda, "synchronize"), patch.object(
            diting, "format_print"
        ):
            diting.main("ft", None, None)

        self.assertEqual(check_ready.call_count, 3)
        self.assertEqual(sleep.call_count, 2)
        self.assertEqual(broadcast_result.call_count, 2)
        preprocess.assert_not_called()


class ComposeConfigurationTest(unittest.TestCase):
    def test_accelerate_workers_and_gpus_come_only_from_config_file(self):
        compose = (Path(__file__).resolve().parent.parent / "docker-compose.yaml").read_text(
            encoding="utf-8"
        )
        self.assertIn("--config_file accelerate_configs/accelerate_config.yaml", compose)
        for setting in ("--num_processes", "--gpu_ids", "NUM_PROCESSES", "ACCELERATE_GPU_IDS"):
            self.assertNotIn(setting, compose)

    def test_compose_exposes_expected_runtime_and_training_arguments(self):
        compose_path = Path(__file__).resolve().parent.parent / "docker-compose.yaml"
        compose = utils.read_yaml(str(compose_path))
        train = compose["services"]["train"]
        expected_environment = {
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
            "HF_DATASETS_OFFLINE",
            "TOKENIZERS_PARALLELISM",
            "PYTHONPATH",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OMP_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "KMP_BLOCKTIME",
            "FT_LORA_R",
            "FT_LORA_ALPHA",
            "FT_LORA_DROPOUT",
            "FT_LORA_TARGET_MODULES",
            "FT_LORA_EXCLUDE_MODULES",
            "FT_PROFILE",
            "FT_DECODER_TOP_LAYERS",
            "FT_LOAD_IN_8BIT",
            "FT_FP16",
            "FT_NUM_TRAIN_EPOCHS",
            "FT_TRAIN_BATCH_SIZE",
            "FT_GRADIENT_ACCUMULATION_STEPS",
            "FT_TRAIN_LEARNING_RATE",
            "FT_LR_ENCODER",
            "FT_LR_DECODER_TOP",
            "FT_LR_DECODER_LOW",
            "FT_WEIGHT_DECAY",
            "FT_EVAL_STRATEGY",
            "FT_SAVE_TOTAL_LIMIT",
            "FT_LOAD_BEST_MODEL_AT_END",
            "FT_MAX_STEPS",
            "FT_SAVE_STEPS",
            "FT_EVAL_STEPS",
            "FT_EVAL_BATCH_SIZE",
            "FT_GENERATION_NUM_BEAMS",
            "FT_NO_TIMESTAMPS",
            "FT_PREPROCESS_NUM_PROC",
            "FT_PREPROCESS_BATCH_SIZE",
            "FT_PREPROCESS_WRITER_BATCH_SIZE",
            "FT_LOGGING_STEPS",
            "RESUME_FROM_CHECKPOINT",
        }
        self.assertEqual(expected_environment, set(train["environment"]))
        self.assertEqual(
            "${DITING_IMAGE:-ftenv:cuda128_fw121_devel}", train["image"]
        )
        self.assertEqual(
            "${FT_LOAD_IN_8BIT:-false}", train["environment"]["FT_LOAD_IN_8BIT"]
        )
        self.assertIn('resume_args="--resume_from_checkpoint $$RESUME_FROM_CHECKPOINT"', train["command"])
        self.assertIn("diting.py --run ft $$resume_args", train["command"])

    def test_common_runtime_sets_mounts_pythonpath_and_unconfined_seccomp(self):
        compose_path = Path(__file__).resolve().parent.parent / "docker-compose.yaml"
        compose = utils.read_yaml(str(compose_path))
        expected_volumes = [
            "/data1/diting:/data1/diting",
            "/data1/asr_datasets:/data1/asr_datasets",
            "/data1/metrics:/data1/metrics",
            "/data1/whisper-model:/data1/whisper-model",
        ]
        for service_name in ("train", "postprocess"):
            service = compose["services"][service_name]
            self.assertEqual(expected_volumes, service.get("volumes"))
            self.assertEqual("/data1/diting", service["environment"].get("PYTHONPATH"))
            self.assertEqual(["seccomp:unconfined"], service.get("security_opt"))

    def test_compose_does_not_override_core_yaml_paths(self):
        compose = (Path(__file__).resolve().parent.parent / "docker-compose.yaml").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("DITING_MODEL_PATH", compose)
        self.assertNotIn("DITING_METRICS_PATH", compose)
        self.assertNotIn("DITING_DATASET_PATH", compose)
        self.assertNotIn("DITING_DATASET_SPLITS", compose)


class PostprocessTest(unittest.TestCase):
    def test_merge_processes_only_the_requested_checkpoint(self):
        merge_model = load_merge_model_with_runtime_stubs()

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint = Path(tmpdir) / "ft" / "checkpoint-7"
            paths = {
                "MODEL_OUT_DIR": str(checkpoint.parent),
                "MERGE_MODEL_SAVEPATH": str(Path(tmpdir) / "merged"),
            }
            with patch.object(merge_model, "_merge_model") as merge, patch.object(
                merge_model, "_files_base_to_merge"
            ):
                result = merge_model.merge_peft_model(paths, str(checkpoint))

            self.assertEqual(Path(result), Path(paths["MERGE_MODEL_SAVEPATH"]) / checkpoint.name)
            merge.assert_called_once()

    def test_merge_main_processes_every_checkpoint_directory(self):
        merge_model = load_merge_model_with_runtime_stubs()

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "ft"
            checkpoints = [output_dir / "checkpoint-2", output_dir / "checkpoint-10"]
            for checkpoint in checkpoints:
                checkpoint.mkdir(parents=True)
            (output_dir / "training_success.json").write_text("{}", encoding="utf-8")
            paths = {
                "MODEL_OUT_DIR": str(output_dir),
                "MERGE_MODEL_SAVEPATH": str(Path(tmpdir) / "merged"),
            }
            with patch.object(
                merge_model, "merge_peft_model", side_effect=lambda paths, path: path
            ) as merge:
                merge_model.main(paths)

            self.assertCountEqual(
                merge.call_args_list,
                [unittest.mock.call(paths, str(checkpoint)) for checkpoint in checkpoints],
            )

    def test_ct2_main_processes_every_merged_checkpoint(self):
        from core import ct2_whisper

        with tempfile.TemporaryDirectory() as tmpdir:
            merged_dir = Path(tmpdir) / "merged"
            checkpoints = [merged_dir / "checkpoint-2", merged_dir / "checkpoint-10"]
            for checkpoint in checkpoints:
                checkpoint.mkdir(parents=True)
            (merged_dir / "not-a-checkpoint.txt").touch()
            paths = {
                "MERGE_MODEL_SAVEPATH": str(merged_dir),
                "CT2_MERGE_MODEL_SAVEPATH": str(Path(tmpdir) / "ct2"),
            }
            with patch.object(
                ct2_whisper, "ctranslate_whisper", side_effect=lambda paths, path: path
            ) as convert:
                ct2_whisper.main(paths)

            self.assertCountEqual(
                convert.call_args_list,
                [unittest.mock.call(paths, str(checkpoint)) for checkpoint in checkpoints],
            )

    def test_ct2_failure_is_not_silently_ignored(self):
        import subprocess
        from core import ct2_whisper

        with tempfile.TemporaryDirectory() as tmpdir:
            merged = Path(tmpdir) / "merged" / "checkpoint-7"
            paths = {"CT2_MERGE_MODEL_SAVEPATH": str(Path(tmpdir) / "ct2")}
            with patch.object(
                ct2_whisper.subprocess,
                "run",
                side_effect=subprocess.CalledProcessError(1, ["converter"]),
            ):
                with self.assertRaises(subprocess.CalledProcessError):
                    ct2_whisper.ctranslate_whisper(paths, str(merged))

    def test_trans_without_training_success_does_not_clean_state(self):
        diting = load_diting_with_runtime_stubs()

        with patch.object(diting, "check_exists_sign", return_value=True), patch.object(
            diting, "path_with_datesuffix", return_value={"MODEL_ID": "task-1"}
        ), patch.object(
            diting, "read_training_success", side_effect=FileNotFoundError("missing")
        ), patch.object(diting, "del_sign_last") as delete_sign, patch.object(
            diting, "remove_dp_ready_flag"
        ) as remove_ready:
            with self.assertRaises(FileNotFoundError):
                diting.main("trans", None, None)

        delete_sign.assert_not_called()
        remove_ready.assert_not_called()

    def test_trans_processes_all_checkpoints_then_cleans_state(self):
        diting = load_diting_with_runtime_stubs()
        diting.core.merge_model = MagicMock()
        diting.core.ct2_whisper = MagicMock()

        paths = {"MODEL_ID": "task-1"}
        with patch.object(diting, "check_exists_sign", return_value=True), patch.object(
            diting, "path_with_datesuffix", return_value=paths
        ), patch.object(
            diting,
            "read_training_success",
            return_value={"final_checkpoint": "/ft/checkpoint-3"},
        ), patch.object(diting.core.merge_model, "main") as merge, patch.object(
            diting.core.ct2_whisper, "main"
        ) as convert, patch.object(
            diting, "del_sign_last"
        ) as delete_sign, patch.object(diting, "remove_dp_ready_flag") as remove_ready:
            diting.main("trans", None, None)

        merge.assert_called_once_with(paths)
        convert.assert_called_once_with(paths)
        delete_sign.assert_called_once_with()
        remove_ready.assert_called_once_with()

    def test_training_import_does_not_require_evaluation_dependencies(self):
        try:
            importlib.import_module("diting")
        except ModuleNotFoundError as exc:
            self.fail(f"training import loaded optional evaluation dependency: {exc}")


if __name__ == "__main__":
    unittest.main()
