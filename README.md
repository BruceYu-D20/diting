

## 1. 准备

### 1.1 说明

本文档旨在说明当前代码的微调流程、流程规范和操作命令。

微调流程分为三个阶段：数据准备阶段、微调阶段、验证阶段。其中，微调阶段由 Docker Compose 中的 `train` 和 `postprocess` 两个一次性服务完成：

1. `train`：读取 `core/core.yaml`，完成离线数据预处理和 LoRA 微调，按 step 保存 checkpoint。训练阶段不执行 eval。
2. `postprocess`：仅在 `train` 成功退出后启动，只合并并转换训练成功状态记录的最终 checkpoint。
3. 验证：由 Docker Compose 中的一次性服务 `eval` 执行（`--run eval`），待验证模型通过环境变量 `MODEL_ID` 传入。该服务不依赖 `train` 和 `postprocess`，可在任意阶段单独启动，不属于训练与后处理依赖链路。

文档将对三个阶段的规范、操作方法、命令逐一解释。

### 1.2 启用多显卡微调

项目使用仓库内的 `accelerate_configs/accelerate_config.yaml`。`docker-compose.yaml` 启动训练时通过 `--config_file accelerate_configs/accelerate_config.yaml` 读取该文件，不需要执行交互式的 `accelerate config`，也不需要修改 `/root/.cache/huggingface/accelerate/default_config.yaml`。

当前配置为：

```yaml
compute_environment: LOCAL_MACHINE
debug: false
distributed_type: MULTI_GPU
downcast_bf16: 'no'
enable_cpu_affinity: true
gpu_ids: 0,1,2
machine_rank: 0
main_training_function: main
mixed_precision: fp16
num_machines: 1
num_processes: 3
rdzv_backend: static
same_network: true
tpu_env: []
tpu_use_cluster: false
tpu_use_sudo: false
use_cpu: false
```

注意以下配置：

- `gpu_ids`：填写容器内实际使用的 GPU ID，多个 ID 用逗号分隔。
- `num_processes`：训练进程数，通常与使用的 GPU 数量一致。
- `mixed_precision`：当前为 `fp16`，与训练参数中的 FP16 混合精度配置配合使用。
- Docker Compose 不再通过 `--gpu_ids` 或 `--num_processes` 覆盖此文件；如需调整多卡配置，直接修改该 YAML。

## 2. 数据准备

### 2.1 数据格式要求

- 数据格式：wav

- 数据采样率：16_000

- 音频数据长度：**15s**左右的**“语义完整”**且**“整段话”**最佳

- 数据质量：不要使用多人说话有语音重叠的音频

### 2.2 数据格式转换及采样率转换

pcm格式转wav：ffmpeg -ar 原始采样率 -f s16le -i 原始文件 -ar 16000 -y 输出文件

其他格式转wav：ffmpeg -i 原始文件 -ar 16000 -y 输出文件

### 2.3 数据存放目录规范

数据以 **语种** 作为区别，存放在不同的语种文件夹下。

在存放时，需确认音频文件已经做完格式和采样率的转换。

#### 2.3.1 语种标志和语种对应关系

| 语种标志 | 语种     |
| -------- | -------- |
| ar       | 阿拉伯语 |
| he       | 希伯来语 |
| en       | 英语     |
| zh       | 中文     |

#### 2.3.2 存放目录说明

| 目录                          | 作用                     |
| ----------------------------- | ------------------------ |
| /data1/audio/origin/{language} | 存放待处理的原始语音文件 |
| /data1/audio/ft_audio/{date}   | 存放微调读取的语音格式   |

eg.

**待处理的文件：**

英语语音文件存放在 /data1/audio/origin/en目录下；阿拉伯语存放在/data1/audio/origin/ar目录下。

**微调的输入文件：**

2025/01/01日处理的文件存放在/data1/audio/ft_audio/20250101目录下

#### 2.3.3 语音文件存放样例

- 每一批语音数据以一个文件夹存放，文件名为日期，格式为yyyyMMdd。
- 语音数据文件夹的同层会有一个或多个csv文件，每个csv代表处理一个或几个语音数据文件夹
- 每个csv的内容包含语音文件的绝对路径和文本内容。
- 脚本可以同时处理多个csv文件

eg.

```
/data1/audio/origin
|--  ar
     |--  audio_20240101-20240103.csv
     |--  20240101
          |--  ar_audio_1_1.wav
          |--  ar_audio_1_2.wav
          |--  ......
     |--  20240102
          |--  ar_audio_2_1.wav
          |--  ar_audio_2_2.wav
          |--  ......
     |--  20240108
          |--  ar_audio_3_1.wav
          |--  ar_audio_3_2.wav
          |--  ......
|--  en
     |--  audio_20240101-20240103.csv
     |--  20240102
          |--  ar_audio_3_1.wav
          |--  ar_audio_3_2.wav
          |--  ......
     |--  20240103
          |--  ar_audio_4_1.wav
          |--  ar_audio_4_2.wav
          |--  ......
```

对例子的说明：

- /data1/audio/origin/ar下20240101、20240102、20240108分别为3个批次的语音数据文件

- audio_20240101_20240103.csv会根据日期范围，处理20240101和20240102中的语音文件

  #### 2.3.4 csv数据格式
  
- 分隔符：\t

- 第一个字段：音频绝对路径

- 第二个字段：转写文本

eg.

/data1/audio/origin/en目录下，20240102、20240103目录中存放语音文件，audio_20240101_20240103.csv存放内容如下：

path：语音文件在服务器上的绝对路径

text： 语音对应的文本内容

文件：audio_20240101_20240103.csv

| path                                            | text                                       |
| ----------------------------------------------- | ------------------------------------------ |
| /data1/audio/origin/en/20240102/ar_audio_3_1.wav | this is a script process original audio    |
| /data1/audio/origin/en/20240102/ar_audio_3_2.wav | jingle bell jingle bell jingle all the way |
| /data1/audio/origin/en/20240103/ar_audio_4_1.wav | this is peppa pig                          |
| ...                                             | ...                                        |

**注意：**

**CSV文件不加表头，默认第一列为path，第二列为text**

**文本用\t分隔开**

#### 2.3.5 语音文件存放和数据csv填写规则约束

脚本会对以下项目进行规则验证：

- 数据 CSV 文件必须以 **audio_** 开头。例如 `audio_20240101_20240103.csv`。
- 数据 CSV 文件必须包含两个日期，分别代表开始时间和结束时间，格式为 `yyyyMMdd`，两个日期中间用 `_` 分隔。开始日期和结束日期可以相同，但开始日期不能晚于结束日期。
- 同一语种下不同 CSV 的日期范围不能重叠。
- CSV 的日期区间必须有可以匹配的日期数据文件夹。例如 `audio_20240101_20240103.csv` 可以匹配 `20240101`、`20240102`、`20240103`。
- 文本字段去除空白后不能为空。
- 音频路径必须存在、必须是文件且为绝对路径，并位于 CSV 可以匹配的日期数据文件夹内。
- 匹配日期文件夹内递归发现的全部文件都必须列入 CSV，不能只列出其中一部分。
- `datacsv_check.py` 只检查 `tools/tool.yaml` 中 `enable: yes` 的语种；`change_audio2array.py` 执行前还会再次进行相同校验。

### 2.4 数据处理

数据处理的目的是将 2.2 步骤处理的语音文件（WAV、采样率 16,000 Hz）转换为微调所需的 `datasets.features.Audio` 数据。

- CSV 校验脚本：`tools/datacsv_check.py`。
- 数据转换脚本：`tools/change_audio2array.py`。
- 实际数据加载与字段生成逻辑：`data_process/load_data.py`。

转换后的数据集包含 `id/path/audio/sentence/locale` 字段，文本会执行统一归一化（NFKC、去 tatweel、去 harakat、空白压缩）。各语种数据合并后，使用固定随机种子 42 按 90% `train`、5% `validation`、5% `test` 划分，并保存到对应语种的 `save_path`。

***重要：请查验下面两点事项后，再进行 2.4.1 的转换操作***

- ***数据已经全部放入配置的 `data_rootpath/{language}` 下。***
- ***数据已经转换成 WAV 格式，采样率为 16,000 Hz。***
- **不转换采样率的数据会影响模型效果。**

#### 2.4.1 配置文件

配置文件为 `tools/tool.yaml`。字段结构如下，路径应按服务器实际数据位置修改：

```yaml
change_audio2array:
  data_rootpath: /data1/audio/origin
  en:
    enable: no
    save_path: /data1/asr_datasets/audio_data_hf_en
  ar:
    enable: yes
    save_path: /data1/asr_datasets/audio_data_hf_ar
  zh:
    enable: no
    save_path: /data1/asr_datasets/audio_data_hf_zh
  he:
    enable: no
    save_path: /data1/asr_datasets/audio_data_hf_he
```

- `change_audio2array`：音频转换工具的配置节点。
- `data_rootpath`：原始数据根目录。
- `en/ar/zh/he`：语种文件夹，会与 `data_rootpath` 拼接，例如 `/data1/audio/origin/ar`。
- `enable`：本次是否处理该语种，取值为 `yes` 或 `no`。
- `save_path`：该语种转换后的数据集保存目录。执行前该目标目录不能已经存在，否则代码会报错；如需重新生成，应先人工确认并处理旧目录。

#### 2.4.2 执行数据处理操作

1. 在服务器项目目录 `/data1/diting` 中，使用 Compose 的服务配置启动一个临时交互容器。该命令会继承当前镜像、目录挂载、`PYTHONPATH` 和 `security_opt`，退出后自动删除容器：

```shell
docker compose run --rm --no-deps train bash -lc 'source /home/conda/etc/profile.d/conda.sh && conda activate ftenv && exec bash'
```

以下命令均在容器内的 `/data1/diting` 目录执行，不需要再次手动设置 `PYTHONPATH`。

2. 【可选预检】检查 CSV 文件：

```shell
python tools/datacsv_check.py
```

若有报错，请按照报错内容修改 CSV 或目录结构。`change_audio2array.py` 在正式转换前也会自动执行相同校验。

3. 执行数据处理：

```shell
python tools/change_audio2array.py
```

4. 将生成后的数据集路径配置到 `core/core.yaml` 的 `dataset_paths` 中，训练时再选择需要使用的 `split`。

### 2.5 输出字段

| 字段     | 类型         | 内容                                            |
| -------- | ------------ | ----------------------------------------------- |
| id       | string       | 随机生成的 UUID，去掉了连字符                   |
| path     | string       | CSV 中记录的原始音频文件路径                    |
| audio    | Audio(16000) | 音频数据，读取时包含 path、array、sampling_rate |
| sentence | string       | 音频对应的文本，经过统一归一化（NFKC、去 tatweel、去 harakat、空白压缩） |
| locale   | string       | 语言标识，例如 ar,ch,en                         |

## 3. 微调

### 3.1 微调流程及对应功能脚本

当前微调链路如下：

1. 离线数据预处理：`diting.py` 自动调用 `data_process/offline_ftdata_preprocess.py`，读取 `core/core.yaml` 中的数据集路径和 split，生成 Whisper 输入特征与标签。
2. 参数微调：`core/ft_multi_gpu.py` 使用 8-bit 量化加载 base 模型、FP16 混合精度和 LoRA 训练；训练过程中不执行 eval。
3. 模型参数合并：`core/merge_model.py` 只合并 `training_success.json` 指定的最终 checkpoint。
4. CT2 转换：`core/ct2_whisper.py` 只转换上一步生成的 merged 模型，并检查转换结果是否完整。

其中步骤 1～2 由 Compose 的 `train` 服务执行，步骤 3～4 由 `postprocess` 服务执行。`postprocess` 必须等待 `train` 以退出码 0 完成；训练失败时不会启动后处理。独立验证不属于该依赖链路。

### 3.2 执行方法

以下命令均在服务器的 `/data1/diting` 目录执行。当前默认镜像为 `ftenv:cuda128_fw121_devel`，也可通过 docker-compose.yaml文件中的`DITING_IMAGE` 指定本地已有镜像。可使用 `docker compose config` 检查最终配置。

1. 只在后台执行训练，不执行 merge 和 CT2：

```shell
docker compose up -d train
```

查看实时日志：

```shell
docker compose logs -f train
```

查看容器是否结束及退出状态：

```shell
docker compose ps -a
```

如需只训练 1 个 epoch：

```shell
FT_NUM_TRAIN_EPOCHS=1 docker compose up -d train
```

2. 在前台执行完整的“训练 → merge → CT2”链路：

```shell
docker compose up --abort-on-container-exit --exit-code-from postprocess postprocess
```

该命令会先运行 `train`，仅在训练成功退出后运行 `postprocess`，并把 `postprocess` 的退出码返回给 shell。不要为该命令添加 `-d`，因为后台模式与等待容器结束、传递退出码的参数冲突。

3. 训练失败后，从人工指定的 checkpoint 续训：

```shell
RESUME_FROM_CHECKPOINT=/data1/diting/model_out/ft_model/<model_id>/checkpoint-N docker compose up -d train
```

续训必须保留原任务的 `sign.txt`，checkpoint 必须直接位于该任务的 `ft_model/<model_id>` 目录下且包含 `trainer_state.json`。续训开始时会删除旧的 `training_success.json`，防止续训失败后误用旧成功状态；续训成功后重新生成最终 checkpoint 和成功状态。代码不会自动选择 checkpoint，也不会自动重启失败任务。

4. 已确认训练成功，只需单独执行或重试后处理：

```shell
docker compose up --no-deps --abort-on-container-exit --exit-code-from postprocess postprocess
```

`--no-deps` 会跳过 Compose 对 `train` 的依赖启动和等待，因此只能在已确认训练成功时使用。后处理代码仍会检查 `sign.txt`、`training_success.json` 和最终 checkpoint。

### 3.3 配置文件

训练数据、base 模型和 metrics 路径统一配置在 `core/core.yaml`，代码直接读取该文件，不使用 `DITING_DATASET_PATH`、`DITING_DATASET_SPLITS`、`DITING_MODEL_PATH` 或 `DITING_METRICS_PATH` 环境变量覆盖。

当前配置为：

```yaml
dataset_paths:
  - name: "/data1/diting/fleurs_hf"
    split: ['test']
  # - name: "/data1/asr_datasets/Casablanca"
  #   split: ['train']
  # - name: "/data1/asr_datasets/common_voice_21"
  #   split: ['train', 'validation']
model_path: "/data1/diting/whisper-large-v3-turbo"
metrics_path: "/data1/metrics"
```

- `dataset_paths`：数据集配置列表，每一项必须同时包含 `name` 和 `split`。多个数据源及其 split 会在预处理阶段合并。当前 `fleurs_hf/test` 是小规模测试配置，正式训练应按实际数据改为相应训练 split。
- `model_path`：本地 Whisper base 模型目录，当前为 `whisper-large-v3-turbo`。
- `metrics_path`：本地 WER/CER metrics 目录，需要包含 `wer` 和 `cer` 子目录。
- `project_path`：当前不需要在 YAML 中配置，代码根据项目文件位置自动确定项目根目录。

`docker-compose.yaml` 中可通过环境变量覆盖以下训练参数及验证服务所需的模型 ID，***参数修改建议联系研发***：

| 环境变量 | 默认值 | 作用 |
| --- | --- | --- |
| `FT_LOAD_IN_8BIT` | `true` | 是否以 8-bit 量化加载 base 模型 |
| `FT_FP16` | `true` | 是否启用 FP16 混合精度 |
| `FT_NUM_TRAIN_EPOCHS` | `2` | 训练 epoch 数 |
| `FT_TRAIN_BATCH_SIZE` | `20` | 每个设备的训练 batch size |
| `FT_GRADIENT_ACCUMULATION_STEPS` | `5` | 梯度累积 step 数 |
| `FT_MAX_STEPS` | `-1` | 最大训练 step；`-1` 表示不由该参数限制 |
| `FT_SAVE_STEPS` | `200` | 每隔多少 step 保存 checkpoint |
| `FT_LOGGING_STEPS` | `10` | 每隔多少 step 记录日志 |
| `RESUME_FROM_CHECKPOINT` | 空 | 人工指定续训 checkpoint 的容器内绝对路径 |
| `MODEL_ID` | 无默认值 | `eval` 服务要验证的模型 ID，传入 `--model_id`；`0` 表示基座模型。未设置时只影响 `eval` 服务，`eval` 容器启动后立即报错退出；`train` 和 `postprocess` 不受影响 |

GPU ID、训练进程数和分布式配置不在 Compose 中覆盖，统一以 `accelerate_configs/accelerate_config.yaml` 为准。

### 3.4 注意事项

为避免任务互相覆盖，并保证训练失败后可以恢复，当前代码使用以下状态和目录：

- `sign.txt`：新训练开始时在项目根目录创建，内容为当前 `model_id`，形如 `20260902.2790`。新训练发现该文件已存在时会拒绝启动；人工续训则需要保留原任务的该文件。
- `ft_dataset_cache.ready`：完整离线预处理缓存的标志。只有该标志与对应 `offline_ds/offline_ds_<model_id>/dataset_dict.json` 同时存在时才复用缓存；不完整缓存会重新生成。
- `training_success.json`：训练成功并完成 GPU/多进程同步后，由主进程写入 `model_out/ft_model/<model_id>/training_success.json`。内容包含 `model_id` 和 `final_checkpoint`，是后处理选择最终 checkpoint 的依据。
- checkpoint：按 `FT_SAVE_STEPS` 保存，`save_total_limit=None`，不会因数量上限自动删除。训练结束还会保存最终完整 checkpoint，包含 LoRA adapter 及 Trainer 的 optimizer、scheduler、RNG、scaler 和 `trainer_state.json` 等状态。

正常完成 merge 和 CT2 后，代码才会删除 `sign.txt` 与 `ft_dataset_cache.ready`。训练、merge 或 CT2 任一步失败，相关标志和现场都会保留，且 `postprocess` 不会处理旧的或全部的 checkpoint。

如果确认没有任务正在运行，且需要人工清理失败任务的标志，可在容器内项目根目录执行：

```shell
python diting.py --run clear
```

该命令只清理 `sign.txt` 和数据预处理 ready 标志，不会选择 checkpoint、执行训练或转换模型。执行前必须核对任务状态，不能用于清理正在运行的任务。

### 3.5 每次启动微调的数据建议

- 总语音时长：建议每次微调增加100小时以上的语音训练数据
- 单条语音时长：建议每个语音文件的总时长在10s-20s左右，且是有效时长。太短的片段无法提供足够的信息，太长的片段会增加训练复杂度。合理的时长可以确保模型在处理长段落时的稳定性，同时避免内存和计算资源的过多消耗。
- 语音完整性：保证每个语音文件中的语音是完整的句子，最大程度保证语义完整
- 数据多样性：尽量覆盖 **不同的语言场景的语音**，**不同性别、不同年龄的人的语音**。数据量越多、场景越多的数据，越有利于模型的泛化能力。

## 4. 生成faster-whisper模型

本章用于在 `train` 成功完成后，人工分步执行模型参数合并（merge）和 CTranslate2（CT2）转换。两个脚本都会读取 `training_success.json` 中记录的最终 checkpoint，不会遍历或处理全部历史 checkpoint。

### 4.1 确认训练已成功结束。在服务器项目目录 `/data1/diting` 执行：

```shell
docker compose ps -a
docker compose logs --tail=50 train
```

必须确认 `train` 容器的退出码为 0。训练失败或仍在运行时，不要执行本章操作。

### 4.2使用 `postprocess` 服务的镜像和目录挂载启动临时交互容器：

```shell
docker compose run --rm --no-deps postprocess bash -lc 'source /home/conda/etc/profile.d/conda.sh && conda activate ftenv && exec bash'
```

`--no-deps` 用于跳过 Compose 对 `train` 的依赖启动和等待，因此必须先确认训练已经成功。以下命令均在容器内的 `/data1/diting` 目录执行。

### 4.3 确认当前任务和训练成功状态：

```shell
cat sign.txt
cat model_out/ft_model/<model_id>/training_success.json
```

其中 `<model_id>` 替换为 `sign.txt` 中记录的任务 ID。`training_success.json` 应包含当前任务的 `model_id` 和 `final_checkpoint`，并确认对应的最终 checkpoint 目录及 LoRA adapter 文件存在。

### 4.4 手动执行 merge+CT2：

- docker compose方式

```shell
docker compose up \
  --no-deps \
  --abort-on-container-exit \
  --exit-code-from postprocess \
  postprocess
```

- python方式

```shell
python core/merge_model.py
```

脚本从 `training_success.json` 读取最终 checkpoint，将 LoRA adapter 与 `core/core.yaml` 中配置的 base 模型合并，输出完整的 Transformers 模型：

```text
model_out/merged_model/<model_id>/checkpoint-N/
```

只有命令退出码为 0 时才继续执行 CT2。如果 merge 失败，应保留现场并先排查问题，不要执行后续转换和清理操作。

### 4.5 手动执行 CT2 转换：

```shell
python core/ct2_whisper.py
```

脚本根据 `training_success.json` 找到同一最终 checkpoint 对应的 merged 模型，并转换为 Faster-Whisper 可加载的 CTranslate2 格式：

```text
model_out/ct2_model/<model_id>/checkpoint-N/
```

转换完成后，代码会检查 `model.bin`、`config.json`、`tokenizer.json` 和 `preprocessor_config.json` 是否存在。CT2 转换失败或输出不完整时，命令会非零退出，此时不要清理任务标志。

### 4.6 确认 merge 和 CT2 均已成功后，清理本次任务标志：

```shell
python diting.py --run clear
```

单独执行 `core/merge_model.py` 和 `core/ct2_whisper.py` 不会自动删除 `sign.txt` 与 `ft_dataset_cache.ready`，因此需要在两步全部成功后手动执行上述清理命令。任何一步失败时都不要执行清理，以便排查问题并重试；重试 merge 时会重新生成该最终 checkpoint 对应的 merged 目录。

## 5. 验证

验证阶段用于独立评估 base 模型或 CT2 微调模型，计算 WER 和 CER。训练阶段的 `eval_strategy="no"`，不会自动执行本章验证；需要在训练和后处理完成后单独运行。

### 5.1 WER和CER

WER（Word Error Rate）和CER（Character Error Rate）通常用于评估ASR（自动语音识别）的识别准确率。

两者区别在于WER基于word（单词）计算；CER基于Character （字符）计算

- WER计算方法

WER=（ASR多识别单词数+ASR漏识别单词数+ASR识别的单词和参考文本不同的单词数）/参考文本总单词数

- CER计算方法

CER=（ASR多识别字符数+ASR漏识别字符数+ASR识别的字符和参考文本不同的字符数）/参考文本总字符数

### 5.2 阿拉伯语的标符

在阿拉伯语中，省略标符可影响单词意义，但基本不对母语者有影响。但在ASR中，对CER和WER影响明显。

eg.

单词 "كتب" 可以有多种含义：

- **كَتَبَ (kataba)**：写了
- **كُتُب (kutub)**：书籍
- **كِتَاب (kitāb)**：一本书

### 5.3 验证指标

验证脚本对每个被评估的 checkpoint 输出 4 项指标：**去标符的 WER、去标符的 CER、带标符的 WER、带标符的 CER**，并在最后输出这四项指标的算术平均值。WER/CER metrics 从 `core/core.yaml` 的 `metrics_path` 离线加载。

### 5.4 执行验证模型脚本

验证前需确认 `eval/eval.yaml` 中的模型和数据路径均已挂载到容器。以下提供两种执行方式。

#### 5.4.1 docker compose 方式

`docker-compose.yaml` 提供一次性服务 `eval`，它与 `train`、`postprocess` 共用公共配置（镜像、目录挂载、离线环境变量、GPU），但没有 `depends_on`，不需要先启动训练或后处理。以下命令均在服务器的 `/data1/diting` 目录执行。

1. 验证微调后的 CT2 模型，默认读取 `Audio.array`：

```shell
MODEL_ID=<model_id> docker compose up eval
```

`model_id` 对应 `model_out/ct2_model/<model_id>/` 下的任务目录，脚本会评估该目录中的 checkpoint。

2. 【按需执行】验证基座模型：

```shell
MODEL_ID=0 docker compose up eval
```

未设置 `MODEL_ID` 时，`eval` 容器启动后会立即报错 `MODEL_ID 未设置，请使用 MODEL_ID=<model_id> docker compose up eval 启动` 并以退出码 1 结束，不会静默执行。

`eval` 服务刻意没有使用 `${MODEL_ID:?...}` 这种必填写法：Compose 在解析阶段会对整个 `docker-compose.yaml` 做变量替换，所有服务都会被检查，因此那样写会导致 `docker compose up -d train`、`postprocess` 等命令也因缺少 `MODEL_ID` 直接失败。现在是“变量可为空 + 容器内校验”，`train` 和 `postprocess` 不受影响。

3. 需要把 `eval` 容器的退出码返回给 shell（例如在脚本中判断验证是否成功）时：

```shell
MODEL_ID=<model_id> docker compose up --abort-on-container-exit --exit-code-from eval eval
```

`eval` 服务固定使用默认的 `--data_type array`。需要按音频文件路径（`--data_type audio`）验证时，使用下面的 python 方式。

4. 查看执行进度：

```shell
docker compose logs -f eval
```

容器内没有 TTY，tqdm 进度条在日志中不便查看。脚本每处理 100 条样本输出一行进度，模型加载完成和单次评估结束时也会各输出一行，格式如下：

```text
进度: gpu 0, model <checkpoint_dir>, 100/<样本总数>
```

基座模型的 `model` 显示为 `base`。`eval` 服务已设置 `PYTHONUNBUFFERED=1`，这些输出会实时写入日志，不需要等任务结束。进度间隔由 `eval/fasterwhisper_eval.py` 中的 `PROGRESS_INTERVAL` 控制。

#### 5.4.2 python 方式

1. 确认 `eval/eval.yaml` 中的模型和数据路径均已挂载到容器，并确认环境已安装 `faster-whisper`。使用临时交互容器进入项目环境：

```shell
docker compose run --rm --no-deps train bash -lc 'source /home/conda/etc/profile.d/conda.sh && conda activate ftenv && exec bash'
```

2. 验证微调后的 CT2 模型，默认读取 `Audio.array`：

```shell
python diting.py --run eval --model_id <model_id>
```

`model_id` 对应 `model_out/ct2_model/<model_id>/` 下的任务目录，脚本会评估该目录中的 checkpoint。

3. 如需读取音频文件路径进行验证：

```shell
python diting.py --run eval --model_id <model_id> --data_type audio
```

4. 【按需执行】验证基座模型：

```shell
python diting.py --run eval --model_id 0
```

**参数解释：**

- `--run eval`：独立执行验证过程。
- `--model_id`：必填。`0` 表示 `eval/eval.yaml` 中配置的基座 Faster-Whisper 模型，其他值表示 CT2 输出目录中的任务 ID。
- `--data_type`：可选值为 `array` 或 `audio`，默认 `array`。`array` 读取 `sample['audio']['array']`，`audio` 读取 `sample['audio']['path']`。

同一份数据、同一个基座模型的验证结果可以复用，不需要在每次微调后重复计算基座指标。

### 5.5 执行验证基座模型脚本

基座模型通过 `--model_id 0` 指定，其路径来自 `eval/eval.yaml` 的 `faster_whisper`：

```shell
python diting.py --run eval --model_id 0
```

如果验证音频路径数据，可追加 `--data_type audio`；不追加时默认使用 `array`。

### 5.6查看日志

验证日志保存在：

```text
/data1/diting/log_dir/eval_log/<model_id>/asr_cp_<model_id>_array.txt
```

日志中可以查看 **WER 带标符、CER 带标符、WER 去标符、CER 去标符** 四个评估值及平均值。当前代码即使使用 `--data_type audio`，日志文件名仍保持 `_array.txt` 后缀；再次验证同一 `model_id` 时会覆盖同名旧日志。

### 5.7 验证的数据集

获取验证数据的两种方式：

- 在数据准备阶段划分训练集、验证集和测试集。当前音频转换工具按 90% `train`、5% `validation`、5% `test` 划分，训练时在 `core/core.yaml` 中按需配置 `train_split` 和 `val_split`。
- **使用固定验证数据集。验证仅用于准确率计算，保持数据和 split 不变，便于与历史模型比较。**

验证脚本通过 `load_from_disk(...)[split]` 加载 `eval/eval.yaml` 指定的数据集和 split。

### 5.8 配置文件 

- 位置：`eval/eval.yaml`。
- 配置示例（路径必须改为服务器上实际存在且已挂载到容器的目录）：

```yaml
gpus: "0"
num_process_pergpu: 4
faster_whisper: "/data1/whisper-model/faster-whisper"
array_data_path: "/data1/asr_datasets/common-17_arsub"
audio_data_path: "/data1/asr_datasets/common-17_arsub"
split: test
```

- `gpus`：用于验证的 GPU ID，在容器内通过 `nvidia-smi` 确认。
- `num_process_pergpu`：单个 GPU 上执行的验证进程数。
- `faster_whisper`：基座 Faster-Whisper 模型目录，在 `--model_id 0` 时生效。
- `array_data_path`：`array` 验证数据目录，样本需包含 `audio.array`。
- `audio_data_path`：`audio` 验证数据目录，样本需包含 `audio.path`。
- `split`：从数据集中读取的指定分区。
- WER/CER 不在这里配置，统一读取 `core/core.yaml` 的 `metrics_path`。

### 6.3 每次启动微调的数据量建议

- 

## 7. 版本日志

V1.0：

基础的微调、合并、转换功能；

基础的验证脚本

基础的工具脚本

V1.1：

要添加微调代码支持多个路径的配置

V1.2 :

2025/2/7 适配faster-whisper 1.1.1版本

V1.3：

2026/11/18 适配当前训练与部署流程：

- 新增 `docker-compose.yaml`，将 `train` 与 `postprocess` 拆分为一次性服务，后处理依赖训练成功退出。
- 新增独立的一次性服务 `eval`，通过环境变量 `MODEL_ID` 指定待验证模型，不依赖 `train` 与 `postprocess`。
- 训练阶段取消 eval，验证保持独立；按 step 保存完整 checkpoint，不限制保留数量。
- 支持人工指定 checkpoint 续训，失败任务不自动重启。
- 新增 `training_success.json`，后处理只合并并转换最终 checkpoint；CT2 失败会非零退出，全部成功后才清理任务标志。
- 数据集、base 模型和 metrics 路径统一从 `core/core.yaml` 读取；GPU 与进程数统一从项目 Accelerate 配置读取。
- 增加离线预处理缓存完整性检查和 FLEURS 数据字段适配。

# 最佳实践

## 1. 微调whisper-large-v3-turbo

- lora r=32
- lora_alpha=32
- lora_dropout=0.05
- learning_rate=2e-4

## 2. 微调whisper-large-v3

- lora r=32
- lora_alpha=32
- lora_dropout=0.05
- learning_rate=6e-5
- FT_LORA_EXCLUDE_MODULES: '${FT_LORA_EXCLUDE_MODULES-.*decoder\.layers\.\d+\.self_attn\..*}'

