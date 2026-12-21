import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from util.utils import normalize_arabic_text


SOURCE_PATH = Path("/data1/asr_datasets/common_voice_21")
OUTPUT_PATH = Path("/data1/asr_datasets/common_voice_21_random_811")
SEED = 42
VALIDATION_SUBSET_SIZE = 500


def resplit_dataset(dataset, seed=SEED, validation_subset_size=VALIDATION_SUBSET_SIZE):
    """全局打乱数据，按 80:10:10 切分，并创建固定的轻量验证子集。"""
    total = dataset.num_rows
    train_end = int(total * 0.8)
    validation_end = train_end + int(total * 0.1)

    shuffled = dataset.shuffle(seed=seed)
    train = shuffled.select(range(0, train_end))
    validation = shuffled.select(range(train_end, validation_end))
    test = shuffled.select(range(validation_end, total))
    validation_subset = validation.shuffle(seed=seed + 1).select(
        range(min(validation_subset_size, validation.num_rows))
    )

    return {
        "train": train,
        "validation": validation,
        "test": test,
        "validation_subset": validation_subset,
    }


def main():
    from datasets import DatasetDict, concatenate_datasets, load_from_disk

    if OUTPUT_PATH.exists():
        raise FileExistsError(f"输出目录已存在，为避免覆盖已停止: {OUTPUT_PATH}")

    source = load_from_disk(str(SOURCE_PATH))
    for split_name, split in source.items():
        print(f"原始 {split_name}: {split.num_rows} 条")

    combined = concatenate_datasets([split for split in source.values()])
    combined = combined.map(
        lambda example: {"sentence": normalize_arabic_text(example["sentence"])}
    )
    print(f"合并总数: {combined.num_rows} 条，全局 shuffle seed={SEED}")

    result = DatasetDict(resplit_dataset(combined))
    result.save_to_disk(str(OUTPUT_PATH))

    print(f"已保存到: {OUTPUT_PATH}")
    for split_name, split in result.items():
        print(f"{split_name}: {split.num_rows} 条")
    print("validation_subset 来自 validation，仅用于训练中的轻量验证，不参与 train/test。")


if __name__ == "__main__":
    main()
