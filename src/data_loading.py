from pathlib import Path
import os
import gc
import pandas as pd


TRAIN_IDS = [
    "1anf0K9RrDTGXNERDKrElu40hMCN8b_S-",
    "1Ixwpka03YB0dBTOJIqvxVvcXyz2B4SHI",
    "1jAGS0ZliUXgHde7PvwCFMHdMr1vz93b_",
    "1vq93LWnkIDral1EZKnoegQZKFfpasn_M",
    "1MR5UrNWpsoPeC9YptWtsRAYZbm_vsA7M",
    "1dZxmuHtOo8IYW0tX279JKCALu7x-7wO_",
    "1e7_8zfl9XmLTcriwCVkvoQh_L3xujLqp",
    "1dc40J1SIX9YQ5EHQ9UQbhJMqjdBg1rvn",
    "1SQ9kD7wTCGJQ6xPtGUdVwg-EMR1dKiSK",
    "1r3-QZvoa-GDjDUstrcZW1g-TMB7tpYlL",
    "1aRLYYPq3IrztPfGL38GxjZZNbUcKzLwu",
    "1vOq06VkyBHe2iejqsKMUblfDgMydLy-M",
]

TEST_IDS = [
    "1BH8fe0bQgeB3Bc7onhVe1-8Zg3MfqDKS",
    "1d97Y7CGALRmVOl_34kRQKLP4ubFe1xFs",
]

TARGET_ID = "1RihDZDpSU_PFJx2PEUKJ2GPgF3QohEk4"


def expected_input_files(data_dir="data", train_parts=3, test_parts=2):
    data_dir = Path(data_dir)

    train_files = [
        data_dir / f"train_data_{i}.pq"
        for i in range(train_parts)
    ]

    test_files = [
        data_dir / f"test_data_{i}.pq"
        for i in range(test_parts)
    ]

    target_file = data_dir / "train_target.csv"

    return train_files + test_files + [target_file]


def inputs_exist(data_dir="data", train_parts=3, test_parts=2):
    return all(
        path.exists()
        for path in expected_input_files(
            data_dir=data_dir,
            train_parts=train_parts,
            test_parts=test_parts,
        )
    )


def download_google_drive_inputs(
    data_dir="data",
    overwrite=False,
    train_parts=3,
    test_parts=2,
):
    import gdown

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    if train_parts > len(TRAIN_IDS):
        raise ValueError(
            f"train_parts={train_parts} больше доступного числа train-файлов: {len(TRAIN_IDS)}"
        )

    if test_parts > len(TEST_IDS):
        raise ValueError(
            f"test_parts={test_parts} больше доступного числа test-файлов: {len(TEST_IDS)}"
        )

    for i, file_id in enumerate(TRAIN_IDS[:train_parts]):
        output = data_dir / f"train_data_{i}.pq"

        if overwrite or not output.exists():
            print(f"Downloading {output.name}...")

            gdown.download(
                f"https://drive.google.com/uc?id={file_id}",
                str(output),
                quiet=False,
            )

    for i, file_id in enumerate(TEST_IDS[:test_parts]):
        output = data_dir / f"test_data_{i}.pq"

        if overwrite or not output.exists():
            print(f"Downloading {output.name}...")

            gdown.download(
                f"https://drive.google.com/uc?id={file_id}",
                str(output),
                quiet=False,
            )

    target_output = data_dir / "train_target.csv"

    if overwrite or not target_output.exists():
        print(f"Downloading {target_output.name}...")

        gdown.download(
            f"https://drive.google.com/uc?id={TARGET_ID}",
            str(target_output),
            quiet=False,
        )


def ensure_bki_inputs(
    data_dir="data",
    auto_download=True,
    train_parts=3,
    test_parts=2,
):
    data_dir = Path(data_dir)

    if inputs_exist(
        data_dir=data_dir,
        train_parts=train_parts,
        test_parts=test_parts,
    ):
        return

    missing = [
        str(path)
        for path in expected_input_files(
            data_dir=data_dir,
            train_parts=train_parts,
            test_parts=test_parts,
        )
        if not path.exists()
    ]

    if not auto_download:
        raise FileNotFoundError(
            "Не найдены входные файлы. "
            "Либо положи их в data/, либо запусти без --no-download. "
            "Missing: " + ", ".join(missing[:10])
        )

    print("Input files not found. Starting automatic download via gdown...")

    download_google_drive_inputs(
        data_dir=data_dir,
        overwrite=False,
        train_parts=train_parts,
        test_parts=test_parts,
    )

    if not inputs_exist(
        data_dir=data_dir,
        train_parts=train_parts,
        test_parts=test_parts,
    ):
        missing_after = [
            str(path)
            for path in expected_input_files(
                data_dir=data_dir,
                train_parts=train_parts,
                test_parts=test_parts,
            )
            if not path.exists()
        ]

        raise FileNotFoundError(
            "Автоскачивание завершилось, но часть файлов всё ещё отсутствует: "
            + ", ".join(missing_after)
        )


def load_parquet_parts(path_template, max_parts):
    path_template = str(path_template)
    parts = []

    for i in range(max_parts):
        path = path_template.format(i)

        if not os.path.exists(path):
            raise FileNotFoundError(f"Expected parquet part not found: {path}")

        print(f"Loading {path}...")
        part = pd.read_parquet(path)
        parts.append(part)

    df = pd.concat(parts, ignore_index=True)

    del parts
    gc.collect()

    memory_gb = df.memory_usage(index=True).sum() / 1e9

    print(f"Loaded shape: {df.shape}; memory GB: {memory_gb:.3f}")

    return df


def load_bki_dataset(
    data_dir="data",
    auto_download=True,
    train_parts=3,
    test_parts=2,
):
    data_dir = Path(data_dir)

    ensure_bki_inputs(
        data_dir=data_dir,
        auto_download=auto_download,
        train_parts=train_parts,
        test_parts=test_parts,
    )

    train_history = load_parquet_parts(
        data_dir / "train_data_{}.pq",
        max_parts=train_parts,
    )

    test_history = load_parquet_parts(
        data_dir / "test_data_{}.pq",
        max_parts=test_parts,
    )

    target = pd.read_csv(data_dir / "train_target.csv")

    return train_history, test_history, target