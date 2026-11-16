"""Write sequence lists for the official VisDrone2019-MOT and UAVDT-MOT splits.

Our first splits (``scripts/make_splits.py``, ``make_visdrone_split.py``) were
seeded random samples, and their training parts contain official test
sequences. This script writes the official assignment instead, so results can
be placed beside published trackers.

VisDrone2019-MOT
    The official train / val / test-dev folders are used as they are
    (56 / 7 / 17 sequences).

UAVDT-MOT
    The benchmark has 50 sequences: 20 official test sequences, listed in the
    toolkit's ``CalculateTrakingAcc.m`` (``seqDirs_overall``) and repeated
    below, and 30 training sequences. UAVDT has no official validation set,
    so a seeded sample of the 30 training sequences is held out for tuning
    and never trained on.

Usage:
    python scripts/make_official_splits.py
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

# From UAV-benchmark-MOTD_v1.0/CalculateTrakingAcc.m, seqDirs_overall.
UAVDT_OFFICIAL_TEST = (
    "M0203", "M0205", "M0208", "M0209", "M0403", "M0601", "M0602", "M0606",
    "M0701", "M0801", "M0802", "M1001", "M1004", "M1007", "M1009", "M1101",
    "M1301", "M1302", "M1303", "M1401",
)

VISDRONE_FOLDERS = {"train": "train", "val": "val", "test": "test-dev"}
VISDRONE_EXPECTED = {"train": 56, "val": 7, "test": 17}
UAVDT_EXPECTED_TOTAL = 50


def list_sequence_dirs(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir() if p.is_dir())


def visdrone_official_splits(visdrone_root: Path) -> dict[str, list[str]]:
    """Sequence names of the official VisDrone2019-MOT folders."""

    splits: dict[str, list[str]] = {}
    for split, folder in VISDRONE_FOLDERS.items():
        splits[split] = list_sequence_dirs(visdrone_root / f"VisDrone2019-MOT-{folder}" / "sequences")
    return splits


def uavdt_official_splits(pool: list[str], val_count: int, seed: int) -> dict[str, list[str]]:
    """Official test set, and the remaining sequences split into train and val.

    ``pool`` is every UAVDT-MOT sequence on disk. The validation sequences are
    a seeded sample of the official training sequences.
    """

    missing = sorted(set(UAVDT_OFFICIAL_TEST) - set(pool))
    if missing:
        raise ValueError(f"Official UAVDT test sequences not found on disk: {missing}")

    official_train = sorted(set(pool) - set(UAVDT_OFFICIAL_TEST))
    if not 0 < val_count < len(official_train):
        raise ValueError(f"val_count must be between 1 and {len(official_train) - 1}.")

    shuffled = list(official_train)
    random.Random(seed).shuffle(shuffled)
    val = sorted(shuffled[:val_count])
    train = sorted(shuffled[val_count:])
    return {"train": train, "val": val, "test": sorted(UAVDT_OFFICIAL_TEST)}


def check_disjoint(splits: dict[str, list[str]]) -> None:
    names = list(splits)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            shared = set(splits[first]) & set(splits[second])
            if shared:
                raise ValueError(f"{first} and {second} share sequences: {sorted(shared)}")


def toolkit_test_sequences(toolkit_root: Path) -> set[str] | None:
    """Sequence names that the toolkit's shipped baseline results cover."""

    results_root = toolkit_root / "RES_MOT"
    if not results_root.is_dir():
        return None
    names: set[str] = set()
    for path in results_root.glob("*/*/M*.txt"):
        names.add(path.stem)
    return names or None


def write_split_files(splits: dict[str, list[str]], out_dir: Path, dataset: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, names in splits.items():
        path = out_dir / f"{dataset}_{split}.txt"
        path.write_text("\n".join(names) + "\n", encoding="utf-8")
        print(f"{path.as_posix()}: {len(names)} sequences")


def overlap_with_old_splits(old_dir: Path, dataset: str, official_test: list[str]) -> dict[str, list[str]]:
    """Official test sequences that the earlier split files place in each split."""

    found: dict[str, list[str]] = {}
    for split in ("train", "val", "test"):
        old: set[str] = set()
        for path in old_dir.glob(f"{dataset}_{split}*.txt"):
            old |= {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}
        found[split] = sorted(old & set(official_test))
    return found


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--visdrone-root", default="Datasets/VisDrone_MOT")
    parser.add_argument("--uavdt-images", default="Datasets/UAVDT/UAV-benchmark-M")
    parser.add_argument("--uavdt-toolkit", default="Datasets/UAVDT/UAV-benchmark-MOTD_v1.0")
    parser.add_argument("--out-dir", default="configs/splits/official")
    parser.add_argument("--old-dir", default="configs/splits", help="Earlier split files, for the overlap report.")
    parser.add_argument("--uavdt-val", type=int, default=5, help="UAVDT training sequences held out for validation.")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.out_dir)

    visdrone = visdrone_official_splits(Path(args.visdrone_root))
    for split, expected in VISDRONE_EXPECTED.items():
        if len(visdrone[split]) != expected:
            raise ValueError(f"VisDrone {split}: expected {expected} sequences, found {len(visdrone[split])}.")
    check_disjoint(visdrone)
    write_split_files(visdrone, out_dir, "visdrone")

    pool = [name for name in list_sequence_dirs(Path(args.uavdt_images)) if name.upper().startswith("M")]
    if len(pool) != UAVDT_EXPECTED_TOTAL:
        raise ValueError(f"UAVDT: expected {UAVDT_EXPECTED_TOTAL} sequences, found {len(pool)}.")
    toolkit = toolkit_test_sequences(Path(args.uavdt_toolkit))
    if toolkit is not None and toolkit != set(UAVDT_OFFICIAL_TEST):
        raise ValueError("The toolkit's baseline results do not cover exactly the 20 official test sequences.")
    uavdt = uavdt_official_splits(pool, val_count=args.uavdt_val, seed=args.seed)
    check_disjoint(uavdt)
    write_split_files(uavdt, out_dir, "uavdt")

    old_dir = Path(args.old_dir)
    for dataset, splits in (("visdrone", visdrone), ("uavdt", uavdt)):
        overlap = overlap_with_old_splits(old_dir, dataset, splits["test"])
        print(
            f"{dataset}: official test sequences in the earlier splits: "
            f"train {len(overlap['train'])}, val {len(overlap['val'])}, test {len(overlap['test'])}"
        )


if __name__ == "__main__":
    main()
