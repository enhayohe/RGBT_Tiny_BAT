import argparse
from pathlib import Path
from typing import List


def check_sequence(seq_dir: Path) -> List[str]:
    issues: List[str] = []
    vis_dir = seq_dir / "visible"
    ir_dir = seq_dir / "infrared"
    vis_ann = seq_dir / "visible.txt"
    ir_ann = seq_dir / "infrared.txt"

    for p in (vis_dir, ir_dir, vis_ann, ir_ann):
        if not p.exists():
            issues.append(f"missing {p.relative_to(seq_dir)}")
            return issues

    vis_files = sorted([p.name for p in vis_dir.glob("*.jpg")])
    ir_files = sorted([p.name for p in ir_dir.glob("*.jpg")])
    vis_count = len(vis_files)
    ir_count = len(ir_files)

    ann_lines = vis_ann.read_text().splitlines()
    ann_count = len(ann_lines)

    if vis_count != ann_count:
        issues.append(f"vis count {vis_count} != ann {ann_count}")
    if ir_count != ann_count:
        issues.append(f"ir count {ir_count} != ann {ann_count}")
    if vis_files != ir_files:
        issues.append("visible/infrared filenames mismatch")

    return issues


def main():
    parser = argparse.ArgumentParser(description="Check VT-Tiny-MOT-SOT symlink integrity and counts.")
    parser.add_argument("--root", default="data/VT-Tiny-MOT-SOT", help="Dataset root containing train/test splits")
    parser.add_argument("--max-report", type=int, default=30, help="Max sequences to list with issues")
    args = parser.parse_args()

    root = Path(args.root)
    splits = ["train", "test"]

    total_seqs = 0
    bad_seqs = 0
    reports = []

    for split in splits:
        split_dir = root / split
        if not split_dir.exists():
            print(f"skip missing split: {split_dir}")
            continue
        for seq_dir in sorted(split_dir.iterdir()):
            if not seq_dir.is_dir():
                continue
            total_seqs += 1
            issues = check_sequence(seq_dir)
            if issues:
                bad_seqs += 1
                if len(reports) < args.max_report:
                    reports.append(f"{split}/{seq_dir.name}: {', '.join(issues)}")

    print(f"Checked sequences: {total_seqs}")
    print(f"Sequences with issues: {bad_seqs}")
    if reports:
        print("Sample issues:")
        for line in reports:
            print("  " + line)
    else:
        print("No issues detected.")


if __name__ == "__main__":
    main()
