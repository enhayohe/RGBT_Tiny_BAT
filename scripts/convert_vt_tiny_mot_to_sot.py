import argparse
import json
import os
from collections import defaultdict
from pathlib import Path


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def load_annotations(ann_path: Path):
    with ann_path.open("r") as f:
        data = json.load(f)
    images = {img["id"]: img for img in data["images"]}
    videos = {v["id"]: v for v in data.get("videos", [])}
    anns = data["annotations"]
    return images, videos, anns


def build_track_index(anns):
    by_track = defaultdict(list)
    for ann in anns:
        tid = ann.get("track_id")
        if tid is None:
            continue
        by_track[tid].append(ann)
    return by_track


def process_split(split: str, data_root: Path, out_root: Path, min_frames: int = 1, max_tracks: int = None):
    ann_path = data_root / "annotations" / f"instances_{split}2017.json"
    if not ann_path.exists():
        raise FileNotFoundError(f"Annotation file not found: {ann_path}")

    images, videos, anns = load_annotations(ann_path)
    tracks = build_track_index(anns)

    img_base = data_root / f"{split}2017"

    kept_tracks = 0
    total_tracks = len(tracks)

    for tid, ann_list in tracks.items():
        if max_tracks is not None and kept_tracks >= max_tracks:
            break
        # group by video_id
        by_video = defaultdict(list)
        for ann in ann_list:
            img_id = ann.get("image_id")
            if img_id not in images:
                # Skip annotations whose images are missing from the JSON.
                continue
            img = images[img_id]
            vid = img.get("video_id")
            by_video[vid].append((img, ann))

        for vid, items in by_video.items():
            video_name = videos.get(vid, {}).get("name") or str(vid)
            # sort by mot_frame_id to keep temporal order
            items.sort(key=lambda x: x[0].get("mot_frame_id", x[0].get("frame_id", 0)))

            kept = []
            for img, ann in items:
                mot_fid = img.get("mot_frame_id", img.get("frame_id"))
                frame_name = f"{mot_fid:05d}.jpg"
                # file_name in annotations points to the visible modality under ./00/
                vis_path = img_base / img["file_name"]
                # infrared counterpart lives in sibling folder ./01/ with same frame name
                ir_path = vis_path.parent.parent / "01" / frame_name

                if not vis_path.exists() or not ir_path.exists():
                    # Skip frames missing either modality.
                    continue

                kept.append((vis_path, ir_path, ann["bbox"]))

            if len(kept) < min_frames:
                continue

            out_seq = out_root / split / f"{video_name}_tid{tid}"
            vis_out = out_seq / "visible"
            ir_out = out_seq / "infrared"
            ensure_dir(vis_out)
            ensure_dir(ir_out)

            with (out_seq / "visible.txt").open("w") as fv, (out_seq / "infrared.txt").open("w") as fi:
                for vis_path, ir_path, bbox in kept:
                    # symlink to save space
                    vis_link = vis_out / vis_path.name
                    ir_link = ir_out / ir_path.name
                    if not vis_link.exists():
                        os.symlink(vis_path, vis_link)
                    if not ir_link.exists():
                        os.symlink(ir_path, ir_link)
                    line = ",".join(str(int(v)) if isinstance(v, (int, float)) else str(v) for v in bbox)
                    fv.write(line + "\n")
                    fi.write(line + "\n")

                kept_tracks += 1

            print(f"Split {split}: kept {kept_tracks}/{total_tracks} tracks with >= {min_frames} frames" + (f", limit {max_tracks}" if max_tracks else "") + ".")


def main():
    parser = argparse.ArgumentParser(description="Convert VT-Tiny-MOT (COCO MOT) to SOT RGB-T format.")
    parser.add_argument("--data_root", default="/root/VT-Tiny-MOT", help="Path to VT-Tiny-MOT root.")
    parser.add_argument("--out_root", default="/root/BAT/data/VT-Tiny-MOT-SOT", help="Output root for SOT sequences.")
    parser.add_argument("--splits", nargs="+", default=["train", "test"], help="Splits to process (train/test).")
    parser.add_argument("--min_frames", type=int, default=1, help="Minimum frames to keep a track.")
    parser.add_argument("--max_tracks", type=int, default=None, help="Optional cap of tracks per split for quick tests.")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_root = Path(args.out_root)

    for split in args.splits:
        process_split(split, data_root, out_root, min_frames=args.min_frames, max_tracks=args.max_tracks)


if __name__ == "__main__":
    main()
