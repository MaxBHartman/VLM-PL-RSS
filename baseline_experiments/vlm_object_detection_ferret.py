"""Run VLM with and without double-pass backpatch. Uses ML Ferret (see vlmObjectUnderstanding.py)."""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ml-ferret"))

import torch
from PIL import Image
from tqdm import tqdm

from ferret.model.builder import load_pretrained_model
from ferret.mm_utils import tokenizer_image_token, get_model_name_from_path
from ferret.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from ferret.conversation import conv_templates
from ferret.utils import disable_torch_init

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = str(REPO_ROOT / "ml-ferret" / "model" / "ferret-7b-v1-3")

# Dataset class names for the prompt (filled from dataset)
DIOR_CLASSES = [
    "airplane", "airport", "baseballfield", "basketballcourt", "bridge",
    "chimney", "dam", "Expressway-Service-area", "Expressway-toll-station",
    "golffield", "groundtrackfield", "harbor", "overpass", "ship", "stadium",
    "storagetank", "tenniscourt", "trainstation", "vehicle", "windmill",
]
XS_VID_CLASSES = ["bicycle-static", "bicycle-person", "car", "person"]  # exclude "ignore"


def build_question(all_classes):
    return f"""You are an expert remote-sensing aerial image classifier. Locate and classify all objects in the image belonging to the following classes: {all_classes}. 

Return exactly each answer in form: LABEL_1: [x1, y1, x2, y2], LABEL_2: [x1, y1, x2, y2], ...
"""


def test_sample(image_path, tokenizer, model, image_processor, question):
    img = Image.open(image_path).convert("RGB")
    image_tensor = image_processor.preprocess(
        img, return_tensors="pt", do_resize=True, do_center_crop=False, size=[336, 336]
    )["pixel_values"][0]
    image_tensor = image_tensor.unsqueeze(0).half().to(model.device)

    if model.config.mm_use_im_start_end:
        qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + question
    else:
        qs = DEFAULT_IMAGE_TOKEN + "\n" + question

    conv = conv_templates["ferret_v1"].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()

    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(model.device)
    gen_kwargs = dict(
        do_sample=False,
        max_new_tokens=512,
        use_cache=True,
    )
    input_token_len = input_ids.shape[1]

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            images=image_tensor,
            **gen_kwargs,
        )
        if hasattr(output_ids, "sequences"):
            output_ids = output_ids.sequences
        output = tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0].strip()
    return output

def load_dataset(dataset_name, data_root=None, split="test"):
    """
    Load object detection dataset. Yields dicts:
      image_path (str), boxes (list of [x1,y1,x2,y2]), labels (list of str),
      image_id (optional), width, height.
    """
    if dataset_name == "DIOR":
        data_root = Path(data_root or REPO_ROOT / "data" / "DIOR")
        if split in ("val", "train"):
            coco_path = data_root / "annotations_coco" / "instances_trainval.json"
            with open(data_root / "Main" / f"{split}.txt") as f:
                split_ids = set(int(line.strip()) for line in f if line.strip())
        else:
            coco_path = data_root / "annotations_coco" / "instances_test.json"
            split_ids = None
        with open(coco_path) as f:
            coco = json.load(f)
        id_to_cat = {c["id"]: c["name"] for c in coco["categories"]}
        img_id_to_info = {im["id"]: im for im in coco["images"]}
        anns_by_img = {}
        for ann in coco.get("annotations", []):
            iid = ann["image_id"]
            anns_by_img.setdefault(iid, []).append(ann)
        for im in coco["images"]:
            iid = im["id"]
            if split_ids is not None and str(iid) not in split_ids:
                continue
            file_name = im["file_name"]
            image_path = data_root / file_name
            if not image_path.exists():
                continue
            w, h = im["width"], im["height"]
            boxes, labels = [], []
            for ann in anns_by_img.get(iid, []):
                x, y, bw, bh = ann["bbox"]
                x1, y1 = x, y
                x2, y2 = x + bw, y + bh
                boxes.append([x1, y1, x2, y2])
                labels.append(id_to_cat[ann["category_id"]])
            yield {
                "image_path": str(image_path),
                "boxes": boxes,
                "labels": labels,
                "image_id": iid,
                "width": w,
                "height": h,
            }

    elif dataset_name == "XS-VID":
        data_root = Path(data_root or "/data/users/maxh3/XS-VID")
        split_file = data_root / f"{split}.txt"
        if not split_file.exists():
            split_file = REPO_ROOT / "runs" / "detect" / "xsvid_base5" / f"{split}.txt"
        if not split_file.exists():
            raise FileNotFoundError(
                f"XS-VID split file not found: {split}.txt under {data_root} or runs/detect/xsvid_base5"
            )
        with open(split_file) as f:
            image_paths = [line.strip() for line in f if line.strip()]
        for line in image_paths:
            image_path = Path(line)
            if not image_path.is_absolute():
                image_path = data_root / line
            if not image_path.exists():
                continue
            try:
                img = Image.open(image_path).convert("RGB")
                w, h = img.size
            except Exception:
                continue
            boxes, labels = [], []
            label_path = str(image_path).replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            label_path = Path(label_path)
            if label_path.exists():
                with open(label_path) as lf:
                    for ln in lf:
                        parts = ln.strip().split()
                        if len(parts) >= 5:
                            cid = int(parts[0])
                            if cid >= len(XS_VID_CLASSES):
                                continue
                            cx, cy, nw, nh = map(float, parts[1:5])
                            x1 = (cx - nw / 2) * w
                            y1 = (cy - nh / 2) * h
                            x2 = (cx + nw / 2) * w
                            y2 = (cy + nh / 2) * h
                            boxes.append([x1, y1, x2, y2])
                            labels.append(XS_VID_CLASSES[cid])
            yield {
                "image_path": str(image_path),
                "boxes": boxes,
                "labels": labels,
                "image_id": str(image_path),
                "width": w,
                "height": h,
            }
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. Use 'DIOR' or 'XS-VID'.")


def parse_model_output(output_text):
    """
    Parse VLM output into list of (label, [x1, y1, x2, y2]).
    Accepts both "LABEL: [x1, y1, x2, y2]" and "LABEL [x1, y1, x2, y2]" (colon optional).
    """
    result = []
    # Colon optional: LABEL: [...] or LABEL [...]
    pattern = re.compile(
        r"(\w+(?:-\w+)*)\s*:?\s*\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]",
        re.IGNORECASE,
    )
    for m in pattern.finditer(output_text):
        label = m.group(1).strip()
        x1, y1, x2, y2 = float(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5))
        result.append((label, [x1, y1, x2, y2]))
    return result


def box_iou(box1, box2):
    """IoU of two boxes [x1, y1, x2, y2]. Returns 0 for degenerate boxes."""
    # Normalize so that width/height are non-negative
    x1_i = min(box1[0], box1[2])
    y1_i = min(box1[1], box1[3])
    x2_i = max(box1[0], box1[2])
    y2_i = max(box1[1], box1[3])
    x1_j = min(box2[0], box2[2])
    y1_j = min(box2[1], box2[3])
    x2_j = max(box2[0], box2[2])
    y2_j = max(box2[1], box2[3])
    xi1 = max(x1_i, x1_j)
    yi1 = max(y1_i, y1_j)
    xi2 = min(x2_i, x2_j)
    yi2 = min(y2_i, y2_j)
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    a1 = max(0, (x2_i - x1_i) * (y2_i - y1_i))
    a2 = max(0, (x2_j - x1_j) * (y2_j - y1_j))
    union = a1 + a2 - inter
    return (inter / union) if union > 0 else 0.0


def verify_predictions(gt_boxes, gt_labels, pred_pairs, iou_threshold=0.5):
    """
    One-to-one match predictions to ground truth by label and IoU >= threshold.
    Matches are chosen by descending IoU to maximize the number of true positives.
    Returns (true_positives, false_positives, false_negatives) for the image.
    """
    n_gt = len(gt_boxes)
    n_pred = len(pred_pairs)
    if n_gt == 0 and n_pred == 0:
        return 0, 0, 0
    if n_gt == 0:
        return 0, n_pred, 0
    if n_pred == 0:
        return 0, 0, n_gt

    # All (iou, pred_idx, gt_idx) with same label and iou >= threshold
    candidates = []
    for pidx, (plabel, pbox) in enumerate(pred_pairs):
        pl = plabel.lower().strip()
        for gidx, (gbox, glabel) in enumerate(zip(gt_boxes, gt_labels)):
            if pl != glabel.lower().strip():
                continue
            iou = box_iou(gbox, pbox)
            if iou >= iou_threshold:
                candidates.append((iou, pidx, gidx))

    # Sort by IoU descending so we assign best matches first
    candidates.sort(key=lambda x: -x[0])
    used_pred = set()
    used_gt = set()
    tp = 0
    for _iou, pidx, gidx in candidates:
        if pidx in used_pred or gidx in used_gt:
            continue
        used_pred.add(pidx)
        used_gt.add(gidx)
        tp += 1

    fp = n_pred - tp
    fn = n_gt - tp
    return tp, fp, fn


def main():
    parser = argparse.ArgumentParser(description="Ferret VLM object detection on DIOR or XS-VID")
    parser.add_argument("--dataset", choices=["DIOR", "XS-VID"], default="DIOR")
    parser.add_argument("--data-root", type=str, default=None, help="Dataset root (default: repo/data/<dataset>)")
    parser.add_argument("--split", type=str, default="test", help="Split: test, val, or train")
    parser.add_argument("--max-samples", type=int, default=None, help="Cap number of images to evaluate")
    parser.add_argument("--iou-threshold", type=float, default=0.15)
    parser.add_argument("--output-csv", type=str, default="ferret_object_detection_dior_results.csv", help="Output CSV path")
    args = parser.parse_args()

    all_classes = DIOR_CLASSES if args.dataset == "DIOR" else XS_VID_CLASSES
    question = build_question(all_classes)

    disable_torch_init()
    model_name = get_model_name_from_path(MODEL_PATH)
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=MODEL_PATH,
        model_base=None,
        model_name=model_name,
        device_map="cuda:0",
    )

    dataset = load_dataset(args.dataset, data_root=args.data_root, split=args.split)
    total_tp, total_fp, total_fn = 0, 0, 0
    num_samples = 0

    csv_path = Path(args.output_csv)
    fieldnames = ["image_id", "image_path", "n_gt", "n_pred", "tp", "fp", "fn", "raw_output"]
    with open(csv_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for sample in tqdm(
            dataset,
            total=args.max_samples if args.max_samples else len(dataset),
            desc="Images",
            unit=" img",
            ncols=80,
        ):
            if args.max_samples is not None and num_samples >= args.max_samples:
                break
            image_path = sample["image_path"]
            image_id = sample.get("image_id", Path(image_path).stem)
            gt_boxes = sample["boxes"]
            gt_labels = sample["labels"]
            output = test_sample(image_path, tokenizer, model, image_processor, question)
            pred_pairs = parse_model_output(output)
            tp, fp, fn = verify_predictions(gt_boxes, gt_labels, pred_pairs, args.iou_threshold)
            total_tp += tp
            total_fp += fp
            total_fn += fn
            num_samples += 1
            writer.writerow({
                "image_id": str(image_id),
                "image_path": image_path,
                "n_gt": len(gt_boxes),
                "n_pred": len(pred_pairs),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "raw_output": output,
            })

    if num_samples == 0:
        print("No samples processed.")
        return
    print(f"Results written to {csv_path}")
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    print(f"\nProcessed {num_samples} images. TP={total_tp} FP={total_fp} FN={total_fn}")
    print(f"Precision={precision:.4f} Recall={recall:.4f} F1={f1:.4f}")


if __name__ == "__main__":
    main()
