"""Run VLM with and without double-pass backpatch. Uses ML Ferret (see vlmObjectUnderstanding.py)."""

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from ultralytics import YOLO 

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


def run_vlm(image_path, tokenizer, model, image_processor, question):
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


def run_vlm_with_scores(image_path, tokenizer, model, image_processor, question):
    """
    Same as run_vlm but also returns per-token logits (scores) for the generated tokens.
    Returns (output_text, scores_tuple) where scores_tuple is a tuple of tensors,
    each of shape (1, vocab_size) for one generated token step.
    """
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
        return_dict_in_generate=True,
        output_scores=True,
    )
    input_token_len = input_ids.shape[1]

    with torch.inference_mode():
        out = model.generate(
            input_ids,
            images=image_tensor,
            **gen_kwargs,
        )
    output_ids = out.sequences
    output = tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0].strip()
    # out.scores: tuple of (batch=1, vocab_size) tensors, one per generated token
    scores = getattr(out, "scores", ())
    return output, scores


def run_vlm_return_ids(image_path, tokenizer, model, image_processor, question):
    """
    Run VLM and return the full output token id sequence (prompt + generated) so callers can
    decode specific positions. Returns (output_text, output_ids, input_token_len) where
    output_ids is (1, seq_len) on model device.
    """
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
    input_token_len = input_ids.shape[1]

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            images=image_tensor,
            do_sample=False,
            max_new_tokens=512,
            use_cache=True,
        )
        if hasattr(output_ids, "sequences"):
            output_ids = output_ids.sequences

    output = tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0].strip()
    return output, output_ids, input_token_len


def run_vlm_with_entropy_all_layers(image_path, tokenizer, model, image_processor, question):
    """
    Run VLM and compute per-layer, per-position entropy for the full sequence.
    Returns (output_text, entropy_by_layer_by_pos, input_token_len, num_vision) where
    - entropy_by_layer_by_pos: tensor (num_layers, seq_len), entropy at each (layer, token position)
    - input_token_len: prompt length (vision + text prompt)
    - num_vision: number of vision token positions (from vision tower num_patches)
    """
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
    input_token_len = input_ids.shape[1]

    num_vision = getattr(model.get_vision_tower(), "num_patches", None)
    if num_vision is None:
        num_vision = (336 // 14) ** 2

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            images=image_tensor,
            do_sample=False,
            max_new_tokens=512,
            use_cache=True,
        )
        if hasattr(output_ids, "sequences"):
            output_ids = output_ids.sequences

    output = tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0].strip()

    with torch.inference_mode():
        outputs = model(
            input_ids=output_ids,
            images=image_tensor,
            output_hidden_states=True,
            return_dict=True,
        )

    hidden_states_tuple = getattr(outputs, "hidden_states", None)
    if hidden_states_tuple is None or len(hidden_states_tuple) == 0:
        logits = outputs.logits
        seq_len = logits.shape[1]
        probs = torch.softmax(logits.float(), dim=-1)
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        ent_full = -(probs * log_probs).sum(dim=-1).squeeze(0)
        entropy_by_layer_by_pos = ent_full.unsqueeze(0)
        return output, entropy_by_layer_by_pos, input_token_len, num_vision

    seq_len = hidden_states_tuple[0].shape[1]
    entropies_list = []
    for layer_h in hidden_states_tuple[1:]:
        logits_pos = model.lm_head(layer_h.squeeze(0))
        probs = torch.softmax(logits_pos.float(), dim=-1)
        log_probs = torch.log_softmax(logits_pos.float(), dim=-1)
        ent = -(probs * log_probs).sum(dim=-1)
        entropies_list.append(ent)
    entropy_by_layer_by_pos = torch.stack(entropies_list, dim=0)
    return output, entropy_by_layer_by_pos, input_token_len, num_vision


def run_vlm_return_hidden_states(image_path, tokenizer, model, image_processor, question, img=None):
    """
    Run VLM and return per-layer hidden states for the full sequence (no entropy).
    Returns (output_text, hidden_states, input_token_len, num_vision) where
    hidden_states: tensor (num_layers, seq_len, hidden_size), float32, on CPU.
    """
    if not img and image_path:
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
    input_token_len = input_ids.shape[1]
    num_vision = getattr(model.get_vision_tower(), "num_patches", None) or (336 // 14) ** 2

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            images=image_tensor,
            do_sample=False,
            max_new_tokens=512,
            use_cache=True,
        )
        if hasattr(output_ids, "sequences"):
            output_ids = output_ids.sequences

    output = tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0].strip()

    with torch.inference_mode():
        outputs = model(
            input_ids=output_ids,
            images=image_tensor,
            output_hidden_states=True,
            return_dict=True,
        )

    hidden_states_tuple = getattr(outputs, "hidden_states", None)
    if hidden_states_tuple is None or len(hidden_states_tuple) <= 1:
        return output, None, input_token_len, num_vision

    # Stack transformer layers only (skip embed): (num_layers, seq_len, hidden_size)
    layer_tensors = [h.squeeze(0).float().cpu() for h in hidden_states_tuple[1:]]
    hidden_states = torch.stack(layer_tensors, dim=0)
    return output, hidden_states, input_token_len, num_vision


def get_yolo_results(image_path, yolo_model, conf_threshold=0.25):
    """
    Run YOLO on one image. Returns (proposal_pairs, prompt_text) where
    proposal_pairs is a list of (label, [x1, y1, x2, y2]) and prompt_text
    is the string to append to the verifier question (e.g. "car: [10, 20, 50, 80], person: [...]").
    """
    results = yolo_model.predict(
        source=image_path,
        conf=conf_threshold,
        verbose=False,
    )
    proposal_pairs = []
    parts = []
    if not results:
        return proposal_pairs, ""
    result = results[0]
    if len(result.boxes) == 0:
        return proposal_pairs, "No proposed detections."
    # Image size for scaling to 0-1000 (VLM expects 0-1000 for x, y)
    orig_shape = getattr(result, "orig_shape", None)
    if orig_shape is not None:
        h, w = orig_shape[0], orig_shape[1]
    else:
        with Image.open(image_path) as img:
            w, h = img.size
    scale_x = 1000.0 / w if w else 1.0
    scale_y = 1000.0 / h if h else 1.0
    for box in result.boxes:
        cls_id = int(box.cls[0])
        label = result.names.get(cls_id, result.names[cls_id]) if isinstance(result.names, dict) else result.names[cls_id]
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        proposal_pairs.append((label, [x1, y1, x2, y2]))
        # Scale to 0-1000 for the VLM prompt
        x1_s, y1_s = x1 * scale_x, y1 * scale_y
        x2_s, y2_s = x2 * scale_x, y2 * scale_y
        box_list = [round(x1_s, 1), round(y1_s, 1), round(x2_s, 1), round(y2_s, 1)]
        parts.append(f"{label}: [{box_list[0]}, {box_list[1]}, {box_list[2]}, {box_list[3]}]")
    prompt_text = ", ".join(parts)
    return proposal_pairs, prompt_text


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
            if split_ids is not None and iid not in split_ids:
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


def parse_model_output(output_text, as_verifier, proposal_pairs=None):
    """
    Parse VLM output into list of (label, [x1, y1, x2, y2]).
    - If as_verifier: expects output like "Yes No No Yes", and proposal_pairs (list of (label, box))
      from the detector; returns only proposals for which the VLM said Yes.
    - If not verifier: parses "LABEL: [x1, y1, x2, y2]" (colon optional) from output_text.
    """
    result = []
    if as_verifier:
        if not proposal_pairs:
            return result
        # Normalize to tokens: split on whitespace/punctuation, treat yes/no
        tokens = re.split(r"[\s,.\n]+", output_text.strip().lower())
        verdicts = []
        for t in tokens:
            if t in ("yes", "no"):
                verdicts.append(t == "yes")
            elif t.startswith("yes") or t == "y":
                verdicts.append(True)
            elif t.startswith("no") or t == "n":
                verdicts.append(False)
        # Pair by index: first verdict -> first proposal, etc.
        for i, (label, box) in enumerate(proposal_pairs):
            if i < len(verdicts) and verdicts[i]:
                result.append((label, box))
        return result
    else:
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
    parser.add_argument("--as_verifier", action="store_true", default=True, help="Use VLM to verify YOLO proposals (default: True)")
    parser.add_argument("--no_as_verifier", dest="as_verifier", action="store_false", help="Use VLM to detect directly instead of verifying")
    args = parser.parse_args()

    all_classes = DIOR_CLASSES if args.dataset == "DIOR" else XS_VID_CLASSES

    as_verifier = args.as_verifier

    if as_verifier:
        question_template = f"""You are an expert remote-sensing aerial image verifier. You will receive locations of objects in the form LABEL_1: [x1, y1, x2, y2], LABEL_2: [x1, y1, x2, y2], ...
These labels are from the following list: {all_classes}.
For each proposed location, check the image and say whether the label at that location is correct. Reply with exactly one word per proposal: Yes or No, in order, separated by spaces.

Here are the proposed locations and objects:
"""
    else:
        question_template = f"""You are an expert remote-sensing aerial image classifier. Locate and classify all objects in the image belonging to the following classes: {all_classes}.

Return exactly each answer in form: LABEL_1: [x1, y1, x2, y2], LABEL_2: [x1, y1, x2, y2], ...
"""

    disable_torch_init()
    model_name = get_model_name_from_path(MODEL_PATH)
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=MODEL_PATH,
        model_base=None,
        model_name=model_name,
        device_map="cuda:0",
    )
    yolo_model = YOLO("/home/maxh3/VLM-PL-RSS/runs/detect/runs/detect/xsvid_base5/weights/best.pt")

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

            if as_verifier:
                proposal_pairs, prompt_text = get_yolo_results(
                    image_path=image_path, yolo_model=yolo_model
                )
                question = question_template + prompt_text
            else:
                proposal_pairs = None
                question = question_template

            output = run_vlm(image_path, tokenizer, model, image_processor, question)
            pred_pairs = parse_model_output(
                output, as_verifier=as_verifier, proposal_pairs=proposal_pairs
            )
            # print(output, pred_pairs, gt_labels)

            tp, fp, fn = verify_predictions(
                gt_boxes, gt_labels, pred_pairs, args.iou_threshold
            )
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
