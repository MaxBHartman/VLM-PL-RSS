import argparse
import json
import os
import xml.etree.ElementTree as ET


DIOR_CLASSES = [
    "airplane",
    "airport",
    "baseballfield",
    "basketballcourt",
    "bridge",
    "chimney",
    "dam",
    "Expressway-Service-area",
    "Expressway-toll-station",
    "golffield",
    "groundtrackfield",
    "harbor",
    "overpass",
    "ship",
    "stadium",
    "storagetank",
    "tenniscourt",
    "trainstation",
    "vehicle",
    "windmill",
]


def _read_split_files(split_files):
    image_ids = []
    for split_file in split_files:
        with open(split_file, "r", encoding="utf-8") as f:
            image_ids.extend([line.strip() for line in f if line.strip()])
    # Preserve order but remove duplicates if any
    seen = set()
    unique_ids = []
    for image_id in image_ids:
        if image_id in seen:
            continue
        seen.add(image_id)
        unique_ids.append(image_id)
    return unique_ids


def _parse_xml(xml_path, skip_difficult=False):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    filename = root.findtext("filename")
    size = root.find("size")
    if size is None:
        raise ValueError(f"Missing size tag in {xml_path}")

    width = int(size.findtext("width"))
    height = int(size.findtext("height"))

    objects = []
    for obj in root.findall("object"):
        name = obj.findtext("name")
        difficult = obj.findtext("difficult")
        if skip_difficult and difficult == "1":
            continue
        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue
        xmin = float(bndbox.findtext("xmin"))
        ymin = float(bndbox.findtext("ymin"))
        xmax = float(bndbox.findtext("xmax"))
        ymax = float(bndbox.findtext("ymax"))
        objects.append((name, xmin, ymin, xmax, ymax))

    return filename, width, height, objects


def _resolve_paths(dior_root, split, ann_dir, split_file, images_dir):
    if ann_dir is None:
        ann_dir = os.path.join(dior_root, "Annotations", "Horizontal Bounding Boxes")
        if not os.path.isdir(ann_dir):
            ann_dir = os.path.join(dior_root, "Annotations")

    if split_file is None:
        if split == "trainval":
            split_file = [
                os.path.join(dior_root, "Main", "train.txt"),
                os.path.join(dior_root, "Main", "val.txt"),
            ]
        else:
            split_file = [os.path.join(dior_root, "Main", f"{split}.txt")]
    elif isinstance(split_file, str):
        split_file = [split_file]

    if images_dir is None:
        if split == "test":
            images_dir = os.path.join(dior_root, "images", "test")
        else:
            images_dir = os.path.join(dior_root, "images", "trainval")

    return ann_dir, split_file, images_dir


def _load_subset_classes(subset_classes, subset_file):
    if subset_classes and subset_file:
        raise ValueError("Use only one of --subset-classes or --subset-file.")
    if subset_classes:
        classes = [c.strip() for c in subset_classes.split(",") if c.strip()]
    elif subset_file:
        with open(subset_file, "r", encoding="utf-8") as f:
            classes = [line.strip() for line in f if line.strip()]
    else:
        return None

    unknown = [c for c in classes if c not in DIOR_CLASSES]
    if unknown:
        raise ValueError(f"Unknown class(es) in subset: {', '.join(unknown)}")
    return classes


def convert_dior_to_coco(
    dior_root,
    split,
    output_path,
    ann_dir=None,
    split_file=None,
    images_dir=None,
    skip_difficult=False,
    subset_classes=None,
    subset_file=None,
):
    ann_dir, split_file, images_dir = _resolve_paths(
        dior_root, split, ann_dir, split_file, images_dir
    )

    if not os.path.isdir(ann_dir):
        raise FileNotFoundError(f"Annotations directory not found: {ann_dir}")
    missing_splits = [path for path in split_file if not os.path.isfile(path)]
    if missing_splits:
        raise FileNotFoundError(
            f"Split file(s) not found: {', '.join(missing_splits)}"
        )
    if not os.path.isdir(images_dir):
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    image_ids = _read_split_files(split_file)

    subset = _load_subset_classes(subset_classes, subset_file)
    if subset is None:
        category_names = list(DIOR_CLASSES)
    else:
        category_names = [name for name in DIOR_CLASSES if name in subset]

    categories = [
        {"id": idx + 1, "name": name, "supercategory": "object"}
        for idx, name in enumerate(category_names)
    ]
    class_to_id = {c["name"]: c["id"] for c in categories}

    images = []
    annotations = []
    ann_id = 1
    invalid_bbox_count = 0
    skipped_non_subset = 0

    for image_id in image_ids:
        xml_path = os.path.join(ann_dir, f"{image_id}.xml")
        if not os.path.isfile(xml_path):
            raise FileNotFoundError(f"Missing annotation: {xml_path}")

        filename, width, height, objects = _parse_xml(
            xml_path, skip_difficult=skip_difficult
        )

        try:
            image_id_int = int(image_id)
        except ValueError:
            raise ValueError(f"Non-numeric image id in split file: {image_id}")

        images.append(
            {
                "id": image_id_int,
                "file_name": os.path.join(
                    "images", os.path.basename(images_dir), filename
                ),
                "width": width,
                "height": height,
            }
        )

        for name, xmin, ymin, xmax, ymax in objects:
            if name not in class_to_id:
                if subset is not None and name in DIOR_CLASSES:
                    skipped_non_subset += 1
                    continue
                raise ValueError(f"Unknown class '{name}' in {xml_path}")
            bbox_w = xmax - xmin
            bbox_h = ymax - ymin
            if bbox_w <= 0 or bbox_h <= 0:
                invalid_bbox_count += 1
                continue
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id_int,
                    "category_id": class_to_id[name],
                    "bbox": [xmin, ymin, bbox_w, bbox_h],
                    "area": bbox_w * bbox_h,
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    coco = {"images": images, "annotations": annotations, "categories": categories}
    if invalid_bbox_count:
        print(f"Skipped {invalid_bbox_count} invalid bbox(es) with non-positive size.")
    if skipped_non_subset:
        print(f"Skipped {skipped_non_subset} annotation(s) not in subset.")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(coco, f)


def main():
    parser = argparse.ArgumentParser(
        description="Convert DIOR (VOC XML) to COCO JSON format."
    )
    parser.add_argument("--dior-root", default="/home/maxh3/VLM-PL-RSS/data/DIOR")
    parser.add_argument("--split", default="trainval")
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON path. Defaults to <dior-root>/annotations_coco/instances_<split>.json",
    )
    parser.add_argument("--ann-dir", default=None)
    parser.add_argument("--split-file", default=None)
    parser.add_argument("--images-dir", default=None)
    parser.add_argument("--skip-difficult", action="store_true")
    parser.add_argument(
        "--subset-classes",
        default=None,
        help="Comma-separated class names to keep (exact DIOR names).",
    )
    parser.add_argument(
        "--subset-file",
        default=None,
        help="Path to a file with one class name per line to keep.",
    )
    args = parser.parse_args()

    output_path = args.output
    if output_path is None:
        output_path = os.path.join(
            args.dior_root, "annotations_coco", f"instances_{args.split}.json"
        )

    convert_dior_to_coco(
        dior_root=args.dior_root,
        split=args.split,
        output_path=output_path,
        ann_dir=args.ann_dir,
        split_file=args.split_file,
        images_dir=args.images_dir,
        skip_difficult=args.skip_difficult,
        subset_classes=args.subset_classes,
        subset_file=args.subset_file,
    )


if __name__ == "__main__":
    main()
