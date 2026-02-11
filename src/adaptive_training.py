from VLMModule import VLMModule
from ultralytics import YOLO
from pathlib import Path
import sys
import shutil
from tqdm import tqdm
import yaml
from PIL import Image
import json
from collections import defaultdict
import numpy as np

# Add ml-ferret to path
sys.path.append(str(Path(__file__).parent.parent / 'ml-ferret'))
from ferret.model.builder import load_pretrained_model

class AdaptiveTraining:
    def __init__(self, base_detector_path=None, vlm_model_path=None):
        self.base_detector_path = base_detector_path
        self.vlm_model_path = vlm_model_path
        
        self.base_detector = None
        self.vlm_model = None
        
        if base_detector_path:
            self.base_detector = YOLO(base_detector_path)
        
        if vlm_model_path:
            self.vlm_model = VLMModule(vlm_model_path)
    
    def load_vlm(self, vlm_model_path):
        """Load VLM model if not already loaded."""
        self.vlm_model_path = vlm_model_path
        self.vlm_model = VLMModule(vlm_model_path)
    
    # ========== COCO Format Handlers ==========
    
    def filter_coco_json(self, input_json_path, output_json_path, class_ids):
        """
        Filter COCO JSON to include only specified classes.
        Returns category mapping from old IDs to new sequential IDs.
        """
        print(f"Filtering COCO JSON for classes: {sorted(class_ids)}")
        
        with open(input_json_path, 'r') as f:
            data = json.load(f)
        
        allowed_set = set(class_ids)
        category_mapping = {old_id: new_id for new_id, old_id in enumerate(sorted(class_ids))}
        
        filtered_categories = [cat for cat in data['categories'] if cat['id'] in allowed_set]
        for cat in filtered_categories:
            cat['id'] = category_mapping[cat['id']]
        
        filtered_annotations = []
        for ann in tqdm(data['annotations'], desc="  Processing annotations"):
            if ann['category_id'] in allowed_set:
                ann_copy = ann.copy()
                ann_copy['category_id'] = category_mapping[ann['category_id']]
                filtered_annotations.append(ann_copy)
        
        images_with_annotations = set(ann['image_id'] for ann in filtered_annotations)
        
        filtered_images = [img for img in data['images'] if img['id'] in images_with_annotations]
        
        filtered_data = {
            'info': data.get('info', {}),
            'licenses': data.get('licenses', []),
            'videos': data.get('videos', []),
            'images': filtered_images,
            'annotations': filtered_annotations,
            'categories': filtered_categories
        }
        
        output_path = Path(output_json_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(filtered_data, f)
        
        print(f"  ✓ Filtered: {len(data['images'])} -> {len(filtered_images)} images")
        print(f"  ✓ Category mapping: {category_mapping}")
        
        return category_mapping
    
    def create_image_list_from_coco(self, coco_json_path, output_txt_path, dataset_root):
        """
        Create a .txt file listing absolute image paths from filtered COCO JSON.
        YOLO will load these images and use existing labels from annotations/yolo/.
        
        Args:
            coco_json_path: Path to filtered COCO JSON
            output_txt_path: Path to output .txt file
            dataset_root: Root path to dataset for constructing absolute paths
        
        Returns:
            Path to created .txt file
        """
        with open(coco_json_path, 'r') as f:
            data = json.load(f)
        
        output_path = Path(output_txt_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        dataset_root = Path(dataset_root)
        
        with open(output_path, 'w') as f:
            for img in data['images']:
                abs_path = dataset_root / 'images' / img['file_name']
                f.write(f"{abs_path}\n")
        
        print(f"Created image list: {output_path} ({len(data['images'])} images)")
        return str(output_path)
    
    def merge_pseudo_labels_to_coco(self, base_coco_path, pseudo_labels, old_class_ids, 
                                    new_class_ids, output_json_path, dataset_root):
        """
        Merge pseudo-labels into COCO JSON with ground truth annotations.
        
        Args:
            base_coco_path: Path to filtered COCO JSON (contains only new classes)
            pseudo_labels: List of dicts with pseudo-label info
            old_class_ids: Original class IDs from previous phase
            new_class_ids: New class IDs being added
            output_json_path: Where to save merged JSON
            dataset_root: Root path to dataset for loading full category info
        """
        with open(base_coco_path, 'r') as f:
            base_data = json.load(f)
        
        all_class_ids = sorted(old_class_ids + new_class_ids)
        all_class_mapping = {old_id: new_id for new_id, old_id in enumerate(all_class_ids)}
        
        with open(Path(dataset_root) / 'annotations' / 'train.json', 'r') as f:
            full_data = json.load(f)
        all_categories_dict = {cat['id']: cat['name'] for cat in full_data['categories']}
        
        merged_categories = [
            {'id': all_class_mapping[cls_id], 'name': all_categories_dict[cls_id]}
            for cls_id in all_class_ids
        ]
        
        updated_annotations = []
        for ann in base_data['annotations']:
            ann_copy = ann.copy()
            ann_copy['category_id'] = all_class_mapping[ann['category_id']]
            ann_copy['is_pseudo'] = False
            updated_annotations.append(ann_copy)
        
        next_ann_id = max([ann['id'] for ann in base_data['annotations']]) + 1 if base_data['annotations'] else 0
        
        for pl in pseudo_labels:
            pseudo_ann = {
                'id': next_ann_id,
                'image_id': pl['image_id'],
                'category_id': all_class_mapping[pl['category_id']],
                'bbox': pl['bbox'],
                'area': pl['area'],
                'iscrowd': 0,
                'ignore': 0,
                'instance_id': next_ann_id,
                'video_id': pl.get('video_id', 0),
                'frame_id': pl.get('frame_id', 0),
                'is_pseudo': True
            }
            updated_annotations.append(pseudo_ann)
            next_ann_id += 1
        
        merged_data = {
            'info': base_data.get('info', {}),
            'licenses': base_data.get('licenses', []),
            'videos': base_data.get('videos', []),
            'images': base_data['images'],
            'annotations': updated_annotations,
            'categories': merged_categories
        }
        
        output_path = Path(output_json_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(merged_data, f)
        
        gt_count = len([a for a in updated_annotations if not a.get('is_pseudo', False)])
        pl_count = len([a for a in updated_annotations if a.get('is_pseudo', False)])
        
        print(f"  ✓ Merged dataset: {len(merged_data['images'])} images")
        print(f"  ✓ Annotations: {len(updated_annotations)} total (GT: {gt_count}, Pseudo: {pl_count})")
        
        return all_class_mapping
    
    # ========== Core Pseudo-Label Generation ==========
    
    def generate_pseudo_labels_for_images(self, image_infos, dataset_root, detector, 
                                         old_class_ids, confidence_threshold=0.5,
                                         group_by_video=False, frames_per_validation=5):
        """
        Generate pseudo-labels for images using detector and validate with VLM.
        
        Args:
            image_infos: List of image info dicts from COCO JSON
            dataset_root: Path to dataset root
            detector: YOLO detector model
            old_class_ids: List of class IDs detector was trained on
            confidence_threshold: Min confidence for detections
            group_by_video: Whether to group by video for temporal validation
            frames_per_validation: Number of frames to use for VLM context
        
        Returns:
            List of pseudo-label dicts
        """
        if self.vlm_model is None:
            raise ValueError("VLM model required for pseudo-label validation")
        
        dataset_root = Path(dataset_root)
        old_class_names = detector.names
        
        if group_by_video:
            images_by_video = defaultdict(list)
            for img in image_infos:
                images_by_video[img['video_id']].append(img)
            for video_id in images_by_video:
                images_by_video[video_id].sort(key=lambda x: x['frame_id'])
            image_groups = list(images_by_video.items())
            desc = "Processing videos"
        else:
            image_groups = [(None, image_infos)]
            desc = "Processing images"
        
        pseudo_labels = []
        validated_count = 0
        rejected_count = 0
        
        for group_id, group_images in tqdm(image_groups, desc=desc):
            for img_idx, img_info in enumerate(group_images):
                img_path = dataset_root / 'images' / img_info['file_name']
                
                if not img_path.exists():
                    continue
                
                pil_image = Image.open(img_path).convert('RGB')
                img_width, img_height = pil_image.size
                
                results = detector.predict(source=str(img_path), conf=confidence_threshold, verbose=False)
                
                if len(results) == 0 or results[0].boxes is None:
                    continue
                
                boxes = results[0].boxes
                
                context_images = []
                if group_by_video and frames_per_validation > 1:
                    context_start = max(0, img_idx - frames_per_validation // 2)
                    context_end = min(len(group_images), img_idx + frames_per_validation // 2 + 1)
                    
                    for ctx_img_info in group_images[context_start:context_end]:
                        ctx_path = dataset_root / 'images' / ctx_img_info['file_name']
                        if ctx_path.exists():
                            context_images.append(Image.open(ctx_path).convert('RGB'))
                
                for box in boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    
                    if cls_id not in old_class_ids or conf < confidence_threshold:
                        continue
                    
                    xywh = box.xywh[0].cpu().numpy()
                    x_center, y_center, width, height = xywh
                    
                    x1 = int(x_center - width / 2)
                    y1 = int(y_center - height / 2)
                    x2 = int(x_center + width / 2)
                    y2 = int(y_center + height / 2)
                    
                    class_name = old_class_names[cls_id]
                    
                    is_valid = self.vlm_model.validatePseudoLabel(
                        pil_image, x1, y1, x2, y2, class_name
                    )
                    
                    if is_valid:
                        validated_count += 1
                        
                        bbox_coco = [x1, y1, int(width), int(height)]
                        area = int(width * height)
                        
                        pseudo_label = {
                            'image_id': img_info['id'],
                            'category_id': cls_id,
                            'bbox': bbox_coco,
                            'area': area,
                            'video_id': img_info.get('video_id', 0),
                            'frame_id': img_info.get('frame_id', 0)
                        }
                        
                        pseudo_labels.append(pseudo_label)
                    else:
                        rejected_count += 1
        
        print(f"\n  Pseudo-label stats: Validated: {validated_count}, Rejected: {rejected_count}")
        
        return pseudo_labels
    
    # ========== YOLO Format Handlers (Legacy DIOR code) ==========
    
    def generatePseudoLabels(self, adaptiveDataPath, baseDetectorPath, vlmModelPath, 
                            confidence_threshold=0.5, output_path_extension="_PL"):
        """Legacy method for YOLO format datasets (DIOR)."""
        adaptive_path = Path(adaptiveDataPath)
        output_path = Path(str(adaptive_path) + output_path_extension)
        output_path.mkdir(exist_ok=True)
        
        baseDetector = YOLO(baseDetectorPath)
        vlmModel = VLMModule(vlmModelPath)
        
        print("GENERATING PSEUDO-LABELS FOR OLD CLASSES (YOLO FORMAT)")
        print(f"Source dataset: {adaptiveDataPath}")
        print(f"Confidence threshold: {confidence_threshold}")
        
        for split in ['train', 'val']:
            print(f"\nProcessing {split} split...")
            
            images_dir = adaptive_path / 'images' / split
            labels_dir = adaptive_path / 'labels' / split
            output_images_dir = output_path / 'images' / split
            output_labels_dir = output_path / 'labels' / split
            
            output_images_dir.mkdir(parents=True, exist_ok=True)
            output_labels_dir.mkdir(parents=True, exist_ok=True)
            
            if not images_dir.exists():
                print(f"  Warning: {images_dir} does not exist, skipping")
                continue
            
            image_files = list(images_dir.glob('*.jpg'))
            print(f"  Found {len(image_files)} images")
            
            pseudo_label_count = 0
            validated_label_count = 0
            merged_files = 0
            
            # Process each image
            for img_path in tqdm(image_files, desc=f"Generating pseudo-labels"):
                shutil.copy(img_path, output_images_dir / img_path.name)
                
                pil_image = Image.open(img_path).convert('RGB')
                img_width, img_height = pil_image.size
                
                results = baseDetector.predict(
                    source=str(img_path),
                    conf=confidence_threshold,
                    verbose=False
                )
                
                pseudo_labels = []
                if len(results) > 0 and results[0].boxes is not None:
                    boxes = results[0].boxes
                    for box in boxes:
                        cls_id = int(box.cls[0])
                        conf = float(box.conf[0])
                        
                        if cls_id < 10 and conf >= confidence_threshold:
                            # Get normalized coordinates (x_center, y_center, width, height)
                            xywhn = box.xywhn[0].cpu().numpy()
                            
                            # Convert normalized coordinates to pixel coordinates for VLM
                            x_center_norm, y_center_norm, width_norm, height_norm = xywhn
                            x_center = x_center_norm * img_width
                            y_center = y_center_norm * img_height
                            width = width_norm * img_width
                            height = height_norm * img_height
                            
                            x1 = int(x_center - width / 2)
                            y1 = int(y_center - height / 2)
                            x2 = int(x_center + width / 2)
                            y2 = int(y_center + height / 2)
                            
                            class_name = baseDetector.names[cls_id]
                            
                            # Validate with VLM
                            pseudo_label_count += 1
                            is_valid = vlmModel.validatePseudoLabel(
                                pil_image, x1, y1, x2, y2, class_name
                            )
                        
                            # Only keep validated pseudo-labels
                            if is_valid:
                                pseudo_labels.append({
                                    'class_id': cls_id,
                                    'xywhn': xywhn
                                })
                                validated_label_count += 1
                
                # Load existing labels (new classes)
                label_path = labels_dir / (img_path.stem + '.txt')
                existing_labels = []
                if label_path.exists():
                    with open(label_path, 'r') as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) >= 5:
                                existing_labels.append({
                                    'class_id': int(parts[0]),
                                    'xywhn': [float(x) for x in parts[1:5]]
                                })
                
                # Merge and save labels
                output_label_path = output_labels_dir / (img_path.stem + '.txt')
                with open(output_label_path, 'w') as f:
                    # Write existing labels (new classes)
                    for label in existing_labels:
                        f.write(f"{label['class_id']} {' '.join(map(str, label['xywhn']))}\n")
                    
                    # Write pseudo-labels (old classes)
                    for label in pseudo_labels:
                        f.write(f"{label['class_id']} {' '.join(map(str, label['xywhn']))}\n")
                
                if pseudo_labels:
                    merged_files += 1
            
            print(f"{split} complete:")
            print(f"    - Total pseudo-labels generated: {pseudo_label_count}")
            print(f"    - Pseudo-labels validated by VLM: {validated_label_count}/{pseudo_label_count}")
            print(f"    - Images with pseudo-labels: {merged_files}/{len(image_files)}")
        
        # Create new yaml
        yaml_files = list(adaptive_path.glob('*.yaml'))
        for yaml_file in yaml_files:
            with open(yaml_file, 'r') as f:
                data = yaml.safe_load(f)
            
            all_names = dict(baseDetector.names)
            all_names.update(data['names'])
            
            data['path'] = str(output_path)
            data['nc'] = len(all_names)
            data['names'] = all_names
            
            output_yaml = output_path / yaml_file.name
            with open(output_yaml, 'w') as f:
                yaml.dump(data, f, default_flow_style=False, sort_keys=False)
            
            print(f"\n✓ Updated config: {output_yaml} (nc: {len(all_names)})")
        
        print("\n" + "=" * 60)
        print(f"New dataset with pseudo-labels: {output_path}")
        
        return str(output_path)
    
    def finetune_base(self, dataset_path, baseDetectorPath, epochs=50, batch_size=16, 
                     imgsz=640, device=0, project="runs/detect", name="adaptive_training"):
        """Legacy method for training on YOLO format datasets."""
        baseDetector = YOLO(baseDetectorPath)
        
        print("FINE-TUNING BASE DETECTOR ON PSEUDO-LABELED DATA")
        print(f"Dataset: {dataset_path}")
        print(f"Starting from: {baseDetectorPath}")
        print(f"Epochs: {epochs}, Batch size: {batch_size}, Image size: {imgsz}")
        
        # Find YAML config file in dataset
        dataset_path_obj = Path(dataset_path)
        yaml_files = list(dataset_path_obj.glob('*.yaml'))
        
        if not yaml_files:
            raise FileNotFoundError(f"No YAML config found in {dataset_path}")
        
        data_yaml = yaml_files[0]
        print(f"Using config: {data_yaml}")
        
        # Fine-tune the model
        print("\nStarting training...")
        results = baseDetector.train(
            data=str(data_yaml),
            epochs=epochs,
            batch=batch_size,
            imgsz=imgsz,
            device=device,
            project=project,
            name=name,
            pretrained=True,
            verbose=True
        )
        
        # Get path to best weights
        best_weights_path = Path(project) / name / "weights" / "best.pt"
        
        print("\n" + "=" * 60)
        print("✓ FINE-TUNING COMPLETE")
        print("=" * 60)
        print(f"Best model saved to: {best_weights_path}")
        
        return str(best_weights_path)
    
    # ========== Training Config Creation ==========
    
    def create_training_config(self, dataset_path, train_data, val_data, class_names, output_yaml_path, use_coco_format=False):
        """
        Create YAML config for YOLO training.
        
        Args:
            dataset_path: Root path to dataset
            train_data: Path to train .txt file, JSON, or directory
            val_data: Path to val .txt file, JSON, or directory
            class_names: Dict of {id: name}
            output_yaml_path: Where to save YAML
            use_coco_format: Unused, kept for compatibility
        """
        config = {
            'path': str(dataset_path),
            'train': str(train_data),
            'val': str(val_data),
            'nc': len(class_names),
            'names': class_names
        }
        
        output_path = Path(output_yaml_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        
        print(f"Created YAML config: {output_path}")
        return str(output_path)
    
    # ========== High-Level Training Methods ==========
    
    def train_base(self, dataset_path, dataset_format, class_ids, model_path='yolo11x.pt',
                  epochs=100, batch_size=16, imgsz=640, device=0, 
                  project="runs/detect", name="base_training", **kwargs):
        """
        Train base model on initial set of classes.
        
        Args:
            dataset_path: Path to dataset root
            dataset_format: 'coco' or 'yolo'
            class_ids: List of class IDs to train on
            model_path: Initial model weights
            epochs, batch_size, imgsz, device: Training params
            project, name: Output directories
        
        Returns:
            Path to best model weights
        """
        dataset_path = Path(dataset_path)
        
        print("=" * 80)
        print("BASE MODEL TRAINING")
        print("=" * 80)
        print(f"Dataset: {dataset_path}")
        print(f"Format: {dataset_format}")
        print(f"Classes: {sorted(class_ids)}")
        print(f"Model: {model_path}")
        
        output_dir = Path(project) / name
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if dataset_format == 'coco':
            labels_symlink = dataset_path / 'labels'
            labels_target = dataset_path / 'annotations' / 'yolo'
            
            if not labels_symlink.exists() and labels_target.exists():
                print(f"\nCreating labels symlink: {labels_symlink} -> {labels_target}")
                labels_symlink.symlink_to(labels_target)
            
            train_json = output_dir / 'train_filtered.json'
            self.filter_coco_json(
                input_json_path=dataset_path / 'annotations' / 'train.json',
                output_json_path=train_json,
                class_ids=class_ids
            )
            
            test_json = output_dir / 'test_filtered.json'
            self.filter_coco_json(
                input_json_path=dataset_path / 'annotations' / 'test.json',
                output_json_path=test_json,
                class_ids=class_ids
            )
            
            print("\nCreating image lists...")
            train_txt = output_dir / 'train.txt'
            self.create_image_list_from_coco(train_json, train_txt, dataset_path)
            
            val_txt = output_dir / 'val.txt'
            self.create_image_list_from_coco(test_json, val_txt, dataset_path)
            
            with open(dataset_path / 'annotations' / 'train.json', 'r') as f:
                data = json.load(f)
            all_categories = {cat['id']: cat['name'] for cat in data['categories']}
            selected_categories = {new_id: all_categories[old_id] 
                                  for new_id, old_id in enumerate(sorted(class_ids))}
            
            yaml_path = output_dir / 'data_config.yaml'
            self.create_training_config(
                dataset_path=dataset_path,
                train_data=str(train_txt.resolve()),
                val_data=str(val_txt.resolve()),
                class_names=selected_categories,
                output_yaml_path=yaml_path,
                use_coco_format=False
            )
        else:
            raise ValueError(f"Unsupported dataset format: {dataset_format}")
        
        print("\n" + "=" * 80)
        print("STARTING TRAINING")
        print("=" * 80)
        
        model = YOLO(model_path)
        results = model.train(
            data=str(yaml_path),
            epochs=epochs,
            batch=batch_size,
            imgsz=imgsz,
            device=device,
            project=project,
            name=name,
            exist_ok=True,
            pretrained=True,
            verbose=True,
            **kwargs
        )
        
        best_weights = Path(project) / name / 'weights' / 'best.pt'
        
        print("\n" + "=" * 80)
        print("✓ BASE TRAINING COMPLETE")
        print("=" * 80)
        print(f"Best model: {best_weights}")
        
        return str(best_weights)
    
    def train_extension(self, dataset_path, dataset_format, old_class_ids, new_class_ids,
                       base_model_path, epochs=50, batch_size=16, imgsz=640, device=0,
                       project="runs/detect", name="extension_training",
                       confidence_threshold=0.5, group_by_video=False, 
                       frames_per_validation=5, **kwargs):
        """
        Train extension model by adding new classes with pseudo-labeling for old classes.
        
        Args:
            dataset_path: Path to dataset root
            dataset_format: 'coco' or 'yolo'
            old_class_ids: List of class IDs from base model
            new_class_ids: List of NEW class IDs to add
            base_model_path: Path to base model weights
            epochs, batch_size, imgsz, device: Training params
            project, name: Output directories
            confidence_threshold: Min confidence for pseudo-labels
            group_by_video: Use video grouping for validation
            frames_per_validation: Frames for temporal context
        
        Returns:
            Path to best model weights
        """
        if self.vlm_model is None:
            raise ValueError("VLM model required for extension training. Call load_vlm() first.")
        
        dataset_path = Path(dataset_path)
        
        print("=" * 80)
        print("EXTENSION TRAINING WITH PSEUDO-LABELING")
        print("=" * 80)
        print(f"Dataset: {dataset_path}")
        print(f"Format: {dataset_format}")
        print(f"Old classes: {sorted(old_class_ids)}")
        print(f"New classes: {sorted(new_class_ids)}")
        print(f"Base model: {base_model_path}")
        
        output_dir = Path(project) / name
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if dataset_format == 'coco':
            new_class_json = dataset_path / 'annotations' / f'train_new_classes_only_{name}.json'
            self.filter_coco_json(
                input_json_path=dataset_path / 'annotations' / 'train.json',
                output_json_path=new_class_json,
                class_ids=new_class_ids
            )
            
            with open(new_class_json, 'r') as f:
                new_data = json.load(f)
            
            base_detector = YOLO(base_model_path)
            
            print("\nGenerating pseudo-labels for old classes...")
            pseudo_labels = self.generate_pseudo_labels_for_images(
                image_infos=new_data['images'],
                dataset_root=dataset_path,
                detector=base_detector,
                old_class_ids=old_class_ids,
                confidence_threshold=confidence_threshold,
                group_by_video=group_by_video,
                frames_per_validation=frames_per_validation
            )
            
            print("\nMerging pseudo-labels with ground truth...")
            merged_train_json = dataset_path / 'annotations' / f'train_merged_{name}.json'
            class_mapping = self.merge_pseudo_labels_to_coco(
                base_coco_path=new_class_json,
                pseudo_labels=pseudo_labels,
                old_class_ids=old_class_ids,
                new_class_ids=new_class_ids,
                output_json_path=merged_train_json,
                dataset_root=dataset_path
            )
            
            all_class_ids = sorted(old_class_ids + new_class_ids)
            test_json = dataset_path / 'annotations' / f'test_filtered_{name}.json'
            self.filter_coco_json(
                input_json_path=dataset_path / 'annotations' / 'test.json',
                output_json_path=test_json,
                class_ids=all_class_ids
            )
            
            with open(dataset_path / 'annotations' / 'train.json', 'r') as f:
                data = json.load(f)
            all_categories = {cat['id']: cat['name'] for cat in data['categories']}
            selected_categories = {class_mapping[cls_id]: all_categories[cls_id] 
                                  for cls_id in all_class_ids}
            
            yaml_path = output_dir / 'data_config.yaml'
            self.create_training_config(
                dataset_path=dataset_path,
                train_data=f'annotations/train_merged_{name}.json',
                val_data=f'annotations/test_filtered_{name}.json',
                class_names=selected_categories,
                output_yaml_path=yaml_path
            )
        else:
            raise ValueError(f"Unsupported dataset format: {dataset_format}")
        
        print("\n" + "=" * 80)
        print("STARTING TRAINING")
        print("=" * 80)
        
        model = YOLO(base_model_path)
        results = model.train(
            data=str(yaml_path),
            epochs=epochs,
            batch=batch_size,
            imgsz=imgsz,
            device=device,
            project=project,
            name=name,
            exist_ok=True,
            pretrained=True,
            verbose=True,
            **kwargs
        )
        
        best_weights = Path(project) / name / 'weights' / 'best.pt'
        
        print("\n" + "=" * 80)
        print("✓ EXTENSION TRAINING COMPLETE")
        print("=" * 80)
        print(f"Best model: {best_weights}")
        
        return str(best_weights)


if __name__ == "__main__":
    # XS-VID Example: Base training on 4 classes, extend to 7 classes
    
    # Base training
    trainer = AdaptiveTraining(base_detector_path=None, vlm_model_path=None)
    
    base_model = trainer.train_base(
        dataset_path="/data/users/maxh3/XS-VID",
        dataset_format="coco",
        class_ids=[0, 1, 2, 3, 4], # 5 + 2 
        model_path='yolo11x.pt',
        epochs=75,
        batch_size=24,
        imgsz=1024,
        device=[1,2],
        project="runs/detect",
        name="xsvid_base5"
    )
    
    print(f"\n✓ Base training complete! Model: {base_model}")
    
    # Extension training (uncomment when ready)
    # trainer.load_vlm("/home/maxh3/VLM-PL-RSS/ml-ferret/model/ferret-7b-v1-3")
    #
    # extended_model = trainer.train_extension(
    #     dataset_path="/data/users/maxh3/XS-VID",
    #     dataset_format="coco",
    #     old_class_ids=[0, 1, 2, 3, 5, 6],
    #     new_class_ids=[7, 8],
    #     base_model_path=base_model,
    #     epochs=50,
    #     batch_size=16,
    #     imgsz=640,
    #     device=0,
    #     project="runs/detect",
    #     name="xsvid_extended8",
    #     confidence_threshold=0.5,
    #     group_by_video=True,
    #     frames_per_validation=5
    # )
    #
    # print(f"\n✓ Extension training complete! Model: {extended_model}")
