"""
This class implements a technique to prune redundant vision tokens in a VLM before layer 0.
"""

import sys
import os
import torch
from PIL import Image
import time
import numpy as np


# Add LLaVA to path
llava_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'LLaVA')
sys.path.insert(0, llava_path)

from llava.model.builder import load_pretrained_model
from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
from llava.utils import disable_torch_init
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates


class VisionPruner:
    def __init__(self, model_path="liuhaotian/llava-v1.5-7b", device="cuda:0", warmup=True):
        """Load LLaVA 1.5 7B model."""
        disable_torch_init()
        
        self.device = device
        model_name = get_model_name_from_path(model_path)
        self.tokenizer, self.model, self.image_processor, self.context_len = load_pretrained_model(
            model_path=model_path,
            model_base=None,
            model_name=model_name,
            device=device
        )
        
        self.vision_tower = self.model.get_vision_tower()
        self.mm_projector = self.model.get_model().mm_projector
        
        if warmup:
            self._warmup()
    
    def _warmup(self):
        """Warmup GPU by running a dummy forward pass."""
        print("Warming up GPU...")
        dummy_image = Image.new('RGB', (336, 336), color='black')
        dummy_path = "/tmp/warmup_dummy.jpg"
        dummy_image.save(dummy_path)
        _ = self.forward(dummy_path, 0.5, "warmup", sync_gpu=False)
        torch.cuda.synchronize()
        os.remove(dummy_path)
        print("Warmup complete.\n")
        
    def forward(self, image_path, topKPercent, prompt, sync_gpu=True):
        """Run model with image and prompt 'What is this image?'"""
        # Load and process image
        image = Image.open(image_path).convert('RGB')
        image_size = image.size
        image_tensor = process_images([image], self.image_processor, self.model.config)
        
        if type(image_tensor) is list:
            image_tensor = [img.to(self.device, dtype=torch.float16) for img in image_tensor]
        else:
            image_tensor = image_tensor.to(self.device, dtype=torch.float16)
        
        # Create conversation with prompt
        conv = conv_templates["llava_v1"].copy()
        prompt = DEFAULT_IMAGE_TOKEN + f"\n{prompt}"
        conv.append_message(conv.roles[0], prompt)
        conv.append_message(conv.roles[1], None)
        prompt_text = conv.get_prompt()
        
        # Tokenize
        input_ids = tokenizer_image_token(prompt_text, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(self.device)
        
        # Generate
        if sync_gpu:
            torch.cuda.synchronize()
        
        with torch.inference_mode():
            output_ids = self.model.generate(
                input_ids,
                images=image_tensor,
                image_sizes=[image_size],
                max_new_tokens=512,
                use_cache=True,
                topKPercent=topKPercent
            )
        
        if sync_gpu:
            torch.cuda.synchronize()
        
        # Decode output
        output = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
        return output

# if __name__ == "__main__":
#     pruner = VisionPruner()  # Warmup happens automatically in __init__
    
#     for topKPercent in np.linspace(0.05, 1., 20):
#         start_time = time.perf_counter()
#         response = pruner.forward("src/walter.jpg", topKPercent, "What is the object in this image?")
#         end_time = time.perf_counter()
#         print(f"\n[topK={topKPercent:.2f}] Time: {end_time - start_time:.3f}s")
#         print(response)