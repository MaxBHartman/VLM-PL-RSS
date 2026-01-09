"""
LLaVA Image Resizing Logic
This module contains the image resizing logic used in LLaVA for preprocessing images to 336x336.
"""

from PIL import Image
import math
from typing import Union, Tuple, Optional


def resize_image_llava(
    image: Image.Image,
    mode: str = "resize",
    target_size: int = 336,
    background_color: Tuple[int, int, int] = (122, 116, 104),
    max_len: int = 1344,
    min_len: int = 672
) -> Image.Image:
    """
    Resize an image using LLaVA's resizing logic.
    
    This function implements the image preprocessing logic from LLaVA that resizes images
    to 336x336 (the standard CLIP vision encoder input size).
    
    Args:
        image (PIL.Image.Image): Input image to resize
        mode (str): Resizing mode. Options:
            - "resize": Direct resize to target_size x target_size (default for 336x336)
            - "pad": Expand to square by padding, then resize if needed
            - "default": No preprocessing, only resize if exceeds max_len
            - "crop": Same as default
        target_size (int): Target dimension (default 336 for CLIP)
        background_color (tuple): RGB color for padding (default is ImageNet mean)
        max_len (int): Maximum dimension before resizing (default 1344)
        min_len (int): Minimum dimension for aspect ratio calculation (default 672)
    
    Returns:
        PIL.Image.Image: Resized image
        
    Examples:
        >>> from PIL import Image
        >>> img = Image.open("example.jpg")
        >>> # Simple resize to 336x336
        >>> resized = resize_image_llava(img, mode="resize")
        >>> # Pad to square then resize
        >>> padded = resize_image_llava(img, mode="pad")
    """
    
    # Step 1: Apply initial preprocessing based on mode
    if mode.lower() == "pad":
        image = expand2square(image, background_color)
    elif mode.lower() in ["default", "crop"]:
        pass  # No preprocessing
    elif mode.lower() == "resize":
        image = image.resize((target_size, target_size))
    else:
        raise ValueError(f"Invalid mode: {mode}. Must be one of: resize, pad, default, crop")
    
    # Step 2: Additional resizing if image is too large
    # This is applied after the initial preprocessing in LLaVA
    if max(image.size) > max_len:
        max_hw, min_hw = max(image.size), min(image.size)
        aspect_ratio = max_hw / min_hw
        shortest_edge = int(min(max_len / aspect_ratio, min_len, min_hw))
        longest_edge = int(shortest_edge * aspect_ratio)
        W, H = image.size
        if H > W:
            H, W = longest_edge, shortest_edge
        else:
            H, W = shortest_edge, longest_edge
        image = image.resize((W, H))
    
    return image


def expand2square(
    pil_img: Image.Image,
    background_color: Tuple[int, int, int] = (122, 116, 104)
) -> Image.Image:
    """
    Expand image to a square by padding with background color.
    
    This is the exact logic from LLaVA's conversation.py and mm_utils.py.
    It maintains the aspect ratio by padding the shorter dimension.
    
    Args:
        pil_img (PIL.Image.Image): Input image
        background_color (tuple): RGB color for padding
                                  Default (122, 116, 104) is ImageNet mean
    
    Returns:
        PIL.Image.Image: Square image with padding
    """
    width, height = pil_img.size
    if width == height:
        return pil_img
    elif width > height:
        result = Image.new(pil_img.mode, (width, width), background_color)
        result.paste(pil_img, (0, (width - height) // 2))
        return result
    else:
        result = Image.new(pil_img.mode, (height, height), background_color)
        result.paste(pil_img, ((height - width) // 2, 0))
        return result


def resize_and_pad_image(
    image: Image.Image,
    target_resolution: Tuple[int, int]
) -> Image.Image:
    """
    Resize and pad an image to a target resolution while maintaining aspect ratio.
    
    This is the logic from LLaVA's mm_utils.py used for "anyres" processing.
    It resizes the image to fit within the target resolution while maintaining aspect ratio,
    then pads with black to reach the exact target resolution.
    
    Args:
        image (PIL.Image.Image): Input image
        target_resolution (tuple): Target resolution as (width, height)
    
    Returns:
        PIL.Image.Image: Resized and padded image at target resolution
    """
    original_width, original_height = image.size
    target_width, target_height = target_resolution
    
    # Calculate scaling factor to fit image within target resolution
    scale_w = target_width / original_width
    scale_h = target_height / original_height
    
    if scale_w < scale_h:
        new_width = target_width
        new_height = min(math.ceil(original_height * scale_w), target_height)
    else:
        new_height = target_height
        new_width = min(math.ceil(original_width * scale_h), target_width)
    
    # Resize the image
    resized_image = image.resize((new_width, new_height))
    
    # Create new image with target resolution and black background
    new_image = Image.new('RGB', (target_width, target_height), (0, 0, 0))
    
    # Paste resized image in the center
    paste_x = (target_width - new_width) // 2
    paste_y = (target_height - new_height) // 2
    new_image.paste(resized_image, (paste_x, paste_y))
    
    return new_image


# Convenience function for the most common case
def resize_to_336(image: Image.Image, preserve_aspect_ratio: bool = False) -> Image.Image:
    """
    Convenience function to resize an image to 336x336 (CLIP standard size).
    
    Args:
        image (PIL.Image.Image): Input image
        preserve_aspect_ratio (bool): If True, resize and pad with black to preserve aspect ratio.
                                      If False, directly resize (may distort image).
    
    Returns:
        PIL.Image.Image: Image resized to 336x336
    """
    if preserve_aspect_ratio:
        return resize_and_pad_image(image, (336, 336))
    else:
        return resize_image_llava(image, mode="resize", target_size=336)


if __name__ == "__main__":
    import os
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = os.path.join(script_dir, "rs.jpg")
    
    if not os.path.exists(input_path):
        exit(1)
    
    image = Image.open(input_path)
    
    padded_image = resize_image_llava(image, mode="pad", target_size=336, max_len=336, min_len=336)
    padded_image.save(os.path.join(script_dir, "rs_padded_336.jpg"))
    
    resized_image = resize_image_llava(image, mode="resize", target_size=336)
    resized_image.save(os.path.join(script_dir, "rs_resized_336.jpg"))
    
    resize_pad_image = resize_and_pad_image(image, (336, 336))
    resize_pad_image.save(os.path.join(script_dir, "rs_resize_pad_336.jpg"))
    
    convenience_image = resize_to_336(image, preserve_aspect_ratio=False)
    convenience_image.save(os.path.join(script_dir, "rs_convenience_336.jpg"))

