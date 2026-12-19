"""Image transforms shared by training and inference."""


def prepare_qwen_inputs(processor, images):
    """Convert BCHW float RGB images to Qwen patch vectors and grids."""
    inputs = processor.image_processor(images=images * 255.0, return_tensors="pt")
    return inputs["pixel_values"], inputs["image_grid_thw"]
