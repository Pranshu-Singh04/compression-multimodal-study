"""
Reusable LLaVA model loader
"""
import torch
from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration

def load_llava(model_id="llava-hf/llava-1.5-7b-hf", device="cuda"):
    """Load LLaVA model and processor"""
    processor = LlavaNextProcessor.from_pretrained(model_id)
    model = LlavaNextForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True
    )
    return model, processor

def get_component_info(model):
    """Get parameter info for each component"""
    components = {
        "vision_tower": model.vision_tower,
        "projector": model.multi_modal_projector,
        "language_model": model.language_model
    }
    
    info = {}
    for name, component in components.items():
        params = sum(p.numel() for p in component.parameters())
        info[name] = {
            'parameters': params,
            'size_gb': params * 2 / 1e9  # FP16 = 2 bytes
        }
    
    return info

if __name__ == "__main__":
    print("Loading LLaVA...")
    model, processor = load_llava()
    print("Model loaded!")
    
    info = get_component_info(model)
    for name, stats in info.items():
        print(f"{name}: {stats['parameters']:,} params ({stats['size_gb']:.2f} GB)")