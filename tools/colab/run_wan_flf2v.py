import gc
import os
import subprocess
import sys
import time

t0 = time.time()
print("=== 1. Hardware & RAM Check ===", flush=True)
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv"], check=False)
subprocess.run(["free", "-h"], check=False)

print("=== 2. Installing diffusers + bitsandbytes + ftfy + imageio-ffmpeg ===", flush=True)
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q", "--upgrade",
    "diffusers>=0.33.0", "transformers>=4.49.0", "accelerate", "bitsandbytes", "ftfy", "imageio", "imageio-ffmpeg"
])

import torch
from PIL import Image
from diffusers import (
    AutoencoderKLWan,
    BitsAndBytesConfig as DiffusersBnBConfig,
    WanImageToVideoPipeline,
    WanTransformer3DModel,
)
from diffusers.utils import export_to_video
from transformers import (
    BitsAndBytesConfig as TransformersBnBConfig,
    CLIPVisionModel,
    UMT5EncoderModel,
)

model_id = "Wan-AI/Wan2.1-FLF2V-14B-720P-diffusers"
print(f"=== 3. Loading {model_id} in 4-bit NF4 (low RAM/VRAM) ({time.time()-t0:.1f}s) ===", flush=True)

t_bnb = TransformersBnBConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)
d_bnb = DiffusersBnBConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)

text_encoder = UMT5EncoderModel.from_pretrained(
    model_id, subfolder="text_encoder", quantization_config=t_bnb, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
)
print(f"Loaded text_encoder (NF4) at {time.time()-t0:.1f}s", flush=True)

transformer = WanTransformer3DModel.from_pretrained(
    model_id, subfolder="transformer", quantization_config=d_bnb, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
)
print(f"Loaded transformer (NF4) at {time.time()-t0:.1f}s", flush=True)

image_encoder = CLIPVisionModel.from_pretrained(
    model_id, subfolder="image_encoder", torch_dtype=torch.float32, low_cpu_mem_usage=True
)
vae = AutoencoderKLWan.from_pretrained(
    model_id, subfolder="vae", torch_dtype=torch.float32, low_cpu_mem_usage=True
)

pipe = WanImageToVideoPipeline.from_pretrained(
    model_id,
    text_encoder=text_encoder,
    transformer=transformer,
    vae=vae,
    image_encoder=image_encoder,
    torch_dtype=torch.bfloat16,
)
if hasattr(pipe.vae, "enable_tiling"):
    pipe.vae.enable_tiling()
pipe.enable_model_cpu_offload()
gc.collect()
torch.cuda.empty_cache()

W, H = 832, 480
first_frame = Image.open("/content/start.jpg").convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
last_frame = Image.open("/content/end.jpg").convert("RGB").resize((W, H), Image.Resampling.LANCZOS)

prompt = (
    "Architectural real-estate interior photography, smooth steady forward dolly-in camera "
    "gliding slowly from the living room doorway entrance into the center of the modern cream and "
    "natural oak living room and gently panning slightly right toward the curved ivory boucle sofa "
    "and floor-to-ceiling panoramic window. Rigid static furniture, stable walls and window mullions, "
    "consistent oak herringbone parquet floor, soft natural morning daylight, zero warping, cinematic gimbal stability."
)
negative_prompt = (
    "warping, morphing, flickering, melting walls, shifting furniture, extra legs, distorted windows, "
    "camera shake, blurry, low quality, CGI plastic look, text, watermark, people"
)

print(f"=== 4. Generating 4s {W}x{H} FLF2V (65 frames, 28 steps) ({time.time()-t0:.1f}s) ===", flush=True)
gen = torch.Generator(device="cuda").manual_seed(42)
output = pipe(
    image=first_frame,
    last_image=last_frame,
    prompt=prompt,
    negative_prompt=negative_prompt,
    height=H,
    width=W,
    num_frames=65,
    num_inference_steps=28,
    guidance_scale=5.0,
    generator=gen,
).frames[0]

out_mp4 = "/content/hexi_living_flf2v.mp4"
export_to_video(output, out_mp4, fps=16)
size_mb = os.path.getsize(out_mp4) / (1024 * 1024)
print(f"=== 5. DONE! Saved {out_mp4} ({size_mb:.2f} MB) in {time.time()-t0:.1f}s ===", flush=True)
