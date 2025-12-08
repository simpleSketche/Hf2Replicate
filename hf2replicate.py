import requests
import os
import sys

HF_API = "https://huggingface.co/api/models/"

# -----------------------------------------------------
# Utility functions
# -----------------------------------------------------

def guess_python_version(libs):
    if "diffusers" in libs:
        return "3.10"
    return "3.9"

def guess_torch_version():
    return "2.1.0"

def extract_libs_from_tags(tags):
    libs = set()
    if "diffusers" in tags:
        libs.add("diffusers")
        libs.add("transformers")
        libs.add("accelerate")
        libs.add("safetensors")
    if "transformers" in tags:
        libs.add("transformers")
    return libs

# -----------------------------------------------------
# Templates
# -----------------------------------------------------

def template_controlnet_predict(model_id):
    return f"""
import torch
from diffusers import ControlNetModel, StableDiffusionControlNetPipeline
from diffusers.utils import load_image
from cog import BasePredictor, Input, Path
from PIL import Image
import tempfile

class Predictor(BasePredictor):
    def setup(self):
        controlnet_id = "{model_id}"
        sd15_id = "runwayml/stable-diffusion-v1-5"

        self.controlnet = ControlNetModel.from_pretrained(
            controlnet_id,
            torch_dtype=torch.float16,
            use_safetensors=True
        )

        self.pipe = StableDiffusionControlNetPipeline.from_pretrained(
            sd15_id,
            controlnet=self.controlnet,
            torch_dtype=torch.float16,
            safety_checker=None
        ).to("cuda")

        self.pipe.enable_xformers_memory_efficient_attention()

    def predict(
        self,
        prompt: str = Input(description="Text prompt"),
        scribble: Path = Input(description="Scribble image (black/white)"),
        num_steps: int = Input(default=20, ge=1, le=50),
        guidance: float = Input(default=8.0, ge=1.0, le=20.0),
    ) -> Path:

        control_image = load_image(str(scribble)).convert("RGB")

        result = self.pipe(
            prompt,
            image=control_image,
            num_inference_steps=num_steps,
            guidance_scale=guidance,
        )

        img = result.images[0]

        out_path = Path(tempfile.mktemp(suffix=".png"))
        img.save(out_path)
        return out_path
"""

def template_diffusers_predict(model_id):
    return f"""
import torch
from diffusers import DiffusionPipeline
from cog import BasePredictor, Input, Path
import tempfile

class Predictor(BasePredictor):
    def setup(self):
        self.pipe = DiffusionPipeline.from_pretrained(
            "{model_id}",
            torch_dtype=torch.float16
        ).to("cuda")

    def predict(
        self,
        prompt: str = Input(description="Prompt text"),
        steps: int = Input(default=20, ge=1, le=100)
    ) -> Path:

        result = self.pipe(prompt, num_inference_steps=steps)
        img = result.images[0]

        out_path = Path(tempfile.mktemp(suffix=".png"))
        img.save(out_path)
        return out_path
"""

def template_transformer_predict(model_id):
    return f"""
from cog import BasePredictor, Input
from transformers import AutoTokenizer, AutoModel
import torch

class Predictor(BasePredictor):
    def setup(self):
        self.tokenizer = AutoTokenizer.from_pretrained("{model_id}")
        self.model = AutoModel.from_pretrained("{model_id}").to("cuda")

    def predict(
        self,
        prompt: str = Input(description="Text prompt")
    ):
        inputs = self.tokenizer(prompt, return_tensors="pt").to("cuda")
        out = self.model(**inputs)
        return str(out)
"""

# -----------------------------------------------------
# Main logic
# -----------------------------------------------------

def main(model_id):
    print(f"Fetching Hugging Face model metadata: {model_id}")
    info = requests.get(HF_API + model_id).json()

    if "error" in info:
        print("Model not found.")
        return

    tags = info.get("tags", [])
    libs = extract_libs_from_tags(tags)

    # Detect model type
    if "controlnet" in tags or "scribble" in tags:
        model_type = "controlnet"
    elif "diffusers" in tags:
        model_type = "diffusers"
    else:
        model_type = "transformer"

    print(f"Detected model type: {model_type}")

    python_version = guess_python_version(libs)
    torch_version = guess_torch_version()

    # Output folder
    folder = model_id.replace("/", "-")
    os.makedirs(folder, exist_ok=True)

    # -----------------------------------------------------
    # Write cog.yaml
    # -----------------------------------------------------
    cog_yaml = f"""
build:
  python_version: "{python_version}"
  gpu: true
  python_packages:
    - torch=={torch_version}
    - torchvision
    - {"\n    - ".join(libs) if libs else "# no extra libs detected"}

predict: "predict.py:Predictor"
"""
    with open(f"{folder}/cog.yaml", "w") as f:
        f.write(cog_yaml)

    # -----------------------------------------------------
    # Write predict.py (template selection)
    # -----------------------------------------------------
    if model_type == "controlnet":
        predict_py = template_controlnet_predict(model_id)
    elif model_type == "diffusers":
        predict_py = template_diffusers_predict(model_id)
    else:
        predict_py = template_transformer_predict(model_id)

    with open(f"{folder}/predict.py", "w") as f:
        f.write(predict_py)

    print("\nGenerated Replicate-ready files:")
    print(f"- {folder}/cog.yaml")
    print(f"- {folder}/predict.py")
    print("\nNext steps:")
    print(f"  cd {folder} && replicate deploy")

# -----------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python hf2replicate.py <model_id>")
        sys.exit(1)

    main(sys.argv[1])
