
import torch
from diffusers import ControlNetModel, StableDiffusionControlNetPipeline
from diffusers.utils import load_image
import subprocess, sys

subprocess.run(
    [sys.executable, "-m", "pip", "install", "--quiet", "--upgrade", "numpy<2"],
    check=True,
)

# After fixing NumPy, we can safely import torch + diffusers
import numpy
print("Active NumPy version:", numpy.__version__)

import torch
from diffusers import ControlNetModel, StableDiffusionControlNetPipeline
from cog import BasePredictor, Input, Path
from PIL import Image
import tempfile

class Predictor(BasePredictor):
    def setup(self):
        controlnet_id = "lllyasviel/control_v11p_sd15_scribble"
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
