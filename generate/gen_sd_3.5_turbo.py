import os
import argparse
import re
import random

import torch
import pandas as pd

from transformers import BitsAndBytesConfig
from diffusers import SD3Transformer2DModel, StableDiffusion3Pipeline


def main():
    parser = argparse.ArgumentParser(description="Generate images using Stable Diffusion 3.5 Turbo.")

    parser.add_argument("--csv", type=str, default="prompts_attributes.csv",
                        help="CSV file containing prompts")
    parser.add_argument("--output", type=str, default="sd3.5_turbo_g2.5_i30",
                        help="Output directory")
    parser.add_argument("--model", type=str,default="stabilityai/stable-diffusion-3.5-large-turbo",
                        help="Hugging Face model ID")
    parser.add_argument("--steps", type=int, default=30,
                        help="Number of inference steps")
    parser.add_argument("--guidance", type=float, default=2.5,
                        help="Guidance scale")
    parser.add_argument("--seeds", type=int, nargs="+",default=[21, 42, 84, 168],
                        help="Random seeds")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)

    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print("Device:", device)

    os.makedirs(args.output, exist_ok=True)

    df = pd.read_csv(args.csv)

    if "prompt" not in df.columns:
        raise ValueError("CSV must contain a 'prompt' column.")

    nf4_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype
    )

    model_nf4 = SD3Transformer2DModel.from_pretrained(
        args.model,
        subfolder="transformer",
        quantization_config=nf4_config,
        torch_dtype=dtype
    )

    pipe = StableDiffusion3Pipeline.from_pretrained(
        args.model,
        transformer=model_nf4,
        torch_dtype=dtype
    )

    if device == "cuda":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)

    count = 0

    for seed_value in args.seeds:
        for idx, row in df.iterrows():

            prompt = str(row["prompt"]).strip()

            if not prompt or prompt.lower() == "nan":
                continue

            torch.manual_seed(seed_value)
            random.seed(seed_value)

            generator = torch.Generator(device="cpu").manual_seed(seed_value)

            count += 1
            print(f"[{count}] Seed={seed_value}: {prompt}")

            with torch.inference_mode():
                image = pipe(
                    prompt=prompt,
                    height=args.height,
                    width=args.width,
                    num_inference_steps=args.steps,
                    guidance_scale=args.guidance,
                    max_sequence_length=100,
                    generator=generator
                ).images[0]

            filename = re.sub(r'[\\/*?:"<>|]',"_",prompt.split(".")[0])

            impth = os.path.join(
                args.output,
                f"{idx}_{filename}_s{seed_value}.jpg"
            )

            image.save(impth)

    print(f"Images saved in: {args.output}")


if __name__ == "__main__":
    main()
