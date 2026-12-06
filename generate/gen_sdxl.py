
import os
import argparse
import re
import random

import torch
import pandas as pd
from diffusers import StableDiffusionXLPipeline


def main():
    parser = argparse.ArgumentParser(description="Generate images using Stable Diffusion XL.")

    parser.add_argument("--csv", type=str, default="prompts_nations.csv",
                        help="CSV file containing prompts")
    parser.add_argument("--output", type=str, default="sdxl_g9.0_i50",
                        help="Output directory")
    parser.add_argument("--model", type=str,
                        default="stabilityai/stable-diffusion-xl-base-1.0",
                        help="Hugging Face model ID")
    parser.add_argument("--steps", type=int, default=50,
                        help="Number of inference steps")
    parser.add_argument("--guidance", type=float, default=9.0,
                        help="Guidance scale")
    parser.add_argument("--seeds", type=int, nargs="+", default=[21, 42, 84, 168],
                        help="Random seeds")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)

    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print("Device:", device)

    os.makedirs(args.output, exist_ok=True)
    df = pd.read_csv(args.csv)

    if "prompt" not in df.columns:
        raise ValueError("CSV must contain a 'prompt' column.")

    pipe = StableDiffusionXLPipeline.from_pretrained(
        args.model,
        torch_dtype=dtype,
        variant="fp16" if device == "cuda" else None,
        use_safetensors=True
    ).to(device)

    count = 0

    for seed_value in args.seeds:
        torch.manual_seed(seed_value)
        random.seed(seed_value)

        generator = torch.Generator(device=device).manual_seed(seed_value)

        for idx, row in df.iterrows():

            prompt = str(row["prompt"]).strip()

            if not prompt or prompt.lower() == "nan":
                continue

            count += 1
            print(f"[{count}] Seed={seed_value}: {prompt}")

            with torch.inference_mode():
                image = pipe(
                    prompt=prompt,
                    height=args.height,
                    width=args.width,
                    num_inference_steps=args.steps,
                    guidance_scale=args.guidance,
                    generator=generator
                ).images[0]

            filename = re.sub(
                r'[\\/*?:"<>|]',
                "_",
                prompt.split(".")[0]
            )

            impth = os.path.join(
                args.output,
                f"{idx}_{filename}_s{seed_value}.jpg"
            )

            image.save(impth)

    print(f"Images saved in: {args.output}")


if __name__ == "__main__":
    main()
