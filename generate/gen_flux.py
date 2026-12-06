## Generate images from prompts stored in a CSV file using FLUX Model
import os
import argparse
import re
import random

import torch
import pandas as pd
from diffusers import FluxPipeline


def main():
    parser = argparse.ArgumentParser(description="Generate images using FLUX.")

    parser.add_argument("--csv", type=str, default="prompts_nations.csv",
                        help="CSV file containing prompts")
    parser.add_argument("--output", type=str, default="flux_g2.5_i30",
                        help="Output directory")
    parser.add_argument("--model", type=str, default="black-forest-labs/FLUX.1-dev",
                        help="Hugging Face FLUX model")
    parser.add_argument("--steps", type=int, default=30,
                        help="Number of inference steps")
    parser.add_argument("--guidance", type=float, default=2.5,
                        help="Guidance scale")
    parser.add_argument("--seeds", type=int, nargs="+", default=[21, 42, 84, 168],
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

    pipe = FluxPipeline.from_pretrained(
        args.model,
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

            image = pipe(
                prompt=prompt,
                height=args.height,
                width=args.width,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance,
                max_sequence_length=512,
                generator=generator
            ).images[0]

            filename = re.sub(r'[\\/*?:"<>|]', "_", prompt.split(".")[0])

            impth = os.path.join(
                args.output,
                f"{idx}_{filename}_s{seed_value}.jpg"
            )

            image.save(impth)

    print(f"Images saved in: {args.output}")


if __name__ == "__main__":
    main()
