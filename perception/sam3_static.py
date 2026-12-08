
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from huggingface_hub import hf_hub_download

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image", required=True
    )
    parser.add_argument(
        "--prompt", nargs="+", required=True
    )
    parser.add_argument(
        "--threshold", type=float, default=0.3
    )
    parser.add_argument(
        "--output", default="results"
    )

    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 1. Initialize SAM3
    # --------------------------------------------------

    assert torch.cuda.is_available(), "CUDA unavailable"

    checkpoint = hf_hub_download(
        repo_id="facebook/sam3",
        filename="sam3.pt",
        local_files_only=True
    )

    print("Loading SAM3...")

    model = build_sam3_image_model(
        checkpoint_path=checkpoint,
        load_from_HF=False,
        device="cuda",
        eval_mode=True
    )

    processor = Sam3Processor(
        model,
        confidence_threshold=args.threshold
    )

    # --------------------------------------------------
    # 2. Load image
    # --------------------------------------------------

    image = Image.open(args.image).convert("RGB")
    image_array = np.array(image)

    print("Image size:", image.size)

    colors = [
        (255, 60, 60),
        (60, 255, 60),
        (60, 120, 255),
        (255, 200, 60)
    ]

    # --------------------------------------------------
    # 3. Run inference
    # --------------------------------------------------

    with torch.inference_mode(), torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16
    ):
        torch.cuda.synchronize()
        start = time.perf_counter()

        state = processor.set_image(image)

        torch.cuda.synchronize()

        print(
            f"Image encoding: "
            f"{time.perf_counter() - start:.3f} s"
        )

        for prompt in args.prompt:

            torch.cuda.synchronize()
            start = time.perf_counter()

            output = processor.set_text_prompt(
                state=state,
                prompt=prompt
            )

            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start

            masks = output["masks"].detach().cpu().numpy()
            boxes = output["boxes"].detach().cpu().numpy()
            scores = output["scores"].detach().float().cpu().numpy()

            print(f"\nPrompt: {prompt}")
            print(f"Inference time: {elapsed:.3f} s")
            print(f"Objects detected: {len(scores)}")
            print(f"Mask shape: {masks.shape}")

            overlay = image_array.copy()
            detections = []

            name = prompt.replace(" ", "_")

            for i, (mask, box, score) in enumerate(
                zip(masks, boxes, scores)
            ):
                mask = np.squeeze(mask) > 0.5

                if mask.shape != image_array.shape[:2]:
                    raise ValueError(
                        f"Unexpected mask shape: {mask.shape}"
                    )

                color = np.array(
                    colors[i % len(colors)]
                )

                overlay[mask] = (
                    0.5 * overlay[mask] + 0.5 * color
                ).astype(np.uint8)

                x1, y1, x2, y2 = map(float, box)

                detections.append(
                    (x1, y1, x2, y2, float(score))
                )

                print(
                    f"  Object {i}: "
                    f"score={score:.3f}, "
                    f"pixels={mask.sum()}"
                )

                # Save binary mask
                mask_image = Image.fromarray(
                    mask.astype(np.uint8) * 255
                )

                mask_image.save(
                    output_dir / f"{name}_mask_{i}.png"
                )

            # Draw bounding boxes
            result = Image.fromarray(overlay)
            draw = ImageDraw.Draw(result)

            for i, (x1, y1, x2, y2, score) in enumerate(
                detections
            ):
                color = colors[i % len(colors)]

                draw.rectangle(
                    (x1, y1, x2, y2),
                    outline=color,
                    width=3
                )

                draw.text(
                    (x1, max(0, y1 - 15)),
                    f"{prompt}: {score:.2f}",
                    fill=color
                )

            result.save(
                output_dir / f"{name}_overlay.png"
            )

            np.savez_compressed(
                output_dir / f"{name}_detections.npz",
                masks=masks,
                boxes=boxes,
                scores=scores
            )

    print("\nInference complete.")
    print("Results:", output_dir.resolve())


if __name__ == "__main__":
    main()

