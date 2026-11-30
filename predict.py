"""Kandinsky ImageSR 2.0: one-step diffusion super-resolution, x1 / x2 / x4.

Packaged for Replicate by Cuelist. Model and code by Kandinsky Lab (MIT);
the bundled VAE comes from FLUX.1-schnell (Apache-2.0).

Two ways to ask for a size:
  - scale: x2 or x4 (or x1 to enhance at the same size), or
  - target_long_edge: the final long edge in pixels (e.g. 4096 or 8192).
    The model picks x1, x2 or x4 to get there and the result is resized
    to fit exactly. This is what Cuelist uses ("upscale to 4K").
Outputs are capped at 8192 px on the long edge, like the official demo.
"""

from __future__ import annotations

import random
import tempfile
import time
from pathlib import Path as FsPath

import numpy as np
import torch
from cog import BasePredictor, Input, Path
from PIL import Image

MODEL_DIR = "/weights/kandinsky-imagesr"
MAX_OUTPUT_SIDE = 8192


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Predictor(BasePredictor):
    def setup(self) -> None:
        from kandinsky_image_sr import KandinskyImageSRPipeline

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        started = time.perf_counter()
        self.pipe = KandinskyImageSRPipeline.from_pretrained(MODEL_DIR, dtype=torch.bfloat16).to("cuda")
        print(f"[setup] pipeline loaded in {time.perf_counter() - started:.1f}s")
        # One tiny pass so the first real request does not pay for CUDA
        # kernel selection.
        with torch.inference_mode():
            self.pipe(Image.new("RGB", (256, 256), (128, 128, 128)), upscale_factor=2)
        print(f"[setup] ready in {time.perf_counter() - started:.1f}s")

    def predict(
        self,
        image: Path = Input(description="Image to upscale."),
        scale: int = Input(
            description="Upscale factor. 1 enhances the image at its own size. Ignored when target_long_edge is set.",
            choices=[1, 2, 4],
            default=2,
        ),
        target_long_edge: int = Input(
            description="Final long edge in pixels (e.g. 4096 or 8192). 0 = use scale. The model picks x1, x2 or x4 and the result is resized to fit.",
            default=0,
            ge=0,
            le=MAX_OUTPUT_SIDE,
        ),
        creativity: int = Input(
            description="0 stays faithful to the input, 8 invents more detail. 4 is the calibrated default.",
            default=4,
            ge=0,
            le=8,
        ),
        output_format: str = Input(description="Output file format.", choices=["png", "jpg", "webp"], default="png"),
        output_quality: int = Input(description="Quality for jpg and webp.", default=95, ge=50, le=100),
        seed: int = Input(description="Random seed.", default=0),
    ) -> Path:
        from kandinsky_image_sr.image_processor import to_srgb
        from kandinsky_image_sr.png import save_png

        _seed_everything(seed)
        with Image.open(str(image)) as opened:
            img = to_srgb(opened)
        w, h = img.size
        long_in = max(w, h)

        def shrink_to(im: Image.Image, long_side: int) -> Image.Image:
            iw, ih = im.size
            if max(iw, ih) <= long_side:
                return im
            r = long_side / max(iw, ih)
            return im.resize((max(1, round(iw * r)), max(1, round(ih * r))), Image.Resampling.LANCZOS)

        def run(im: Image.Image, factor: int, level: int) -> Image.Image:
            started = time.perf_counter()
            with torch.inference_mode():
                res = self.pipe(im, upscale_factor=factor, creativity=int(level)).images[0]
            print(f"[predict] x{factor} {im.size[0]}x{im.size[1]} -> {res.size[0]}x{res.size[1]} in {time.perf_counter() - started:.2f}s")
            return res

        if target_long_edge > 0:
            final_long = target_long_edge
            if long_in >= final_long:
                # Already big enough: enhance at the target size.
                out = run(shrink_to(img, final_long), 1, creativity)
            else:
                # The smallest factor that reaches the target, with the
                # input first brought to exactly target / factor, so the
                # model never computes pixels that are thrown away (3000
                # px to 4K runs as 2048 x2, not 6000 then shrink). A
                # small source gets a second pass (512 px to 8K: x4,
                # then x4) instead of a long resize at the end.
                # Within 10% of the target, a final resize is cleaner than
                # another pass. The second pass runs two creativity
                # levels lower, so invented detail does not compound.
                out = img
                for n in range(2):
                    cur = max(out.size)
                    if cur >= final_long * 0.9:
                        break
                    factor = next((f for f in (2, 4) if cur * f >= final_long), 4)
                    out = run(shrink_to(out, final_long // factor), factor, creativity if n == 0 else max(0, creativity - 2))
        else:
            factor = int(scale)
            final_long = min(MAX_OUTPUT_SIDE, long_in * factor)
            out = run(shrink_to(img, final_long // factor), factor, creativity)

        # Land on the exact size asked for.
        ow, oh = out.size
        if max(ow, oh) != final_long:
            r = final_long / max(ow, oh)
            out = out.resize((max(1, round(ow * r)), max(1, round(oh * r))), Image.Resampling.LANCZOS)

        out_dir = FsPath(tempfile.mkdtemp())
        if output_format == "png":
            path = out_dir / "output.png"
            save_png(out, path)
        elif output_format == "jpg":
            path = out_dir / "output.jpg"
            out.convert("RGB").save(path, format="JPEG", quality=output_quality, subsampling=0, optimize=True)
        else:
            path = out_dir / "output.webp"
            out.save(path, format="WEBP", quality=output_quality, method=4)
        return Path(path)
