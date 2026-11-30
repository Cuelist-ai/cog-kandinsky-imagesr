# Kandinsky ImageSR 2.0 for Replicate

One-step diffusion super-resolution by [Kandinsky Lab](https://kandinskylab.ai/en/models/image-super-resolution-2/), packaged with [Cog](https://github.com/replicate/cog) by Cuelist.

- Upscales x2 or x4, or enhances at x1, with a creativity level from 0 (faithful) to 8 (invents more detail).
- `target_long_edge` (e.g. 4096 or 8192) picks the factor for you and resizes the result to fit exactly.
- Output up to 8192 px on the long edge; PNG, JPG or WebP.

Model weights and code: MIT. The bundled VAE comes from FLUX.1-schnell (Apache-2.0).

## Publish

1. On replicate.com, create the model: **public**, hardware **Nvidia H100**.
2. Push this folder to a GitHub repo.
3. In the repo's **Settings > Secrets and variables > Actions**, add the secret `REPLICATE_API_TOKEN` and the variable `REPLICATE_MODEL` (`owner/name` from step 1).
4. **Actions > Push to Replicate > Run workflow.** The first build takes about 20-40 minutes.

## Inputs

| input | default | |
|---|---|---|
| image | | the image to upscale |
| scale | 2 | 1, 2 or 4 (ignored when target_long_edge is set) |
| target_long_edge | 0 | final long edge in px, 0 = use scale |
| creativity | 4 | 0-8 |
| output_format | png | png, jpg, webp |
| output_quality | 95 | jpg/webp quality |
| seed | 0 | |
