import glob, os, sys, time, traceback

# Must be set before torch loads. Cuts fragmentation, which otherwise leaves the decode short.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from diffusers import AutoencoderKLWan, WanPipeline
from diffusers.utils import export_to_video

model, jobs = sys.argv[1], sys.argv[2]
with open(f"{jobs}/worker.pid", "w") as f:
    f.write(str(os.getpid()))
vae = AutoencoderKLWan.from_pretrained(model, subfolder="vae", torch_dtype=torch.float32)
pipe = WanPipeline.from_pretrained(model, vae=vae, torch_dtype=torch.bfloat16)
if torch.cuda.get_device_properties(0).total_memory >= 40 * 2**30:
    pipe.to("cuda")
else:
    # Only the part of the pipeline in use sits on the GPU, so the 5B model and its 11 GB
    # text encoder fit a 24 GB card. Moving parts back and forth makes each step much slower.
    pipe.enable_model_cpu_offload()
# Decoding 121 frames at 1280x704 in one go needs more memory than a 24 GB card has left after
# sampling; in tiles it fits.
pipe.vae.enable_tiling()
open(f"{jobs}/READY", "w").close()

STEPS = 50
while True:
    for prompt_file in sorted(glob.glob(f"{jobs}/*.prompt")):
        job = prompt_file[: -len(".prompt")]

        def progress(_pipe, step, _t, kwargs):
            with open(f"{job}.progress", "w") as f:
                f.write(f"step {step + 1}/{STEPS}")
            return kwargs

        try:
            with open(prompt_file) as f:
                prompt = f.read().strip()
            width, height = 1280, 704
            if os.path.exists(f"{job}.size"):
                with open(f"{job}.size") as f:
                    width, height = (int(n) for n in f.read().strip().split("x"))
            with open(f"{job}.progress", "w") as f:
                f.write("encoding the prompt")
            frames = pipe(
                prompt=prompt,
                height=height,
                width=width,
                num_frames=121,
                num_inference_steps=STEPS,
                guidance_scale=5.0,
                callback_on_step_end=progress,
            ).frames[0]
            with open(f"{job}.progress", "w") as f:
                f.write("writing the video")
            export_to_video(frames, f"{job}.tmp.mp4", fps=24)
            os.rename(f"{job}.tmp.mp4", f"{job}.mp4")
        except Exception:
            with open(f"{job}.error", "w") as f:
                f.write(traceback.format_exc()[-2000:])
        os.remove(prompt_file)
    time.sleep(1)
