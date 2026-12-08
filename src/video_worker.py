import glob, os, subprocess, sys, time, traceback

# Must be set before torch loads. Cuts fragmentation, which otherwise leaves the decode short.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import imageio_ffmpeg
import torch
from diffusers import AutoencoderKLWan, DiffusionPipeline
from diffusers.utils import export_to_video, load_video

model, jobs = sys.argv[1], sys.argv[2]
with open(f"{jobs}/worker.pid", "w") as f:
    f.write(str(os.getpid()))
vae = AutoencoderKLWan.from_pretrained(model, subfolder="vae", torch_dtype=torch.float32)
# Wan2.2-TI2V-5B loads as WanPipeline, Lucy Edit as LucyEditPipeline (from model_index.json).
pipe = DiffusionPipeline.from_pretrained(model, vae=vae, torch_dtype=torch.bfloat16)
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


def load_input(path):
    """The video to edit as 24 fps frames at the editor's 480p size, portrait or landscape like
    the source, cropped to fill. At most 81 frames, a count of the form 4k+1 the model needs."""
    reader = imageio_ffmpeg.read_frames(path)
    w, h = next(reader)["size"]
    reader.close()
    width, height = (480, 832) if h > w else (832, 480)
    scaled = f"{path}.24fps.tmp.mp4"
    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", path, "-an",
         "-vf", f"fps=24,scale={width}:{height}:force_original_aspect_ratio=increase,"
                f"crop={width}:{height}",
         "-frames:v", "81", scaled],
        check=True,
    )
    frames = load_video(scaled)
    n = (len(frames) - 1) // 4 * 4 + 1
    return frames[:n], width, height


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
            edit = {}
            if os.path.exists(f"{job}.input"):
                video, width, height = load_input(f"{job}.input")
                edit = {"video": video}
            with open(f"{job}.progress", "w") as f:
                f.write("encoding the prompt")
            frames = pipe(
                prompt=prompt,
                height=height,
                width=width,
                num_frames=len(edit["video"]) if edit else 121,
                num_inference_steps=STEPS,
                guidance_scale=5.0,
                callback_on_step_end=progress,
                **edit,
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
