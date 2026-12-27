# LibreDub

Open-source multi-speaker video dubbing, voice cloning, lip-sync, and DaVinci Resolve / Premiere Pro timeline export. Runs on a single 16 GB+ NVIDIA GPU (RTX 30-series or newer).

See all demos and comparisons [here](https://hectorrguez.github.io/libredub/).

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg" />
    <img alt="Cost per minute of dubbed and lip-synced video on a linear $0 to $4 scale: ElevenLabs Native Lipsync $3.80/min, HeyGen Precision $1.50/min, Rask AI Creator Pro $0.99/min, HeyGen Speed $0.81/min, LibreDub ~$0.06/min warm GPU runtime on Vast.ai." src="assets/benchmarks-light.svg" width="100%" />
  </picture>
</p>

https://github.com/user-attachments/assets/79452ec2-3fb3-49bc-a201-3ef7d15e019f

## Quickstart

### With a coding agent

Paste this into **Claude Code**, **Codex**, **Antigravity**, or **Cursor**. Your agent reads [`AGENTS.md`](AGENTS.md), starts the Docker GPU worker locally or on Vast.ai, and runs each stage:

```text
Clone https://github.com/HectorRguez/libredub, read AGENTS.md, and dub film.mp4 into Spanish.
```

> [!WARNING]
> For the orchestration, models with native audio processing work best. They can hear the tone, pauses and laughs of the original and direct the new voices to match. Models without it work from a transcript and still frames, so the dub can lose some of that expression.

Ask your agent to include a **DaVinci Resolve / Premiere Pro timeline** if you want an editable project (`timeline.otioz`, `timeline.otio`, or FCP7 XML) with the untouched original video on V1, per-shot lip-sync overlays on V2, and separate music/SFX and per-speaker dialogue tracks.

### Manual use (without a coding agent)

Start the GPU container and open `http://127.0.0.1:8080` in a browser:

```bash
docker run -d --rm --name libredub-worker --gpus all \
  -p 127.0.0.1:8080:8080 \
  -v "$HOME/.cache/libredub/models:/models" \
  ghcr.io/hectorrguez/libredub:latest
```

1. **Upload the video.** LibreDub writes down what is said, and when.
2. **Type the translation** next to each line and choose who speaks it. You write the translation yourself: LibreDub does not translate.
3. **Make the voices** and listen to them with the video. Lines that are too long or too short for the original are marked.
4. **Pick the unclear faces.** LibreDub matches most speakers to their faces itself, and asks only about the ones it is unsure of.
5. **Render** and download the video.

With a rented GPU, the SSH tunnel in [`AGENTS.md`](AGENTS.md) gives you the same address.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/worker-page-still.webp" />
  <img src="assets/worker-page.webp" width="100%" alt="The worker page: a person types the Spanish translation under two English lines, and then clicks the face of a speaker that LibreDub was unsure of" />
</picture>

<sub><a href="https://hectorrguez.github.io/libredub/#faces">Try the face step on the website</a> and see what a right and a wrong pick do to the dub. Shots from <a href="https://mango.blender.org">Tears of Steel</a>, (CC) Blender Foundation.</sub>

The page uses the same HTTP API as the agents. See [`AGENTS.md`](AGENTS.md) for its endpoints, the WebVTT script format (`dub_script.vtt`), and the Vast.ai setup.

## Architecture

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg" />
    <img alt="4-stage LibreDub pipeline on one 16 GB+ NVIDIA GPU: Prepare (4.4 GiB), Direct (coding agent or manual WebVTT, 0 GiB), Voice (OpenVoice v2 and Drama 3, 13.7 to 25.0 GiB), Lip-Sync and Export (TBDub and Wan2.2, 8.9 to 18.9 GiB)." src="assets/architecture-light.svg" width="100%" />
  </picture>
</p>

Memory usage and model offloading adjust automatically to your GPU (measured end-to-end on the 28 s *Tears of Steel* clip):

| GPU | Peak VRAM | 28 s clip runtime |
|---|---:|---:|
| RTX 5090 (32 GB) | 24.98 GiB | 2m 55s |
| RTX 4090 / L4 (24 GB) | 20.70 GiB | ~4m 43s |
| RTX 3090 (24 GB) | 20.75 GiB | ~6m 36s |
| RTX 5060 Ti (16 GB) | 13.70 GiB | ~7m 52s |

See [TECHNICAL_NOTES.md](TECHNICAL_NOTES.md) for voice cloning, lip-sync optimization, and detailed timing breakdowns.

### Stack

| Stage | Components |
|---|---|
| **Audio separation & transcription** | [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator), [Resemble-Enhance](https://huggingface.co/ResembleAI/resemble-enhance), optional [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) |
| **Face tracking** | [RetinaFace-PyTorch](https://github.com/yakhyo/retinaface-pytorch), [OC-SORT](https://github.com/noahcao/OC_SORT), [Light-ASD](https://github.com/Junhua-Liao/Light-ASD) |
| **Direction** | Standard WebVTT (`dub_script.vtt`), authored in the browser or via [`AGENTS.md`](AGENTS.md) |
| **Voice cloning & synthesis** | [OpenVoiceV2](https://huggingface.co/myshell-ai/OpenVoiceV2) ([code](https://github.com/myshell-ai/OpenVoice)), [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) ([GGUF](https://huggingface.co/Jmica/Drama-3-GGUF) via [audio.cpp](https://github.com/0xShug0/audio.cpp)) |
| **Lip-sync** | [TBDub](https://github.com/TaoLiveAIGC/TBDub) ([weights](https://huggingface.co/TaoLiveAIGC/TBDub)), [Wan2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B), [HuBERT](https://huggingface.co/facebook/hubert-large-ll60k), [SageAttention 2++](https://github.com/thu-ml/SageAttention) |

## License & Attribution

**Built with Fish Audio.**

Code in this repository is licensed under the MIT License ([LICENSE](LICENSE)). Downloaded model weights keep their own upstream licenses. [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) is free for commercial use under $500k annual revenue (including agencies delivering finished dubs to clients), with a separate license required above that threshold or for hosted self-serve services. Only clone the voice of an identifiable person with their consent or another legal right.
