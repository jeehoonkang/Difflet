"""Single-process, four-chip MiniMax-H3 resident over ``furiosa-opt-engine``."""

from __future__ import annotations

import asyncio
import gc
import json
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

from difflet.backends.furiosa.minimax_h3.inputs import EngineTransformerCall
from difflet.platforms.furiosa import RNGD_CHIP_COUNT, RNGD_PE_COUNT

_PIXEL_MEAN = (0.485, 0.456, 0.406)
_PIXEL_STD = (0.229, 0.224, 0.225)
_SAMPLE_RATE = 32_000
_TEXT_HIDDEN_SIZE = 5120
_VIDEO_LATENT_CHANNELS = 24
_AUDIO_LATENT_CHANNELS = 32


@dataclass(frozen=True)
class ResidentRequestResult:
    video: Any
    audio: Any
    sample_rate: int
    seconds: dict[str, float]


class FuriosaMiniMaxH3Resident:
    def __init__(
        self,
        *,
        model_dir: str,
        resolved_source_id: str,
        height: int,
        width: int,
        num_frames: int,
        text_bucket: int,
        log,
        cache_config=None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.resolved_source_id = resolved_source_id
        self.height = int(height)
        self.width = int(width)
        self.num_frames = int(num_frames)
        self.text_bucket = int(text_bucket)
        self._log = log
        # EngineCacheConfig: Difflet's TeaCache mode on the engine's cached call, or None.
        self.cache_config = cache_config
        self.pipeline = None
        self.tokenizer = None
        self.video_stats = None
        self.audio_stats = None
        self.sample_rate = _SAMPLE_RATE
        self.video_decoder_seconds = 0.0

    def load(self) -> None:
        import furiosa_opt_engine as engine
        from transformers import AutoTokenizer

        load_started = time.perf_counter()
        profile = getattr(getattr(engine, "minimax_h3", None), "Pipeline", None)
        if profile is None:
            raise RuntimeError(
                "furiosa-opt-engine lacks MiniMax-H3 pipeline support; install a compatible build"
            )
        self.video_stats = self._load_latent_stats(self.model_dir / "video_vae" / "config.json")
        self.audio_stats = self._load_latent_stats(self.model_dir / "audio_vae" / "config.json")
        audio_config = self._read_config(self.model_dir / "audio_vae" / "config.json")
        self.sample_rate = int(
            audio_config.get("sample_rate", audio_config.get("sampling_rate", _SAMPLE_RATE))
        )
        if self.sample_rate != _SAMPLE_RATE:
            raise ValueError(f"MiniMax-H3 engine checkpoint must use {_SAMPLE_RATE} Hz audio")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_dir / "tokenizer", local_files_only=True
        )
        checkpoint = engine.Checkpoint(self.model_dir)
        load_options = engine.LoadOptions()
        load_options.parse(checkpoint)
        device = engine.Device(
            engine.Placement.visible(range(RNGD_CHIP_COUNT), range(RNGD_PE_COUNT))
        )
        pipeline = load_options.load(checkpoint, device)
        if not isinstance(pipeline, profile):
            raise TypeError(
                f"furiosa-opt-engine loaded {type(pipeline).__name__}, expected MiniMax-H3 Pipeline"
            )
        if self.text_bucket > int(pipeline.max_text_tokens):
            raise ValueError(
                f"Difflet text bucket {self.text_bucket} exceeds engine limit "
                f"{pipeline.max_text_tokens}"
            )
        self.pipeline = pipeline
        from difflet.models.minimax_h3.pipeline import load_minimax_h3_schedulers

        # The scheduler configs sit beside FL2VA at the snapshot root, not inside it.
        self.video_scheduler, self.audio_scheduler = load_minimax_h3_schedulers(
            self.model_dir.parent
        )
        self._log(
            f"opt-engine {version('furiosa-opt-engine')} loaded checkpoint "
            f"{self.resolved_source_id} on {RNGD_CHIP_COUNT} chips ({self.width}x{self.height}, "
            f"{self.num_frames} frames; text bucket {self.text_bucket}; step cache "
            f"{self.cache_config.label if self.cache_config else 'off'}) in "
            f"{time.perf_counter() - load_started:.1f}s"
        )

    def generate(
        self,
        prompt: str,
        *,
        steps: int,
        seed: int,
        scratch_dir: str | Path,
        should_stop=None,
        first_image=None,
        last_image=None,
        num_keyframes: int | None = None,
    ) -> ResidentRequestResult:
        del scratch_dir, num_keyframes
        if first_image is not None or last_image is not None:
            raise ValueError("RNGD MiniMax-H3 currently supports text-to-video only")
        if self.pipeline is None or self.tokenizer is None:
            raise RuntimeError("FuriosaMiniMaxH3Resident.load() must run before generation")

        import torch

        from difflet.models.minimax_h3.pipeline import denoise_minimax_h3_t2va

        seconds: dict[str, float] = {}
        def check(where: str) -> None:
            if should_stop is not None and should_stop():
                raise asyncio.CancelledError(where)

        self.pipeline.transformer.reset_cache()
        try:
            started = time.perf_counter()
            conditioning = self._encode(prompt)
            seconds["text"] = time.perf_counter() - started
            check("after text encoding")
            cache = None
            if self.cache_config is not None:
                from difflet.backends.furiosa.minimax_h3.teacache import EngineCachePolicy

                # The schedule's grid has `steps` points, so the loop makes steps - 1 calls.
                cache = EngineCachePolicy(self.cache_config, num_steps=int(steps) - 1)
            transformer = EngineTransformerCall(
                self.pipeline,
                num_text_tokens=conditioning["num_text_tokens"],
                cache=cache,
            )
            denoise_start = time.perf_counter()
            output = denoise_minimax_h3_t2va(
                transformer,
                encoder_hidden_states=conditioning["encoder_hidden_states"],
                encoder_attention_mask=conditioning["attention_mask"],
                num_text_tokens=conditioning["num_text_tokens"],
                height=self.height,
                width=self.width,
                num_frames=self.num_frames,
                num_inference_steps=int(steps),
                seed=int(seed),
                video_scheduler=self.video_scheduler,
                audio_scheduler=self.audio_scheduler,
                # The engine takes FP32 latents (it is not a BF16 graph like Neuron's); a BF16
                # round trip of the latents every step drifts from the reference trajectory.
                model_dtype=torch.float32,
                step_callback=lambda index: check(f"after denoise step {index + 1}/{steps}"),
            )
            seconds["denoise"] = time.perf_counter() - denoise_start
            seconds["dit_step_mean"] = transformer.mean_step_seconds
            if cache is not None:
                seconds["dit_calls"] = float(transformer.calls)
                seconds["cached_steps"] = float(cache.cached_steps)
            check("after denoising")
            decode_start = time.perf_counter()
            video = self._decode_video(output.video_latents)
            seconds["video_vae"] = time.perf_counter() - decode_start
            decode_start = time.perf_counter()
            audio = self._decode_audio(output.audio_latents)
            seconds["audio_vae"] = time.perf_counter() - decode_start
        finally:
            self.pipeline.transformer.reset_cache()

        self._log("request: " + ", ".join(
            f"{key} {value:.0f}" if key in ("dit_calls", "cached_steps") else f"{key} {value:.2f}s"
            for key, value in seconds.items()))
        return ResidentRequestResult(
            video=video,
            audio=audio,
            sample_rate=self.sample_rate,
            seconds=seconds,
        )

    def shutdown(self) -> None:
        self.pipeline = None
        self.tokenizer = None
        self.video_stats = None
        self.audio_stats = None
        gc.collect()

    def _encode(self, prompt: str) -> dict[str, Any]:
        import numpy as np
        import torch

        tokens = self.tokenizer(
            prompt, add_special_tokens=False, return_tensors="pt"
        )["input_ids"][0]
        count = int(tokens.numel())
        if count < 1:
            raise ValueError("MiniMax-H3 requires at least one prompt token")
        if count > self.text_bucket:
            raise ValueError(
                f"the prompt has {count} tokens; this RNGD profile supports {self.text_bucket}"
            )
        encoded = (
            self.pipeline.text_encoder.prepare(tokens.to(dtype=torch.int64))
            .forward()
            .to_host()
        )
        hidden = torch.from_numpy(np.asarray(encoded)).view(torch.bfloat16)
        if tuple(hidden.shape) != (count, _TEXT_HIDDEN_SIZE):
            raise RuntimeError(
                f"H3 engine text encoder returned unexpected shape {tuple(hidden.shape)}"
            )
        states = torch.zeros((1, self.text_bucket, _TEXT_HIDDEN_SIZE), dtype=torch.bfloat16)
        states[0, :count].copy_(hidden)
        mask = torch.zeros((1, self.text_bucket), dtype=torch.bool)
        mask[0, :count] = True
        return {
            "encoder_hidden_states": states,
            "attention_mask": mask,
            "num_text_tokens": count,
        }

    def _decode_video(self, normalized_latents):
        import torch

        mean, std = self.video_stats
        latents = normalized_latents.float() * std + mean
        decoded = self.pipeline.video_vae.prepare(
            latents.contiguous(), frame_num=self.num_frames
        ).forward().to_host()
        video = torch.from_numpy(decoded)
        if video.ndim == 4:
            video = video.unsqueeze(0)
        expected = (1, 3, self.num_frames, self.height, self.width)
        if tuple(video.shape) != expected:
            raise RuntimeError(
                f"H3 engine video decoder returned {tuple(video.shape)}, expected {expected}"
            )
        pixel_mean = torch.tensor(_PIXEL_MEAN, dtype=torch.float32).view(1, 3, 1, 1, 1)
        pixel_std = torch.tensor(_PIXEL_STD, dtype=torch.float32).view(1, 3, 1, 1, 1)
        return (video.float() * pixel_std + pixel_mean).clamp(0, 1).contiguous()

    def _decode_audio(self, normalized_latents):
        import torch

        mean, std = self.audio_stats
        latents = normalized_latents.float() * std + mean
        decoded = self.pipeline.audio_vae.prepare(latents.contiguous()).forward().to_host()
        audio = torch.from_numpy(decoded)
        if audio.ndim != 3 or audio.shape[:2] != (2, 1):
            raise RuntimeError(
                f"H3 engine audio decoder returned unexpected shape {tuple(audio.shape)}"
            )
        return audio.permute(1, 0, 2).contiguous().clamp(-1, 1)

    @staticmethod
    def _read_config(path: Path) -> dict[str, Any]:
        return json.loads(path.read_text())

    @classmethod
    def _load_latent_stats(cls, path: Path):
        import torch

        config = cls._read_config(path)
        mean = torch.tensor(config["latents_mean"], dtype=torch.float32)
        std = torch.tensor(config["latents_std"], dtype=torch.float32)
        expected_channels = (
            _VIDEO_LATENT_CHANNELS if path.parent.name == "video_vae" else _AUDIO_LATENT_CHANNELS
        )
        if (
            mean.shape != (expected_channels,)
            or std.shape != (expected_channels,)
            or not bool(torch.isfinite(mean).all() and torch.isfinite(std).all())
            or bool((std <= 0).any())
        ):
            raise ValueError(f"MiniMax-H3 VAE latent statistics are invalid in {path}")
        if path.parent.name == "video_vae":
            return mean.view(1, -1, 1, 1, 1), std.view(1, -1, 1, 1, 1)
        return mean.view(1, -1, 1), std.view(1, -1, 1)


__all__ = ["FuriosaMiniMaxH3Resident", "ResidentRequestResult"]
