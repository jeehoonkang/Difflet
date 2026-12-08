"""Map Difflet's positional H3 DiT call to the opt-engine transformer contract."""

from __future__ import annotations

import time


class EngineTransformerCall:
    def __init__(self, pipeline, *, num_text_tokens: int, cache=None) -> None:
        self.pipeline = pipeline
        self.num_text_tokens = int(num_text_tokens)
        # An EngineCachePolicy selects the engine's cached call; None runs every block.
        self.cache = cache
        self.calls = 0
        self.total_seconds = 0.0

    @property
    def mean_step_seconds(self) -> float:
        return self.total_seconds / self.calls if self.calls else 0.0

    def __call__(self, *args):
        import numpy as np
        import torch

        import furiosa_opt_engine as engine

        if len(args) not in (12, 13):
            raise TypeError(
                f"Difflet H3 transformer supplied {len(args)} operands; expected 12 or 13"
            )
        (
            video,
            audio,
            prompt,
            timestep,
            timestep_indices,
            token_tags,
            positions,
            video_rows,
            audio_rows,
            text_rows,
            _encoder_attention_mask,
            attention_mask,
            *modulation,
        ) = args
        if modulation:
            raise ValueError(
                "opt-engine computes H3 modulation on RNGD; external tables unsupported"
            )
        if video.ndim != 3 or audio.ndim != 3 or prompt.ndim != 3:
            raise ValueError("Difflet H3 video, audio, and prompt inputs must be batched tensors")
        if video.shape[0] != 1 or audio.shape[0] != 1 or prompt.shape[0] != 1:
            raise ValueError("RNGD MiniMax-H3 currently supports one request per worker")
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError("Difflet H3 positions must have shape (sequence, 3)")
        sequence = int(positions.shape[0])
        if token_tags.shape != (sequence,) or timestep_indices.shape != (sequence,):
            raise ValueError("Difflet H3 operands disagree on packed sequence length")

        video_indices = [int(value) for value in video_rows.tolist()]
        audio_indices = [int(value) for value in audio_rows.tolist()]
        text_indices = [int(value) for value in text_rows.tolist()]
        live_rows = self.num_text_tokens + len(audio_indices) + len(video_indices)
        if (
            _encoder_attention_mask.shape != (1, prompt.shape[1])
            or self.num_text_tokens < 1
            or self.num_text_tokens > prompt.shape[1]
            or int(_encoder_attention_mask.sum().item()) != self.num_text_tokens
            or not bool(_encoder_attention_mask[0, : self.num_text_tokens].all())
            or bool(_encoder_attention_mask[0, self.num_text_tokens :].any())
            or len(text_indices) != prompt.shape[1]
            or text_indices[: self.num_text_tokens] != list(range(self.num_text_tokens))
            or attention_mask.shape != (1, sequence)
            or int(attention_mask.sum().item()) != live_rows
            or not bool(attention_mask[0, :live_rows].all())
            or bool(attention_mask[0, live_rows:].any())
        ):
            raise ValueError("Difflet H3 masks and text rows must match the live packed prefix")
        if not video_indices or not audio_indices or not text_indices:
            raise ValueError("H3 engine call requires nonempty text, video, and audio rows")
        if any(
            index < 0 or index >= sequence
            for rows in (video_indices, audio_indices, text_indices)
            for index in rows
        ):
            raise ValueError("H3 row indices lie outside the packed sequence")
        if len(video_indices) != video.shape[1] or len(audio_indices) != audio.shape[1]:
            raise ValueError("Difflet H3 modality tensors and row indices have different lengths")

        slots = timestep.flatten()
        indices = timestep_indices.flatten()
        video_slot = int(indices[video_indices[0]].item())
        audio_slot = int(indices[audio_indices[0]].item())
        if (
            video_slot < 0
            or video_slot >= slots.numel()
            or audio_slot < 0
            or audio_slot >= slots.numel()
            or any(
                int(indices[index].item()) != video_slot
                for index in text_indices[: self.num_text_tokens]
            )
            or any(int(indices[index].item()) != video_slot for index in video_indices)
            or any(int(indices[index].item()) != audio_slot for index in audio_indices)
        ):
            raise ValueError("H3 timestep indices must select one schedule slot per modality")
        times = (float(slots[video_slot].item()), float(slots[audio_slot].item()))
        started = time.perf_counter()
        prompt_rows = (
            prompt[0, : self.num_text_tokens].to(device="cpu", dtype=torch.bfloat16).contiguous()
        )
        # Difflet carries compact modality rows; opt-engine consumes packed sequence buffers.
        video_rows_tensor = torch.zeros((sequence, video.shape[2]), dtype=torch.float32)
        video_rows_tensor[video_indices] = video[0].to(device="cpu", dtype=torch.float32)
        audio_rows_tensor = torch.zeros((sequence, audio.shape[2]), dtype=torch.float32)
        audio_rows_tensor[audio_indices] = audio[0].to(device="cpu", dtype=torch.float32)
        position_tensor = positions.to(device="cpu", dtype=torch.float64).contiguous()
        prepared = self.pipeline.transformer.prepare(
            prompt=engine.HostTensor.from_dlpack(prompt_rows),
            video=engine.HostTensor.from_dlpack(video_rows_tensor),
            audio=engine.HostTensor.from_dlpack(audio_rows_tensor),
            positions=engine.HostTensor.from_dlpack(position_tensor),
            times=times,
            text_rows=text_indices[: self.num_text_tokens],
            audio_rows=audio_indices,
            video_rows=video_indices,
            selected_video=video_indices,
            bounds=[0, live_rows, sequence],
            video_mask=[True] * len(video_indices),
            audio_mask=[True] * len(audio_indices),
        )
        if self.cache is None:
            result = prepared.forward()
        else:
            result = prepared.forward_cached(self.cache.decide)
        video_output, audio_output = result.to_host()
        self.calls += 1
        self.total_seconds += time.perf_counter() - started
        video_tensor = torch.from_numpy(np.asarray(video_output)).unsqueeze(0)
        audio_tensor = torch.from_numpy(np.asarray(audio_output)).unsqueeze(0)
        if self.cache is not None:
            self.cache.record(video_tensor)
        return video_tensor, audio_tensor


__all__ = ["EngineTransformerCall"]
