"""Model loading and transcription — pure ML, no UI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch
from transformers import (
    AutoConfig,
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    AutoTokenizer,
    PreTrainedConfig,
)

from .audio import TARGET_SR

if TYPE_CHECKING:
    from transformers import (
        CohereAsrForConditionalGeneration,
        CohereAsrV2ForConditionalGeneration,
    )

    type CohereModel = (
        CohereAsrForConditionalGeneration | CohereAsrV2ForConditionalGeneration
    )


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    n_chunks: int
    alignment: dict | None = None


def load_model(
    model_id: str,
    device: str,
    dtype: torch.dtype,
    *,
    config: PreTrainedConfig | None = None,
) -> tuple[Any, CohereModel]:
    """Load the native Transformers implementation for either Cohere ASR generation."""
    if config is None:
        config = AutoConfig.from_pretrained(model_id)
    processor_kwargs = {}
    if config.model_type == "cohere_asr_v2":
        # The alignment subfolder has no config.json. Without the root config,
        # offline Transformers can silently substitute the transcription tokenizer.
        processor_kwargs["alignment_tokenizer"] = AutoTokenizer.from_pretrained(
            model_id, subfolder="alignment_tokenizer", config=config
        )
    processor = AutoProcessor.from_pretrained(
        model_id, config=config, **processor_kwargs
    )
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id,
        config=config,
        device_map=device,
        dtype=dtype,
        # Avoid a separate Hub kernel download on GPU, including in offline mode.
        use_kernels=False,
    )
    model.eval()
    return processor, model


@torch.inference_mode()
def transcribe(
    processor: Any,
    model: CohereModel,
    audio: np.ndarray,
    *,
    language: str | None,
    punctuation: bool = True,
    transcript_mode: Literal["verbatim", "clean"] = "verbatim",
    word_timestamps: bool = False,
    max_new_tokens: int = 440,
    temperature: float | None = None,
    sampling_rate: int = TARGET_SR,
) -> TranscriptionResult:
    """Transcribe one recording, reassembling the processor's chunks in order."""
    is_v2 = model.config.model_type == "cohere_asr_v2"
    if is_v2:
        inputs = processor.apply_transcription_request(
            audio, language=language, transcript_mode=transcript_mode
        )
    else:
        inputs = processor(
            audio=audio,
            sampling_rate=sampling_rate,
            return_tensors="pt",
            language=language,
            punctuation=punctuation,
        )
    audio_chunk_index = inputs["audio_chunk_index"]
    n_chunks = len(audio_chunk_index)
    inputs = inputs.to(model.device, dtype=model.dtype)

    # Override the checkpoint's total length limit with the per-chunk token cap.
    gen_kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens, "max_length": None}
    if temperature is not None and temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=temperature)
    if word_timestamps:
        gen_kwargs["return_alignment_logits"] = True
    outputs = model.generate(**inputs, **gen_kwargs)

    if word_timestamps:
        # Align each chunk before joining so word times include the chunk offsets.
        texts = processor.decode(outputs.sequences, skip_special_tokens=True)
        alignment = processor.align_word_timestamps(
            texts,
            outputs.alignment_logits,
            inputs["attention_mask"],
            language=language,
            audio_chunk_index=audio_chunk_index,
        )[0]
        return TranscriptionResult(alignment["text"], n_chunks, alignment)

    decoded = processor.decode(
        outputs,
        skip_special_tokens=True,
        audio_chunk_index=audio_chunk_index,
        **({} if is_v2 else {"language": language}),
    )
    return TranscriptionResult(decoded[0], n_chunks)
