"""Typer entrypoint that orchestrates the local Cohere Transcribe pipeline."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Annotated, Literal, Optional

import av
import typer

from .audio import TARGET_SR, decode_audio
from .compute import Device, Dtype, dtype_name, resolve
from .console import fail, human_size, status, stderr

MODELS = {
    "v2": "CohereLabs/cohere-transcribe-2.0",
    "nano": "CohereLabs/cohere-transcribe-2.0-nano",
    "v1": "CohereLabs/cohere-transcribe-03-2026",
}
SUPPORTED_LANGUAGES = (
    "auto",
    "en",
    "de",
    "fr",
    "it",
    "es",
    "pt",
    "el",
    "nl",
    "pl",
    "vi",
    "zh",
    "ar",
    "ja",
    "ko",
)

app = typer.Typer(
    name="cohere",
    add_completion=False,
    rich_markup_mode="rich",
    help="Transcribe audio/video locally with [bold cyan]Cohere Transcribe[/].",
)


def _validate_options(
    model_type: str,
    language: str | None,
    *,
    punctuation: bool,
    transcript_mode: str,
    word_timestamps: bool,
) -> str | None:
    """Check capabilities before loading weights and return the processor language."""
    if model_type == "cohere_asr_v2":
        if not punctuation:
            raise typer.BadParameter("--no-punctuation requires --model v1.")
        return None if language == "auto" else language

    if model_type != "cohere_asr":
        raise typer.BadParameter(
            f"Expected a Cohere Transcribe model, got {model_type}."
        )

    for requested, option in (
        (language == "auto", "--language auto"),
        (transcript_mode == "clean", "--transcript-mode clean"),
        (word_timestamps, "--word-timestamps"),
    ):
        if requested:
            raise typer.BadParameter(f"{option} requires --model v2 or --model nano.")
    return language or "en"


@app.command()
def main(
    file: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Audio or video file to transcribe.",
        ),
    ],
    language: Annotated[
        Optional[str],
        typer.Option(
            "--language",
            "-l",
            help="Language code or auto (default on v2 and Nano, en on v1).",
        ),
    ] = None,
    model_id: Annotated[
        str,
        typer.Option(
            "--model",
            "-m",
            help="v2 (2B), nano (450M), v1 (original), Hugging Face ID or local path.",
        ),
    ] = "v2",
    transcript_mode: Annotated[
        Literal["verbatim", "clean"],
        typer.Option(
            "--transcript-mode",
            help="Keep or remove fillers and repetitions (v2 and Nano).",
        ),
    ] = "verbatim",
    word_timestamps: Annotated[
        bool,
        typer.Option(
            "--timestamps",
            "--word-timestamps",
            help="Output JSON with word times in seconds (v2 and Nano).",
        ),
    ] = False,
    temperature: Annotated[
        Optional[float],
        typer.Option(
            "--temperature",
            "-t",
            min=0.0,
            max=2.0,
            help="Sampling temperature (0 = greedy).",
        ),
    ] = None,
    max_new_tokens: Annotated[
        int,
        typer.Option("--max-new-tokens", min=1, help="Per-chunk generation cap."),
    ] = 440,
    punctuation: Annotated[
        bool,
        typer.Option(
            "--punctuation/--no-punctuation",
            help="Enable casing and punctuation on v1. Always on for v2 and Nano.",
        ),
    ] = True,
    device: Annotated[
        Device,
        typer.Option("--device", "-d", help="Inference device."),
    ] = Device.auto,
    dtype: Annotated[
        Dtype,
        typer.Option("--dtype", help="Model dtype (auto = bf16 on CUDA, else fp32)."),
    ] = Dtype.auto,
    output: Annotated[
        Optional[Path],
        typer.Option(
            "--output", "-o", help="Write transcript to a file (else stdout)."
        ),
    ] = None,
    quiet: Annotated[
        bool,
        typer.Option("--quiet", "-q", help="Suppress decorative output."),
    ] = False,
) -> None:
    """Transcribe a local audio or video file with Cohere Transcribe."""
    if language is not None and language not in SUPPORTED_LANGUAGES:
        supported = ", ".join(SUPPORTED_LANGUAGES)
        fail(f"unsupported language [yellow]{language}[/]. supported: {supported}")

    model_id = MODELS.get(model_id, model_id)
    # Accept Cohere's short checkpoint names without shadowing local directories.
    if f"CohereLabs/{model_id}" in MODELS.values() and not Path(model_id).is_dir():
        model_id = f"CohereLabs/{model_id}"
    if not quiet:
        stderr.print(
            f"[dim]→[/] [bold]{file.name}[/] [dim]({human_size(file.stat().st_size)})[/]"
        )

    # Decode audio
    t0 = time.monotonic()
    try:
        with status("[cyan]decoding audio…[/]", quiet=quiet):
            audio = decode_audio(file)
    except (ValueError, av.error.InvalidDataError) as exc:
        fail(str(exc))
    duration_s = len(audio) / TARGET_SR
    if not quiet:
        stderr.print(
            f"[dim]  decoded {duration_s:.1f}s of audio in {time.monotonic() - t0:.1f}s[/]"
        )

    # Load model + processor (cached after first run by HF)
    t0 = time.monotonic()
    try:
        with status(f"[cyan]loading {model_id}…[/]", quiet=quiet):
            # Keep the ML stack out of --help and invalid-input paths.
            from transformers import AutoConfig
            from transformers.utils import logging as transformers_logging

            from .transcribe import load_model, transcribe

            if quiet:
                transformers_logging.disable_progress_bar()
            config = AutoConfig.from_pretrained(model_id)
            language = _validate_options(
                config.model_type,
                language,
                punctuation=punctuation,
                transcript_mode=transcript_mode,
                word_timestamps=word_timestamps,
            )
            resolved_device, resolved_dtype = resolve(device, dtype)
            processor, model = load_model(
                model_id, resolved_device, resolved_dtype, config=config
            )
    except typer.BadParameter:
        raise
    except Exception as exc:
        fail(f"failed to load model: {exc}")
    if not quiet:
        stderr.print(
            f"[dim]  {model_id} ready in {time.monotonic() - t0:.1f}s "
            f"(lang={language or 'auto'}, device={resolved_device}, dtype={dtype_name(resolved_dtype)})[/]"
        )

    # Inference
    t0 = time.monotonic()
    try:
        with status("[cyan]transcribing…[/]", quiet=quiet):
            result = transcribe(
                processor,
                model,
                audio,
                language=language,
                punctuation=punctuation,
                transcript_mode=transcript_mode,
                word_timestamps=word_timestamps,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
    except Exception as exc:
        fail(f"inference failed: {exc}", code=2)
    infer_elapsed = time.monotonic() - t0

    if not quiet and result.n_chunks > 1:
        stderr.print(f"[dim]  reassembled {result.n_chunks} chunks[/]")

    text = (
        json.dumps(result.alignment, ensure_ascii=False)
        if result.alignment is not None
        else result.text
    )
    rtf = infer_elapsed / duration_s if duration_s > 0 else float("inf")
    summary = f"[dim]({len(result.text)} chars, infer={infer_elapsed:.1f}s, rtf={rtf:.2f}×)[/]"

    if output:
        output.write_text(text, encoding="utf-8")
        if not quiet:
            stderr.print(f"[bold green]✓[/] wrote [cyan]{output}[/] {summary}")
    else:
        if not quiet:
            stderr.print(f"[bold green]✓[/] done {summary}")
        typer.echo(text)


if __name__ == "__main__":
    app()
