# cohere-transcribe-cli

[![PyPI](https://img.shields.io/pypi/v/cohere-transcribe-cli.svg?logo=pypi&logoColor=white)](https://pypi.org/project/cohere-transcribe-cli/)
[![Python](https://img.shields.io/pypi/pyversions/cohere-transcribe-cli.svg?logo=python&logoColor=white)](https://pypi.org/project/cohere-transcribe-cli/)
[![License](https://img.shields.io/pypi/l/cohere-transcribe-cli.svg)](LICENSE)

Transcribe audio or video locally with [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0).
The CLI detects the language, splits long recordings at quiet points, and
reassembles the transcript. It uses CUDA, Apple MPS, or CPU as available.

## Run

```bash
uvx --from cohere-transcribe-cli cohere MEDIA_FILE
```

## Install

```bash
uv tool install cohere-transcribe-cli
cohere MEDIA_FILE
```

To run from this checkout, use `uv run cohere MEDIA_FILE`.

## Choose a model

The first run downloads the selected model to the Hugging Face cache.
Audio stays on your machine. To reuse the cache offline, set `HF_HUB_OFFLINE=1`.

| `--model` | Checkpoint | Download | Default language |
| --- | --- | --- | --- |
| `v2` (default) | [Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | 4.3 GB | Auto |
| `nano` | [Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | 0.9 GB | Auto |
| `v1` | [Original Transcribe](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026) | ~4 GB | English |

`-m` also accepts a checkpoint name like `cohere-transcribe-2.0-nano`, a
Hugging Face ID, or a local Cohere ASR model directory.
Use `-l` to specify a language, especially on short clips. Supported codes are
`ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi`, and `zh`.

## Examples

```bash
cohere talk.m4a -l de -o talk.txt
cohere clip.wav -m nano -q > out.txt
cohere dictation.wav --transcript-mode clean
cohere meeting.mp4 --word-timestamps -o meeting.json
cohere clip.wav -m v1 --no-punctuation
```

Transcribe 2 and Nano support `-l auto` and produce punctuated text.
The default `verbatim` mode keeps fillers and repetitions. Use `clean` to
remove them. Only the original model supports `--no-punctuation`.

With `--word-timestamps` (or `--timestamps`), Transcribe 2 and Nano return JSON with the full
`text` and a `chunks` array. Each entry has `text` and a `timestamp` pair
in seconds from the start of the recording. Chinese and Japanese are timed
by token. Check `unaligned_words` and `alignment_error` for timing issues.

The transcript or JSON goes to stdout unless you pass `-o`. Status goes to
stderr. Run `cohere --help` for every flag.

## License

MIT
