"""Exercise the CLI with real audio decoding and no Hub or GPU access."""

import json
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, Mock, patch

import torch
from transformers import BatchFeature
from typer import unstyle
from typer.testing import CliRunner

from cohere_transcribe_cli import cli


class TranscribeCliTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.file = Path(folder) / "speech.wav"
        with wave.open(str(self.file), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            wav.writeframes(bytes(32000))

        self.config = SimpleNamespace(model_type="cohere_asr_v2")
        self.index = [(0, 0), (0, 1)]
        self.mask = torch.ones(2, 3, dtype=torch.bool)
        inputs = BatchFeature(
            {"audio_chunk_index": self.index, "attention_mask": self.mask}
        )
        self.processor = Mock(return_value=inputs)
        self.processor.apply_transcription_request.return_value = inputs
        self.processor.decode.return_value = ["Hello!"]
        self.model = Mock(config=self.config, device="cpu", dtype=torch.float32)

        def loader(name, result):
            return self.enterContext(
                patch(f"transformers.{name}.from_pretrained", return_value=result)
            )

        self.load_config = loader("AutoConfig", self.config)
        self.load_tokenizer = loader("AutoTokenizer", Mock())
        self.load_processor = loader("AutoProcessor", self.processor)
        self.load_model = loader("AutoModelForSpeechSeq2Seq", self.model)
        self.enterContext(patch("transformers.utils.logging.disable_progress_bar"))

    def invoke(self, *options):
        return CliRunner().invoke(
            cli.app,
            [str(self.file), "--device", "cpu", *options],
            catch_exceptions=False,
        )

    def test_default_v2_automatic_language_and_plain_text(self):
        text = "[music] " + "Café. " * 40
        self.processor.decode.return_value = [text]
        result = self.invoke()
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(result.stdout, text + "\n")
        self.assertIn("reassembled 2 chunks", unstyle(result.stderr))
        model_id = "CohereLabs/cohere-transcribe-2.0"
        self.load_config.assert_called_once_with(model_id)
        self.load_tokenizer.assert_called_once_with(
            model_id, subfolder="alignment_tokenizer", config=self.config
        )
        self.assertIs(
            self.load_processor.call_args.kwargs["alignment_tokenizer"],
            self.load_tokenizer.return_value,
        )
        self.assertFalse(self.load_model.call_args.kwargs["use_kernels"])
        self.model.eval.assert_called_once_with()
        self.processor.apply_transcription_request.assert_called_once_with(
            ANY, language=None, transcript_mode="verbatim"
        )
        self.processor.decode.assert_called_once_with(
            self.model.generate.return_value,
            skip_special_tokens=True,
            audio_chunk_index=self.index,
        )
        self.assertNotIn(
            "return_alignment_logits", self.model.generate.call_args.kwargs
        )
        self.processor.align_word_timestamps.assert_not_called()

    def test_nano_clean_with_explicit_language_and_sampling(self):
        result = self.invoke(
            "-m",
            "nano",
            "-l",
            "de",
            "--transcript-mode",
            "clean",
            "-t",
            "0.4",
            "--max-new-tokens",
            "60",
            "-q",
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(result.stderr, "")
        self.load_config.assert_called_once_with(
            "CohereLabs/cohere-transcribe-2.0-nano"
        )
        self.processor.apply_transcription_request.assert_called_once_with(
            ANY, language="de", transcript_mode="clean"
        )
        kwargs = self.model.generate.call_args.kwargs
        self.assertEqual(kwargs["max_new_tokens"], 60)
        self.assertTrue(kwargs["do_sample"])
        self.assertEqual(kwargs["temperature"], 0.4)

    def test_checkpoint_names_and_full_ids_select_the_same_model(self):
        for model_id in cli.MODELS.values():
            self.config.model_type = (
                "cohere_asr" if model_id == cli.MODELS["v1"] else "cohere_asr_v2"
            )
            for name in (model_id, model_id.split("/")[1]):
                with self.subTest(name=name):
                    result = self.invoke("-m", name, "-q")
                    self.assertEqual(result.exit_code, 0, result.output)
                    self.load_config.assert_called_with(model_id)
                    self.assertEqual(self.load_model.call_args.args[0], model_id)

    def test_word_timestamps_align_each_chunk_before_reassembly(self):
        texts = ["Café", "encore"]
        alignment = {
            "text": "Café encore",
            "chunks": [{"text": "Café", "timestamp": [0.2, 0.6]}],
            "unaligned_words": [{"text": "encore", "index": 1}],
            "alignment_error": "Could not align the last word.",
        }
        self.processor.decode.return_value = texts
        self.processor.align_word_timestamps.return_value = [alignment]
        result = self.invoke("-m", "v2", "-l", "auto", "--word-timestamps", "-q")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(json.loads(result.stdout), alignment)
        self.assertTrue(self.model.generate.call_args.kwargs["return_alignment_logits"])
        outputs = self.model.generate.return_value
        self.processor.decode.assert_called_once_with(
            outputs.sequences, skip_special_tokens=True
        )
        self.processor.align_word_timestamps.assert_called_once_with(
            texts,
            outputs.alignment_logits,
            self.mask,
            language=None,
            audio_chunk_index=self.index,
        )

    def test_custom_v2_checkpoint_with_json_file_output(self):
        target = self.file.with_suffix(".json")
        alignment = {"text": "你好", "chunks": []}
        self.processor.align_word_timestamps.return_value = [alignment]
        result = self.invoke(
            "-m", "org/custom", "-l", "zh", "--timestamps", "-o", str(target)
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.load_config.assert_called_once_with("org/custom")
        self.assertEqual(result.stdout, "")
        self.assertEqual(json.loads(target.read_text(encoding="utf-8")), alignment)
        self.assertEqual(
            self.processor.align_word_timestamps.call_args.kwargs["language"], "zh"
        )

    def test_original_model_preserves_prompt_and_decode_options(self):
        self.config.model_type = "cohere_asr"
        result = self.invoke("-m", "v1", "--no-punctuation", "-t", "0")
        self.assertEqual(result.exit_code, 0, result.output)
        self.load_config.assert_called_once_with("CohereLabs/cohere-transcribe-03-2026")
        self.load_tokenizer.assert_not_called()
        self.processor.assert_called_once_with(
            audio=ANY,
            language="en",
            punctuation=False,
            sampling_rate=16000,
            return_tensors="pt",
        )
        self.processor.decode.assert_called_once_with(
            self.model.generate.return_value,
            skip_special_tokens=True,
            audio_chunk_index=self.index,
            language="en",
        )
        self.assertNotIn("do_sample", self.model.generate.call_args.kwargs)

    def test_incompatible_options_rejected_before_loading_weights(self):
        for kind, options, hint in [
            ("cohere_asr", ["-l", "auto"], "--model v2"),
            ("cohere_asr", ["--transcript-mode", "clean"], "--model v2"),
            ("cohere_asr", ["--word-timestamps"], "--model v2"),
            ("cohere_asr_v2", ["--no-punctuation"], "--model v1"),
            ("whisper", [], "Cohere Transcribe"),
        ]:
            with self.subTest(kind=kind, options=options):
                self.config.model_type = kind
                result = self.invoke("-m", "./local", *options)
                self.assertNotEqual(result.exit_code, 0)
                self.assertIn(hint, unstyle(result.stderr))
                self.assertEqual(result.stdout, "")
                self.load_model.assert_not_called()

    def test_bad_language_or_mode_does_not_contact_hub(self):
        for options in [["-l", "unknown"], ["--transcript-mode", "unknown"]]:
            with self.subTest(options=options):
                result = self.invoke(*options)
                self.assertNotEqual(result.exit_code, 0)
                self.load_config.assert_not_called()
