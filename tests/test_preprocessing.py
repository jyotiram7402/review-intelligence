import numpy as np
import soundfile as sf
from PIL import Image

from review_intel.config import PreprocessingSettings
from review_intel.preprocessing.audio import normalize_waveform
from review_intel.preprocessing.image import load_image
from review_intel.preprocessing.preprocessor import ReviewPreprocessor
from review_intel.preprocessing.text import clean_text, split_sentences, tokenize
from review_intel.schemas import ReviewInput


class StubTranscriber:
    def __init__(self, transcript: str) -> None:
        self.transcript = transcript
        self.calls = 0

    def transcribe(self, waveform: np.ndarray, sample_rate: int) -> str:
        self.calls += 1
        return self.transcript


def test_clean_text_removes_noise():
    raw = "<p>Sooooo good!!!</p> Visit https://spam.example now &amp; mail me@x.com"
    assert clean_text(raw) == "Soo good!!! Visit now & mail"


def test_clean_text_handles_empty():
    assert clean_text(None) == ""
    assert clean_text("   ") == ""


def test_split_sentences():
    text = "Great sound. Battery dies fast! Would I buy again? No"
    expected = ["Great sound.", "Battery dies fast!", "Would I buy again?", "No"]
    assert split_sentences(text) == expected


def test_tokenize_lowercases():
    assert tokenize("Don't BUY it, 2 stars") == ["don't", "buy", "it", "2", "stars"]


def test_normalize_waveform():
    waveform = normalize_waveform(np.array([0.2, 0.4, 0.6], dtype=np.float32))
    assert np.isclose(np.abs(waveform).max(), 1.0)
    assert np.isclose(waveform.mean(), 0.0, atol=1e-6)
    assert normalize_waveform(np.array([])).size == 0


def test_load_image_resizes_and_converts(tmp_path):
    path = tmp_path / "photo.png"
    Image.new("RGBA", (2000, 1000), (255, 0, 0, 255)).save(path)
    image = load_image(path, max_side=500)
    assert image.size == (500, 250)
    assert image.mode == "RGB"


def test_preprocessor_combines_text_and_transcript(tmp_path):
    audio_path = tmp_path / "voice.wav"
    timeline = np.linspace(0, 1, 16_000, endpoint=False)
    sf.write(audio_path, 0.5 * np.sin(2 * np.pi * 220 * timeline), 16_000)
    transcriber = StubTranscriber("  Battery overheats quickly. ")
    preprocessor = ReviewPreprocessor(PreprocessingSettings(), transcriber)

    review = ReviewInput(review_id="r1", text="Nice <b>screen</b>.", audio_path=str(audio_path))
    prepared = preprocessor.prepare(review)

    assert prepared.text == "Nice screen."
    assert prepared.transcript == "Battery overheats quickly."
    assert prepared.waveform is not None and prepared.waveform.size > 0
    assert prepared.sentences == ["Nice screen.", "Battery overheats quickly."]
    assert transcriber.calls == 1


def test_preprocessor_skips_missing_media(tmp_path):
    review = ReviewInput(
        review_id="r2",
        text="Fine",
        audio_path=str(tmp_path / "missing.wav"),
        image_path=str(tmp_path / "missing.png"),
    )
    prepared = ReviewPreprocessor().prepare(review)
    assert prepared.waveform is None
    assert prepared.image is None
    assert prepared.full_text == "Fine"
