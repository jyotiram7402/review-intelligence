from transformers import pipeline


class Text2TextGenerator:
    def __init__(
        self,
        model_name: str = "google/flan-t5-base",
        device: str = "cpu",
        max_new_tokens: int = 96,
    ) -> None:
        self._pipeline = pipeline("text2text-generation", model=model_name, device=device)
        self._max_new_tokens = max_new_tokens

    def generate(self, prompt: str) -> str:
        output = self._pipeline(
            prompt,
            max_new_tokens=self._max_new_tokens,
            num_beams=4,
            no_repeat_ngram_size=3,
            do_sample=False,
        )
        return str(output[0]["generated_text"]).strip()
