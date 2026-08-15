
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)


class LocalLLM:
    """
    Local Hugging Face LLM running on the available GPU.

    The model is loaded once and reused by all agents.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-8B",
        max_new_tokens: int = 1024,
    ):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens

        self._validate_gpu()
        self._load_model()

    def _validate_gpu(self):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA GPU is required to run the local LLM."
            )

        self.device = torch.device("cuda")

    def _load_model(self):
        print(f"Loading model: {self.model_name}")

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=quantization_config,
            device_map="auto",
        )

        self.model.eval()

        print("Model loaded successfully.")

    def generate(
      self,
      messages: list[dict],
      max_new_tokens: int | None = None,
      max_input_tokens: int = 4096,
  ) -> str:
      """
      Generate a response from the local LLM.

      Limits input context and output length to keep GPU
      memory usage predictable.
      """

      if max_new_tokens is None:
          max_new_tokens = self.max_new_tokens

      prompt = self.tokenizer.apply_chat_template(
          messages,
          tokenize=False,
          add_generation_prompt=True,
          enable_thinking=False,
      )

      inputs = self.tokenizer(
          prompt,
          return_tensors="pt",
          truncation=True,
          max_length=max_input_tokens,
      ).to(self.model.device)

      with torch.inference_mode():
          outputs = self.model.generate(
              **inputs,
              max_new_tokens=max_new_tokens,
              do_sample=False,
              use_cache=True,
          )

      generated_tokens = outputs[
          0
      ][inputs["input_ids"].shape[-1]:]

      response = self.tokenizer.decode(
          generated_tokens,
          skip_special_tokens=True,
      ).strip()

      del inputs
      del outputs

      if torch.cuda.is_available():
          torch.cuda.empty_cache()

      return response
