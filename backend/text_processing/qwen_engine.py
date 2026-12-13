import torch

from collections import namedtuple
from backend.text_processing import parsing, emphasis
from backend import memory_management
from backend.xpu.prompt_cache import get_prompt_cache

from backend.config import opts


PromptChunkFix = namedtuple('PromptChunkFix', ['offset', 'embedding'])


class PromptChunk:
    def __init__(self):
        self.tokens = []
        self.multipliers = []


class QwenTextProcessingEngine:
    def __init__(
        self,
        text_encoder,
        tokenizer,
        emphasis_name="Original",
        min_length=256,
        max_length=4096,
        model_id="qwen",
        arch="z_image",
    ):
        super().__init__()

        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.arch = arch

        current_emphasis = getattr(opts, "emphasis", emphasis_name)
        self.emphasis = emphasis.get_current_option(current_emphasis)()
        self.min_length = min_length
        self.max_length = max_length

        self.id_end = getattr(self.tokenizer, "eos_token_id", None)
        if self.id_end is None:
            self.id_end = 151643
        self.id_pad = getattr(self.tokenizer, "pad_token_id", None)
        if self.id_pad is None:
            self.id_pad = self.id_end

        self.token_mults = {}
        try:
            vocab = self.tokenizer.get_vocab()
            tokens_with_parens = [(k, v) for k, v in vocab.items() if '(' in k or ')' in k or '[' in k or ']' in k]
            for text, ident in tokens_with_parens:
                mult = 1.0
                for c in text:
                    if c == '[':
                        mult /= 1.1
                    if c == ']':
                        mult *= 1.1
                    if c == '(':
                        mult *= 1.1
                    if c == ')':
                        mult /= 1.1
                if mult != 1.0:
                    self.token_mults[ident] = mult
        except Exception:
            pass

    def tokenize(self, texts):
        tokenized = self.tokenizer(
            texts,
            truncation=True,
            max_length=self.max_length,
            add_special_tokens=False,
        )["input_ids"]
        return tokenized

    def encode_with_transformers(self, tokens):
        try:
            device = next(self.text_encoder.parameters()).device
        except StopIteration:
            device = memory_management.text_encoder_device()

        tokens = tokens.to(device)
        if hasattr(self.text_encoder, 'model') and hasattr(self.text_encoder.model, 'embed_tokens'):
            self.text_encoder.model.embed_tokens.to(device=device)

        outputs = self.text_encoder(
            input_ids=tokens,
            output_hidden_states=True,
            return_dict=True,
        )

        if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
            return outputs.last_hidden_state
        if hasattr(outputs, "hidden_states") and outputs.hidden_states:
            return outputs.hidden_states[-1]
        return outputs[0]

    def tokenize_line(self, line):
        parsed = parsing.parse_prompt_attention(line, self.emphasis.name)
        tokenized = self.tokenize([text for text, _ in parsed])

        chunks = []
        chunk = PromptChunk()
        token_count = 0

        def next_chunk():
            nonlocal token_count
            nonlocal chunk

            chunk.tokens = chunk.tokens + [self.id_end]
            chunk.multipliers = chunk.multipliers + [1.0]
            current_chunk_length = len(chunk.tokens)

            token_count += current_chunk_length
            remaining_count = self.min_length - current_chunk_length

            if remaining_count > 0:
                chunk.tokens += [self.id_pad] * remaining_count
                chunk.multipliers += [1.0] * remaining_count

            chunks.append(chunk)
            chunk = PromptChunk()

        for tokens, (text, weight) in zip(tokenized, parsed):
            if text == 'BREAK' and weight == -1:
                next_chunk()
                continue

            for token in tokens:
                chunk.tokens.append(token)
                chunk.multipliers.append(weight)
                if len(chunk.tokens) >= self.max_length - 1:
                    next_chunk()

        if chunk.tokens or not chunks:
            next_chunk()

        return chunks, token_count

    def __call__(self, texts):
        zs = []
        prompt_cache = get_prompt_cache()
        current_emphasis = getattr(opts, "emphasis", "Original")
        self.emphasis = emphasis.get_current_option(current_emphasis)()

        for line in texts:
            cache_key = prompt_cache.make_key(
                self.model_id,
                self.arch,
                line,
                extra={"emphasis": self.emphasis.name, "max_length": self.max_length},
            )

            def _compute(line_text=line):
                chunks, _ = self.tokenize_line(line_text)
                line_z_values = []

                max_tokens = max(len(chunk.tokens) for chunk in chunks)
                for chunk in chunks:
                    tokens = list(chunk.tokens)
                    multipliers = list(chunk.multipliers)
                    remaining_count = max_tokens - len(tokens)
                    if remaining_count > 0:
                        tokens += [self.id_pad] * remaining_count
                        multipliers += [1.0] * remaining_count

                    z = self.process_tokens([tokens], [multipliers])[0]
                    line_z_values.append(z)
                return line_z_values

            line_z_values = prompt_cache.get_or_compute(cache_key, _compute)
            zs.extend(line_z_values)

        return torch.stack(zs)

    def process_tokens(self, batch_tokens, batch_multipliers):
        tokens = torch.asarray(batch_tokens)
        z = self.encode_with_transformers(tokens)

        self.emphasis.tokens = batch_tokens
        self.emphasis.multipliers = torch.asarray(batch_multipliers).to(z)
        self.emphasis.z = z
        self.emphasis.after_transformers()
        return self.emphasis.z
