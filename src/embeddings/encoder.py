import hashlib
import math
from collections import Counter

import numpy as np
import torch
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer

try:
    from utils import config
    from .cmi import score_token_positions
except ImportError:
    from utils import config
    from cmi import score_token_positions


class BertSoftCMIEncoder:
    def __init__(self, model_name=config.MODEL_NAME, device=config.DEVICE):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(device)
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def build_idf(self, texts):
        total = 0
        document_frequency = Counter()
        for text in texts:
            text = str(text)
            if not text.strip():
                continue
            total += 1
            document_frequency.update(set(self.tokenizer.tokenize(text)))

        return {
            token: math.log((total + 1) / (frequency + 1)) + 1.0
            for token, frequency in document_frequency.items()
        }

    def build_idf_lookup(self, texts) -> torch.Tensor:
        idf = self.build_idf(texts)
        lookup = torch.ones(
            len(self.tokenizer), dtype=torch.float32, device=self.device
        )
        for token, weight in idf.items():
            token_id = self.tokenizer.convert_tokens_to_ids(token)
            if (
                token_id is not None
                and token_id != self.tokenizer.unk_token_id
                and 0 <= token_id < len(lookup)
            ):
                lookup[token_id] = float(weight)

        for special_id in self.tokenizer.all_special_ids:
            if 0 <= special_id < len(lookup):
                lookup[special_id] = 0.0
        return lookup

    def _batch_embedding_multi(self, texts, idf_lookup, uni_soft, bi_soft, lambdas, layers):
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            max_length=config.MAX_LENGTH,
            padding=True,
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        token_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        idf_weights = idf_lookup[token_ids] * attention_mask.float()

        position_scores = torch.zeros_like(token_ids, dtype=torch.float32)
        for index in range(token_ids.shape[0]):
            tokens = self.tokenizer.convert_ids_to_tokens(
                token_ids[index].detach().cpu().tolist()
            )
            position_scores[index] = torch.as_tensor(
                score_token_positions(tokens, uni_soft, bi_soft),
                dtype=torch.float32,
                device=self.device,
            )

        with torch.no_grad():
            hidden_states = self.model(
                **inputs, output_hidden_states=True
            ).hidden_states

        if hidden_states is None:
            raise RuntimeError("The transformer did not return hidden states")

        output = {}
        for lam in lambdas:
            weights = idf_weights * (1.0 - lam * position_scores) * attention_mask.float()
            denominator = weights.sum(dim=1).clamp_min(1e-9).unsqueeze(-1)
            for layer in layers:
                if layer < 0 or layer >= len(hidden_states):
                    raise ValueError(
                        f"Requested hidden layer {layer}; model has "
                        f"{len(hidden_states)} hidden-state tensors"
                    )
                embedding = (
                    hidden_states[layer] * weights.unsqueeze(-1)
                ).sum(dim=1) / denominator
                output[(layer, lam)] = embedding.detach().cpu().numpy()
        return output

    def encode_multi(self, texts, idf_lookup, uni_soft, bi_soft, lambdas, layers, desc):
        texts = list(texts)
        if not texts:
            raise ValueError("Cannot encode an empty text collection")
        results = {}
        for start in tqdm(range(0, len(texts), config.BATCH_SIZE), desc=desc):
            batch = self._batch_embedding_multi(
                texts[start:start + config.BATCH_SIZE],
                idf_lookup,
                uni_soft,
                bi_soft,
                lambdas,
                layers,
            )
            for key, value in batch.items():
                results.setdefault(key, []).append(value)
        return {
            key: np.concatenate(values, axis=0)
            for key, values in results.items()
        }

    @staticmethod
    def _signature(*parts):
        digest = hashlib.md5()
        for part in parts:
            digest.update(
                part if isinstance(part, bytes) else str(part).encode("utf-8")
            )
        return digest.hexdigest()[:10]

    def encoder_signature(self, idf_lookup, uni_soft, bi_soft):
        return self._signature(
            self.model_name,
            config.MAX_LENGTH,
            config.PROTECT_FUNCTION_WORDS,
            idf_lookup.detach().cpu().numpy().tobytes(),
            sorted(uni_soft.items()),
            sorted(bi_soft.items()),
        )

    def encode_cached(
        self, name, texts, idf_lookup, uni_soft, bi_soft, lambdas, layers, signature=None
    ):
        texts = list(texts)
        if not texts:
            raise ValueError("Cannot encode an empty text collection")
        signature = signature or self.encoder_signature(idf_lookup, uni_soft, bi_soft)
        content_key = self._signature(signature, len(texts), "\x00".join(texts))
        cache_dir = config.OUTPUT_DIR / "embedding_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)

        def cache_path(layer, lam):
            return cache_dir / f"{name}_L{layer}_lam{lam:g}_{content_key}.npy"

        requested = [(layer, lam) for layer in layers for lam in lambdas]
        missing = [
            key for key in requested
            if not cache_path(*key).is_file()
        ]
        if missing:
            computed = self.encode_multi(
                texts,
                idf_lookup,
                uni_soft,
                bi_soft,
                sorted({lam for _, lam in missing}),
                sorted({layer for layer, _ in missing}),
                desc=name,
            )
            for key in missing:
                target = cache_path(*key)
                temporary = target.with_suffix(".tmp.npy")
                np.save(temporary, computed[key].astype(np.float32))
                temporary.replace(target)
        else:
            print(f"Using cached embeddings: {name}")

        return {key: np.load(cache_path(*key)) for key in requested}

    def encode(
        self,
        texts,
        idf_lookup,
        uni_soft,
        bi_soft,
        lam=config.SELECTED_LAMBDA,
        layer=config.LAYER_PICK,
        desc="Encoding",
    ) -> np.ndarray:
        return self.encode_multi(
            texts, idf_lookup, uni_soft, bi_soft, [lam], [layer], desc
        )[(layer, lam)]
