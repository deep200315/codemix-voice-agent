"""Text embedders for RAG: BGE-M3 (multilingual dense) and a selector by kind.

BGE-M3 needs the [rag] extra (FlagEmbedding); it is imported, and the model loaded,
only on the first `embed` call. Pass `encode_fn` to inject a backend in tests.
"""

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from codemix.config.stages import EmbedderKind
from codemix.interfaces.embedder import Embedder

EncodeFn = Callable[[list[str]], np.ndarray]

BGE_M3_DIM = 1024
# The repo also ships ONNX exports and README images (~2.3 GB) that FlagEmbedding never reads.
UNUSED_REPO_FILES = ["onnx/*", "imgs/*", "*.onnx", "*.onnx_data"]


def resolve_model_dir(model: str, *, download_fn: Callable[..., str] | None = None) -> str:
    """A local directory for `model`: itself if it is one, else a pruned HF snapshot.

    Passing FlagEmbedding a local path stops it from fetching the whole repo, which also
    makes cached models work with HF_HUB_OFFLINE=1.
    """
    if Path(model).is_dir():
        return model
    if download_fn is None:
        from huggingface_hub import snapshot_download

        download_fn = snapshot_download
    return str(download_fn(model, ignore_patterns=UNUSED_REPO_FILES))


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization to float32; all-zero rows stay zero."""
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    out: np.ndarray = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)
    return out


def embedder_name(embedder: Embedder) -> str:
    """Identity recorded in an index manifest; falls back to the class name."""
    return str(getattr(embedder, "name", type(embedder).__name__))


class BgeM3Embedder:
    def __init__(
        self,
        model: str = "BAAI/bge-m3",
        *,
        dim: int = BGE_M3_DIM,
        batch_size: int = 16,
        max_length: int = 512,
        use_fp16: bool = False,
        encode_fn: EncodeFn | None = None,
    ) -> None:
        self.model = model
        self.dim = dim
        self.name = f"bge_m3:{model}"
        self.batch_size = batch_size
        self.max_length = max_length
        self.use_fp16 = use_fp16
        self._encode = encode_fn

    def _load(self) -> EncodeFn:
        from FlagEmbedding import BGEM3FlagModel

        model = BGEM3FlagModel(resolve_model_dir(self.model), use_fp16=self.use_fp16)

        def encode(texts: list[str]) -> np.ndarray:
            out = model.encode(texts, batch_size=self.batch_size, max_length=self.max_length)
            return np.asarray(out["dense_vecs"])

        return encode

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if self._encode is None:
            self._encode = self._load()
        vectors = np.asarray(self._encode(list(texts)), dtype=np.float32)
        if vectors.shape != (len(texts), self.dim):
            raise ValueError(f"{self.name}: expected {(len(texts), self.dim)}, got {vectors.shape}")
        return l2_normalize(vectors)


def make_embedder(kind: EmbedderKind, model: str = "BAAI/bge-m3") -> Embedder:
    """Build an embedder by kind; `model` only applies to bge_m3."""
    if kind == "bge_m3":
        return BgeM3Embedder(model)
    if kind == "hashing":
        from codemix.components.rag.hashing_embedder import HashingEmbedder

        return HashingEmbedder()
    raise ValueError(f"unknown embedder kind {kind!r}")
