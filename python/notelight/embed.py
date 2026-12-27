"""Text embedders.

The indexer and searcher depend only on the `Embedder` protocol, so tests can
use the deterministic `HashingEmbedder` with no model download or network.

`OnnxEmbedder` runs a sentence-embedding model with ONNX Runtime and Hugging
Face `tokenizers`. The default model is `BAAI/bge-small-en-v1.5` (384
dimensions, MIT license). Its files are pinned to one revision and verified by
SHA-256 when downloaded, so the vectors in an index never silently change.
"""

from __future__ import annotations

import hashlib
import importlib
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from notelight import paths
from notelight.download import download_verified
from notelight.errors import ModelNotAvailableError

__all__ = [
    "BGE_SMALL_EN_V15",
    "EMBEDDER_NAMES",
    "Embedder",
    "HashingEmbedder",
    "ModelFile",
    "ModelSpec",
    "OnnxEmbedder",
    "ensure_model_files",
    "load_tokenizer",
    "make_embedder",
    "name_for_model_id",
]

Vectors = npt.NDArray[np.float32]


class Embedder(Protocol):
    """Turns text into L2-normalized float32 vectors."""

    @property
    def model_id(self) -> str:
        """Identifier recorded in the index manifest; two embedders with the
        same id must produce the same vectors."""
        ...

    @property
    def dim(self) -> int:
        """Vector dimension."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        """Embed passages for indexing. Returns shape `(len(texts), dim)`."""
        ...

    def embed_query(self, text: str) -> Vectors:
        """Embed a search query. Returns shape `(dim,)`."""
        ...


def _l2_normalize(m: Vectors) -> Vectors:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    out: Vectors = (m / np.maximum(norms, 1e-12)).astype(np.float32, copy=False)
    return out


# --------------------------------------------------------------------------
# Hashing embedder (tests, offline baseline)
# --------------------------------------------------------------------------

_WORD = re.compile(r"\w+")


class HashingEmbedder:
    """Deterministic bag-of-words embedder based on feature hashing.

    Each lowercase word adds +1 or -1 to one of `dim` buckets, chosen by a
    hash. Texts sharing words get similar vectors, which is enough to test
    the pipeline end to end. It is not a semantic model.
    """

    def __init__(self, dim: int = 256) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = dim

    @property
    def model_id(self) -> str:
        return f"hashing-{self._dim}"

    @property
    def dim(self) -> int:
        return self._dim

    def _embed(self, text: str) -> Vectors:
        v = np.zeros(self._dim, dtype=np.float32)
        for word in _WORD.findall(text.lower()):
            h = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=8).digest(), "little")
            v[h % self._dim] += 1.0 if (h >> 63) & 1 else -1.0
        return _l2_normalize(v)

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, text in enumerate(texts):
            out[i] = self._embed(text)
        return out

    def embed_query(self, text: str) -> Vectors:
        return self._embed(text)


# --------------------------------------------------------------------------
# Pinned model files
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelFile:
    """One file of a model repository, pinned by size and SHA-256."""

    path: str
    sha256: str
    size: int


@dataclass(frozen=True)
class ModelSpec:
    """A sentence-embedding model on the Hugging Face Hub, pinned to a revision."""

    repo: str
    revision: str
    onnx: ModelFile
    tokenizer: ModelFile
    dim: int
    max_tokens: int = 512
    query_prefix: str = ""
    base_url: str = "https://huggingface.co"
    #: Cosine below which the best chunk is only loosely related to a query
    #: ("no close match"); None if not measured for this model.
    match_floor: float | None = None

    @property
    def model_id(self) -> str:
        """Repository plus short revision, e.g. `BAAI/bge-small-en-v1.5@5c38ec7c405e`."""
        return f"{self.repo}@{self.revision[:12]}"

    def url(self, file: ModelFile) -> str:
        """Download URL of one file at the pinned revision."""
        return f"{self.base_url}/{self.repo}/resolve/{self.revision}/{file.path}"


BGE_SMALL_EN_V15 = ModelSpec(
    repo="BAAI/bge-small-en-v1.5",
    revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    onnx=ModelFile(
        path="onnx/model.onnx",
        sha256="828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
        size=133_093_490,
    ),
    tokenizer=ModelFile(
        path="tokenizer.json",
        sha256="d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        size=711_396,
    ),
    dim=384,
    # bge v1.5 recommends this instruction for short queries against passages.
    query_prefix="Represent this sentence for searching relevant passages: ",
    # Chosen on the notes benchmark's tune split and off-topic queries; see
    # docs/design-notes.md, "No close match". Mirrored in web-demo/embed.js.
    match_floor=0.60,
)

DownloadCallback = Callable[[ModelFile], None]


def _local_path(spec: ModelSpec, file: ModelFile, cache_dir: Path) -> Path:
    return cache_dir / spec.repo.replace("/", "--") / spec.revision / file.path


def ensure_model_files(
    spec: ModelSpec,
    *,
    cache_dir: Path | None = None,
    offline: bool = False,
    on_download: DownloadCallback | None = None,
) -> tuple[Path, Path]:
    """Return local paths of the model and tokenizer, downloading them if needed.

    A cached file is trusted if its size matches; a freshly downloaded file is
    checked against its SHA-256 before it is moved into the cache.

    Raises:
        ModelNotAvailableError: a file is missing and `offline` is set, or a
            download failed verification.
    """
    cache = cache_dir if cache_dir is not None else paths.model_cache_dir()
    local: list[Path] = []
    for file in (spec.onnx, spec.tokenizer):
        dest = _local_path(spec, file, cache)
        if not (dest.is_file() and dest.stat().st_size == file.size):
            if offline:
                raise ModelNotAvailableError(
                    f"{spec.repo} is not in the model cache ({cache}) and --offline is set; "
                    "run once without --offline to download it"
                )
            if on_download is not None:
                on_download(file)
            try:
                download_verified(spec.url(file), dest, file.sha256, error=ModelNotAvailableError)
            except OSError as e:  # URLError, HTTPError, timeouts, disk errors
                raise ModelNotAvailableError(
                    f"downloading {spec.repo} ({file.path}) failed: {e}; check the network, "
                    "or use --embedder none for a keyword-only index"
                ) from e
        local.append(dest)
    return local[0], local[1]


# --------------------------------------------------------------------------
# ONNX embedder
# --------------------------------------------------------------------------


def load_tokenizer(path: Path, max_tokens: int, *, pad: bool = True) -> Any:
    """Load a `tokenizer.json` for encoding, with tokenizers 0.x or 1.x.

    Texts are truncated to `max_tokens`; with `pad`, `encode_batch` pads each
    batch to its longest text. Both majors are supported because 1.x needs
    Python 3.11, so Python 3.10 still installs 0.x. In 1.x, `Tokenizer` is only
    the configuration and `compile()` returns the object that encodes.
    """
    # Typed as Any: each major's stubs lack the other's names.
    tokenizers: Any = importlib.import_module("tokenizers")
    tokenizer = tokenizers.Tokenizer.from_file(str(path))
    if hasattr(tokenizer, "compile"):
        tokenizer.truncation = tokenizers.Truncation(max_length=max_tokens)
        if pad:
            tokenizer.padding = tokenizers.Padding()
        return tokenizer.compile()
    tokenizer.enable_truncation(max_length=max_tokens)
    if pad:
        tokenizer.enable_padding()
    return tokenizer


class OnnxEmbedder:
    """Sentence embeddings with ONNX Runtime: CLS pooling, then L2 normalization.

    The model is located (and downloaded if needed) on the first call that
    embeds text, not in the constructor. A sync that finds nothing to embed
    never loads ONNX Runtime; call `load()` to fail early instead.
    """

    def __init__(
        self,
        spec: ModelSpec = BGE_SMALL_EN_V15,
        *,
        cache_dir: Path | None = None,
        offline: bool = False,
        batch_size: int = 32,
        on_download: DownloadCallback | None = None,
    ) -> None:
        self._spec = spec
        self._cache_dir = cache_dir
        self._offline = offline
        self._batch_size = batch_size
        self._on_download = on_download
        self._session: Any = None
        self._tokenizer: Any = None
        self._input_names: set[str] = set()

    def load(self) -> None:
        """Locate or download the model files and start the ONNX session.

        Raises:
            ModelNotAvailableError: the model is not cached and `offline` is
                set, or a download failed verification.
        """
        if self._session is not None:
            return
        # Imported here: both are slow to import and unused by keyword-only
        # indexes, up-to-date syncs and the test suite.
        import onnxruntime as ort

        model_path, tokenizer_path = ensure_model_files(
            self._spec,
            cache_dir=self._cache_dir,
            offline=self._offline,
            on_download=self._on_download,
        )
        tokenizer = load_tokenizer(tokenizer_path, self._spec.max_tokens)
        options = ort.SessionOptions()
        options.log_severity_level = 3  # errors only
        session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._input_names = {i.name for i in session.get_inputs()}
        self._tokenizer = tokenizer
        self._session = session

    @property
    def model_id(self) -> str:
        return self._spec.model_id

    @property
    def dim(self) -> int:
        return self._spec.dim

    def _run(self, texts: Sequence[str]) -> Vectors:
        self.load()
        encodings = self._tokenizer.encode_batch(list(texts))
        feeds = {
            "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in encodings], dtype=np.int64),
        }
        feeds = {k: v for k, v in feeds.items() if k in self._input_names}
        hidden = self._session.run(None, feeds)[0]  # (batch, seq, dim)
        return _l2_normalize(np.asarray(hidden[:, 0, :], dtype=np.float32))  # CLS token

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        # Batch texts of similar length together so little time goes to padding.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for start in range(0, len(order), self._batch_size):
            idx = order[start : start + self._batch_size]
            out[idx] = self._run([texts[i] for i in idx])
        return out

    def embed_query(self, text: str) -> Vectors:
        vector: Vectors = self._run([self._spec.query_prefix + text])[0]
        return vector


# --------------------------------------------------------------------------
# Registry used by the CLI
# --------------------------------------------------------------------------

#: Names accepted by `--embedder`. "none" builds a keyword-only (BM25) index.
EMBEDDER_NAMES = ("bge-small", "hashing", "none")


def make_embedder(
    name: str, *, offline: bool = False, on_download: DownloadCallback | None = None
) -> Embedder | None:
    """Build the embedder registered under `name` (None for "none")."""
    if name == "bge-small":
        return OnnxEmbedder(BGE_SMALL_EN_V15, offline=offline, on_download=on_download)
    if name == "hashing":
        return HashingEmbedder()
    if name == "none":
        return None
    raise ValueError(f"unknown embedder {name!r}; choose one of {', '.join(EMBEDDER_NAMES)}")


def name_for_model_id(model_id: str | None) -> str | None:
    """The registry name whose embedder produces `model_id`, if any."""
    if model_id is None:
        return "none"
    if model_id == BGE_SMALL_EN_V15.model_id:
        return "bge-small"
    if model_id == HashingEmbedder().model_id:
        return "hashing"
    return None


def match_floor_for(model_id: str | None) -> float | None:
    """The "no close match" cosine floor for vectors from `model_id`, if known."""
    if model_id == BGE_SMALL_EN_V15.model_id:
        return BGE_SMALL_EN_V15.match_floor
    return None
