
from __future__ import annotations

import hashlib
import logging
import os
import struct
import time
import zlib
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_MANAS_MAGIC = b"MANAS_Brain__v01"
_MANAS_VERSION = 1
_MANAS_HEADER_FMT = "<16s I I I I I I I"


class SourceAwareMemoryStore:

    WRITE_ONCE_KEYS: Set[str] = {"source", "freshness_category", "created_at"}

    def __init__(self, neural_core: Any = None,
                   brain_path: str = "data/brain.manas",
                   max_file_size_mb: int = 50):
        self._core = neural_core
        self.brain_path = brain_path
        self.max_file_size_mb = max_file_size_mb

        os.makedirs(os.path.dirname(brain_path), exist_ok=True)

        self._write_once_protected: Dict[int, Dict[str, Any]] = {}
        self._save_count = 0
        self._load_count = 0
        self._last_save_size = 0

    def save(self, force: bool = False) -> Dict[str, Any]:
        if self._core is None:
            return {"status": "no_core_attached"}

        self._save_count += 1
        t0 = time.time() * 1000

        state = self._core.inspect()

        header = struct.pack(
            _MANAS_HEADER_FMT,
            _MANAS_MAGIC, _MANAS_VERSION,
            state.total_neurons, state.n_layers,
            state.vocab_size,
            state.total_params, state.network_params,
            state.embedding_params,
        )

        neuron_data = self._serialize_neurons()
        vocab_data = self._serialize_vocabulary()
        metadata = self._serialize_metadata()
        src_anchors = self._serialize_source_anchors()

        body = neuron_data + vocab_data + metadata + src_anchors
        checksum = struct.pack("<I", zlib.crc32(body))

        full_data = header + body + checksum

        try:
            with open(self.brain_path, "wb") as f:
                f.write(full_data)
            self._last_save_size = len(full_data)
        except OSError as e:
            return {"status": "save_failed", "error": str(e)[:200]}

        ms = time.time() * 1000 - t0
        logger.info("Brain saved: %d bytes, %d neurons, save #%d (%.1fms)",
                      len(full_data), state.total_neurons, self._save_count, ms)

        return {
            "status": "saved",
            "path": self.brain_path,
            "bytes": len(full_data),
            "neurons": state.total_neurons,
            "vocab_size": state.vocab_size,
            "save_count": self._save_count,
            "ms": round(ms, 1),
        }

    def load(self) -> Dict[str, Any]:
        if not os.path.exists(self.brain_path):
            return {"status": "no_brain_file", "path": self.brain_path}

        self._load_count += 1
        t0 = time.time() * 1000

        try:
            with open(self.brain_path, "rb") as f:
                data = f.read()
        except OSError as e:
            return {"status": "load_failed", "error": str(e)[:200]}

        header_size = struct.calcsize(_MANAS_HEADER_FMT)
        magic, version, n_neurons, n_layers, vocab_size, total_params, \
            net_params, emb_params = struct.unpack(
                _MANAS_HEADER_FMT, data[:header_size],
            )

        if magic != _MANAS_MAGIC:
            return {"status": "invalid_magic", "got": magic[:16]}

        body = data[header_size:-4]
        stored_crc = struct.unpack("<I", data[-4:])[0]
        computed_crc = zlib.crc32(body)
        if stored_crc != computed_crc:
            return {"status": "checksum_mismatch",
                      "stored": stored_crc, "computed": computed_crc}

        ms = time.time() * 1000 - t0
        return {
            "status": "loaded",
            "path": self.brain_path,
            "bytes": len(data),
            "version": version,
            "neurons": n_neurons,
            "layers": n_layers,
            "vocab_size": vocab_size,
            "total_params": total_params,
            "network_params": net_params,
            "embedding_params": emb_params,
            "load_count": self._load_count,
            "ms": round(ms, 1),
        }

    def _serialize_neurons(self) -> bytes:
        if self._core is None:
            return b""
        data = b""
        for layer_idx in sorted(self._core._layers.keys()):
            for neuron in self._core._layers[layer_idx]:
                data += neuron.serialize()
        return struct.pack("<I", len(data)) + data

    def _serialize_vocabulary(self) -> bytes:
        if self._core is None or not hasattr(self._core, '_vocabulary'):
            return struct.pack("<I", 0)
        vocab_items = list(self._core._vocabulary)
        data = b""
        for word in vocab_items:
            word_bytes = word.encode("utf-8")[:128]
            data += struct.pack("<I", len(word_bytes)) + word_bytes
        return struct.pack("<I", len(vocab_items)) + data

    def _serialize_metadata(self) -> bytes:
        texts = struct.pack("<I", getattr(self._core, '_texts_learned', 0))
        files = struct.pack("<I", getattr(self._core, '_files_ingested', 0))
        counter = struct.pack("<I", getattr(self._core, '_neuron_counter', 0))
        return texts + files + counter

    def _serialize_source_anchors(self) -> bytes:
        if self._core is None or not hasattr(self._core, '_source_anchors'):
            return struct.pack("<I", 0)
        anchors = self._core._source_anchors
        data = b""
        for source, nid in anchors.items():
            src_bytes = source.encode("utf-8")[:256]
            data += struct.pack("<I", len(src_bytes)) + src_bytes
            data += struct.pack("<I", nid)
        return struct.pack("<I", len(anchors)) + data

    def protect_write_once(self, neuron_id: int,
                              key: str, value: Any) -> bool:
        if key not in self.WRITE_ONCE_KEYS:
            return False

        if neuron_id not in self._write_once_protected:
            self._write_once_protected[neuron_id] = {}

        if key in self._write_once_protected[neuron_id]:
            logger.debug("写保护: n%d.%s 已存在, 跳过覆盖", neuron_id, key)
            return False

        self._write_once_protected[neuron_id][key] = value
        return True

    def is_write_once_protected(self, neuron_id: int,
                                   key: str) -> bool:
        return (
            neuron_id in self._write_once_protected and
            key in self._write_once_protected[neuron_id]
        )

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "brain_path": self.brain_path,
            "save_count": self._save_count,
            "load_count": self._load_count,
            "last_save_size": self._last_save_size,
            "write_once_keys": list(self.WRITE_ONCE_KEYS),
            "protected_neurons": len(self._write_once_protected),
            "max_size_mb": self.max_file_size_mb,
        }


__all__ = [
    "SourceAwareMemoryStore",
    "_MANAS_MAGIC",
]
