"""
AdaptiveDataLoader Chunk校准Mixin

职责:
  - find_optimal_chunk: TCP拥塞控制Chunk校准 (慢启动→二分搜索)
  - calibrate: 标定chunk_size和batch_size
  - _try_chunk_size: 尝试特定chunk大小
  - _mock_trial: Mock测试
  - _sample_texts: 采样文本
  - _store_experience: 存储经验到认知矩阵
"""
import gc
import time
import logging
from common.L1_0_definitions.brand import get_logger
from typing import Callable, Tuple, Optional

import numpy as np

from common.L1_0_definitions.types.adaptive.data_types import (
    ResourceScore, ChunkAttempt
)

_logger = get_logger("adaptive_loader")


class ChunkCalibrationMixin:
    """TCP拥塞控制Chunk校准"""

    TCP_SLOW_START_FACTOR = 2.0
    TCP_DECAY_FACTOR = 0.5
    MIN_CHUNK = 32
    MAX_CHUNK = 200000
    CALIBRATION_EPOCHS = 5
    EWMA_ALPHA = 0.3

    def _init_chunk_calibration(self):
        self._resource_monitor = GlobalResourceMonitor()
        self._attempts: list = []
        self._optimal_chunk: int = 64
        self._optimal_throughput: float = 0.0
        self._ewma_chunk: float = 64.0

    def find_optimal_chunk(
        self, tokenizer, batch_size: int = 4,
        trial_fn: Callable[[int], Tuple[bool, float, ResourceScore]] = None,
    ) -> int:
        """TCP拥塞控制Chunk校准 (慢启动→二分搜索)"""
        if self._profile is None:
            self.detect_resources()

        print(f"\n  ╔{'═'*50}╗")
        print(f"  ║  TCP拥塞控制Chunk校准 (慢启动→二分搜索)   ║")
        print(f"  ╚{'═'*50}╝", flush=True)
        self._resource_monitor.reset()
        self._attempts.clear()

        chunk = self.MIN_CHUNK
        upper_bound = self.MAX_CHUNK
        lower_bound = self.MIN_CHUNK

        if trial_fn is None:
            calib_chunk, _ = self.calibrate(tokenizer)
            upper_bound = min(upper_bound, calib_chunk * 4)
            _logger.info("[Loader] Mock校准, 上限由标定约束: %d", upper_bound)

        if self._tian_gui_checker:
            for cap in [100000, 50000, 20000, 10000, 5000, 1000]:
                if not self._tian_gui_checker(cap):
                    upper_bound = min(upper_bound, cap)
                    _logger.info("[Loader] 天规约束: max_chunk <= %d", cap)
                    break

        if self._previous_optimal_chunk is not None:
            chunk = self._previous_optimal_chunk
            if chunk >= lower_bound and chunk <= upper_bound:
                _logger.info("[Loader] ↓ 经验切片复用 chunk=%d", chunk)
                chunk = max(lower_bound, chunk)
            else:
                chunk = self.MIN_CHUNK

        print(f"  [慢启动] start={chunk} upper={upper_bound}", flush=True)
        phase = 0
        while chunk <= upper_bound:
            if self._tian_gui_checker and not self._tian_gui_checker(chunk):
                upper_bound = chunk
                break

            ok, thr, res = self._try_chunk_size(chunk, tokenizer, batch_size, trial_fn)
            self._attempts.append(ChunkAttempt(
                chunk_size=chunk, ok=ok, throughput=thr,
                resource=res, duration_s=0.0,
            ))
            phase += 1
            tag = "S" if phase <= 4 else "s"
            print(f"    [{tag}] chunk={chunk:>6d} ok={ok} thr={thr:>8.1f}samp/s "
                  f"mem={res.mem_percent:.0f}% cpu={res.cpu_percent:.0f}% "
                  f"gpu={res.gpu_percent:.0f}%", flush=True)

            if not ok:
                upper_bound = chunk
                break
            if thr > self._optimal_throughput:
                self._optimal_throughput = thr
                self._optimal_chunk = chunk
            chunk = int(chunk * self.TCP_SLOW_START_FACTOR)

        low = max(lower_bound, self._optimal_chunk // 2) if self._optimal_chunk > lower_bound else lower_bound
        high = min(upper_bound, chunk * 2) if chunk < upper_bound else upper_bound

        if high - low > 2:
            print(f"  [二分搜索] low={low} high={high}", flush=True)
            while high - low > 1:
                mid = (low + high) // 2
                ok, thr, res = self._try_chunk_size(mid, tokenizer, batch_size, trial_fn)
                self._attempts.append(ChunkAttempt(
                    chunk_size=mid, ok=ok, throughput=thr,
                    resource=res, duration_s=0.0,
                ))
                print(f"    [B] chunk={mid:>6d} ok={ok} thr={thr:>8.1f}samp/s "
                      f"mem={res.mem_percent:.0f}%", flush=True)
                if ok:
                    low = mid
                    if thr > self._optimal_throughput:
                        self._optimal_throughput = thr
                        self._optimal_chunk = mid
                else:
                    high = mid

        self._optimal_chunk = low
        self._ewma_chunk = float(self._optimal_chunk)

        self._store_experience()

        print(f"  [结果] optimal_chunk={self._optimal_chunk} "
              f"throughput={self._optimal_throughput:.0f}samp/s", flush=True)
        self._print_attempts_table()
        print(flush=True)
        return self._optimal_chunk

    def _try_chunk_size(
        self, chunk_size: int, tokenizer, batch_size: int,
        trial_fn: Callable = None,
    ) -> Tuple[bool, float, ResourceScore]:
        start_res = self._resource_monitor.monitor()

        if trial_fn is not None:
            ok, thr = trial_fn(chunk_size)
        else:
            ok, thr = self._mock_trial(chunk_size, tokenizer, batch_size)

        end_res = self._resource_monitor.monitor()

        if end_res.is_overloaded or start_res.is_overloaded:
            ok = False

        return ok, thr, end_res

    def _mock_trial(
        self, chunk_size: int, tokenizer, batch_size: int = 4,
    ) -> Tuple[bool, float]:
        sample = self._sample_texts(min(500, chunk_size))
        if not sample:
            return True, 0.0

        t0 = time.perf_counter()
        try:
            ids = tokenizer.encode(" ".join(sample[:min(20, len(sample))]))
        except Exception:
            gc.collect()
            return False, 0.0

        dur = max(time.perf_counter() - t0, 0.001)
        throughput = chunk_size / max(dur, 1e-6)
        return True, throughput

    def _sample_texts(self, n: int) -> list:
        texts: list = []
        for fp in self._discovered[:30]:
            try:
                exts = self._extract_texts_from_path(fp)
                texts.extend(exts)
                if len(texts) >= n:
                    break
            except Exception:
                continue
        return texts[:n]

    def _store_experience(self) -> None:
        if self._cognitive_matrix is not None and hasattr(self._cognitive_matrix, 'frequency_spectrum'):
            try:
                arr = self._cognitive_matrix.frequency_spectrum
                arr_flat = arr.ravel() if arr is not None else np.array([])
                if arr_flat.size > 0:
                    arr_flat[0] = float(self._optimal_chunk)
                self._cognitive_matrix.consciousness_energy = self._optimal_throughput
                _logger.info("[Loader] 经验切片写入认知矩阵: chunk=%d", self._optimal_chunk)
            except Exception:
                import traceback
                _logger.debug('跳过: %s', traceback.format_exc()[-120:])

    def _print_attempts_table(self) -> None:
        if not self._attempts:
            return
        print(f"  {'─'*55}")
        print(f"  {'步':>3s} {'chunk':>7s} {'ok':>5s} {'thr(samp/s)':>12s} {'mem%':>5s} {'cpu%':>5s}")
        for i, a in enumerate(self._attempts):
            mark = "←" if a.chunk_size == self._optimal_chunk else " "
            print(f"  {i:3d} {a.chunk_size:>7d} {str(a.ok):>5s} "
                  f"{a.throughput:>12.1f} {a.resource.mem_percent:>5.0f} "
                  f"{a.resource.cpu_percent:>5.0f} {mark}")

    def calibrate(self, tokenizer, sample_limit: int = 500) -> Tuple[int, int]:
        """标定chunk_size和batch_size"""
        if self._profile is None:
            self.detect_resources()

        safe_ram_mb = self._profile.ram_available_mb * 0.6
        token_bytes = 4

        total_tokens_in_sample = 0
        sampled = 0
        for fp in self._discovered[:100]:
            texts = self._extract_texts_from_path(fp)
            for text in texts[:5]:
                ids = tokenizer.encode(text)
                total_tokens_in_sample += len(ids)
                sampled += 1
                if sampled >= sample_limit:
                    break
            if sampled >= sample_limit:
                break

        if sampled == 0:
            sampled = 1
            total_tokens_in_sample = 100

        avg_tokens = total_tokens_in_sample / sampled
        avg_seq_len = int(avg_tokens)
        avg_seq_len = max(16, min(avg_seq_len, 256))
        bytes_per_sample = avg_seq_len * token_bytes * 4

        chunk_size = int(safe_ram_mb * 1024 * 1024 / max(bytes_per_sample, 1))
        chunk_size = max(50, min(chunk_size, 5000))

        if self._tian_gui_checker:
            for cap in [5000, 2000, 1000, 500]:
                if not self._tian_gui_checker(cap):
                    chunk_size = min(chunk_size, cap)
                    break

        if self._profile.has_cuda:
            vram_mb = self._profile.gpu_vram_free_mb * 0.5
            est_per_batch = avg_seq_len * token_bytes * 2 * 4 / (1024 * 1024)
            batch_size = max(2, min(int(vram_mb / max(est_per_batch, 0.01)), 32))
        else:
            batch_size = 4

        _logger.info(
            "[Loader] 标定: avg_tokens=%d chunk=%d batch=%d",
            avg_seq_len, chunk_size, batch_size,
        )
        return chunk_size, batch_size

    def smooth_chunk_ewma(self, new_chunk: int) -> int:
        self._ewma_chunk = (
            self.EWMA_ALPHA * new_chunk
            + (1.0 - self.EWMA_ALPHA) * self._ewma_chunk
        )
        smoothed = int(self._ewma_chunk)
        smoothed = max(self.MIN_CHUNK, min(smoothed, self.MAX_CHUNK))
        _logger.info("[Loader] EWMA平滑: raw=%d smoothed=%d ewma_state=%.1f",
                      new_chunk, smoothed, self._ewma_chunk)
        return smoothed

    def try_chunk(
        self, chunk_size: int, tokenizer, batch_size: int = 4,
    ) -> Tuple[bool, float]:
        return self._try_chunk_size(chunk_size, tokenizer, batch_size)


__all__ = ["ChunkCalibrationMixin"]