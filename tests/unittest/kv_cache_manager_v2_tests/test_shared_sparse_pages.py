# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""GPU payload pages change owners while their canonical host history stays addressable."""

import ctypes
import os
import sys
import unittest
from importlib.util import find_spec
from typing import TYPE_CHECKING, cast

if not TYPE_CHECKING and find_spec("kv_cache_manager_v2") is not None:
    from kv_cache_manager_v2 import (
        AttentionLayerConfig,
        Batch,
        BatchDesc,
        BufferConfig,
        BufferId,
        CudaStream,
        GpuCacheTierConfig,
        HostCacheTierConfig,
        KVCacheDesc,
        KVCacheManager,
        KVCacheManagerConfig,
        LayerId,
        SparseCacheConfig,
    )
else:
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        AttentionLayerConfig,
        Batch,
        BatchDesc,
        BufferConfig,
        BufferId,
        CudaStream,
        GpuCacheTierConfig,
        HostCacheTierConfig,
        KVCacheDesc,
        KVCacheManager,
        KVCacheManagerConfig,
        LayerId,
        SparseCacheConfig,
    )

_TEST_DIR = os.path.dirname(os.path.abspath(__file__))
_ADDED_TEST_DIR = _TEST_DIR not in sys.path
if _ADDED_TEST_DIR:
    sys.path.insert(0, _TEST_DIR)
try:
    from cuda_test_utils import CachedCudaStream, _unwrap, init_cuda_once  # noqa: E402
finally:
    if _ADDED_TEST_DIR:
        sys.path.remove(_TEST_DIR)

import cuda.bindings.driver as drv  # noqa: E402

WIDTH = 32
LAYERS = (0, 1)
ROLE_BYTES = {"key": 16, "scale": 2}


def _read_gpu(address: int, size: int) -> bytes:
    out = (ctypes.c_ubyte * size)()
    _unwrap(drv.cuMemcpyDtoH(ctypes.addressof(out), address, size))
    return bytes(out)


def _write_gpu(address: int, data: bytes) -> None:
    src = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    _unwrap(drv.cuMemcpyHtoD(address, ctypes.addressof(src), len(data)))


def _pattern(layer: int, token: int, width: int) -> bytes:
    return bytes((layer * 57 + token + i + width) % 251 for i in range(width))


class TestSharedSparsePages(unittest.TestCase):
    def setUp(self):
        init_cuda_once()
        self.stream = CachedCudaStream()
        self.handle = cast(CudaStream, self.stream.handle)
        self.manager = KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=WIDTH,
                cache_tiers=[GpuCacheTierConfig(64 << 20), HostCacheTierConfig(64 << 20)],
                constraints=[
                    BatchDesc(kv_caches=[KVCacheDesc(capacity=8 * WIDTH, history_length=0)])
                ],
                layers=[
                    AttentionLayerConfig(
                        layer,
                        [
                            BufferConfig(role, WIDTH * size, is_sparse=True)
                            for role, size in ROLE_BYTES.items()
                        ]
                        + [BufferConfig("index", 128)],
                        sparse_cache=SparseCacheConfig(
                            num_selected_blocks=40, max_cached_units=64, unit_tokens=1
                        ),
                    )
                    for layer in LAYERS
                ],
                sparse_local_prefill=True,
            )
        )
        self.batch = Batch(
            self.manager,
            self.handle,
            self.manager.sparse_index_table_specs(),
            max_batch_size=1,
            max_blocks_per_seq=8,
            shared_sparse_pages=7,
        )
        self.cache = self.manager.create_kv_cache(None, None)
        self.assertTrue(self.cache.resume(self.handle))
        self.assertTrue(self.cache.resize(3 * WIDTH, 0))

    def tearDown(self):
        self.stream.synchronize()
        if self.cache.batch_row is not None:
            self.batch.remove_kv_cache(self.cache)
        self.cache.close()
        self.batch = None
        self.manager.shutdown()

    def _gpu_page(self, page, layer, role):
        base = self.batch.get_sparse_cache_base_address(LayerId(layer), role)
        return int(base) + (page * len(LAYERS) + layer) * WIDTH * ROLE_BYTES[role]

    def _home(self, ordinal, layer, role):
        slot = self.cache.get_base_page_indices(self.manager.get_layer_group_id(layer))[ordinal]
        scale = self.manager.get_page_index_scale(layer, role)
        base = self.manager.get_mem_pool_base_address(layer, role)
        return int(base) + int(slot) * scale * WIDTH * ROLE_BYTES[role]

    def test_restore_dirty_tail_into_reassigned_pages(self):
        pages = [3, 1, 5]
        restored = [6, 4, 0]
        end = 2 * WIDTH + 1
        self.batch.zero_sparse_home(self.cache, self.cache.capacity)
        self.stream.synchronize()
        for i, page in enumerate(pages):
            for layer in LAYERS:
                for role, size in ROLE_BYTES.items():
                    data = b"".join(_pattern(layer, i * WIDTH + j, size) for j in range(WIDTH))
                    _write_gpu(self._gpu_page(page, layer, role), data)
                    _write_gpu(self._gpu_page(restored[i], layer, role), b"\xff" * len(data))
        self.batch.copy_sparse_prefill_pages(self.cache, pages, 0, WIDTH - 1, True)
        self.batch.copy_sparse_prefill_pages(self.cache, pages, WIDTH - 1, end, True)
        self.batch.copy_sparse_prefill_pages(self.cache, restored, 0, end, False)
        self.stream.synchronize()
        for i, page in enumerate(restored):
            for layer in LAYERS:
                for role, size in ROLE_BYTES.items():
                    n = min(WIDTH, end - i * WIDTH)
                    valid = b"".join(_pattern(layer, i * WIDTH + j, size) for j in range(n))
                    self.assertEqual(
                        ctypes.string_at(self._home(i, layer, role), WIDTH * size),
                        valid + bytes((WIDTH - n) * size),
                    )
                    self.assertEqual(
                        _read_gpu(self._gpu_page(page, layer, role), WIDTH * size),
                        valid + b"\xff" * ((WIDTH - n) * size),
                    )

    def test_default_stream_orders_copy_and_page_binding(self):
        self.cache.suspend()
        self.handle = CudaStream(0)
        self.assertTrue(self.cache.resume(self.handle))
        self.batch = Batch(
            self.manager,
            self.handle,
            self.manager.sparse_index_table_specs(),
            max_batch_size=1,
            max_blocks_per_seq=8,
            shared_sparse_pages=7,
        )
        marker = _pattern(0, 7, ROLE_BYTES["key"])
        _write_gpu(self._gpu_page(3, 0, "key"), marker)
        self.batch.copy_sparse_prefill_pages(self.cache, [3], 0, 1, True)
        self.assertTrue(self.cache.resize(1, 1))
        self.batch.set_sparse_cache_pages(self.batch.add_kv_cache(self.cache), [5, 6])
        self.batch.publish()
        _unwrap(drv.cuStreamSynchronize(0))
        self.assertEqual(ctypes.string_at(self._home(0, 0, "key"), len(marker)), marker)

    def test_decode_resolves_scattered_pages_for_data_and_scales(self):
        import torch

        self.assertTrue(self.cache.resize(3 * WIDTH, 3 * WIDTH))
        for i in range(3):
            for layer in LAYERS:
                for role, size in ROLE_BYTES.items():
                    data = b"".join(_pattern(layer, i * WIDTH + j, size) for j in range(WIDTH))
                    ctypes.memmove(self._home(i, layer, role), data, len(data))
        row = self.batch.add_kv_cache(self.cache)
        with self.assertRaises(RuntimeError):
            self.batch.publish()
        with self.assertRaises(RuntimeError):
            self.batch.set_sparse_cache_pages(row, [7, 0])
        pages = [5, 1]
        self.batch.set_sparse_cache_pages(row, pages)
        self.batch.publish()
        self.stream.synchronize()
        selected = torch.arange(40, dtype=torch.int32, device="cuda")[None]
        out = torch.full((1, 2, 40), -1, dtype=torch.int32, device="cuda")
        torch.cuda.synchronize()
        for layer in LAYERS:
            buffers = [BufferId(layer, role) for role in ROLE_BYTES]
            self.batch.fetch_sparse_pages(buffers, selected, out, self.handle)
            self.stream.synchronize()
            rows = out[0, 0].tolist()
            touched = set()
            for token, index in enumerate(rows):
                page, offset = divmod(index, WIDTH)
                physical, layer_offset = divmod(page, len(LAYERS))
                self.assertEqual(layer_offset, layer)
                self.assertIn(physical, pages)
                touched.add(physical)
                for role, size in ROLE_BYTES.items():
                    self.assertEqual(
                        _read_gpu(self._gpu_page(physical, layer, role) + offset * size, size),
                        _pattern(layer, token, size),
                    )
            self.assertEqual(touched, set(pages))


if __name__ == "__main__":
    unittest.main()
