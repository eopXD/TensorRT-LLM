# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MTP later draft passes address prefilling and decoding requests in the same sparse pool."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.dsa.backend import DSATrtllmAttention

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="DSA page conversion runs on CUDA"
)


@pytest.mark.parametrize("with_decode", [True, False], ids=["mixed", "prefill-only"])
def test_draft_pass_reads_prefill_pages_and_resolved_decode_entries(with_decode):
    def gpu(data):
        return torch.tensor(data, dtype=torch.int32, device="cuda")

    layer = 2
    backend = object.__new__(DSATrtllmAttention)
    backend.layer_idx = layer
    selected = [[0, 4, -1], [1, 3, -1]]
    pages = [[3, 5], [1, -1]]
    lengths = [5, 4]
    wanted = [[44, 68, -1], [21, 23, -1]]
    if with_decode:
        # The last row pads a captured graph. Its selection names valid token
        # ordinals, but the row holds no pages and must yield invalid indices.
        selected += [[1, 4, -1], [0, 1, 2]]
        pages += [[-1, -1], [-1, -1]]
        lengths += [5, 3]
        wanted += [[57, 91, -1], [-1, -1, -1]]
    selected = gpu(selected)
    num_rows = selected.shape[0]

    def fetch(state, layer_idx, decode_selection, requests, kv_lens, *, repeated_selection):
        assert repeated_selection
        assert with_decode and layer_idx == layer
        torch.testing.assert_close(decode_selection, selected[2:])
        assert requests.tolist() == [0, 1]
        assert kv_lens.tolist() == [5, 3]
        # Decode request zero occupies Batch row one.
        return gpu([[[-1, -1, -1]], [[57, -1, -1]]])

    state = SimpleNamespace(
        batch_rows=gpu([1, -1]),
        active_request_count=gpu([int(with_decode)]),
        history_lengths=gpu([0, 4]),
        queries_per_request=1,
        coverage=None,
        layers={
            layer: SimpleNamespace(
                buffer_ids=("key",),
                arena_base_addresses=(0x1000,),
                data_buffer_index=0,
                unit_tokens=1,
            )
        },
        write_layer=layer if with_decode else None,
        write_indices={1: gpu([[[-1]], [[91]]])},
        out_slots={layer: (0,)},
        nvfp4_scratch=None,
    )
    metadata = SimpleNamespace(
        in_mtp_draft_loop=True,
        indexer_skip_topk=True,
        num_contexts=0,
        num_ctx_tokens=0,
        sparse_image_seqs=2,
        num_tokens=num_rows,
        num_seqs=num_rows,
        kv_lens_cuda=gpu(lengths),
        block_table=gpu(pages),
        req_idx_per_token=gpu(list(range(num_rows))),
        sparse_offload_state=state,
        sparse_mla_topk=selected.shape[1],
        sparse_offload_attn_indices=torch.empty_like(selected),
        kv_cache_manager=SimpleNamespace(
            tokens_per_block=4,
            num_local_layers=3,
            layer_offsets={layer: 2},
            fetch_sparse_indices=fetch,
        ),
    )
    forward_args = SimpleNamespace(sparse_runtime_params=SimpleNamespace())
    rows = backend._sparse_offload_arena_indices(selected, metadata, forward_args)
    assert rows.tolist() == wanted
    assert forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr == 0x1000
