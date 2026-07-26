# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""ROCm AITER MLA metadata compatibility for the pinned vLLM image.

The ROCm vLLM 0.19.1 image includes the query-head repeat behavior from
vllm-project/vllm#35850, but its bundled AITER metadata functions still require
the effective kernel head count to be a multiple of 16. This patch bridges that
packaging gap only for AFD configs.
"""

from __future__ import annotations

import torch
from vllm.config import VllmConfig
from vllm.model_executor.layers.attention.mla_attention import (
    MLACommonMetadataBuilder,
)
from vllm.v1.attention.backends.mla import rocm_aiter_mla as rocm_aiter_mla_module
from vllm.v1.attention.backends.mla.rocm_aiter_mla import (
    AiterMLABackend,
    AiterMLADecodeMetadata,
    AiterMLAMetadata,
    AiterMLAMetadataBuilder,
)
from vllm.v1.kv_cache_interface import AttentionSpec

from afd_plugin.config import parse_optional_afd_config

AITER_MLA_KERNEL_HEADS = 16
AITER_MLA_REPEATABLE_HEAD_COUNTS = frozenset({4, 8})


class AFDAiterMLAMetadataBuilder(AiterMLAMetadataBuilder):
    """Use the repeated kernel head shape with the image's older AITER."""

    _afd_kernel_num_attention_heads: int | None = None

    # Patch reason: the pinned image already repeats 4- or 8-head AFD queries
    # to 16 in AiterMLAImpl, but its older AITER metadata API rejects the
    # original local head count before decode reaches that repeat logic.
    # Patch functionality: copy the pinned upstream initializer and describe
    # the effective repeated 16-head kernel shape to AITER for affected AFD
    # configs. Non-AFD and other head counts delegate to upstream unchanged.
    # Signature: matches upstream; no added parameters.
    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        num_attention_heads = vllm_config.model_config.get_num_attention_heads(
            vllm_config.parallel_config
        )
        if (
            parse_optional_afd_config(vllm_config) is None
            or num_attention_heads not in AITER_MLA_REPEATABLE_HEAD_COUNTS
        ):
            super().__init__(kv_cache_spec, layer_names, vllm_config, device)
            return

        MLACommonMetadataBuilder.__init__(
            self,
            kv_cache_spec,
            layer_names,
            vllm_config,
            device,
            AiterMLAMetadata,
        )

        self.compilation_config = vllm_config.compilation_config
        self.decode_attn_out_dtype = vllm_config.model_config.dtype
        # kernel block size is always 1.
        max_num_pages_per_req = vllm_config.model_config.max_model_len
        max_num_reqs = vllm_config.scheduler_config.max_num_seqs
        max_num_pages = max_num_reqs * max_num_pages_per_req

        # Preparing persistent buffers
        # TODO: we can disambiguate between decode and mixed-prefill decode here
        # so we can only use the persistent buffer if a cudagraph is actually
        # being used.

        # paged_kv_last_page_len is always 1s (kernel block size is always 1),
        # so we create it once and reuse slices in both eager and cudagraph modes.
        self.paged_kv_last_page_len = torch.ones(
            max_num_reqs, dtype=torch.int32, device=device
        )

        # Persistent buffer for paged_kv_indices to avoid blocking boolean mask
        # indexing (block_table_tensor[mask]) which has data-dependent output size.
        self.paged_kv_indices = torch.zeros(
            max_num_pages, dtype=torch.int32, device=device
        )

        from aiter import dtypes, get_mla_metadata_info_v1

        self._num_attention_heads = num_attention_heads
        # ### PATCH START: AFD repeated AITER MLA kernel metadata
        self._afd_kernel_num_attention_heads = AITER_MLA_KERNEL_HEADS
        # ### PATCH END: AFD repeated AITER MLA kernel metadata
        q_dtype = self.decode_attn_out_dtype
        kv_cache_dtype_str = getattr(vllm_config.cache_config, "cache_dtype", "auto")
        if kv_cache_dtype_str in ("fp8", "fp8_e4m3", "fp8_e5m2"):
            kv_cache_dtype_str = "fp8"
        else:
            kv_cache_dtype_str = "bf16"
        kv_dtype = dtypes.d_dtypes.get(kv_cache_dtype_str, dtypes.bf16)
        (
            (work_meta_data_size, work_meta_data_type),
            (work_indptr_size, work_indptr_type),
            (work_info_set_size, work_info_set_type),
            (reduce_indptr_size, reduce_indptr_type),
            (reduce_final_map_size, reduce_final_map_type),
            (reduce_partial_map_size, reduce_partial_map_type),
        ) = get_mla_metadata_info_v1(
            max_num_reqs,
            1,
            # ### PATCH START: AFD repeated AITER MLA kernel metadata
            self._afd_kernel_num_attention_heads,
            # ### PATCH END: AFD repeated AITER MLA kernel metadata
            q_dtype,
            kv_dtype,
            is_sparse=False,
            fast_mode=True,
        )
        self._mla_work_meta_data = torch.empty(
            work_meta_data_size, dtype=work_meta_data_type, device=device
        )
        self._mla_work_indptr = torch.empty(
            work_indptr_size, dtype=work_indptr_type, device=device
        )
        self._mla_work_info_set = torch.empty(
            work_info_set_size, dtype=work_info_set_type, device=device
        )
        self._mla_reduce_indptr = torch.empty(
            reduce_indptr_size, dtype=reduce_indptr_type, device=device
        )
        self._mla_reduce_final_map = torch.empty(
            reduce_final_map_size, dtype=reduce_final_map_type, device=device
        )
        self._mla_reduce_partial_map = torch.empty(
            reduce_partial_map_size,
            dtype=reduce_partial_map_type,
            device=device,
        )

        if self.compilation_config.cudagraph_mode.has_full_cudagraphs():
            self.paged_kv_indptr = torch.zeros(
                max_num_reqs + 1, dtype=torch.int32, device=device
            )

            self.qo_indptr = torch.zeros(
                max_num_reqs + 1, dtype=torch.int32, device=device
            )

    # Patch reason: the pinned AITER decode metadata call must use the same
    # effective 16-head shape as the repeated query passed to its decode kernel.
    # Patch functionality: copy the pinned upstream decode metadata builder and
    # substitute only the effective kernel head count for affected AFD configs.
    # Non-AFD and other head counts delegate to upstream unchanged.
    # Signature: matches upstream; no added parameters.
    def _build_decode(
        self,
        block_table_tensor: torch.Tensor,
        seq_lens_device: torch.Tensor,
        max_seq_len: int,
        query_start_loc_cpu: torch.Tensor,
        query_start_loc_device: torch.Tensor,
        num_decode_tokens: int,
        dcp_tot_seq_lens_device: torch.Tensor | None,
    ) -> AiterMLADecodeMetadata:
        if self._afd_kernel_num_attention_heads is None:
            return super()._build_decode(
                block_table_tensor,
                seq_lens_device,
                max_seq_len,
                query_start_loc_cpu,
                query_start_loc_device,
                num_decode_tokens,
                dcp_tot_seq_lens_device,
            )

        # kernel block size is always 1, although the kv block size is not 1.
        device = self.device
        num_reqs = seq_lens_device.size(0)

        # kernel block size is always 1, so each page has exactly 1 token.
        # last_page_len is always 1 - just slice the pre-initialized buffer.
        paged_kv_last_page_len = self.paged_kv_last_page_len[:num_reqs]

        paged_kv_indptr = torch.cat(
            [
                torch.zeros(1, dtype=seq_lens_device.dtype, device=device),
                seq_lens_device.cumsum(dim=0, dtype=torch.int32),
            ]
        )
        qo_len = query_start_loc_cpu[1:] - query_start_loc_cpu[:-1]
        max_qo_len = qo_len.max().item()

        if self.compilation_config.cudagraph_mode.has_full_cudagraphs():
            self.paged_kv_indices.fill_(-1)
        rocm_aiter_mla_module._copy_page_indices_kernel[(num_reqs,)](
            self.paged_kv_indices,
            block_table_tensor,
            block_table_tensor.stride(0),
            paged_kv_indptr,
            BLOCK_SIZE=1024,
        )
        paged_kv_indices = self.paged_kv_indices

        if self.compilation_config.cudagraph_mode.has_full_cudagraphs():
            self.paged_kv_indptr[: 1 + num_reqs].copy_(
                paged_kv_indptr, non_blocking=True
            )
            self.paged_kv_indptr[1 + num_reqs :].fill_(paged_kv_indptr[-1])
            paged_kv_indptr = self.paged_kv_indptr[: 1 + num_reqs]

            # paged_kv_last_page_len already uses the pre-initialized buffer slice
            # (set above), so no copy needed - buffer is always 1s.

            self.qo_indptr[: 1 + num_reqs].copy_(
                query_start_loc_device, non_blocking=True
            )
            self.qo_indptr[1 + num_reqs :] = query_start_loc_device[-1]
            qo_indptr = self.qo_indptr[: 1 + num_reqs]

        else:
            qo_indptr = torch.arange(
                0, num_reqs + 1, step=1, dtype=torch.int32, device=device
            )

        from aiter import get_mla_metadata_v1

        get_mla_metadata_v1(
            qo_indptr,
            paged_kv_indptr,
            paged_kv_last_page_len,
            # ### PATCH START: AFD repeated AITER MLA kernel metadata
            self._afd_kernel_num_attention_heads,
            # ### PATCH END: AFD repeated AITER MLA kernel metadata
            1,
            True,
            self._mla_work_meta_data,
            self._mla_work_info_set,
            self._mla_work_indptr,
            self._mla_reduce_indptr,
            self._mla_reduce_final_map,
            self._mla_reduce_partial_map,
            page_size=1,
            kv_granularity=16,
            max_seqlen_qo=max_qo_len,
            uni_seqlen_qo=max_qo_len,
            fast_mode=True,
        )

        attn_metadata = AiterMLADecodeMetadata(
            block_table=block_table_tensor,
            seq_lens=seq_lens_device,
            paged_kv_indptr=paged_kv_indptr,
            paged_kv_indices=paged_kv_indices,
            paged_kv_last_page_len=paged_kv_last_page_len,
            qo_indptr=qo_indptr,
            dcp_tot_seq_lens=dcp_tot_seq_lens_device,
            max_qo_len=max_qo_len,
            attn_out_dtype=self.decode_attn_out_dtype,
        )

        return attn_metadata


# Patch reason: affected AFD ROCm configs need the compatibility metadata
# builder while the pinned image still bundles the older AITER metadata API.
# Patch functionality: select the AFD subclass, which delegates unchanged for
# non-AFD configs and unaffected head counts.
# Signature: matches upstream; no added parameters.
@staticmethod
def get_builder_cls() -> type[AiterMLAMetadataBuilder]:
    # ### PATCH START: AFD ROCm AITER MLA metadata compatibility
    return AFDAiterMLAMetadataBuilder
    # ### PATCH END: AFD ROCm AITER MLA metadata compatibility


AiterMLABackend.get_builder_cls = get_builder_cls

__all__ = [
    "AFDAiterMLAMetadataBuilder",
    "AITER_MLA_KERNEL_HEADS",
    "AITER_MLA_REPEATABLE_HEAD_COUNTS",
    "get_builder_cls",
]
