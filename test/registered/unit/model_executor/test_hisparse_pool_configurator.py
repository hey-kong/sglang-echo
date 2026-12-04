import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestHiSparsePoolConfigurator(CustomTestCase):
    def test_echo_defaults_and_overrides(self):
        from sglang.srt.mem_cache.sparsity import factory

        for raw, pool, prefetch in (
            (None, None, False),
            # Existing GLM-5.2 HiSparse / EAGLE deployment.
            (
                '{"top_k":2048,"device_buffer_size":4096,"host_to_device_ratio":5}',
                None,
                False,
            ),
            ('{"echo_pool_size":"auto"}', "auto", False),
            ('{"echo_pool_size": "auto", "echo_prefetch_enabled": true}', "auto", True),
            ('{"echo_pool_size": 136448}', 136448, False),
            ('{"echo_pool_size": null}', None, False),
        ):
            with (
                self.subTest(raw=raw),
                patch.object(
                    factory,
                    "get_memory",
                    return_value=SimpleNamespace(hisparse_config=raw),
                ),
            ):
                extra = factory.parse_hisparse_config().sparse_extra_config
                self.assertEqual(extra["echo_pool_size"], pool)
                self.assertIs(extra["echo_prefetch_enabled"], prefetch)

    def test_echo_auto_sizing(self):
        from sglang.srt.managers.hisparse_coordinator import resolve_auto_echo_pool_size

        allocator = SimpleNamespace(
            compress_ratio=4,
            hisparse_attn_allocator=SimpleNamespace(
                page_size=64, available_size=lambda: 152832
            ),
        )
        for batch, buffer_size, prefill, expected in (
            (256, 1536, 0, 136448),
            (8, 1536, 0, 12288),
            (8, 1537, 0, 12288),  # target rounds down
            (256, 1536, 21504, 131072),  # exactly enough for Top-k
            (256, 1536, 21507, 131072),  # incomplete C4 group
        ):
            with self.subTest(batch=batch, buffer_size=buffer_size, prefill=prefill):
                self.assertEqual(
                    resolve_auto_echo_pool_size(
                        allocator, batch, 512, buffer_size, prefill
                    ),
                    expected,
                )
        for prefill, slots in ((21508, 5440), (102400, 25600)):
            with (
                self.subTest(prefill=prefill),
                self.assertRaisesRegex(ValueError, f"{slots} prefill slots"),
            ):
                resolve_auto_echo_pool_size(allocator, 256, 512, 1536, prefill)
        with self.assertRaisesRegex(ValueError, "target is 130"):
            resolve_auto_echo_pool_size(allocator, 2, 65, 65, 0)

        # MLA keeps full token positions. With page_size=1 the temporary
        # slot used by each decode row also comes from the physical partition.
        allocator.compress_ratio = 1
        allocator.hisparse_attn_allocator.page_size = 1
        allocator.hisparse_attn_allocator.available_size = lambda: 32
        self.assertEqual(resolve_auto_echo_pool_size(allocator, 4, 2, 8, 5), 19)

    def test_echo_auto_reserves_prefill_on_switchable_decode_worker(self):
        from sglang.srt.managers import hisparse_coordinator
        from sglang.srt.mem_cache.sparsity import factory
        from sglang.srt.model_executor import model_runner

        runner = MagicMock(
            max_running_requests=256, effective_logical_max_total_num_tokens=200000
        )
        runner.model_config.context_len = 102400
        runner.model_config.hf_text_config = SimpleNamespace(index_topk=512)
        allocator = runner.token_to_kv_pool_allocator
        allocator.compress_ratio = 4
        allocator.hisparse_attn_allocator.page_size = 64
        allocator.hisparse_attn_allocator.available_size.return_value = 152832
        memory = SimpleNamespace(
            hisparse_config='{"echo_pool_size":"auto","top_k":512,"device_buffer_size":1536}'
        )
        role = SimpleNamespace(
            disaggregation_mode="decode", enable_pd_role_switch=False
        )
        with (
            patch.object(factory, "get_memory", return_value=memory),
            patch.object(model_runner, "get_disagg", return_value=role),
            patch.object(model_runner, "get_parallel") as parallel,
            patch.object(model_runner, "get_exec") as execution,
            patch.object(model_runner, "get_dp_tp_group"),
            patch.object(hisparse_coordinator, "resolve_shared_index_layers"),
            patch.object(hisparse_coordinator, "HiSparseCoordinator") as coordinator,
        ):
            parallel.return_value.dcp_enabled = False
            execution.return_value.overlap.enable_two_batch_overlap = False
            execution.return_value.kernel.enable_deepseek_v4_fp4_indexer = False
            model_runner.ModelRunner.maybe_init_hisparse_coordinator(runner)
            self.assertEqual(coordinator.call_args.kwargs["echo_pool_size"], 136448)
            role.enable_pd_role_switch = True
            with self.assertRaisesRegex(ValueError, "25600 prefill slots"):
                model_runner.ModelRunner.maybe_init_hisparse_coordinator(runner)
            coordinator.assert_called_once()

    def test_echo_prefetch_config_migration(self):
        from sglang.srt.mem_cache.sparsity import factory

        for value in ("0", "0.01"):
            config = SimpleNamespace(
                hisparse_config=f'{{"echo_prefetch_fraction": {value}}}'
            )
            with (
                self.subTest(value=value),
                patch.object(factory, "get_memory", return_value=config),
                self.assertRaisesRegex(ValueError, 'echo_prefetch_enabled": false'),
            ):
                factory.parse_hisparse_config()

    def test_echo_prefetch_config_boolean(self):
        from sglang.srt.mem_cache.sparsity import factory

        for value in ("true", "false", '"false"', "0"):
            config = SimpleNamespace(
                hisparse_config=f'{{"echo_prefetch_enabled": {value}}}'
            )
            with (
                self.subTest(value=value),
                patch.object(factory, "get_memory", return_value=config),
            ):
                if value in ("true", "false"):
                    extra = factory.parse_hisparse_config().sparse_extra_config
                    self.assertIs(extra["echo_prefetch_enabled"], value == "true")
                else:
                    with self.assertRaisesRegex(ValueError, "JSON boolean"):
                        factory.parse_hisparse_config()

    def _compute_cell_size(
        self,
        kv_cache_dtype: torch.dtype,
        *,
        enable_hisparse: bool,
        host_to_device_ratio: int = 1,
    ) -> int:
        num_layers = 2
        hf_config = SimpleNamespace(
            architectures=["GlmMoeDsaForCausalLM"],
            index_topk=2048,
            index_head_dim=128,
        )
        hf_config.get_text_config = lambda: hf_config

        override = get_context().override_server_args(
            enable_hisparse=enable_hisparse,
            hisparse_config=f'{{"host_to_device_ratio": {host_to_device_ratio}}}',
            enable_hierarchical_cache=False,
            disaggregation_mode="null",
            dsa_prefill_backend="flashmla_sparse",
            dsa_decode_backend="flashmla_sparse",
        )
        server_args = override.install()
        self.addCleanup(override.restore)

        kvc = MagicMock(
            use_mla_backend=True,
            kv_cache_dtype=kv_cache_dtype,
            is_draft_worker=False,
            model_config=SimpleNamespace(
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                hf_config=hf_config,
            ),
            layer_info=SimpleNamespace(start_layer=0, end_layer=num_layers),
            server_args=server_args,
        )

        with get_parallel().override(attn_tp_size=1):
            configurator = object.__new__(DefaultPoolConfigurator)
            return configurator._compute_cell_size(kvc, num_layers=num_layers)

    def test_mla_layout_without_hisparse(self):
        for kv_cache_dtype, expected_cell_size in (
            (torch.bfloat16, 2568),
            (torch.float8_e4m3fn, 1576),
        ):
            with self.subTest(kv_cache_dtype=kv_cache_dtype):
                cell_size = self._compute_cell_size(
                    kv_cache_dtype,
                    enable_hisparse=False,
                )
                self.assertEqual(cell_size, expected_cell_size)

    def test_hisparse_indexer_scales_with_ratio(self):
        for host_to_device_ratio, expected_cell_size in (
            (2, 1840),
            (4, 2368),
        ):
            with self.subTest(host_to_device_ratio=host_to_device_ratio):
                cell_size = self._compute_cell_size(
                    torch.float8_e4m3fn,
                    enable_hisparse=True,
                    host_to_device_ratio=host_to_device_ratio,
                )
                self.assertEqual(cell_size, expected_cell_size)


if __name__ == "__main__":
    unittest.main()
