#!/usr/bin/env bash
# Run from the checkout root with the local package installed.
set -euo pipefail
: "${MODEL_PATH:?Set MODEL_PATH to the pinned GLM snapshot (only metadata and tokenizer required)}"
export SGLANG_TEST_GLM53_CHECKPOINT="$MODEL_PATH"
tests=(python -m pytest -q -c /dev/null -p no:cacheprovider)
"${tests[@]}" \
  test/registered/unit/models/test_glm53_w4a8.py \
  test/registered/unit/models/test_glm53_launch.py \
  test/registered/unit/models/test_deepseek_quark_block_fp8_loading.py \
  test/registered/unit/layers/quantization/test_compressed_tensors_mixed_precision.py \
  test/registered/unit/mem_cache/test_hisparse_allocator.py \
  test/registered/unit/model_executor/test_hisparse_pool_configurator.py
"${tests[@]}" test/manual/kernels/test_glm53_snapshot.py
"${tests[@]}" -rs \
  test/registered/unit/managers/test_priority_scheduling_disaggregation.py \
  test/registered/unit/disaggregation/test_disaggregation_wire.py \
  test/registered/unit/model_executor/test_pool_configurator.py \
  test/registered/unit/models/test_glmmoedsa_correction_bias_fp32.py \
  test/registered/unit/parser/test_glm53_chat_template.py \
  test/registered/unit/mem_cache/test_decode_retraction_backup.py \
  -k '(echo or hisparse or dsa or glm or rebootstrap or retraction) and not TestDecodeRetractionBackup'
TRITON_INTERPRET=1 "${tests[@]}" \
  test/manual/kernels/test_echo_cache.py \
  test/manual/kernels/test_echo_c4_writeback.py \
  test/manual/perf/test_echo_throughput_check.py \
  test/manual/perf/test_echo_benchmark_stats.py
run=(python -I benchmark/echo/glm53/run.py)
for mode in plain hisparse echo prefetch
do
  "${run[@]}" single "$mode" --dry-run
  if [[ $mode != plain ]]
  then
    "${run[@]}" decode "$mode" --dry-run
  fi
done
"${run[@]}" prefill --dry-run
"${run[@]}" router --dry-run
for workload in 4k128 32k512 32k8k 100k2k
do
  "${run[@]}" bench --workload "$workload" --dry-run
done
