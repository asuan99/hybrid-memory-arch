# 07. 코드 리딩 리스트

기준 트리: [../sglang/](../sglang/) = upstream SGLang `25ce8063` (논문 baseline과 동일 revision).
경로는 `sglang/python/sglang/srt/` 기준이고, 라인 번호는 이 revision에서 확인한 값이다.

우선순위 표기
- **★★★** 구현 전에 반드시 정독
- **★★** 해당 Phase 착수 시 정독
- **★** 필요할 때 참조

각 항목의 "읽으며 답할 질문"에 답을 적어 두면 그대로 설계 메모가 된다.

---

## 0. 먼저 볼 것 (하루 분량)

| 순서 | 파일 | 이유 |
|---|---|---|
| 1 | `mem_cache/README.md` | 메모리 계층 전체 지도. allocation → hybrid_cache → allocator → pool → pool_host → storage |
| 2 | `utils/cuda_vmm_utils.py` :515–:668 (`VmmReservation`) | TCP의 물리 페이지 조작이 이 클래스 위에 선다 |
| 3 | `layers/moe/dwdp/page_pool.py` 전체 (126줄), `weight_buffer.py` :98–:200, `weight_manager.py` 전체 (142줄) | **Cache Streamer와 거의 같은 구조**(레이어 VA → 2슬롯 alias, copy stream prefetch)가 MoE 가중치용으로 이미 있다 |
| 4 | `mem_cache/memory_pool.py` :1963–:2540 (`MHATokenToKVPool`) | KV 버퍼 생성과 get/set 계약 |
| 5 | `kernels/ops/kvcache/hisparse.py` :271–:400, `managers/hisparse_coordinator.py` :111–:330 | decode 중 graph 안에서 host KV를 읽는 유일한 선례 |

---

## A. 메모리 풀 — TCP가 교체하는 계층

### A1. ★★★ `utils/cuda_vmm_utils.py` (1241줄)
- `check_drv` :61, `tensor_from_pointer` :72, `make_rw_access_desc` :152
- `make_device_allocation_prop` :269, `get_device_granularity` :322, `align_up` :330
- `VmmReservation` :515 — `map` :545(새 핸들 생성+매핑), `map_existing` :608(기존 핸들 매핑 = alias), `close` :645
- `BumpArenaStub` :410 — VMM 영역을 `torch.cuda.MemPool`로 노출하는 C stub
- 프로세스 간 핸들 공유 `export_shareable_handles` :724, `exchange_posix_fds` :792 (P/D 분리 확장 시)

읽으며 답할 질문
- `close(release_handles=False)`가 매핑만 풀고 핸들은 남기는가? 핸들 수명 관리를 누가 하는가?
- unmap 전용 API가 없다. `cuMemUnmap`을 어디에 추가하는 게 자연스러운가?

### A2. ★★★ `mem_cache/kv_vmm_backing.py` (278줄)
- `KvVmmArena` :27, `commit_range` :69 — 증가 전용 backing
- `KvVmmBufferOwner` :144, `ensure_prefix` :248, `finalize` :254

질문
- 버퍼(레이어 K/V)마다 VA 구간이 어떻게 배치되는가? 버퍼 사이 간격이 granularity 정렬인가?
- shrink를 넣으려면 `_back_spans` :232의 어떤 가정을 깨야 하는가?

### A3. ★★★ `mem_cache/memory_pool.py` (5718줄)
- `ReqToTokenPool` :272 — `alloc` :311, `free` :354
- `MambaPool` :395 — `State`(conv, temporal), 텐서 생성 :597–:640 (page-major 분기 :597, 기본 분기 :611/:637), `copy_from` :1033, `mamba2_layer_cache` :972
- `HybridReqToTokenPool` :1225 — `alloc` :1435, `get_mamba_indices` :1492, `free_mamba_cache` :1664, `register_layer_transfer_counter` :1430
- `KVCache` :1823 — get/set 추상 계약 :1909–:1930, `post_capture_active` :1825
- `MHATokenToKVPool` :1963 — `_create_buffers` :2141, 일반 할당 :2313/:2317, `_build_kv_buffer_descs`, `_alloc_post_capture_buffers` :2361(`KvVmmBufferOwner` :2364), `get_key_buffer` :2500, `get_kv_buffer` :2536, `set_kv_buffer` :2539
- `HybridLinearKVPool` :3784 — attention 레이어만 KV를 갖는 래퍼, `_wait_for_layer`, `get_key_buffer` :4044, `get_kv_buffer` :4058, `set_kv_buffer` :4107

질문
- post-capture 경로가 켜지는 조건은? (`kv_pool_runtime.py`의 `is_post_capture_kv_active`)
- KV 텐서의 row 0(패딩)과 `page_size` 여유분이 VMM 페이지 경계와 어떻게 맞물리는가?
- `HybridLinearKVPool.get_kv_buffer`가 Streamer의 alias 텐서를 돌려주는 단일 지점이 될 수 있는가?
- Mamba state 텐서가 `[layer, slot, ...]`인지 page-major인지 결정하는 조건은?

### A4. ★★ `mem_cache/allocator/`
- `base.py` `BaseTokenToKVPoolAllocator` :41 — `available_size`, `free_group_begin/end`, `resize` :200
- `paged.py` `PagedTokenToKVPoolAllocator` :116 — `alloc_extend` :183, `alloc_decode` :231, `free` :270
- `mamba.py` `MambaSlotAllocator` :30 (88줄)
- 비교용: `unified_sub_pool.py` `MultiEndedAllocator` :267(UMP의 양끝 할당), `unified_mamba.py` :42

질문
- free list가 GPU 텐서인가 CPU인가? park(free list에서 일시 제거)를 어디에 넣는가?
- `resize`(:200)는 무엇을 위해 있는가? TCP의 grow/shrink와 겹치는가?

### A5. ★★ 풀 크기 결정 — `mem_cache/kv_cache_configurator.py` (2625줄), `model_executor/pool_configurator.py` (1361줄)
- Mamba slot 배수 상수 `kv_cache_configurator.py:167–:172`
- `_derive_pool_sizes` :400, `_init_pools` :457, `_handle_max_mamba_cache` :2401 (`mamba_full_memory_ratio` 적용 :2511)
- `pool_configurator.py` `DefaultPoolConfigurator` :198, `_compute_cell_size` :296
- 인자: `arg_groups/fields/schedule.py` `max_mamba_cache_size` :199, `mamba_full_memory_ratio` :203 (기본 0.9)

질문
- 정적 state:KV 분할이 계산되는 정확한 식은? TCP 초기 분할을 어디서 주입하는가?
- running 요청 상한이 Mamba slot 수로 묶이는 지점은?

### A6. ★ 비교 대상 UMP — `mem_cache/unified_memory_pool.py` (2086줄), `arg_groups/kv_cache_hook.py`
- `UnifiedKVPool` :293, `SubPoolSpec`들 :74–:250
- `handle_unified_memory_pool` :197, HiCache 거부 :256
- `arg_groups/fields/memory.py` `enable_unified_memory` :80 (도움말에 제약 목록)

질문: 논문 Table 2의 서술(양끝 할당, envelope 복사, HiCache 거부)이 코드와 일치하는가?

### A7. ★ `mem_cache/mamba_checkpoint_pool.py` (373줄)
요청당 checkpoint slot 관리. TCP의 donor 후보(cold checkpoint)를 판단할 때 필요.

---

## B. Host 캐시와 전송 — Streamer의 소스

### B1. ★★★ `mem_cache/pool_host/mha.py` (1452줄)
- `MHATokenToKVPoolHost` :74, `init_kv_buffer` :167
- `load_to_device_per_layer` :251, `backup_from_device_all_layer` :416
- `get_page_buffer_meta` :640

질문
- 레이아웃(`layer_first`, `page_first` 등)별 host 버퍼 shape은? 한 레이어의 한 요청 prefix가 host에서 연속인가?
- 전송 커널은 무엇을 쓰는가(sgl-kernel `transfer_kv_*` vs jit)?

### B2. ★★ `mem_cache/pool_host/mamba.py` (706줄), `pool_host/group.py`
- `MambaPoolHost` :67, `load_to_device_per_layer` :499, `backup_from_device_all_layer` :548

### B3. ★★★ `managers/cache_controller.py` (1347줄)
- `LayerLoadingEvent` :54, `LayerDoneCounter` :72
- `HiCacheController` :284 — `write` :794, `load` :842, `start_loading` :942

질문
- 레이어 단위 로드가 prefill에서 어떻게 소비되는가? 왜 graph와 호환되지 않는가?
- Streamer의 prefill 경로에 이것을 그대로 쓸 수 있는가?

### B4. ★★ `mem_cache/hybrid_cache/hybrid_cache_controller.py` (964줄), `hybrid_pool_assembler.py` (2157줄)
- `HybridCacheController` :107, `write` :324, `load` :515
- `build_hybrid_mamba_stack` (assembler) — Mamba 모델의 풀·host 풀 조립

### B5. ★★ Radix cache — `mem_cache/unified_radix_cache.py`, `mem_cache/unified_cache/components/{full,mamba}.py`, `mem_cache/hiradix_cache.py`
- `UnifiedRadixCache` :161 — `match_prefix` :555, `insert` :583, `evict` :603, `cache_finished_req` :959
- `FullComponent` :43 (`evict_component` :160, `build_hicache_transfers` :344), `MambaComponent` :59
- 비교용 구버전: `mem_cache/mamba_radix_cache.py`

질문
- 노드 접근 시각을 어디서 읽어 cold(τ초) 판정을 할 수 있는가?
- host에 사본이 있는 prefix 길이 h를 admission 시점에 어떻게 얻는가?

### B6. ★★★ HiSparse — `managers/hisparse_coordinator.py` (1050줄), `kernels/ops/kvcache/hisparse.py`, `mem_cache/hisparse_memory_pool.py`
- 코디네이터 :111, 스트림 정의 :208–:211, `set_decode_producer_stream` :318
- 커널 래퍼 `load_cache_to_device_buffer_mla` :350, JIT 모듈 빌드 `_jit_sparse_module` :170
- graph 연동: `decode_cuda_graph_runner.py` :976–:980(캡처), :1399–:1400(replay 전 `num_real_reqs`)

질문
- 커널이 host 메모리를 UVA로 직접 읽는가, DMA를 쓰는가?
- 가변 길이(실제 요청 수)를 graph에 어떻게 전달하는가? Streamer의 step별 전송 계획 전달에 같은 방식을 쓸 수 있는가?

---

## C. CUDA graph와 attention — handshake 삽입 지점

### C1. ★★★ `model_executor/runner/decode_cuda_graph_runner.py` (1569줄)
- `DecodeCudaGraphRunner` :214, `capture` :987, `capture_one_shape` :1105
- `load_batch` :1228 — replay 전 정적 버퍼 채우기. 끝부분 :1385–:1407이 step별 메타데이터 기록 위치
- `execute` :1414, `backend.replay` :1444

질문
- 캡처 시 attention 레이어 사이에 커스텀 커널을 넣으면 graph 노드로 그대로 기록되는가?
- graph replay와 다른 스트림의 copy 제출 순서를 어떻게 보장하는가?

### C2. ★★ `model_executor/runner_backend/full_cuda_graph_backend.py`, `model_executor/cuda_graph_buffer_registry.py` (1048줄)
- `CudaGraphBufferRegistry` :264, `register_slot` :313, `fill_from` :381 — Streamer용 정적 버퍼(슬롯 테이블, copy run)를 등록할 곳

### C3. ★★★ `layers/attention/hybrid_linear_attn_backend.py` (1547줄)
- `MambaAttnBackendBase` :49, `init_cuda_graph_state` :503, `_replay_metadata` :639
- `Mamba2AttnBackend` :957
- `HybridLinearAttnBackend` :1075 — full attention vs linear 분기 :1130, :1152

질문: attention 레이어 진입/종료에 대기·해제 커널을 넣는다면 이 분기점이 가장 좁은 seam인가?

### C4. ★★ `layers/attention/flashinfer_backend.py` (A100 기본), `layers/attention/flashattention_backend.py`
- flashinfer `get_kv_buffer` 호출 :1332, :1383–:1384, :1494
- FA3 `get_kv_buffer` :1250

질문: KV를 "레이어 텐서 + 토큰 인덱스"로만 접근하는가? alias된 텐서를 넘겨도 인덱싱이 그대로 맞는가?

### C5. ★ `layers/attention/mamba/mamba.py`, `mamba2_metadata.py`
Mamba2 mixer가 conv/SSM state를 slot 인덱스로 읽고 쓰는 방식. Mamba state를 slot-major로 바꿀 경우 영향 범위 확인.

### C6. ★ 커널 빌드 — `python/sglang/kernels/jit/`, `kernels/ops/kvcache/`
graph에 들어갈 대기/해제 커널과 copy-run 커널을 HiSparse와 같은 JIT 방식으로 빌드.

---

## D. 스케줄러 — Algorithm 1 삽입 지점

### D1. ★★★ `managers/scheduler.py` (6019줄)
- `event_loop_normal` :1920, `event_loop_overlap` :1955
- `check_hicache_events` 호출 :3610, `get_next_batch_to_run` :3615
- `get_new_batch_prefill` :3783 → `_get_new_batch_prefill_raw` :3810
  - `req.init_next_round_input(tree_cache)` :3972 ← (n_s, n_f, h)가 확정되는 지점
  - `adder.add_one_req` :3983
  - `ready_to_load_host_cache` :4068
- `update_running_batch` :4154, `run_batch` :4298 (`forward_ct += 1` :4305 ← epoch 콜백)
- `process_batch_result` :4715

### D2. ★★★ `managers/schedule_policy.py` (1439줄)
- `PrefillAdder` :558, `rem_total_tokens` :711, `_check_prefill_budget` :728, `_mamba_gap_budget_for_req` :745
- `add_one_req` :1156 — `init_load_back` :1210, `_select_prefill_admission` :1267, `_commit_prefill_admission` :1347

질문
- 지금 Mamba slot 부족은 admission에서 어떻게 감지되는가? (`_mamba_gap_budget_for_req`)
- "resident 영역 경합" 판정에 쓸 `room(G)`를 기존 budget 값으로 계산할 수 있는가?

### D3. ★★ `mem_cache/prefill_budget.py` (413줄)
- `PrefillBudget` :61, `check_prefill` :98, `reserve` :139

### D4. ★★ `managers/schedule_batch.py`, `mem_cache/allocation.py`
- `prepare_for_extend` :2678, `check_decode_mem` :3195, `retract_decode` :3214, `prepare_for_decode` :3470
- `allocation.py` `alloc_req_slots` :289, `alloc_for_extend` :344, `alloc_for_decode` :587, `assign_req_to_token_pool` :654

질문: streamed 요청의 `req_to_token`이 prefix는 streaming row, 생성 토큰은 resident row를 가리키게 하려면 어느 함수를 바꾸는가?

---

## E. 모델과 dummy 로딩

### E1. ★★ `configs/nemotron_h.py` (559줄)
- 레이어 문자 :35–:38, `layers_block_type`/`hybrid_override_pattern` 해석 :167–:200

### E2. ★★ `models/nemotron_h.py` (1349줄)
- `NemotronHAttention`의 `RadixAttention(layer_id=...)` :692–:697
- `ALL_DECODER_LAYER_TYPES` :812, 패턴으로 레이어 생성 :852

### E3. ★ `model_loader/loader.py`
- `DummyModelLoader` :1606, `initialize_dummy_weights` :1644

### E4. ★ `configs/mamba_utils.py` (376줄)
- `mamba2_state_dtype` :47 (SSM state 기본 fp32), `mamba_cache_per_req` :116, conv/temporal shape :222–:230

---

## F. 테스트와 벤치마크 (repo root 기준)

| 경로 | 용도 |
|---|---|
| `test/registered/unit/mem_cache/test_mamba_unittest.py` | Mamba 풀과 radix cache 단위 테스트 하네스 |
| `test/registered/mem_cache/test_post_capture_kv_sizing.py` | VMM post-capture KV 경로 테스트. TCP 단위 테스트의 출발점 |
| `test/registered/unit/mem_cache/test_unified_tri_pool.py` | UMP 테스트. 비교 실험 구성 참고 |
| `test/registered/hicache/test_qwen35_hicache.py` | hybrid 모델 + HiCache 통합 테스트 |
| `test/manual/models/test_nvidia_nemotron_nano_v2.py` | Nemotron-H 실행 설정 |
| `benchmark/hicache/bench_multiturn.py`, `bench_mix.py` | 혼합 multi-turn 워크로드 드라이버의 출발점 |

---

## G. 외부 참고

| 자료 | 이유 |
|---|---|
| `/usr/local/cuda-12.9/include/cuda.h` `cuMemMap` 주석 (:13160 부근) | offset은 0이어야 함, 매핑되지 않은 VA에만 map 가능, map 후 `cuMemSetAccess` 필요 |
| `/usr/local/cuda-12.9/include/cuda_runtime_api.h` `cudaMemcpyBatchAsync` :7333 | 논문의 전송 API. A100 클러스터 CUDA 버전이 12.8 이상인지 확인 필요 |
| `cuda.h`의 `cuStreamWaitValue32`/`cuStreamWriteValue32` | handshake 대안 |
| vAttention (ASPLOS 2025) | VMM 기반 KV 풀의 원 설계 |
| 로컬 vLLM 0.12.0 `~/.local/lib/python3.10/site-packages/vllm/v1/core/kv_cache_coordinator.py` | `HybridKVCacheCoordinator`. 논문이 감사한 revision보다 오래됨 |

---

## Phase별 읽기 순서 요약

| Phase | 정독 | 참조 |
|---|---|---|
| 0 프리미티브 | A1, DWDP(0장 3번), B6 커널 부분, G | C6 |
| 1 dummy 모델·baseline | E1–E4, A5, F | A6 |
| 2 TCP | A1–A4, A5 | A6, A7, B5 |
| 3 Scheduler | D1–D3, B5 | D4 |
| 4 Streamer | C1–C4, B1, B3, B6, D4 | B2, B4, C5 |
