# 06. TideCache 재구현 계획

TideCache 구현체는 공개되지 않았다. 이 계획은 논문에 공개된 알고리즘만으로 세 컴포넌트를 다시 만드는 것을 목표로 한다. 논문에 적히지 않아 재구현 쪽에서 정한 부분은 **[설계 결정]** 으로 표시한다.

## 0. 확정된 전제

| 항목 | 결정 |
|---|---|
| 기반 코드 | upstream SGLang, 논문 baseline과 같은 revision `25ce8063` (2026-09-17). [sglang/](../sglang/)에 shallow clone으로 고정 |
| 개발 환경 | 로컬 RTX 5060 Ti 16 GB, CUDA 12.9, driver 580 |
| 평가 환경 | A100 (KISTI 클러스터) |
| 검증 모델 | Nemotron-H Nano v2 9B 치수의 dummy 모델, attention:Mamba 비율 sweep |
| 구현 순서 | 프리미티브 검증 → dummy 모델과 baseline → TCP → Scheduler → Streamer → 평가 |

## 1. 조사로 바뀐 그림

`25ce8063`을 직접 읽어 보니 논문이 새로 만든 것처럼 보이는 부품 상당수가 이미 upstream에 있다. 재구현은 "새로 짓기"보다 "기존 부품을 잇고 빠진 부분을 채우기"에 가깝다.

| TideCache 요소 | upstream에 이미 있는 것 | 빠진 것 |
|---|---|---|
| 고정 VA + 물리 페이지 backing | `utils/cuda_vmm_utils.py`의 `VmmReservation`(:515, `map`/`map_existing`), `mem_cache/kv_vmm_backing.py`의 `KvVmmArena`·`KvVmmBufferOwner`. KV 버퍼를 VMM 위에 만드는 post-capture 경로(`memory_pool.py:2361`) | 증가만 가능. unmap, 핸들 회수, subpool 간 재배분이 없음. Mamba 풀은 VMM 경로 자체가 없음 |
| 레이어별 VA를 2개 물리 슬롯에 alias | `layers/moe/dwdp/page_pool.py`의 `PagePool.map_pages`와 `weight_buffer.py`의 `buffer_index_for_layer`(:197): MoE 가중치를 **레이어 % 2 슬롯**에 alias 매핑 | KV에 적용한 사례 없음 |
| 2슬롯 double buffer prefetch | `layers/moe/dwdp/weight_manager.py`: copy stream + prefetch/consume 이벤트로 WAR/RAW 처리(:77–:127) | 이벤트 기반이라 매 step 바뀌는 전송을 CUDA graph 안에 넣지 못함 |
| decode 중 host→GPU KV 읽기 (graph 내부) | HiSparse: `kernels/ops/kvcache/hisparse.py`의 `load_cache_to_device_buffer_mla`(:350). pinned host 메모리를 커널이 UVA로 직접 읽고, graph에 캡처되며, 실제 요청 수는 replay 직전 `num_real_reqs.fill_`(`decode_cuda_graph_runner.py:1399`)로 전달 | MLA·sparse 전용 |
| 레이어 단위 host→GPU 로드 (prefill) | `managers/cache_controller.py`의 `LayerDoneCounter`(:72), `start_loading`(:942), `pool_host/mha.py`의 `load_to_device_per_layer`(:251) | graph 비호환 (CPU 쪽 대기) |
| 동적 공유 풀 (비교 대상) | `mem_cache/unified_memory_pool.py`, `--enable-unified-memory` | HiCache와 함께 쓸 수 없음(`arg_groups/kv_cache_hook.py:256`). 논문 Table 2와 일치 |
| 정적 state:KV 분할 | `mamba_full_memory_ratio`(기본 0.9, `arg_groups/fields/schedule.py:203`), `kv_cache_configurator.py`의 `_handle_max_mamba_cache`(:2401), 요청당 Mamba slot 배수 상수(:167–:172) | 이것이 TCP가 대체할 대상 |

결론: 가장 큰 리스크로 봤던 "같은 물리 핸들을 여러 VA에 매핑"은 DWDP가 이미 하고 있다. 남은 핵심 리스크는 (1) 매 step 가변 전송을 graph 안에서 동기화하는 방법, (2) Mamba state처럼 2 MiB보다 큰 객체의 페이지 단위 회수다.

## 2. Dummy 모델군

### 2.1 치수

Nemotron-Nano-9B-v2 config를 그대로 쓰고 `hybrid_override_pattern`만 바꾼다. `--load-format dummy`(`model_loader/loader.py:1606` `DummyModelLoader`)로 가중치 없이 띄운다.

- hidden 4480, attention 40 heads / KV 8 heads × 128, Mamba 128 heads × 80, d_state 128, n_groups 8, d_conv 4, vocab 131072
- 원본 패턴: 56 레이어 = Mamba 27 + attention 4 + MLP 25. attention이 14, 21, 30, 39번에 몰린 **비균일 1:6.75**
- 문자 의미: `M` Mamba2, `*` attention, `-` MLP, `E` MoE (`configs/nemotron_h.py:35–38`)

### 2.2 비율과 패턴 규칙

mixer(`M` 또는 `*`) 뒤마다 MLP(`-`)를 하나 둔다. attention 수 A를 정하면 mixer 수는 A(k+1)이고, attention은 mixer 열에 균등 간격으로 배치한다. mixer 수는 30–32로 원본(31)과 맞췄다.

| 이름 | A : M | mixer 수 | 비고 |
|---|---|---|---|
| r1 | 16 : 16 | 32 | 요청 비율 1:1 |
| r2 | 10 : 20 | 30 | 요청 비율 1:2 |
| r3 | 8 : 24 | 32 | 요청 비율 1:3 |
| r4 | 6 : 24 | 30 | 요청 비율 1:4 |
| **r7** | 4 : 28 | 32 | 추가. 논문 Ring-2.6(1:7)과 같음. 슬롯 점유 M/L = 50%로 스트리밍에 가장 불리 |
| **orig** | 4 : 27 | 31 | 추가. 원본 패턴 그대로. 비균일 간격에서 레이어별 deadline 검증 |
| **r3-clustered** | 8 : 24 | 32 | 추가. r3과 같은 비율에 attention을 앞쪽에 몰아 배치. 간격 불균일의 효과만 분리 |
| **attn-only** | 32 : 0 | 32 | 추가. bounded-state 구간이 없는 대조군. TCP는 할 일이 없고 Streamer는 attention끼리만 overlap |

r1–r4는 레이어 수(60–64)와 MLP 수가 조금씩 다르다. 비율 간 비교는 절대 latency보다 "같은 비율 안에서 baseline 대비 개선율"로 한다.

### 2.3 비율별 캐시 특성 (TP1, KV bf16, SSM state fp32)

SGLang 기본값은 SSM state fp32다(`configs/mamba_utils.py:47` `mamba2_state_dtype`). Mamba 레이어 하나의 요청당 state는 conv 72 KiB + SSM 5.0 MiB = **5.07 MiB**, attention 레이어 하나의 토큰당 KV는 **4 KiB**다.

| 이름 | 토큰당 KV | 요청당 state (slot 1개) | KV = state가 되는 context | streamed prefix 점유 M/L |
|---|---|---|---|---|
| r1 | 64 KiB | 81 MiB | 1.3K | 12.5% |
| r2 | 40 KiB | 101 MiB | 2.6K | 20.0% |
| r3 | 32 KiB | 122 MiB | 3.9K | 25.0% |
| r4 | 24 KiB | 122 MiB | 5.2K | 33.3% |
| r7, orig | 16 KiB | 137–142 MiB | 8.8–9.1K | 50.0% |
| attn-only | 128 KiB | 0 | — | 6.3% |

읽는 법:
- SGLang은 running 요청 하나에 state slot을 여러 개 예약한다(checkpoint 포함, `kv_cache_configurator.py:167` 기본 배수 3). 실제 요청당 state는 위 값의 2–3배다.
- 짧은 chat 요청(1K 내외)은 모든 비율에서 state가 KV보다 크다. 긴 agent 세션(40K+)은 KV가 압도한다. 두 부류가 섞이면 고정 분할이 반드시 한쪽에서 막힌다. **TCP의 이득이 이 모델군에서 크게 나타날 조건이 갖춰져 있다.**
- 비율이 1:1에 가까울수록 L이 커져 M/L 절감은 커지지만, step당 전송량 L·A·b도 커진다(아래 식 (1)).

### 2.4 플랫폼 제약

- 9B bf16 가중치는 약 18 GB라 로컬 16 GB에 올라가지 않는다. **로컬은 같은 패턴과 같은 KV/state 치수에 hidden과 MLP 폭만 줄인 mini 변형**으로 기능을 검증한다. 캐시 geometry가 같으므로 메모리 동작은 동일하다.
- 9B 치수의 성능 측정은 A100에서 한다.
- Nemotron-H는 triton attention backend를 쓸 수 없다(server args 검증). A100 기본은 flashinfer, 로컬 Blackwell 소비자 GPU에서 어떤 backend가 선택되는지는 Phase 1에서 확인한다.

## 3. 단계별 계획

각 Phase는 독립 검증 지점을 가진다. "검증"란의 Fig./식 번호는 논문 기준이다.

### Phase 0. 프리미티브 검증 — `proto/`, SGLang과 독립

| 항목 | 내용 | 통과 조건 |
|---|---|---|
| P0-1 VMM remap | `VmmReservation` 패턴으로 VA 예약 → 2 MiB 핸들 N개 → map/unmap 반복. 다른 스트림에서 GEMM이 도는 동안 unmap/map 지연과 GEMM 지연 변화 측정 | remap 1회 지연과 forward 간섭이 epoch(8 step) 안에 숨는 수준 |
| P0-2 KV alias | DWDP `PagePool` 방식으로 L개 레이어 VA를 2개 슬롯에 alias. 한 VA에 쓰고 다른 VA에서 읽어 일치 확인 | 값 일치. 이미 DWDP가 하므로 확인용 |
| P0-3 graph 내 handshake | (a) FREE/READY 플래그를 spin-wait하는 1-warp 커널을 `torch.cuda.graph`에 캡처하고, graph launch **이후** 다른 스트림에서 제출한 `cudaMemcpyAsync`를 기다리는지 확인. (b) `cuStreamWaitValue32`/`cuStreamWriteValue32`를 캡처한 변형. (c) HiSparse식 UVA 직접 읽기 커널 | 세 방식의 정확성, 대기 지연, deadlock 조건 정리 |
| P0-4 H2D 대역폭 | pinned host → device. `cudaMemcpyBatchAsync`(CUDA 12.8+) vs 반복 `cudaMemcpyAsync` vs UVA 커널. 크기별 실효 대역폭 | 식 (1)의 BW 값 확보 (로컬, A100 각각) |

**[설계 결정] 전송 방식 후보가 둘이다.**
- 논문 방식: copy engine DMA + 플래그 handshake. SM을 쓰지 않는 대신 동기화가 복잡하다.
- HiSparse 방식: attention 직전에 graph 안에서 UVA 복사 커널. 동기화는 단순하지만 SM을 소모하고, "BSL 연산과 overlap"이 아니라 직렬 실행이 된다. 다만 커널을 별도 스트림에 두고 이벤트로 잇는 변형은 graph 안에서도 가능하다.

P0-3, P0-4 결과로 하나를 고른다. 논문 재현이 목적이므로 기본은 DMA + handshake로 하고, UVA는 비교 baseline으로 남긴다.

### Phase 1. Dummy 모델과 baseline

1. `analysis/make_dummy_models.py`: 2.2의 패턴으로 config.json 생성 (9B 치수, mini 치수 두 벌). 토크나이저는 원본 것을 복사하거나 `--skip-tokenizer-init`.
2. 각 모델을 `--load-format dummy`로 띄워 확인: CUDA graph로 decode가 도는지, attention backend, `max_total_num_tokens`와 Mamba slot 수.
3. 워크로드 드라이버: `benchmark/hicache/bench_multiturn.py`를 기반으로 두 소스를 하나의 FCFS 큐에 섞는다.
   - 독립 요청: 입력 ~1K, 출력 ~700, open-loop Poisson
   - 세션: context 40K–110K, 8–28 턴, closed-loop, tool gap 재현
   - dummy 가중치라 출력이 무의미하므로 `ignore_eos` + 고정 출력 길이. 턴 간 입력은 이전 출력 토큰을 이어 붙여 prefix 재사용만 재현
4. baseline 측정 (SGLang, SGLang + HiCache)
   - `mamba_full_memory_ratio` sweep (논문 Fig. 12 방식)
   - batch별 decode step 시간 T(식 (1) 입력), 요청 수 × 평균 context 평면의 수용 영역(Fig. 3 방식)
   - `--enable-unified-memory`(UMP) 결과도 GPU-only로 기록 (Fig. 11의 비교 대상)

### Phase 2. Transparent Cache Pool

| 작업 | 위치 (신규는 `mem_cache/tidecache/`) |
|---|---|
| `PhysicalArena`: 2 MiB 핸들 free list, 핸들 생성·회수 | 신규. `VmmReservation`, `make_device_allocation_prop`, `get_device_granularity` 재사용 |
| `VmmSubPool`: 최대치보다 큰 VA 예약, 매핑된 페이지 집합, `grow(n_pages)`/`shrink(pages)` | 신규. `KvVmmArena.commit_range`를 일반화 |
| KV 풀을 subpool 위에 생성 | `MHATokenToKVPool`의 post-capture 경로(`_alloc_post_capture_buffers` :2361, `_build_kv_buffer_descs`)를 확장. `HybridLinearKVPool`(:3784)은 수정 없이 내부 full pool만 교체 |
| Mamba 풀을 subpool 위에 생성 | `MambaPool`(:395)의 conv/temporal 텐서 생성부(:597–:640)를 VMM 버퍼로 대체 |
| slot allocator에 park/unpark, "매핑된 row만 할당" | `allocator/paged.py` `PagedTokenToKVPoolAllocator`, `allocator/mamba.py` `MambaSlotAllocator` |
| 이동 프로토콜: epoch E=8, plan → park → step fence → worker의 unmap/map/set-access → apply | 신규 `TcpMover`. step fence는 마지막 forward 이벤트 |
| 정책: admission 실패 시 막힌 subpool 확장, 출처 free → idle → cold(τ초) | 신규. cold 판정은 radix tree 노드 접근 시각 사용 |
| 시작 분할을 고정 비율에서 TCP 초기값으로 | `kv_cache_configurator.py` `_derive_pool_sizes`(:400), `_handle_max_mamba_cache`(:2401) |

**[설계 결정] Mamba state의 페이지 경계.** 9B 치수에서 SSM state는 레이어당 slot 하나가 5 MiB라 2 MiB 페이지 여러 장에 걸친다. 텐서 레이아웃이 `[layer, slot, ...]`이면 slot 하나가 레이어마다 흩어져 있다. 두 방안 중 하나를 Phase 2 초기에 정한다.
- (a) 레이어별로 subpool을 따로 두고 "slot 범위 단위"로 grow/shrink. 매핑 호출 수가 레이어 수만큼 늘어난다.
- (b) `[slot, layer, ...]` slot-major 레이아웃으로 바꿔 slot 하나를 연속 구간으로 만든다. upstream의 page-major Mamba 뷰(`build_page_major_mamba_views`, `memory_pool.py:597` 근처)가 선례다. Mamba 커널의 stride 가정을 확인해야 한다.

**[설계 결정] TP.** 단일 GPU를 먼저 완성한다. TP>1에서는 epoch 시작 시 busy flag all-reduce(논문 §4.1)를 `tp_cpu_group`으로 한다. upstream `HiMambaRadixCache.writing_check`의 MIN all-reduce가 선례다.

검증
- 단위: grow/shrink 후 살아 있는 row의 값이 보존되는지, unmap된 row를 allocator가 내주지 않는지
- Fig. 11 재현: HiCache·스트리밍 끈 상태에서 고정 large/small 분할, UMP와 turns/s 비교
- Fig. 10 재현: 독립 요청 burst 동안 state/KV 할당량 추이

### Phase 3. Request Scheduler (resident만)

| 작업 | 위치 |
|---|---|
| head request의 (n_s, n_f, h) 계산 | `managers/scheduler.py` `_get_new_batch_prefill_raw`(:3810)의 루프, `req.init_next_round_input` (:3972) 직후. 이 시점에 prefix 매칭 길이와 host hit 길이가 정해진다 |
| Algorithm 1 분기, 막힌 컴포넌트 식별 후 `GROW` 요청 | `managers/schedule_policy.py` `PrefillAdder.add_one_req`(:1156), `init_load_back` 호출부(:1210) 앞 |
| PRESSURE(Q)용 이동 평균 (출력 길이, 도착률, 프롬프트 길이, miss 비율) | 신규. 모든 rank가 같은 값을 갖도록 broadcast된 요청 이벤트만으로 갱신 |
| epoch 콜백 | `Scheduler.run_batch`(:4298)의 `forward_ct += 1`(:4305) 지점 |

검증: Phase 2와 같은 실험에서 GROW 횟수, admission 대기 시간 분포.

### Phase 4. Cache Streamer

| 작업 | 위치 |
|---|---|
| global-KV subpool에 streaming 영역 추가: 레이어별 VA를 M=2 슬롯에 alias (레이어 ℓ → (ℓ−1) mod 2) | Phase 2 `VmmSubPool` 확장. DWDP `PagePool.map_pages` 패턴 |
| 스트리밍 요청의 prefix 토큰은 streaming row, 생성 토큰은 resident row를 가리키도록 `req_to_token` 구성 | `mem_cache/allocation.py` `alloc_for_extend`(:344), `assign_req_to_token_pool`(:654) |
| step별 전송 계획: 배치의 streamed prefix를 연속 slot row에 배정, host row를 copy run으로 병합 | 신규 `CacheStreamer.plan_step()`. 호출은 `DecodeCudaGraphRunner.load_batch`(:1228) 끝, HiSparse `num_real_reqs.fill_`(:1399) 옆 |
| graph 내부 대기/해제 커널 | attention 레이어 진입/종료. `HybridLinearAttnBackend.forward_decode` 분기(:1152) 또는 `HybridLinearKVPool.get_kv_buffer`(:4058) 래퍼. 커널은 `kernels/jit` 빌드 방식(HiSparse와 동일)을 따른다 |
| host 측 전송 제출: 슬롯별 첫 전송 → graph replay → 나머지 전송 | `DecodeCudaGraphRunner.execute`(:1414)의 `backend.replay`(:1444) 앞뒤 |
| host 소스 | HiCache host 풀 `pool_host/mha.py` `MHATokenToKVPoolHost`. `hicache_mem_layout`은 레이어 단위 연속 복사에 유리한 layer-first 계열로 고정 |
| prefill 경로 **[설계 결정]** | graph 밖이므로 기존 `LayerDoneCounter` 기반 레이어 로드(`cache_controller.py:942`)를 streaming 슬롯 대상으로 재사용 |
| 턴 종료: 생성 KV를 HiCache로 백업, streaming row 반납 | `cache_finished_req` 경로 |
| C 보정 | `analysis/capacity_model.py`를 비율별 L, 실측 T와 BW로 확장. 결과를 admission 상한으로 사용 |

검증
- 정확성: 같은 요청을 resident와 streamed로 각각 decode해 logits 일치 (dummy 가중치도 결정적이므로 비교 가능)
- Fig. 13 재현: 같은 batch에서 decode step 시간 차이, 최대 지속 batch, 유효 KV 용량
- 늦은 전송으로 인한 stall 횟수와 P99 (논문에 없는 지표)

### Phase 5. 평가

- 매트릭스: 모델 8종(2.2) × {SGLang, +HiCache, TideCache w/o streaming, TideCache} × {로컬 mini, A100 9B}
- 지표: turns/s, P50/**P99** per-token latency, agent TTFT, stall 비율, GROW 빈도
- 논문에 없는 분석: 비율별 스트리밍 순기여, 균등 vs 군집 배치, PCIe에서 식 (1) 예측 vs 실측
- 결과 보고서: `hybrid-memory-arch/REPORT.md`

## 4. 비율별 스트리밍 예측 (식 (1), 예시)

C = η·BW·T/(L·b), b = 4 KiB, η = 0.9. **T와 BW는 Phase 0–1에서 실측으로 바꿀 자리표시 값**(BW 32 GB/s, T 20 ms)이다.

| 이름 | L | C (토큰) |
|---|---|---|
| r1 | 16 | 8.8K |
| r2 | 10 | 14.1K |
| r3 | 8 | 17.6K |
| r4 | 6 | 23.4K |
| r7, orig | 4 | 35.2K |
| attn-only | 32 | 4.4K |

PCIe 환경에서는 한 step에 숨길 수 있는 스트리밍 prefix가 세션 1개(40K+) 미만이다. A100에서 Streamer는 "정확성과 오버헤드 검증 + 식 (1) 예측과의 일치 확인"을 주목표로 두고, 이득의 크기는 superchip으로 외삽한다. TCP는 링크와 무관하므로 A100에서도 이득을 측정할 수 있다.

## 5. 리스크

| 리스크 | 영향 | 대응 |
|---|---|---|
| graph 내 spin-wait 커널이 copy와 deadlock (같은 SM 자원, MPS 등) | Streamer 불가 | P0-3에서 세 방식 비교. 최악의 경우 UVA 직접 읽기로 후퇴 |
| Mamba state가 페이지보다 커서 shrink 단위가 거침 | TCP 이득 감소 | 3장 Phase 2의 레이아웃 결정 |
| `25ce8063` 빌드 의존성 (kernel 패키지, torch 버전) | 착수 지연 | 새 conda env. 실패 시 가장 가까운 릴리스 태그로 후퇴하고 diff 기록 |
| 로컬 Blackwell 소비자 GPU에서 일부 커널 미지원 | 로컬 검증 범위 축소 | 기능 검증은 mini 모델, 성능은 A100 |
| CUDA graph replay 중 VA 매핑 변경 | 정의되지 않은 동작 | 이동은 step fence 이후, 매핑되지 않은 row만 대상 (논문 프로토콜 그대로) |
| 논문 미기재 상수 (τ, k, h_min, η, 선제 확장 임계) | 재현 편차 | 모두 설정값으로 노출, Phase 5에서 sweep |

## 6. 산출물 디렉토리 (예정)

```
hybrid-memory-arch/
├── sglang/                 upstream @25ce8063 (읽기 기준, 수정은 별도 브랜치)
├── proto/                  Phase 0 마이크로벤치마크
├── models/                 dummy config.json (9B, mini)
├── analysis/               capacity_model.py, make_dummy_models.py
├── bench/                  혼합 워크로드 드라이버
└── REPORT.md               Phase 5 결과
```
