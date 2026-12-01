# 02. 설계 메커니즘

세 컴포넌트는 하나의 메모리 레이아웃 위에서 동작한다. 그 레이아웃의 불변식은 **모든 캐시 컴포넌트가 고정 가상 주소를 유지한다**는 것이다. TideCache가 바꾸는 것은 두 가지뿐이다.

- 어떤 물리 페이지가 그 주소를 받치는가 (TCP)
- 한 step 동안 그 주소에 어떤 호스트 row가 올라와 있는가 (Cache Streamer)

SGLang에서 교체되는 것은 memory-pool 계층뿐이고, radix cache와 HiCache는 그대로 상속한다.

```
Control plane   Request Scheduler ──(resident / streamed 선택, blocking 컴포넌트 보고)
Data plane      Virtual layouts  : [bounded states][global-KV resident][global-KV streaming]
                Physical memory  : 2 MiB 페이지 arena (TCP가 재분배) + 공유 슬롯 M=2
                Host memory      : HiCache (턴 사이 swap) + 스트리밍 소스
```

## 1. Transparent Cache Pool (§4.1)

### 구조

- 물리 arena를 CUDA virtual memory API로 2 MiB 페이지 단위로 한 번에 할당한다.
- 각 subpool은 받을 수 있는 물리 몫보다 큰 가상 주소 공간을 예약하고, 텐서는 그 예약 전체에 걸친다.
- allocator는 backing page가 매핑된 row만 사용한다. row는 SGLang의 인덱스 주소를 그대로 쓰므로 forward pass는 물리 위치와 무관하다.
- 확장은 arena 페이지를 가상 범위에 map, 축소는 활성 요청이 쓰지 않는 페이지를 unmap. 살아 있는 데이터를 옮기지 않는다.

### 기존 방식과의 차이 (Table 2)

| | SGLang UMP | vLLM Hybrid KV Manager | TCP |
|---|---|---|---|
| 공유 방식 | raw uint8 버퍼의 양 끝에서 할당, 페이지 envelope에 전 레이어 KV 묶음 | 동일 크기 페이지를 cache group에 배분 | 물리 페이지 매핑만 변경 |
| 재분할 시 복사 | 파편화 회수 시 live envelope 복사 가능 | 없음 | 없음 |
| 소비자 측 변경 | stride 호환 backend, 논리→물리 인덱스 변환 필요 | KV 커넥터가 SupportsHMA 구현 필요 | 없음 |
| HiCache/offloading | 감사한 revision에서 거부 | — | 그대로 동작 |

감사 기준: SGLang revision 25ce8063, vLLM revision 94a29d3. UMP는 기본 비활성(`--enable-unified-memory`).

### 이동 프로토콜 (Fig. 5)

E = 8 forward pass를 1 epoch으로 하고, 동시에 진행 중인 이동은 최대 1개.

1. **Plan**: receiver, 양, donor를 정한다.
2. **Park**: donor row를 free list에서 뺀다. 사용 중인 row는 건드리지 않는다.
3. **Step fence**: park 이전에 발행된 forward pass가 모두 끝날 때까지 기다린다.
4. **Remap** (worker thread): `cuMemUnmap` → `cuMemMap` → `cuMemSetAccess`. GPU를 기다리지 않고 어떤 batch도 쓰지 않는 메모리만 건드리므로 forward pass는 계속된다.
5. **Apply**: 모든 rank의 worker가 끝난 첫 epoch에 receiver row를 un-park.

TP 일관성: 각 epoch은 busy flag의 all-reduce 한 번으로 시작해 모든 rank가 같은 forward pass 전에 같은 이동을 적용한다.

### 정책: failure-driven

스케줄러가 head request를 admit하지 못하면 막고 있는 subpool을 키운다. 페이지 출처는 회수 비용 순.

1. 어느 subpool에도 속하지 않은 free page
2. 다른 subpool의 유휴 용량 (미사용 row의 페이지 unmap)
3. donor의 cold prefix (τ초 동안 미접근) 와 그 checkpoint를 evict

- eviction 없이 조달되면 대기 큐 길이에 비례해 키운다 (상한 k). 여러 epoch짜리 이동으로 요청 하나만 받는 것을 피한다.
- eviction이 필요하면 head request 필요량까지만 키운다.
- hot prefix는 donor로 쓰지 않는다. tool gap 뒤 재사용될 prefix를 버리면 재계산이 든다.
- subpool은 receiver에 공급할 때만 줄어든다.
- admission 실패 전에도 여유가 적은 subpool을 한 단계 선제 확장할 수 있다.

## 2. Cache Streamer (§4.2)

### 전제: 전부 스트리밍은 불가능

GPT-OSS-120B, GH200, 8K context 29개 요청의 global-KV는 18개 GAL에 걸쳐 8.76 GB. 400 GB/s로 21.9 ms가 걸려 decode step(19.7 ms)을 넘는다. 그래서 스케줄러가 고른 일부 요청만 스트리밍한다.

### Q1. 선택된 요청의 GPU 사용량을 어떻게 줄이는가 (Fig. 6)

global-KV subpool을 두 영역으로 나눈다. 레이어별 텐서 인터페이스는 동일하다.

- **Resident 영역**: 레이어마다 독립 backing page. 비스트리밍 요청의 prefix와 **모든 요청의 새로 생성된 KV**가 들어간다. TCP가 관리.
- **Streaming 영역**: L개 GAL의 가상 범위를 M = 2개 물리 슬롯에 alias 매핑. 레이어 ℓ은 슬롯 (ℓ−1) mod M 사용.

결과적으로 streamed prefix는 전체 global-KV의 M/L만 GPU에 차지한다. 스트리밍 대상은 호스트에 이미 있는 과거 prefix뿐이고, 생성 KV는 턴 종료 시 HiCache가 백업한다. alias 매핑은 시작 시 고정되며 실행 중 바뀌지 않는다.

### Double-buffered overlap (Fig. 7)

H2D 스트림 하나가 한 슬롯을 채우는 동안 GPU는 다른 슬롯을 읽는다. 예: attention이 슬롯 B의 KV2를 다 읽으면, KV3과 그 사이 BSL이 연산하는 동안 슬롯 B를 KV4로 덮어쓴다. 전송을 숨기는 시간은 BSL 연산과 global attention 연산 둘 다에서 나온다.

### Q2. 선택적 전송과 낮은 launch 오버헤드를 어떻게 함께 얻는가 (Fig. 8)

문제: 전송할 prefix의 호스트 주소, 목적지 row, 길이가 매 step 바뀌는데 CUDA graph는 고정된 연산과 의존성만 캡처한다. 의존성은 양방향이다(전송은 이전 reader의 슬롯 반납을, attention은 전송 완료를 기다림).

| 방식 | 선택적 전송 | 낮은 launch 오버헤드 | 문제 |
|---|---|---|---|
| (a) Graph Segmentation | O | X | 반복 launch와 호스트 조정으로 bubble 발생 |
| (b) Fixed-Range Transfer | X | O | 비활성 row와 빈 용량까지 전송해 대역폭 낭비 |
| (c) Graph-Compatible Handshake | O | O | 채택 |

**Handshake 동작**

- replay 전 준비(메타데이터만 변경, staging copy 없음): streamed prefix를 연속된 슬롯 row에 배정, page-table entry 갱신, 인접 호스트 row를 copy run으로 병합.
- `cudaMemcpyBatchAsync`로 호스트 캐시에서 슬롯으로 직접 복사.
- 슬롯마다 영속 플래그 2개.
  - copy stream: `FREE`를 기다렸다 clear → 복사 → `READY` 게시
  - graph 내부 소형 커널: 레이어의 첫 KV 접근 전 `READY`를 기다렸다 clear, 마지막 read 후 `FREE` 게시
- 플래그는 소비 시 clear되어 이전 step의 신호가 현재 wait를 만족시키지 못한다.
- 호스트는 슬롯별 첫 전송을 제출 → 전체 decode graph를 한 번 launch → 나머지 전송 제출. 플래그 검사가 실행 시점에 일어나므로 graph launch 이후 제출된 전송도 기다릴 수 있다.
- 보조 커널은 warp 하나를 쓰고 graph 안에서 replay된다. 전송이 늦으면 해당 consumer만 stall한다.

요점: DMA 주소와 길이는 가변, graph 노드와 플래그 주소는 고정.

### Q3. 용량을 얼마나 늘릴 수 있는가: 식 (1)

한 step에 A row를 스트리밍하면 L·A·b 바이트를 전송한다. 숨기려면 L·A·b ≤ η·BW·T.

```
C = η · BW · T / (L · b)          숨김 가능 row 상한 (admission 제한에 사용)
r = C · (1 − M/L) / D             상대 용량 이득, 유효 용량 = (1 + r) · D
```

GPT-OSS-120B 예: L=18, b=2 KiB, M=2, D=147,648, T=13.16 ms, BW=400 GB/s, η=0.9 → C ≈ 128.5K, 이득 77%. 실제 구성은 streaming 126,976 + resident 133,056 = 260,032 토큰(1.76×).
`analysis/capacity_model.py`로 재현 확인함.

제약: 이것은 총량 대역폭 한계일 뿐이고, 전송은 레이어별 deadline도 맞춰야 한다. C는 예상 batch에서의 오프라인 decode 보정으로 정한다.

## 3. Request Scheduler (§4.3, Alg. 1)

head request r의 입력: state slot 수 n_s, 캐시되지 않은 global-KV row n_f, 호스트에 캐시된 prefix 길이 h.

- resident 턴: n_f + h row를 resident로 점유
- streamed 턴: n_f row만 resident, h row는 streaming 슬롯 사용. step마다 레이어당 h·b 바이트 전송

```
1. n_s > free(S)                         → GROW(S)                 state가 막음
2. h ≥ h_min 이고 room(G) − h < PRESSURE(Q) 이면   resident 영역이 경합 중
     A + h ≤ C                           → ADMIT(streamed), A += h
     그렇지 않고 h ≤ C                    → SKIP (이번 iteration은 건너뜀)
3. n_f + h ≤ room(G)                     → ADMIT(resident)
4. 아니면                                 → GROW(G)

PRESSURE(Q) = Σ need(q) + N·ℓ̄/2 + λ·ℓ̄·p̄·φ
GROW(X): n = need − free;  n ≤ idle 이면 n *= min(|Q|, k);  TAKE(free→idle→cold);  PARK, FENCE, REMAP, APPLY
```

- 스트리밍은 resident 영역이 경합할 때만 선택된다. 여유가 있으면 resident가 기본이다.
- PRESSURE는 한 턴 동안의 수요 예측: 대기 요청 필요량 + 실행 중 N개의 decode 증가분(평균 출력 길이 ℓ̄) + 그 동안의 도착(step당 λ, 프롬프트 길이 p̄, cache miss 비율 φ). 모두 모든 rank가 관측하는 이벤트의 count 기반 이동 평균이다.
- room(G) = resident 영역의 free row + 호스트 사본이 있는 cached row − in-flight prefill 예약분.
- SKIP은 head-of-line blocking 완화: 슬롯이 찼을 때 다른 자원이 필요한 요청을 먼저 통과시킨다.
- 스케줄러는 애플리케이션 라벨이나 우선순위를 받지 않는다. 판단 근거는 요청 크기와 큐 상태뿐이다.
