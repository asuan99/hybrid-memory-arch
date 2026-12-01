# 03. 평가

## 1. 설정 (§5.1)

**구현**: SGLang에 약 9K 라인 추가, 대부분 memory-pool 패키지. multi-head, latent, sparse-indexed global attention과 sliding-window 캐시, recurrent state 지원. attention backend와 CUDA graph runner는 유지. 모델별 커널 수정 없음.

**테스트베드**

| | GB300 노드 | GH200 |
|---|---|---|
| GPU | GB300 4개, 각 HBM3e 288 GB, NVLink 연결 | H100 1개, HBM3 96 GB |
| CPU / 호스트 메모리 | Grace 72코어 2개 / LPDDR5X 960 GB | Grace 72코어 1개 / LPDDR5X 480 GB |
| H2D | NVLink-C2C, 실측 211 GB/s (4 GPU 동시 시 각 182–192) | NVLink-C2C (용량 산정에 400 GB/s 사용) |

**모델 (Table 3)**

| 모델 | GAL : BSL | TP | 플랫폼 |
|---|---|---|---|
| Kimi K3 (48L) | MLA : KDA = 1 : 3 | 4 | GB300 |
| Ring-2.6-1T | MLA : LA = 1 : 7 | 4 | GB300 |
| GLM-5.3-Flash | DSA : KDA = 11 : 34 | 1 | GB300 |
| Qwen3.8-2.4T (36L) | GQA : GDN = 1 : 3 | 4 | GB300 |
| GLM-5.3-Flash | DSA : KDA = 11 : 34 | 4 | GH200 |
| Qwen3.8-27B | GQA : GDN = 1 : 3 | 1 | GH200 |
| GPT-OSS-120B | GQA : SWA = 1 : 1 | 1 | GH200 |

Kimi K3와 Qwen3.8-2.4T는 HBM에 맞추려고 앞쪽 48, 36 레이어만 사용(레이어당 캐시 geometry는 보존). SGLang memory fraction은 0.80–0.95.

**워크로드**

| | Chat (독립 요청) | Coding Agent (세션) |
|---|---|---|
| 출처 | ShareGPT | SemiAnalysis의 Claude Code multi-turn trace |
| 크기 | 입력 896–1152, 출력 평균 703 토큰 | context 40K–110K 토큰, 8–28 턴 |
| 도착 | open-loop Poisson | closed-loop replay (tool gap 보존, 출력이 다음 턴 입력으로) |

두 소스가 하나의 FCFS 큐를 공유. 구성 표기는 `req/s × sessions`. warm-up 360 s(GB300) 또는 600 s 이상(GH200), 측정 600 s(변동 워크로드는 900 s).

**지표**: Turns/s(에이전트 세션), P50 per-token latency(전체 요청, end-to-end latency ÷ 출력 토큰 수), P50 TTFT(세션 요청). 두 latency 모두 prefill과 queueing 포함.

**Baseline**: SGLang (Tuned), SGLang w/ HiCache (Tuned). 둘 다 테스트한 split ratio 중 최선을 사용.

## 2. End-to-end (§5.2)

### 메모리 압박 하 성능 (Fig. 9)

구성마다 세션 prefix가 resident global-KV 용량을 넘는 load point 하나를 사용. 값은 SGLang w/ HiCache (Tuned) = 1.00 기준 TideCache의 speedup.

| 플랫폼 | 모델 | P50 latency/token | Turns/s | P50 TTFT |
|---|---|---|---|---|
| GH200 | GLM-5.3-Flash | 2.43 | 1.82 | 3.05 |
| GH200 | Qwen3.8-27B | 1.78 | 1.31 | 2.16 |
| GH200 | GPT-OSS-120B | 2.29 | 2.04 | 3.01 |
| GB300 | Kimi K3 | 1.42 | 1.40 | 2.83 |
| GB300 | Ring-2.6-1T | 1.26 | 1.44 | 2.34 |
| GB300 | GLM-5.3-Flash | 1.54 | 1.21 | 1.50 |
| GB300 | Qwen3.8-2.4T | 1.30 | 1.08 | 1.40 |

> 값은 원문 Fig. 9(PDF 9쪽)의 막대 라벨을 직접 읽어 옮긴 것이다. 본문 요약 범위(turns 최대 2.04/GH200, 1.44/GB300, TTFT 1.40–3.05, latency 20–59% 감소)와 일치한다.

- 요약 수치: turns 최대 2.04×, P50 per-token latency 20–59% 감소, agent P50 TTFT 1.40–3.05×.
- HiCache 없는 SGLang은 HiCache 대비 0.18–0.57 수준.
- GH200의 이득이 더 크다. 논문의 설명: global-KV에 남는 HBM이 적을수록 용량 이득이 크다.

### 변동 워크로드 적응 (Fig. 10, Qwen3.8-27B / GH200)

900 s 측정을 300 s씩 3구간으로: 독립 요청 도착률 0.05 → 1.6 → 0.05 req/s. 에이전트 10세션은 burst 전후에만 새 턴 발행. 정적 baseline은 state:global-KV = 1.0 고정, TideCache는 0.6에서 시작해 온라인 적응.

| | SGLang | SGLang w/ HiCache | TideCache w/o streaming | TideCache |
|---|---|---|---|---|
| 완료 agent turn | 57 | 115 | 174 | 183 |
| Turns/s | 0.063 | 0.128 | 0.193 | 0.203 |
| P50 latency/token (ms) | 135.8 | 63.4 | 40.3 | 39.3 |
| P50 TTFT (s) | 78.62 | 25.70 | 8.13 | 5.68 |

- TCP가 bounded-state 할당을 burst 중 약 5.6 → 17.6 GiB로 키우고 이후 약 6.0 GiB로 되돌린다. GPU 캐시 예산의 약 절반이 주인을 바꾼다.
- 정적 baseline은 running 32개 한계에 도달. burst 큐 최대치: HiCache 74, TideCache 15.
- HiCache 대비: turn +59%, latency −38%, TTFT −78%.
- 스트리밍의 추가 기여: turn 174 → 183, TTFT 8.13 → 5.68 s (−30%).

## 3. Ablation (§5.3)

### TCP 단독 (Fig. 11)

호스트 캐싱과 스트리밍을 끄고 고정 파티션(large/small ratio) 및 UMP와 비교. Kimi K3(ratio 약 1.3/0.26)와 GLM-5.3-Flash(약 2.8/0.85), 각 3개 mixture.

- 6개 지점에서 더 나은 고정 파티션의 96.3–113.6%를 mixture별 튜닝 없이 달성.
- Kimi K3에서 UMP와 동등(0–3.7% 높음).
- GLM의 DSA backend는 UMP revision 25ce8063에서 미지원(N/A). TCP는 기존 레이아웃 그대로 지원.

### Split ratio 민감도 (Fig. 12, Kimi K3)

ratio 2–6 sweep. SGLang w/ HiCache는 ratio 3에서 67 turn으로 최고(다른 ratio는 44–59). TideCache는 ratio 3에서 시작해 94 turn(+40%), P50 per-token latency 29.5% 낮음. Baseline을 튜닝해도 격차가 닫히지 않는다는 근거.

### 시스템 오버헤드 (Fig. 13, GPT-OSS-120B / GH200, 8K context)

같은 GPU 캐시 예산과 split에서 batch size별 decode throughput(3회 중앙값).

- 양쪽이 모두 유지 가능한 batch에서 decode-step 시간 차이 −1.1% ~ +6.3%.
- 유효 global-KV 용량 148K → 260K 토큰, 최대 지속 batch 16 → 29.
- peak decode throughput 1.19K → 1.47K tok/s (+24%).

## 4. 주장과 근거의 대응

| 주장 | 근거 | 강도 [해석] |
|---|---|---|
| 고정 파티션은 워크로드에 따라 한쪽이 막힌다 | Fig. 3 (용량 모델), Fig. 12 | 모델 기반이지만 Fig. 12가 실측으로 보강 |
| TCP는 복사 없이 동적 공유하며 인터페이스를 보존한다 | Fig. 11, Table 2 | UMP 대비 실측은 Kimi K3 한 모델뿐 |
| decode 중 링크가 비어 있다 | §3.2의 산술 (211 GB/s × 57 ms ≈ 12 GB) | 실측 링크 사용률 그래프 없음 |
| 스트리밍이 유효 용량을 늘린다 | 식 (1), Fig. 13 (148K → 260K) | 한 구성에서 확인 |
| 두 메커니즘이 결합해 end-to-end 이득을 낸다 | Fig. 9, Fig. 10 | Fig. 10에서 대부분의 이득은 TCP에서 나옴 |
| 오버헤드가 작다 | Fig. 13 (최대 +6.3%) | 한 구성, 동일 batch 조건 |
