# 01. 논문 구조와 논증 흐름

본문 10쪽, 참고문헌 3쪽. 부록 없음. 섹션 7개.

## 1. 섹션 구성

| § | 제목 | 분량 | 역할 |
|---|---|---|---|
| 1 | Introduction | 약 2쪽 | 문제 제기, 기회 2가지, 기여 3가지 |
| 2 | Background | 약 0.7쪽 | 2.1 Hybrid 추론, 2.2 Hybrid 캐시 관리, 2.3 Superchip offloading |
| 3 | Motivation | 약 0.8쪽 | 3.1 워크로드에 따른 캐시 수요, 3.2 decode 중 유휴 링크 |
| 4 | Design | 약 4쪽 | 4.1 TCP, 4.2 Cache Streamer, 4.3 Request Scheduler |
| 5 | Evaluation | 약 2.5쪽 | 5.1 설정, 5.2 End-to-end, 5.3 Ablation |
| 6 | Related Work | 약 0.4쪽 | Hybrid 캐시 관리, KV offloading |
| 7 | Conclusion | 1문단 | |

Design이 전체의 40%를 차지하고, 그 안에서도 §4.2 Cache Streamer가 가장 길다.

## 2. 논증 사슬

논문은 "기회 2개 → 메커니즘 2개 + 조정자 1개" 구조로 짜여 있다.

```
전제  Hybrid 모델이 open-weight 주류가 됨 (Kimi K3, Ring-2.6, GLM-5.3-Flash, Qwen3.8, GPT-OSS)
      → 캐시가 이질적: global-KV는 context에 비례, bounded state는 요청 수에만 비례

기회 A (§3.1)  고정 파티션은 한쪽 풀이 남아도 다른 쪽이 막힘      → TCP (§4.1)
기회 B (§3.2)  decode 중 CPU–GPU 링크가 비어 있음                 → Cache Streamer (§4.2)
               + BSL 구간에는 global-KV가 필요 없음
결합            스트리밍이 비운 HBM을 다른 캐시와 추가 요청에 넘김  → Request Scheduler (§4.3)

공통 불변식    모든 캐시 컴포넌트가 고정 가상 주소를 유지 → backend, page table, CUDA graph, HiCache 무수정
```

두 메커니즘이 서로를 강화한다는 주장이 핵심 서사다. 스트리밍이 HBM을 비우면 window KV와 recurrent state가 더 들어가고, 그렇게 커진 decode batch가 다음 전송을 숨길 연산 시간을 더 준다.

## 3. 기여 (논문이 명시한 3가지)

1. Hybrid 서빙의 두 기회를 식별: 유휴 파티션 용량, decode 중 유휴 CPU–GPU 대역폭.
2. TCP, Cache Streamer, Request Scheduler를 설계하고 SGLang의 고정 가상 주소 뒤에 구현.
3. 두 superchip 플랫폼에서 7개 모델/플랫폼 구성을 평가.

## 4. 핵심 용어

| 용어 | 정의 |
|---|---|
| global-attention layer (GAL) | 모든 이전 위치에 attend. KV가 context에 비례해 증가 (full, DSA, QSA, MLA, GQA) |
| bounded-state layer (BSL) | 요청당 캐시 크기가 context와 무관 (SWA, Mamba, GDN, KDA, LA) |
| cache component | global-KV, window KV, recurrent state 세 종류 |
| subpool | 컴포넌트별 고정 가상 주소 범위. 물리 페이지 수만 가변 |
| resident / streamed | prefix가 GPU에 상주하는 실행 / 레이어 단위로 호스트에서 스트리밍하는 실행 |
| head request | SGLang 대기 큐의 첫 요청. 스케줄러의 판단 대상 |

## 5. Figure / Table 지도

| 항목 | 내용 | 뒷받침하는 주장 |
|---|---|---|
| Fig. 1 | 두 기회의 개념도 | 서론 |
| Fig. 2 | Hybrid block 구조 | 배경 |
| Table 1 | 세대별 CPU–GPU 링크 대역폭 (A100 64 → VR300 1,800 GB/s) | Superchip이 전제인 이유 |
| Fig. 3 | Ring-2.6-1T 한 GPU의 수용 가능 영역 (S=61, G=1.09M) | 기회 A |
| Table 2 | SGLang UMP, vLLM Hybrid KV Manager, TCP 비교 | TCP의 차별점 |
| Fig. 4 | 전체 아키텍처 | 설계 개요 |
| Fig. 5 | 페이지 이동 프로토콜 (plan, park, fence, remap, apply) | §4.1 |
| Fig. 6 | global-KV subpool의 resident / streaming 영역과 alias 매핑 | §4.2 |
| Fig. 7 | 2슬롯 double-buffer overlap 타임라인 | §4.2 |
| Fig. 8 | 선택적 전송 방식 3가지 비교 | Graph-Compatible Handshake의 필요성 |
| 식 (1) | 숨김 가능 한계 C와 상대 이득 r | 스트리밍의 용량 상한 |
| Alg. 1 | Request Admission | §4.3 |
| Table 3 | 평가 모델 7종 구성 | §5.1 |
| Fig. 9 | 7개 구성의 end-to-end 성능 | 주 결과 |
| Fig. 10 | 변동 워크로드 적응 (Qwen3.8-27B, GH200) | 온라인 적응 |
| Fig. 11 | TCP 단독 vs 고정 파티션 vs UMP | TCP ablation |
| Fig. 12 | split ratio 민감도 (Kimi K3) | baseline 튜닝의 공정성 |
| Fig. 13 | batch size별 decode throughput (GPT-OSS-120B) | 오버헤드 |

## 6. 구조상 눈에 띄는 점 [해석]

- Related Work가 뒤에 짧게 있고, 실질적 비교는 §1과 §4.1(Table 2, 각주의 revision 감사)에 분산되어 있다. 경쟁 시스템(UMP, vLLM HMA)을 특정 커밋 기준으로 감사했다는 점을 강조한다.
- Motivation이 측정 실험이 아니라 산술과 용량 모델(Fig. 3)에 기대고 있다. 프로파일링 그래프가 없다.
- Design의 각 소절이 질문형 소제목("How can selected requests use less GPU memory?" 등 3개)으로 진행된다.
- 평가는 P50만 보고하며 tail latency가 없다.
- 부록, 아티팩트 링크, 코드 공개 언급이 없다. 말미에 AI 사용 고지가 있다.
