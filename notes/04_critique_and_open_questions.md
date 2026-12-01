# 04. 비판적 검토와 열린 질문

이 문서는 전부 분석자의 해석이다. 논문에 적힌 사실은 출처 절을 괄호로 표시했다.

## 1. 강점

- **불변식 하나로 통합**: "고정 가상 주소"가 TCP의 재분할과 Streamer의 alias 매핑을 모두 가능하게 하고, backend, CUDA graph, HiCache 무수정을 보장한다. 설계 아이디어가 구현 통합 비용 문제와 정확히 맞물린다.
- **Hybrid 구조에 특화된 관찰**: 기존 layer-wise offloading(Pie, FlexGen)은 모든 레이어가 context 비례 데이터를 가진다고 본다. TideCache는 GAL만 그렇고 BSL이 숨길 시간을 준다는 점을 쓴다.
- **CUDA graph와 동적 전송의 양립**: 플래그 handshake는 그래프 구조를 고정한 채 DMA 인자만 바꾸는 방법으로, 스트리밍 외의 용도에도 재사용할 수 있어 보인다.
- **Baseline 튜닝**: split ratio sweep(Fig. 12)으로 "baseline이 튜닝되지 않았다"는 반론을 미리 막았다.

## 2. 한계와 의문

### 평가

1. **Tail latency 부재**: P50만 보고한다. 늦은 전송은 consumer를 stall시키므로(§4.2) 스트리밍의 비용은 P99에 나타날 가능성이 높다.
2. **스트리밍의 순 기여가 작게 보이는 구간**: 변동 워크로드에서 turn은 174 → 183(+5%)이다. TTFT는 30% 줄지만, HiCache 대비 이득의 대부분은 TCP에서 나온다. Fig. 9에는 "w/o streaming" 막대가 없어 구성별 분해가 불가능하다.
3. **구성별 load point가 하나**: Fig. 9는 "세션 prefix가 resident 용량을 넘는" 지점 하나씩이다. 메모리 압박이 없는 구간에서의 동작(오버헤드만 남는지)은 Fig. 13의 한 모델로만 확인된다.
4. **잘린 모델**: Kimi K3 48L, Qwen3.8-2.4T 36L. 전체 깊이에서는 L이 커져 M/L은 유리해지지만 step당 전송량 L·A·b도 커진다.
5. **GB300의 이득이 작음**: Qwen3.8-2.4T는 turn 1.08×. HBM이 넉넉하면 효과가 줄어든다는 뜻이고, 논문도 이를 인정한다.
6. **합성 mixture**: ShareGPT + Claude Code trace 두 소스. 문서 분석이나 라벨링 워크로드는 서론에서 언급되지만 실험에는 없다.
7. **UMP 비교 범위**: UMP는 HiCache 미지원으로 GPU-only ablation에만, 그것도 Kimi K3에만 등장한다.

### 설계

8. **C의 오프라인 보정**: C는 예상 batch에서 한 번 보정한다(§4.2). 실제 T는 batch 크기에 따라 변하므로 batch가 작아지면 C가 과대 추정된다. 온라인 보정이 없다.
9. **레이어별 deadline**: 식 (1)은 총량 한계이고 "전송은 각 레이어의 deadline도 맞춰야 한다"고만 적혀 있다. GAL 간격이 불균일한 모델(GLM-5.3-Flash의 11:34)에서 간격이 좁은 구간의 분석이 없다.
10. **GAL:BSL = 1:1 (GPT-OSS)**: 숨길 BSL이 레이어당 하나뿐이다. 그런데도 77% 이득이 나오는 것은 double buffer가 attention 연산 자체도 overlap 시간으로 쓰기 때문이다. BSL 간격의 기여와 double buffer의 기여가 분리되어 있지 않다.
11. **M = 2 고정**: M sweep이 없다. M을 늘리면 deadline 여유는 늘고 M/L 절감은 줄어든다.
12. **Prefill 경로**: 스트리밍 요청의 uncached 토큰 n_f를 prefill할 때도 prefix가 레이어별로 필요하다. "매 forward pass 전에 슬롯을 배정한다"(§4)는 서술로 보아 prefill에도 적용되는 듯하지만, 분석과 식은 decode step만 다룬다. prefill은 T가 길어 유리할 수 있으나 명시가 없다.
13. **Sparse attention과의 관계**: DSA는 선택된 KV만 읽는데(HiSparse가 이를 활용), TideCache는 prefix 전체를 스트리밍한다. 둘의 결합은 다루지 않는다.
14. **Recurrent state checkpoint 비용**: Ring-2.6-1T에서 요청당 5 slot, 175 MiB를 예약한다(§2.1). checkpoint 정책은 SGLang의 것을 그대로 쓰고 최적화 대상이 아니다.
15. **단방향 활용**: H2D만 쓴다. 생성 KV는 턴 끝에 HiCache가 백업한다. 긴 출력에서는 resident 영역이 생성 KV로 찬다.
16. **Host 메모리 대역폭 경합**: TP4에서 GPU당 H2D가 211 → 182–192 GB/s로 떨어진다(§2.3). 호스트 측 메모리 대역폭이나 NUMA 영향은 논의되지 않는다.

### 적용 범위

17. **Superchip 전제**: Table 1이 보여 주듯 PCIe 플랫폼의 링크는 10배 이상 느리다. `analysis/capacity_model.py`의 외삽(T를 GH200 값으로 고정한 거친 추정):

| H2D 대역폭 | C (rows) | 용량 이득 r |
|---|---|---|
| 32 GB/s (A100 PCIe4 단방향 가정) | 10.3K | 6.2% |
| 64 GB/s (H100 PCIe5 단방향 가정) | 20.6K | 12.4% |
| 211 GB/s (GB300 실측) | 67.8K | 40.8% |
| 400 GB/s (GH200 sizing) | 128.5K | 77.4% |

   A100에서는 Cache Streamer의 이득이 한 자릿수 %로 떨어진다. 반면 TCP는 링크와 무관하므로 그대로 유효하다.

## 3. 우리 연구와의 연결

| 우리 쪽 | TideCache와의 관계 |
|---|---|
| **BulletServe dual pool** (Mamba state pool + KV pool, RPC 공유) | 현재 `--mamba-state-memory-fraction` 고정 분할은 §3.1이 지적하는 정적 파티션 그대로다. TCP 방식(CUDA VMM으로 물리 페이지 remap)이 직접적인 대안이다. 다만 BulletServe는 prefill/decode 두 프로세스가 풀을 공유하므로, 프로세스 간 가상 주소 예약과 remap 동기화(논문은 TP rank 간 all-reduce로 해결)를 다시 설계해야 한다. |
| **Zamba2 (sequential, shared attention)** | Mamba 블록 여러 개마다 attention이 오는 구조라 BSL 간격이 존재한다. Streamer의 전제에 맞는다. KV footprint가 원래 작아 절대 이득은 제한적일 수 있다. |
| **Falcon-H1 (parallel hybrid)** | 매 레이어가 attention + Mamba를 병렬로 가진다. GAL 사이에 BSL-only 구간이 없어 논문의 "bounded-state 구간" 전제가 성립하지 않는다. GPT-OSS(1:1)보다 더 불리한 경우이며, 같은 레이어의 Mamba branch 시간만 overlap에 쓸 수 있다. 논문이 다루지 않은 구조다. |
| **P/D disaggregation (SM partitioning)** | TideCache는 prefill/decode 간섭을 다루지 않는다. Decode 엔진에 SM을 적게 주면 T가 길어져 C가 커진다는 상호작용이 있다. SM 비율과 스트리밍 용량의 공동 최적화는 열린 문제다. |
| **Ops-analysis의 phase 분석** | "SSM decode는 O(1), attention decode는 O(S_kv) 메모리 대역폭"이라는 기존 결과가 식 (1)의 T와 b를 모델별로 추정하는 입력이 된다. |
| **A100 테스트베드** | 위 외삽대로 Streamer 재현 가치는 낮고, TCP 재현 가치는 높다. |

## 4. 후속 작업 후보

1. 식 (1)을 Zamba2, Falcon-H1, Hymba에 적용: `Ops-analysis`의 decode latency로 T를, 모델 config로 L과 b를 넣어 C와 r을 계산한다.
2. BulletServe의 고정 Mamba/KV 분할이 실제로 막히는 지점을 Fig. 3 방식(요청 수 × 평균 context 평면)으로 그려 본다.
3. A100에서 `cuMemMap` 기반 subpool remap의 지연과 forward pass 간섭을 측정하는 마이크로벤치마크.
4. Parallel hybrid에서 레이어 내 overlap만으로 숨길 수 있는 전송량을 추정한다.

## 5. 저자에게 묻고 싶은 것

- Fig. 9의 각 구성에서 streaming을 끈 결과는?
- 실제 운영 중 전송이 deadline을 넘겨 stall한 비율은?
- C를 온라인으로 조정하지 않는 이유는?
- prefill forward pass에서 streamed prefix는 어떻게 공급되는가?
- 코드 공개 계획과 SGLang upstream 반영 여부는?
