# 05. 관련 연구 지도

논문 §1, §2, §6에서 인용한 시스템을 축별로 정리했다. "TideCache의 위치"는 논문 자신의 서술이다.

## 1. Hybrid 캐시 관리 (GPU 내부 분배)

| 시스템 | 방식 | 출처 |
|---|---|---|
| 정적 파티션 (SGLang 기본) | 시작 시 컴포넌트별 예산 고정 | Zheng et al., 2024 |
| SGLang Unified Memory Pool | byte 버퍼 공유, live slot 복사로 compaction | SGLang 블로그 "Unified memory in SGLang", rev 25ce8063 |
| vLLM Hybrid KV Cache Manager | 공유 block을 cache group에 동적 배분 | vLLM design docs, rev 94a29d3 |
| Jenga | LCM 크기 parent page의 2단계 allocator | arXiv:2503.18292 |
| vAttention | CUDA VMM으로 연속 가상 KV 캐시를 on-demand backing | ASPLOS 2025 |
| Prism | GPU를 공유하는 모델 간 물리 페이지 remap | Yu et al., 2025 |
| SGLang Unified Radix Cache | 모든 컴포넌트의 prefix 매칭, 삽입, eviction을 하나의 트리로 | LMSYS 블로그 2026-08-11 |

**TideCache의 위치**: vAttention과 Prism의 프리미티브(CUDA VMM)를 한 hybrid 모델의 캐시 컴포넌트 사이에 적용하고, 모든 GAL이 공유하는 영역을 추가하고, remap을 admission 큐로 구동한다.

## 2. KV offloading (GPU–호스트 계층)

| 시스템 | 방식 | 출처 |
|---|---|---|
| HiCache | 계층 캐시. 턴 사이에 prefix 백업, 다음 턴 전에 전체 복원. 복원 후 턴 내내 상주 | LMSYS 블로그 2025-09-10 |
| HiSparse | decode 중 선택된 KV만 fetch. sparse attention 전용 | arXiv:2608.07009 |
| InfiniGen | attention이 실제로 읽을 KV만 fetch | arXiv:2406.19707 |
| Pie | transformer 레이어 KV를 host–device 간 swap | arXiv:2411.09317 |
| FlexGen | weight, activation, KV를 GPU/CPU/disk에 배치 | arXiv:2303.06865 |
| ZeRO-Inference | 레이어 weight를 CPU/NVMe에서 스트리밍 | DeepSpeed 블로그 2022 |
| SuperInfer | superchip에서 요청을 회전시키며 양방향 전송 활용 | arXiv:2601.20309 |

**TideCache의 위치**: context 비례 데이터는 GAL에만 있고 BSL 연산이 전송을 숨길 시간을 준다는 hybrid 구조를 이용한다.

## 3. Hybrid 모델과 레이어

| 항목 | 출처 |
|---|---|
| Mamba | arXiv:2312.00752 |
| Gated DeltaNet (GDN) | arXiv:2412.06464 |
| Kimi Linear / Kimi Delta Attention (KDA) | arXiv:2510.26692 |
| Kimi K3 | arXiv:2607.24653 |
| Ling / Ring 2.6 | arXiv:2606.15079 |
| Qwen3.8-Next 아키텍처 (QSA) | arXiv:2608.30320 |
| GPT-OSS | arXiv:2508.10925 |
| ABC: bounded-memory control | ACL 2022 |

## 4. 워크로드

| 항목 | 출처 |
|---|---|
| ShareGPT | HF `anon8231489123/ShareGPT_Vicuna_unfiltered` |
| Claude Code traces (SemiAnalysis) | HF `semianalysisai/cc-traces-weka-062126` |
| ServeGen | NSDI 2026 |
| Parrot | OSDI 2024 |

## 5. 논문이 인용하지 않았지만 검색에서 함께 나온 것

TideCache 검색 시 같이 나온 논문들이다. 내용은 아직 읽지 않았고 제목만 확인했다.

- HiState: Hierarchical Prefix Cache Management for Hybrid LLM Serving in Agentic Workloads (arXiv:2610.41508)
- HybridCache: Enhancing Prefix Caching for Linear–Softmax Language Models (NeurIPS 2026 poster)
- LayerKV: Layer-wise KV Cache Management (arXiv:2410.00428)
- HCache: Fast State Restoration in LLM Serving (arXiv:2410.05004)
- Apt-Serve: Adaptive Request Scheduling on Hybrid Cache (arXiv:2504.07494)
- CacheFlow: 3D-Parallel KV Cache Restoration (arXiv:2604.25080)

## 6. 다음에 읽을 것 (우선순위)

1. **SGLang Unified Memory Pool 블로그와 소스** — TCP의 직접 비교 대상이고 BulletServe가 SGLang fork라 가장 가깝다.
2. **vAttention** — CUDA VMM 프리미티브의 원 출처. TCP 재현 시 필요.
3. **HiState** — 같은 문제(hybrid, agentic, prefix cache)를 다루는 동시기 연구로 보인다.
4. **HiSparse** — decode 중 fetch라는 같은 시점의 다른 접근.
5. **SuperInfer** — superchip 전제의 스케줄링.
