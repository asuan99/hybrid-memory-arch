# hybrid-memory-arch

Hybrid LLM 서빙의 메모리 아키텍처를 연구하기 위한 논문 분석 프로젝트.
첫 번째 대상 논문은 TideCache이다.

> **TideCache: Efficient Hybrid LLM Serving with Transparent Cache Management and Layer-Wise Streaming**
> Jinbin Luo, Xiaozhe Yao, Shang Yang, Zhijian Liu, Song Han, Qinghao Hu (MIT, ETH Zurich, UCSD)
> arXiv:2611.26619v1 [cs.DC], 2026-11-19 — https://arxiv.org/abs/2611.26619

## 한 줄 요약

Hybrid 모델(global-attention 레이어 + bounded-state 레이어)의 서로 다른 캐시를
**고정 가상 주소 뒤에서 물리 페이지만 재배치**해 공유하고(Transparent Cache Pool),
bounded-state 레이어가 연산하는 동안 **다음 global-attention 레이어의 prefix KV를 호스트에서 미리 가져와**
GPU 상주량을 줄이는(Cache Streamer) SGLang 기반 서빙 시스템. 대상 플랫폼은 CPU–GPU superchip(GH200, GB300).

## 디렉토리 구조

| 경로 | 내용 |
|---|---|
| [paper/](paper/) | 원문 PDF와 추출 텍스트 (arXiv v1) |
| [notes/01_paper_structure.md](notes/01_paper_structure.md) | 논문의 섹션 구성과 논증 흐름, Figure/Table 지도 |
| [notes/02_design_mechanisms.md](notes/02_design_mechanisms.md) | 세 컴포넌트(TCP, Cache Streamer, Request Scheduler)의 동작 원리 |
| [notes/03_evaluation.md](notes/03_evaluation.md) | 실험 설정, 수치 결과, ablation |
| [notes/04_critique_and_open_questions.md](notes/04_critique_and_open_questions.md) | 한계, 미해결 질문, 우리 연구(BulletServe, Zamba2/Falcon-H1, A100)와의 관계 |
| [notes/05_related_work.md](notes/05_related_work.md) | 관련 연구 지도와 읽을 목록 |
| [notes/06_implementation_plan.md](notes/06_implementation_plan.md) | 공개 알고리즘 기반 재구현 계획 (Phase 0–5, dummy 모델군, 리스크) |
| [notes/07_code_reading_list.md](notes/07_code_reading_list.md) | 재구현을 위해 읽어야 할 SGLang 코드 목록 (우선순위, 라인, 질문) |
| [analysis/capacity_model.py](analysis/capacity_model.py) | 식 (1) 스트리밍 용량 모델 계산기. 논문 수치 재현 및 플랫폼별 외삽 |
| [sglang/](sglang/) | upstream SGLang, 논문 baseline revision `25ce8063`에 고정 (shallow clone) |

## 읽는 순서

1. `notes/01` 로 논문 전체 골격을 잡는다.
2. `notes/02` 로 메커니즘을 본다. 핵심은 "고정 가상 주소" 하나의 불변식이 세 컴포넌트를 묶는다는 점이다.
3. `notes/03` 으로 주장이 실험에서 어떻게 뒷받침되는지 확인한다.
4. `notes/04` 가 이 프로젝트의 본론이다. 후속 실험 아이디어는 여기서 출발한다.

## 표기 규칙

- 논문에 적힌 내용과 분석자의 해석을 구분한다. 해석, 추론, 외삽은 **[해석]** 으로 표시한다.
- 용어는 논문을 따른다: global-KV, window KV, recurrent state, bounded-state layer(BSL), global-attention layer(GAL), resident / streamed.

## 계산기 실행

```bash
python3 analysis/capacity_model.py                      # 논문 수치 재현 + 대역폭 sweep
python3 analysis/capacity_model.py --bw 32 --T 13.16    # 임의 조건
```
