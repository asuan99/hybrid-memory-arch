#!/usr/bin/env python3
"""TideCache Eq. (1) 스트리밍 용량 모델 계산기.

    C = eta * BW * T / (L * b)        # 한 decode step 안에 숨길 수 있는 streamed row 수
    r = C * (1 - M / L) / D           # resident-only 풀 대비 상대 용량 이득

L  : global-attention 레이어 수
b  : 레이어당 row(토큰)당 바이트
M  : 스트리밍 슬롯 수 (논문은 2 고정)
D  : 같은 GPU 예산을 전부 resident로 쓸 때의 global-KV 용량 (rows)
T  : decode step 연산 시간 (s)
BW : 지속 H2D 대역폭 (bytes/s, 논문은 GB = 1e9 사용)
eta: 스케줄링 여유 (<1)

사용 예:
    python capacity_model.py                 # 논문 수치 재현 + 플랫폼 sweep
    python capacity_model.py --bw 32 --T 13.16 --L 18 --b 2048 --D 147648
"""
import argparse


def hidden_bound(bw_gbs, t_ms, L, b, eta=0.9):
    return eta * bw_gbs * 1e9 * t_ms * 1e-3 / (L * b)


def capacity_gain(C, L, D, M=2):
    return C * (1 - M / L) / D


def report(label, bw_gbs, t_ms, L, b, D, M=2, eta=0.9):
    C = hidden_bound(bw_gbs, t_ms, L, b, eta)
    r = capacity_gain(C, L, D, M)
    print(f"{label:<34} BW={bw_gbs:>6.0f} GB/s  C={C/1e3:>7.1f}K rows  "
          f"r={r*100:>6.1f}%  effective={(1+r)*D/1e3:>7.1f}K")
    return C, r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bw", type=float, help="H2D bandwidth, GB/s")
    p.add_argument("--T", type=float, default=13.16, help="decode step compute time, ms")
    p.add_argument("--L", type=int, default=18)
    p.add_argument("--b", type=int, default=2048, help="bytes per row per layer")
    p.add_argument("--D", type=int, default=147648)
    p.add_argument("--M", type=int, default=2)
    p.add_argument("--eta", type=float, default=0.9)
    a = p.parse_args()

    if a.bw is not None:
        report("custom", a.bw, a.T, a.L, a.b, a.D, a.M, a.eta)
        return

    print("== 논문 §4.2 재현: GPT-OSS-120B / GH200 (기대값 C≈128.5K, r≈77%) ==")
    report("GH200 sizing calibration", 400, 13.16, 18, 2048, 147648)

    print("\n== 논문 본문 산술 검증 ==")
    full = 29 * 8192 * 18 * 2048
    print(f"29 req x 8K ctx x 18 layers x 2KiB = {full/1e9:.2f} GB (논문 8.76 GB), "
          f"400 GB/s 전송 {full/400e9*1e3:.1f} ms (논문 21.9 ms)")
    print(f"GB300 211 GB/s x 57 ms decode step = {211*0.057:.1f} GB (논문 ~12 GB)")
    print(f"Fig.3: G=1.09M tokens / 64K ctx = {1.09e6/64e3:.0f} requests (논문 17)")

    print("\n== 외삽(논문에 없음): 같은 모델/T에서 링크 대역폭만 바꿀 때 ==")
    print("   주의: T는 GH200 보정값 그대로. 실제로는 GPU마다 T가 달라지므로 경향만 참고.")
    for label, bw in [
        ("A100 PCIe4 (단방향 ~32)", 32),
        ("H100 PCIe5 (단방향 ~64)", 64),
        ("GB300 실측 H2D", 211),
        ("GH200 sizing", 400),
        ("VR300 (단방향 ~900 가정)", 900),
    ]:
        report(label, bw, 13.16, 18, 2048, 147648)

    print("\n== 외삽: global-attention 간격(=L)에 따른 슬롯 점유율 M/L ==")
    for L in (4, 6, 12, 18, 36):
        print(f"L={L:>2}: streamed prefix의 GPU 점유 = M/L = {2/L*100:5.1f}% of full")


if __name__ == "__main__":
    main()
