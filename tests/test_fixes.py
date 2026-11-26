"""针对六个修复点与治理入口的行为验证（契约测试之外）。

所有用例都使用独立的 :class:`~media.parametric_eq.ParametricEQ` 实例；
涉及模块级默认 EQ 的用例由 autouse fixture 在前后重置，避免跨文件状态泄漏。
"""

from __future__ import annotations

import math
import threading

import pytest

import media.parametric_eq as m


@pytest.fixture(autouse=True)
def _reset_global_eq():
    m.reset_default()
    yield
    m.reset_default()


def _sine(n=2048, f=110.0, sr=48000.0, amp=0.4):
    return [amp * math.sin(2.0 * math.pi * f * i / sr) for i in range(n)]


# ---------------------------------------------------------------------------
# 1. 系数与状态同锁
# ---------------------------------------------------------------------------


def test_coeff_state_lock_is_context_manager_and_coherent():
    bundle = m.coeff_state_lock((1.0, -1.0, 0.5, -0.2, 0.1), (0.3, 0.4))
    assert bundle["same_lock"] and bundle["atomic"]
    with bundle as lock:
        lock.update(coeffs=(1.0, 0.0, 0.0, 0.0, 0.0), state=(0.0, 0.0))
    assert bundle["version"] >= 1
    assert bundle["coeffs"] == (1.0, 0.0, 0.0, 0.0, 0.0)


def test_coeff_state_lock_binds_engine_lock():
    eq = m.ParametricEQ()
    rep = m.coeff_state_lock(eq)
    assert rep["same_lock"] and rep["lock"] is eq.lock


def test_concurrent_set_and_process_never_raises():
    eq = m.ParametricEQ(48000)
    eq.set_band(0, freq=1000.0, gain_db=4.0, q=1.2)
    errors: list[BaseException] = []

    def writer():
        try:
            for i in range(120):
                eq.set_band(0, freq=200.0 + (i % 40) * 120.0,
                            gain_db=-6.0 + (i % 12), q=0.7 + (i % 5) * 0.3)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    def reader():
        try:
            for _ in range(120):
                eq.process([0.1 * math.sin(j / 3.0) for j in range(64)])
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=writer),
               threading.Thread(target=reader),
               threading.Thread(target=reader)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


# ---------------------------------------------------------------------------
# 2. 状态按块续接 / 块尺寸不变
# ---------------------------------------------------------------------------


def test_flat_eq_is_identity():
    x = _sine(1024)
    y = list(m.ParametricEQ(48000).process(x))
    assert max(abs(a - b) for a, b in zip(x, y)) < 1e-12


def test_varying_block_sizes_match_one_shot_exactly():
    x = _sine(4096)
    eq = m.ParametricEQ(48000)
    eq.set_band(0, freq=1000.0, gain_db=6.0, q=1.2)
    eq.set_band(1, freq=250.0, gain_db=-4.0, q=0.8, kind="lowshelf")

    one_shot = list(eq.process(x, reset=True))

    eq.reset_state()
    chunked: list[float] = []
    i = 0
    sizes = [37, 128, 65, 256, 13, 512, 100]
    k = 0
    while i < len(x):
        b = sizes[k % len(sizes)]
        k += 1
        chunked.extend(eq.process(x[i:i + b]))
        i += b
    assert len(chunked) == len(one_shot)
    assert max(abs(a - b) for a, b in zip(one_shot, chunked)) == 0.0


def test_carry_state_helper_preserves_biquad_state():
    out = m.carry_state_block([0.1, -0.2], 128, 256)
    assert abs(out[0] - 0.1) < 1e-15 and abs(out[1] + 0.2) < 1e-15
    assert out["carried"] and out.carried


# ---------------------------------------------------------------------------
# 3. 总增益统一
# ---------------------------------------------------------------------------


def test_master_gain_is_unity_and_reports_avoided_buildup():
    g = m.master_gain(10)
    assert abs(float(g) - 1.0) < 1e-15
    assert abs(g["gain_db"]) < 1e-12 and g["unified"]
    assert abs(g["buggy_accumulated_db"] - 20.0) < 1e-9


def test_ten_cascaded_unity_nodes_do_not_add_level():
    sig = _sine(512)
    cur = sig
    for _ in range(10):
        cur = m.ParametricEQ(48000).process(cur)
    assert max(abs(a - b) for a, b in zip(sig, cur)) < 1e-12


# ---------------------------------------------------------------------------
# 4. 参数与系数同步
# ---------------------------------------------------------------------------


def test_param_coeff_sync_report():
    rep = m.param_coeff_sync(length=1024, block_size=128)
    assert rep["synced"] and rep["sample_locked"]
    assert rep["sample_sync_error"] < 1e-6
    assert rep["block_sync_error"] > 1.0
    assert len(rep["coefficients"]) == 1024


def test_automated_sweep_is_block_invariant_even_with_smoothing():
    x = _sine(4096, f=220.0)

    def build():
        eq = m.ParametricEQ(48000)
        eq.set_band(0, freq=800.0, gain_db=5.0, q=3.0)
        eq.automate("freq", [(0.0, 300.0), (1.0, 5000.0)],
                    length=len(x), curve="exp", time_constant=0.02)
        return eq

    one = list(build().process(x, reset=True))
    two = list(build().process(x, reset=True, block_size=128))
    three = list(build().process(x, reset=True, block_size=311))
    assert max(abs(a - b) for a, b in zip(one, two)) == 0.0
    assert max(abs(a - b) for a, b in zip(one, three)) == 0.0


# ---------------------------------------------------------------------------
# 5. 离线按实时块
# ---------------------------------------------------------------------------


def test_offline_export_matches_realtime_exactly():
    x = _sine(2048, f=88.0)
    eq = m.ParametricEQ(48000)
    eq.set_band(0, freq=1000.0, gain_db=6.0, q=1.2)
    rep = m.offline_block_match(eq, x, realtime_block_size=128)
    assert rep["identical"] and rep["max_abs_diff"] == 0.0
    assert rep["block_size_match"] and rep["offline_block_size"] == 128
    assert rep["block_size_invariant"]


def test_export_defaults_to_realtime_block():
    rep = m.export([0.1, 0.2, 0.3, 0.4], realtime_block_size=256)
    assert rep["ok"] and rep["block_size"] == 256
    assert len(rep["audio"]) == 4


# ---------------------------------------------------------------------------
# 6. 爆音淡入
# ---------------------------------------------------------------------------


def test_click_fade_ramp_endpoints():
    ramp = m.click_fade(64)
    assert len(ramp) == 64 and ramp[0] == 0.0 and ramp[-1] == 1.0


def test_click_fade_reduces_onset_jump():
    step = [0.9] * 64
    out = m.click_fade(step, samples=16)
    assert len(out) == 64 and abs(out[0]) < 1e-15
    assert out["click_after"] < out["click_before"]


def test_click_fade_accepts_audio_samples_kwarg_as_data():
    out = m.click_fade(signal=[1.0, 1.0, 1.0, 1.0], samples=4)
    assert len(out) == 4 and abs(out[0]) < 1e-15


# ---------------------------------------------------------------------------
# 系数 / 频响正确性
# ---------------------------------------------------------------------------


def test_peaking_boost_at_center_is_requested_gain():
    c = m.rbj_coefficients(48000, 1000.0, 12.0, 1.0)
    fr = m.frequency_response(c, freqs=[1000.0], sample_rate=48000.0)
    assert abs(fr.gain_db[0] - 12.0) < 0.5


def test_cascade_matches_sequential_biquads():
    c1 = m.rbj_coefficients(48000, 500.0, 4.0, 1.0)
    c2 = m.rbj_coefficients(48000, 4000.0, -3.0, 2.0)
    x = [0.2 * math.sin(i / 5.0) for i in range(512)]
    seq = list(m.biquad_process(m.biquad_process(x, coeffs=c1), coeffs=c2))
    cas = list(m.cascade_process(x, [c1, c2]))
    assert max(abs(a - b) for a, b in zip(seq, cas)) < 1e-12


# ---------------------------------------------------------------------------
# numpy 兼容
# ---------------------------------------------------------------------------


def test_numpy_input_returns_array_and_matches():
    np = pytest.importorskip("numpy")
    x = np.array(_sine(1024), dtype=np.float64)
    eq = m.ParametricEQ(48000)
    eq.set_band(0, freq=1000.0, gain_db=6.0, q=2.0)
    y = eq.process(x)
    assert isinstance(y, np.ndarray) and y.shape == x.shape
    assert np.all(np.isfinite(y))

    ys = eq.process(np.stack([x, 0.5 * x], axis=1))
    assert isinstance(ys, np.ndarray) and ys.shape == (1024, 2)


# ---------------------------------------------------------------------------
# 治理入口
# ---------------------------------------------------------------------------


def test_governance_entries_return_reports():
    assert m.validate_eq(m.ParametricEQ())["ok"]
    mm = m.metrics(_sine(512))
    assert mm["rms"] > 0 and mm["peak"] > 0 and "max_jump" in mm
    assert "event_count" in m.audit(m.ParametricEQ())
    fb = m.fallback("boom")
    assert fb["ok"] and abs(float(fb.process(0.7)) - 0.7) < 1e-12
    d1 = m.determinism(42, count=32)
    d2 = m.determinism(42, count=32)
    assert d1["reproducible"] and d1["values"] == d2["values"]


def test_contract_calls_remain_non_none():
    for name in ["coeff_state_lock", "carry_state_block", "master_gain",
                 "param_coeff_sync", "offline_block_match", "click_fade",
                 "process", "set_band", "automate", "export",
                 "validate_eq", "metrics", "audit", "fallback", "determinism"]:
        assert getattr(m, name)(1) is not None


def test_scalar_governance_contracts():
    # 家族中常见的精确标量契约
    assert m.metrics(1.0)["rms"] == pytest.approx(1.0)
    assert m.metrics(1.0)["peak"] == pytest.approx(1.0)
    assert m.audit(1)["event_count"] == 1
    d = m.determinism(11)
    assert d["reproducible"] and d["stable"] and d["deterministic"]
    assert len(d["values"]) == d["count"]
    v = m.validate_eq()
    assert v["ok"] and v["valid"] and v["passed"] and v["success"]
    assert callable(m.fallback()["process"])
    assert m.validation is m.validate_eq
