"""LLM 404 model-fallback tests: a 404 "Function/Model not found" switches
to the next fallback model and the call succeeds; non-404 failures don't
switch; exhausted fallbacks raise. All mocked — no network."""

import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import httpx
from openai import APITimeoutError, APIStatusError

from astock.config import load_config
from astock.llm import LLMClient, LLMError

URL = "https://integrate.api.nvidia.com/v1/chat/completions"

# 跨通道次级兜底三值（.env / probe_llm.py 用同名）；测试默认清掉，
# 否则 load_dotenv 读入的 agnes 值会让现有 404/超时报错断言意外掉档。
_FB_ENV = ("ASTOCK_FALLBACK_BASE_URL", "ASTOCK_FALLBACK_KEY",
           "ASTOCK_FALLBACK_MODEL")


def _status_err(status: int, detail: str) -> APIStatusError:
    req = httpx.Request("POST", URL)
    body = {"status": status, "title": "Not Found", "detail": detail}
    return APIStatusError(detail, response=httpx.Response(status, request=req, json=body), body=body)


def _err404() -> APIStatusError:
    return _status_err(404, "Function 'ac74040f-9fc9': Not found for account 'Xis'")


def _err401() -> APIStatusError:
    return _status_err(401, "Unauthorized: invalid API key")


def _ok(content: str = "OK"):
    msg = SimpleNamespace(content=content)
    choice = SimpleNamespace(message=msg, finish_reason="stop")
    return SimpleNamespace(choices=[choice])


class _FakeAPI:
    """Plays a scripted list of results (values or exceptions) in order."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0
        self.last_kwargs: dict = {}

    def create(self, **kwargs):
        item = self.script[self.calls]
        self.calls += 1
        self.last_kwargs = kwargs
        if isinstance(item, Exception):
            raise item
        return item


def _client(model: str, fallback_env: str, secondary: bool = False) -> LLMClient:
    """secondary=False：清掉 ASTOCK_FALLBACK_* 三值，次级通道不启用（现有 404
    /报错 断言依赖此行为）；secondary=True：设三值启用次级通道。"""
    os.environ["ASTOCK_FALLBACK_MODELS"] = fallback_env
    saved = {k: os.environ.get(k) for k in _FB_ENV}
    try:
        if secondary:
            os.environ["ASTOCK_FALLBACK_BASE_URL"] = "https://backup.example/v1"
            os.environ["ASTOCK_FALLBACK_KEY"] = "backup-key"
            os.environ["ASTOCK_FALLBACK_MODEL"] = "backup/model"
        else:
            for k in _FB_ENV:
                os.environ.pop(k, None)
        cfg = load_config(api_key="mock-key", provider="nim", model=model)
        return LLMClient(cfg)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        os.environ.pop("ASTOCK_FALLBACK_MODELS", None)


def _play(llm: LLMClient, script: list):
    api = _FakeAPI(script)
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=api))
    return api


def _play_secondary(llm: LLMClient, script: list):
    """把次级通道 client 换成 fake（避免真调网络），返回 fake。"""
    api = _FakeAPI(script)
    llm._secondary["client"] = SimpleNamespace(chat=SimpleNamespace(completions=api))
    return api


def _cleanup():
    os.environ.pop("ASTOCK_FALLBACK_MODELS", None)
    for k in _FB_ENV:
        os.environ.pop(k, None)


def test_404_switches_and_succeeds():
    llm = _client("m/primary", "m/fb1, m/fb2")
    api = _play(llm, [_err404(), _ok("OK")])  # primary 404 → fb1 succeeds
    out = llm.chat("sys", "user")
    assert out == "OK"
    assert llm.model == "m/fb1", f"should switch to fb1, got {llm.model}"
    assert api.calls == 2
    print("  404 → 切到 fb1 成功 OK")


def test_404_switch_sticks_for_next_calls():
    llm = _client("m/primary", "m/fb1")
    _play(llm, [_err404(), _ok("A"), _ok("B")])
    assert llm.chat("sys", "u1") == "A"
    assert llm.chat("sys", "u2") == "B"  # no more 404 — stays on fb1
    print("  切换对后续调用生效 OK")


def test_404_exhausted_raises():
    llm = _client("m/primary", "m/fb1,m/fb2")
    api = _play(llm, [_err404(), _err404(), _err404()])  # primary + both fallbacks
    try:
        llm.chat("sys", "user")
        raise AssertionError("should raise after all fallbacks 404")
    except Exception as e:
        assert "404" in str(e) or "Not Found" in str(e) or "失败" in str(e), str(e)[:100]
    assert api.calls == 3, f"each model tried once, got {api.calls}"
    print("  备选耗尽 → 报错 OK（每模型只试一次）")


def test_non404_no_switch():
    llm = _client("m/primary", "m/fb1")
    api = _play(llm, [_err401()])
    try:
        llm.chat("sys", "user")
        raise AssertionError("401 should raise immediately")
    except Exception:
        pass
    assert llm.model == "m/primary", "401 must not switch models"
    assert api.calls == 1, "401 must not retry"
    print("  401 不切换不重试 OK")


def _timeout_err() -> APITimeoutError:
    return APITimeoutError(request=httpx.Request("POST", URL))


def test_timeout_switches_to_secondary():
    """主通道超时（不是 404）重试耗尽 → 切次级通道（.env 的 agnes 语义）→ 成功。
    这正是 2026-12-18 复盘「Request timed out」没掉到 agnes 的修复。"""
    llm = _client("m/primary", "", secondary=True)
    assert llm._secondary is not None
    llm.config.llm_retry_delay = 0  # 避免测试里 5/10s 退避实睡
    primary = _play(llm, [_timeout_err(), _timeout_err(), _timeout_err()])
    secondary = _play_secondary(llm, [_ok("OK-FB")])
    out = llm.chat("sys", "user")
    assert out == "OK-FB"
    assert primary.calls == 3, f"主通道应耗尽 3 次，got {primary.calls}"
    assert secondary.calls == 1, f"次级通道应成功 1 次，got {secondary.calls}"
    print("  主通道超时 → 切次级通道成功 OK")


def test_secondary_disabled_without_env():
    """未配 ASTOCK_FALLBACK_* → 无次级通道；主通道超时重试耗尽直接抛 LLMError。"""
    llm = _client("m/primary", "")  # secondary=False
    assert llm._secondary is None, "no fallback env → secondary must be None"
    llm.config.llm_retry_delay = 0
    _play(llm, [_timeout_err(), _timeout_err(), _timeout_err()])
    try:
        llm.chat("sys", "user")
        raise AssertionError("should raise LLMError: no secondary channel")
    except LLMError:
        pass
    print("  未配次级 env → 超时直接报错 OK")


def test_secondary_skipped_when_same_url():
    """主通道 base_url 与次级同 URL（openai_compatible 直指 agnes）→ 次级不启用
    （切到同一家没意义）。"""
    saved = {k: os.environ.get(k) for k in _FB_ENV}
    try:
        for k in _FB_ENV:
            os.environ.pop(k, None)
        os.environ["ASTOCK_BASE_URL"] = "https://backup.example/v1"
        os.environ["OPENAI_COMPATIBLE_API_KEY"] = "k0"
        os.environ["ASTOCK_FALLBACK_BASE_URL"] = "https://backup.example/v1"
        os.environ["ASTOCK_FALLBACK_KEY"] = "bk"
        os.environ["ASTOCK_FALLBACK_MODEL"] = "backup/model"
        cfg = load_config(api_key="mock-key", provider="openai_compatible",
                          model="backup/model")
        llm = LLMClient(cfg)
        assert llm._secondary is None, "same-URL secondary must be skipped"
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        os.environ.pop("ASTOCK_BASE_URL", None)
        os.environ.pop("OPENAI_COMPATIBLE_API_KEY", None)
    print("  次级与主同 URL → 不启用 OK")


def test_nim_builtin_defaults():
    llm = _client("nvidia/nemotron-3-super-120b-a12b", "")  # no env → built-in chain
    assert "z-ai/glm-5.3-flash" in llm.fallback_models
    assert "deepseek-ai/deepseek-v4.1-flash" in llm.fallback_models
    assert llm.fallback_models[0] == "z-ai/glm-5.3-flash"
    print(f"  NIM 内置备选链 OK（{len(llm.fallback_models)} 个）")


def test_primary_excluded_from_chain():
    llm = _client("z-ai/glm-5.3-flash", "")  # primary == first builtin fallback
    assert "z-ai/glm-5.3-flash" not in llm.fallback_models, "primary must be excluded"
    assert llm.fallback_models, "remaining fallbacks stay"
    print("  主模型从备选链排除 OK")


def test_first_dict_helper():
    from astock.llm import first_dict
    assert first_dict([{"a": 1}, {"b": 2}]) == {"a": 1}
    assert first_dict([1, {"a": 1}, 2]) == {"a": 1}
    assert first_dict([1, 2]) == {}
    assert first_dict({"a": 1}) == {"a": 1}
    assert first_dict("text") == {}
    print("  first_dict helper OK")


def test_nim_disables_thinking_by_default():
    """NIM 默认发 chat_template_kwargs 关思考（deepseek/nemotron 实测生效，
    GLM 忽略——2026-10-23 探针验证，run #42 提速改造）。"""
    import httpx as _hx
    llm = _client("m/primary", "")
    api = _play(llm, [_ok("{}")])
    llm.chat("sys", "user", json_mode=True)
    ctk = api.last_kwargs.get("extra_body", {}).get("chat_template_kwargs", {})
    assert ctk.get("thinking") is False and ctk.get("enable_thinking") is False, \
        f"NIM should send thinking-off kwargs, got {api.last_kwargs.get('extra_body')}"
    # timeout 拆分：connect 10s 快速暴露网络故障（run #42 时间黑洞）
    assert isinstance(llm._timeout, _hx.Timeout)
    assert llm._timeout.connect == 10.0
    assert llm._timeout.read == float(llm.config.llm_timeout)
    print("  NIM 默认关思考 + connect timeout 拆分 OK")


def test_thinking_env_override():
    """ASTOCK_LLM_THINKING=1 → 恢复思考，不发 extra_body。"""
    os.environ["ASTOCK_LLM_THINKING"] = "1"
    try:
        cfg = load_config(api_key="mock-key", provider="nim", model="m/primary")
        llm = LLMClient(cfg)
        api = _play(llm, [_ok("{}")])
        llm.chat("sys", "user")
        assert "extra_body" not in api.last_kwargs, "thinking=1 must not send extra_body"
    finally:
        os.environ.pop("ASTOCK_LLM_THINKING", None)
    print("  ASTOCK_LLM_THINKING=1 恢复思考 OK")


def test_non_nim_no_thinking_param():
    """其他 provider 兼容性未验证（顶层参数会被网关 400）——不发送 extra_body。"""
    cfg = load_config(api_key="mock-key", provider="openai", model="m/primary")
    llm = LLMClient(cfg)
    api = _play(llm, [_ok("{}")])
    llm.chat("sys", "user")
    assert "extra_body" not in api.last_kwargs, "non-nim provider must not send extra_body"
    print("  非 NIM provider 不发思考参数 OK")


def test_openai_compatible_env_wiring():
    """CI 兜底通道接线：workflow 设 ASTOCK_BASE_URL + OPENAI_COMPATIBLE_API_KEY
    环境变量 → openai_compatible provider 解析正确（GitHub Models 已于
    2026-07-30 下线，兜底改为任意 OpenAI 兼容平台）。"""
    saved = {k: os.environ.pop(k, None)
             for k in ("ASTOCK_BASE_URL", "OPENAI_COMPATIBLE_API_KEY", "ASTOCK_MODEL")}
    try:
        os.environ["ASTOCK_BASE_URL"] = "https://openrouter.ai/api/v1"
        os.environ["OPENAI_COMPATIBLE_API_KEY"] = "k0"
        cfg = load_config(provider="openai_compatible", model="nvidia/nemotron-3-ultra-550b-a55b:free")
        assert cfg.resolved_base_url() == "https://openrouter.ai/api/v1"
        assert cfg.resolved_api_key() == "k0"
        assert cfg.resolved_model() == "nvidia/nemotron-3-ultra-550b-a55b:free"
        llm = LLMClient(cfg)
        api = _play(llm, [_ok("{}")])
        llm.chat("sys", "user")
        assert "extra_body" not in api.last_kwargs, "openai_compatible must not send chat_template_kwargs"
    finally:
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v
            else:
                os.environ.pop(k, None)
    print("  openai_compatible 兜底接线/不发思考参数 OK")


def test_probe_emit_and_no_keys():
    """probe_llm.py：GITHUB_OUTPUT 写出 + 兜底配置解析 + 全缺时 exit 1。"""
    import importlib.util
    import tempfile
    spec = importlib.util.spec_from_file_location(
        "probe_llm", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "probe_llm.py"))
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)

    out = os.path.join(tempfile.mkdtemp(prefix="probe_test_"), "gh_out.txt")
    os.environ["GITHUB_OUTPUT"] = out
    try:
        probe._emit("openai_compatible", "m1", "", base_url="https://x/v1")
        content = open(out, encoding="utf-8").read()
        assert ("provider=openai_compatible" in content and "model=m1" in content
                and "fallback=" in content and "base_url=https://x/v1" in content)
    finally:
        os.environ.pop("GITHUB_OUTPUT", None)

    # _fallback_cfg：三项齐全 → tuple；缺一 → None
    saved = {k: os.environ.pop(k, None)
             for k in ("ASTOCK_FALLBACK_BASE_URL", "ASTOCK_FALLBACK_KEY",
                       "ASTOCK_FALLBACK_MODEL", "NVIDIA_API_KEY", "NIM_API_KEY",
                       "ASTOCK_MODEL")}
    try:
        assert probe._fallback_cfg() is None, "partial fallback env → None"
        os.environ.update({"ASTOCK_FALLBACK_BASE_URL": "https://x/v1",
                           "ASTOCK_FALLBACK_KEY": "k",
                           "ASTOCK_FALLBACK_MODEL": "m"})
        assert probe._fallback_cfg() == ("https://x/v1", "k", "m")
        # NIM key 与兜底全缺 → exit 1
        for k in ("ASTOCK_FALLBACK_BASE_URL", "ASTOCK_FALLBACK_KEY", "ASTOCK_FALLBACK_MODEL"):
            os.environ.pop(k)
        assert probe.main() == 1, "no NIM key and no fallback → exit 1"
    finally:
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v
    print("  probe GITHUB_OUTPUT/兜底解析/无 key 退出 OK")


def test_deep_pricing_list_wrapped():
    """glm-5.3-flash 把 JSON 对象包进数组——deep_analyze / pricing 不崩，
    取第一个 dict 元素（2026-10-23 CI 实测 003017 因此失败过）。"""
    import tempfile
    from types import SimpleNamespace
    import astock.analysis as analysis_mod
    import astock.pricing as pricing_mod
    from test_e2e_mock import _mock_kline

    class ListLLM:
        def __init__(self, payload):
            self.payload = payload

        def chat_json(self, system, user, **kw):
            return [self.payload]  # 对象包进数组

    cfg = load_config(api_key="mock-key")

    v = analysis_mod.deep_analyze(cfg, ListLLM(
        {"code": "600601", "score": 77, "verdict": "值得买入",
         "buy_logic": "包在数组里", "risks": [], "catalysts": [],
         "dimension_summary": {"技术面": "多头"}}),
        analysis_mod.MarketRegime(), {"code": "600601", "name": "mock"})
    assert v.score == 77 and v.verdict == "值得买入", "wrapped dict not unwrapped"

    df = _mock_kline("600601")
    close = float(df["Close"].iloc[-1])
    e_lo, e_hi = round(close * 0.98, 2), round(close * 1.02, 2)
    plan = pricing_mod.suggest_prices(cfg, ListLLM(
        {"entry_low": e_lo, "entry_high": e_hi,
         "stop_loss": round(e_lo - close * 0.04, 2),
         "target_low": round(e_hi * 1.10, 2),
         "target_high": round(e_hi * 1.25, 2)}),
        {"code": "600601", "name": "mock"},
        SimpleNamespace(score=80, verdict="值得买入", buy_logic="x", risks=[]), df)
    assert not plan.fallback and plan.entry_low > 0, "wrapped pricing not unwrapped"
    print("  deep/pricing 数组包裹防御 OK")


def test_deep_empty_list_degrades():
    """空数组 → 降级为默认"放弃"，不崩（pipeline 兜一层 errors 记录）。"""
    import astock.analysis as analysis_mod

    class EmptyLLM:
        def chat_json(self, system, user, **kw):
            return []

    v = analysis_mod.deep_analyze(load_config(api_key="mock-key"), EmptyLLM(),
                                  analysis_mod.MarketRegime(),
                                  {"code": "600602", "name": "mock"})
    assert v.verdict == "放弃" and v.score == 0
    print("  deep 空数组降级为放弃 OK")


def test_pipeline_skips_failing_deep():
    """深度分析单只 LLMError（如 glm-5.3-flash 超时）→ 只跳过该只，
    其余照常定价出 picks——成功的部分不被报废（2026-10-23 run #37 教训）。"""
    import tempfile
    import astock.pipeline as pipeline_mod
    from astock.llm import LLMError
    from test_e2e_mock import MockLLM as BaseMockLLM, _mock_kline, _mock_universe

    class FlakyDeepLLM(BaseMockLLM):
        deep_calls = 0

        def chat_json(self, system, user, **kw):
            if "做深度分析" in system:
                FlakyDeepLLM.deep_calls += 1
                if FlakyDeepLLM.deep_calls == 1:  # 第一只被深度分析的股票超时
                    raise LLMError("mock: Request timed out.")
            return super().chat_json(system, user, **kw)

    pipeline_mod.fetch_universe = _mock_universe
    pipeline_mod.get_kline = _mock_kline
    pipeline_mod._merge_kline_momentum = lambda pre, limit: pre.head(limit)
    pipeline_mod.momentum_summary = lambda df: {"close": 21.0, "chg_5d": 1.2,
                                                "chg_20d": 3.4, "rsi": 55.0}
    pipeline_mod.stock_fund_flow = lambda code, days=20: {
        "history": [{"date": "2026-09-23", "main_net_yi": 0.5}],
        "sum_5d": 2.5, "sum_20d": 8.0, "today": 0.3}
    pipeline_mod.stock_news = lambda code, limit=8: [
        {"date": "2026-09-23", "title": f"mock 新闻 {code}"}]
    pipeline_mod._collect_market_snapshot = lambda result: {
        "indexes": [], "index_trends": [], "market_flow": [],
        "northbound": None, "boards": [], "industry_boards": [],
        "hot_stocks": [], "themes": [], "news": []}

    out = tempfile.mkdtemp(prefix="astock_skip_test_")
    cfg = load_config(api_key="mock-key", candidate_count=8, triage_count=4,
                      max_picks=3, output_dir=out)
    result = pipeline_mod.run_pipeline(cfg, FlakyDeepLLM())
    assert FlakyDeepLLM.deep_calls >= 2, "deep stage never ran the failing branch"
    assert result.picks, "partial deep failures must not scrap the run"
    assert len(result.picks) == 3, f"expected 3 picks, got {len(result.picks)}"
    assert any(e.startswith("深度分析") and "失败" in e for e in result.errors), \
        f"failure not recorded: {result.errors}"
    print(f"  单只深度分析失败跳过 OK（picks={len(result.picks)}, errors 记录失败）")


def main() -> int:
    print("LLM FALLBACK TESTS:")
    _cleanup()
    test_404_switches_and_succeeds()
    test_404_switch_sticks_for_next_calls()
    test_404_exhausted_raises()
    test_non404_no_switch()
    test_timeout_switches_to_secondary()
    test_secondary_disabled_without_env()
    test_secondary_skipped_when_same_url()
    test_nim_builtin_defaults()
    test_primary_excluded_from_chain()
    test_first_dict_helper()
    test_nim_disables_thinking_by_default()
    test_thinking_env_override()
    test_non_nim_no_thinking_param()
    test_openai_compatible_env_wiring()
    test_probe_emit_and_no_keys()
    test_deep_pricing_list_wrapped()
    test_deep_empty_list_degrades()
    test_pipeline_skips_failing_deep()
    _cleanup()
    print("ALL LLM FALLBACK TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
