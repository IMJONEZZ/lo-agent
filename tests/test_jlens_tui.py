"""Phase-2 tests: lens render functions + LensScreen against the mock service."""

from __future__ import annotations

import threading
import time

import pytest

pytest.importorskip("numpy")
pytest.importorskip("gguf")
pytest.importorskip("textual")

import numpy as np  # noqa: E402

from rich.console import Console  # noqa: E402

from local_harness.inference.capabilities import Capabilities  # noqa: E402
from local_harness.jlens.model_reader import ReadoutWeights  # noqa: E402
from local_harness.jlens.service import LensService, create_app  # noqa: E402
from local_harness.tui import lens_render as LR  # noqa: E402
from local_harness.tui.render import ability_glyphs  # noqa: E402
from jlens_support import MockSidecar  # noqa: E402


def _render(r) -> str:
    con = Console(width=100, record=True, file=open("/dev/null", "w"))
    con.print(r)
    return con.export_text()


def test_lens_grid_marks_cursor_and_output_match():
    T, L, K = 5, 3, 4
    top_ids = np.zeros((T, L, K), dtype=np.int32)
    # make the final column the "output"; column 0 disagrees
    top_ids[:, -1, 0] = [10, 11, 12, 13, 14]
    top_ids[:, 0, 0] = [99, 11, 99, 13, 99]  # some match, some not
    vocab = [f"w{i}" for i in range(120)]
    out = _render(
        LR.lens_grid(
            pieces=["a", "b", "c", "d", "e"],
            layers=[0, 5, 11],
            top_ids=top_ids,
            final_ids=top_ids[:, -1, 0],
            cursor=(2, 1),
            vocab=vocab,
        )
    )
    assert "L0" in out and "L11" in out
    assert "›  2" in out or "› 2" in out  # cursor marker on row 2


def test_live_strip_and_glyphs():
    strip = _render(
        LR.live_strip(
            [{"piece": " yen", "rank": 5}, {"piece": " euro", "rank": 61}],
            [{"piece": " euro", "rank": 38, "prev": 61}],
        )
    )
    assert "jspace" in strip and "yen" in strip and "⚠" in strip

    caps = Capabilities(activations=True, interventions=True)
    assert "⊹steer" in ability_glyphs(caps)
    caps2 = Capabilities(activations=True, interventions=False)
    assert "⊹lens" in ability_glyphs(caps2)


def test_pins_and_decompose_panels():
    pins = _render(LR.pins_panel([{"piece": " yen", "ranks": [8000, 900, 50, 1]}]))
    assert "yen" in pins and "r1" in pins
    dec = _render(
        LR.decompose_panel(
            [{"piece": " yen", "coeff": 0.4}, {"piece": " currency", "coeff": 0.2}], explained=0.72
        )
    )
    assert "yen" in dec and "72% var" in dec


def _mock_service(monkeypatch, sc):
    m = sc.model
    w = ReadoutWeights(
        arch="mock",
        n_layers=m.n_layers,
        d_model=m.d,
        n_vocab=m.vocab,
        w_unembed=m.w_unembed,
        norm_weight=m.norm_weight,
        norm_bias=None,
        norm_type="rms",
        eps=1e-5,
        n_nextn=0,
        model_name="mock",
    )
    monkeypatch.setattr(ReadoutWeights, "from_gguf", staticmethod(lambda p: w))
    return LensService(model_path="/mock/toy.gguf", native_url=sc.url, lens_path=None)


@pytest.mark.asyncio
async def test_lens_screen_renders_grid(monkeypatch):
    """Mount LensScreen against a live mock lens service; the grid appears."""
    import uvicorn
    from textual.app import App

    from local_harness.tui.lens_screen import LensScreen

    with MockSidecar() as sc:
        app_svc = create_app(_mock_service(monkeypatch, sc))
        cfg = uvicorn.Config(app_svc, host="127.0.0.1", port=0, log_level="error")
        server = uvicorn.Server(cfg)
        t = threading.Thread(target=server.run, daemon=True)
        t.start()
        for _ in range(100):
            if server.started and server.servers:
                break
            time.sleep(0.05)
        port = server.servers[0].sockets[0].getsockname()[1]

        class Host(App):
            def on_mount(self):
                self.push_screen(
                    LensScreen(f"http://127.0.0.1:{port}", prompt="a b c d e", can_steer=True)
                )

        async with Host().run_test() as pilot:
            # let the screen's on_mount fetch vocab + slice
            for _ in range(40):
                await pilot.pause(0.1)
                screens = [s for s in pilot.app.screen_stack if isinstance(s, LensScreen)]
                if screens and screens[0].slice is not None:
                    break
            ls = [s for s in pilot.app.screen_stack if isinstance(s, LensScreen)][0]
            assert ls.slice is not None
            assert ls.top_ids is not None and ls._layers
            # the grid renders from real slice data
            text = _render(
                LR.lens_grid(
                    pieces=ls.slice["pieces"],
                    layers=ls._layers,
                    top_ids=ls.top_ids,
                    final_ids=ls._final_ids(),
                    cursor=ls.cursor,
                    vocab=ls.vocab,
                )
            )
            assert "J-Lens" in text and "L0" in text
            # cursor navigation works
            await ls.action_cursor(1, 0)
            assert ls.cursor[0] == 1
        server.should_exit = True


# --------------------------------------------------- sourcing + discoverability --


def test_help_panel_documents_every_binding():
    """The hint bar can only show a few keys; ? must cover all of them."""
    from local_harness.tui.lens_screen import LensScreen

    text = _render(LR.help_panel())
    bound = {b[0] for b in LensScreen.BINDINGS}
    bound.discard("question_mark")
    for key in bound - {"up", "down", "left", "right", "q", "escape"}:
        assert key in text, f"{key!r} is bound but undocumented in the help panel"
    assert "generated" in text  # explains the prompt/generation divider


def test_empty_state_offers_a_way_forward():
    out = _render(LR.empty_state("No turn from the chat to read yet"))
    assert "Nothing to read yet" in out
    for key in ("e", "r", "?"):
        assert key in out


@pytest.mark.asyncio
async def test_screen_with_no_prompt_shows_empty_state_and_slices_nothing(monkeypatch):
    """It used to silently analyze a hardcoded pangram, which read as a random prompt."""
    from textual.app import App

    from local_harness.tui.lens_screen import LensScreen

    with MockSidecar() as sc:
        import uvicorn

        app_svc = create_app(_mock_service(monkeypatch, sc))
        cfg = uvicorn.Config(app_svc, host="127.0.0.1", port=0, log_level="error")
        server = uvicorn.Server(cfg)
        t = threading.Thread(target=server.run, daemon=True)
        t.start()
        for _ in range(100):
            if server.started and server.servers:
                break
            time.sleep(0.05)
        port = server.servers[0].sockets[0].getsockname()[1]

        class Host(App):
            def on_mount(self):
                self.push_screen(LensScreen(f"http://127.0.0.1:{port}"))  # no prompt

        async with Host().run_test() as pilot:
            for _ in range(20):
                await pilot.pause(0.1)
            ls = [s for s in pilot.app.screen_stack if isinstance(s, LensScreen)][0]
            assert ls.slice is None  # nothing analyzed without a choice
            assert ls.vocab  # but the service was reached
        server.should_exit = True


def test_lens_seed_prefers_the_prompt_you_sent(tmp_path):
    """Seeding with the answer only ever re-reads finished text."""
    from local_harness.events.log import EventLog
    from local_harness.tui.app import HarnessApp

    log = EventLog(str(tmp_path / "e.db"))
    run_id = log.create_run("explain backprop")

    app = HarnessApp.__new__(HarnessApp)  # no TUI mount; just the seed logic
    app.event_log = log
    app._run_ids = [run_id]
    app._blank = False
    app.active = None
    text, answer, source = app._lens_seed()
    assert text == "explain backprop"
    assert answer is None  # nothing generated yet
    assert "prompt" in source

    app._run_ids = []
    assert app._lens_seed() == (None, None, "")


def test_lens_seed_carries_the_actual_answer(tmp_path):
    """A finished turn seeds prompt AND the answer the model really produced,
    so the grid can be compared against the true output tokens."""
    from local_harness.events.log import RUN_COMPLETED, EventLog
    from local_harness.tui.app import HarnessApp

    log = EventLog(str(tmp_path / "e.db"))
    run_id = log.create_run("what is the capital of France?")
    log.append(run_id, RUN_COMPLETED, {"answer": "The capital is Paris."})

    app = HarnessApp.__new__(HarnessApp)
    app.event_log = log
    app._run_ids = [run_id]
    app._blank = False
    app.active = None
    text, answer, source = app._lens_seed()
    assert text == "what is the capital of France?"
    assert answer == "The capital is Paris."
    assert "turn" in source


def test_lens_seed_respects_new_and_the_viewed_run(tmp_path):
    """After /new the lens must ask, not resurrect an old run; and when viewing
    an older run it must read THAT run, not the newest in the sidebar."""
    from local_harness.events.log import EventLog
    from local_harness.tui.app import HarnessApp

    log = EventLog(str(tmp_path / "e.db"))
    old = log.create_run("old question")
    new = log.create_run("newest question")

    app = HarnessApp.__new__(HarnessApp)
    app.event_log = log
    app._run_ids = [old, new]

    app._blank = True  # /new was just pressed
    app.active = None
    assert app._lens_seed() == (None, None, "")

    app._blank = False
    app.active = old  # browsing history: the older run
    text, _, _ = app._lens_seed()
    assert text == "old question"

    app.active = None  # nothing selected → newest wins
    text, _, _ = app._lens_seed()
    assert text == "newest question"


def test_loading_state_names_the_text_and_offers_escape():
    """While a multi-minute slice runs, the tab must say WHAT it is reading and
    how to bail — a bare status string read as analyzing a random prompt."""
    out = _render(
        LR.loading_state("computing slice… · 12s", "explain backprop", "your last prompt")
    )
    assert "your last prompt" in out
    assert "explain backprop" in out
    assert "esc" in out and "cancel" in out
    assert "different text" in out


def test_grid_rows_show_the_turns_own_tokens_even_without_a_vocab():
    """A failed client-side vocab fetch used to render every row label as a
    bare token number — the user's own text became unreadable."""
    T, L, K = 3, 2, 1
    top_ids = np.full((T, L, K), 4242, dtype=np.int32)
    out = _render(
        LR.lens_grid(
            pieces=["Hello", " there", " friend"],
            layers=[0, 5],
            top_ids=top_ids,
            final_ids=top_ids[:, -1, 0],
            cursor=(0, 0),
            vocab=[],
        )
    )
    assert "Hello" in out and "there" in out and "friend" in out
    # cells still degrade to [id] with no vocab, but the rows stay readable
    assert "[4242]" in out


@pytest.mark.asyncio
async def test_missing_vocab_is_refetched_before_a_slice():
    """on_mount's vocab fetch can fail (service busy); the next slice must
    retry instead of rendering token numbers forever."""
    from local_harness.tui.lens_screen import LensScreen

    ls = LensScreen("http://x")

    class FakeClient:
        async def vocab(self):
            return ["a", "b"]

    ls.client = FakeClient()
    await ls._ensure_vocab()
    assert ls.vocab == ["a", "b"]

    class ExplodingClient:
        async def vocab(self):
            raise RuntimeError("still busy")

    ls.client = ExplodingClient()
    await ls._ensure_vocab()  # keeps the vocab it has, no crash
    assert ls.vocab == ["a", "b"]


def test_generation_estimate_comes_from_prior_timings():
    """`n` used to look like a hang: no estimate, no feedback. The estimate is
    per-token cost from the last slice, times re-prefill + new tokens."""
    from local_harness.tui.lens_screen import LensScreen

    ls = LensScreen("http://x")
    assert ls._estimate_s() is None  # first slice: nothing to base it on
    ls._timings = {"prompt_ms": 5000.0}  # 10 tokens took 5s → 0.5 s/tok
    ls._last_prefill = 10
    ls._n_predict = 20
    assert ls._estimate_s() == pytest.approx(15.0)  # re-prefill 10 + generate 20


def test_slice_teacher_forces_the_actual_answer(monkeypatch):
    """`completion` rides along after the prompt: the grid then covers the real
    output tokens, with n_prompt still marking the prompt/answer boundary."""
    with MockSidecar() as sc:
        svc = _mock_service(monkeypatch, sc)
        out = svc.api_slice(
            {"prompt": "alpha beta", "completion": "gamma delta epsilon", "stride": 2, "top_n": 2}
        )
    assert out["n_prompt"] == 3  # bos + 2 prompt words
    assert out["n_forced"] == 3  # the answer's tokens, no bos
    assert len(out["tokens"]) == 6
    # without a completion nothing changes
    with MockSidecar() as sc:
        svc = _mock_service(monkeypatch, sc)
        out = svc.api_slice({"prompt": "alpha beta", "stride": 2, "top_n": 2})
    assert out["n_forced"] == 0 and out["n_prompt"] == 3


def test_grid_compares_against_the_actual_output():
    """With the transcript supplied, solid = the cell called the REAL next
    token, and ≈ marks rows where sampling beat the model's own top-1."""
    T, L, K = 3, 2, 1
    top_ids = np.zeros((T, L, K), dtype=np.int32)
    top_ids[0, :, 0] = 7  # every layer at pos 0 says 7
    top_ids[1, :, 0] = 9  # final layer at pos 1 says 9...
    vocab = [f"w{i}" for i in range(20)]
    actual = np.array([7, 8, -1])  # ...but the model actually said 8
    out = _render(
        LR.lens_grid(
            pieces=["a", "b", "c"],
            layers=[0, 1],
            top_ids=top_ids,
            final_ids=top_ids[:, -1, 0],
            cursor=(0, 0),
            vocab=vocab,
            actual_ids=actual,
        )
    )
    assert "actual output" in out  # legend switches to transcript mode
    assert "≈" in out  # pos 1: sampled 8 ≠ greedy 9


def test_turn_line_names_prompt_answer_and_generation():
    out = _render(LR.turn_line("what is the capital of France?", n_forced=5, n_gen=24))
    assert "capital of France" in out
    assert "actual answer (5 tok)" in out
    assert "lens-generated (24 tok)" in out
    long = _render(LR.turn_line("x" * 400))
    assert "…" in long  # truncated, not a wall of text
