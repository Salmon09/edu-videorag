"""Study agent: Gemini function-calling loop. Gemini, Pinecone and YouTube are mocked."""
import pytest

from src import agent, config, library, llm, store, web_search as ws


def hit(i, score, subject="PCC203COM", unit="III"):
    return {"id": f"v{i}#0", "score": score, "yt_id": f"YT0000000{i}", "title": f"Deadlock lecture {i}",
            "channel": "Neso Academy", "start": 60 * i, "end": 60 * i + 45, "subject": subject,
            "unit": unit, "unit_title": "Deadlocks", "topic": "deadlock", "text": f"passage {i} about deadlock"}


@pytest.fixture
def world(monkeypatch):
    monkeypatch.setattr(config, "MIN_SCORE", 0.35)
    seen = {"queries": [], "filters": [], "contents": []}
    db = {"deadlock": [hit(1, 0.82), hit(2, 0.71)], "weather": [hit(9, 0.12)]}

    monkeypatch.setattr(llm, "embed", lambda texts, task="": [[0.0]] * len(texts))

    def query_filtered(vec, k, ns, flt):
        q = seen["queries"][-1] if seen["queries"] else ""
        seen["filters"].append(flt)
        return next((v for key, v in db.items() if key in q), [])
    monkeypatch.setattr(store, "query_filtered", query_filtered)
    orig = agent.Session.search_lectures

    def spy(self, query, subject=None):
        seen["queries"].append(query)
        return orig(self, query, subject)
    monkeypatch.setattr(agent.Session, "search_lectures", spy)
    monkeypatch.setattr(ws, "search_videos", lambda q, n=None: [ws.Video("WEB00000001", "OS lecture", "NPTEL", 900)])
    monkeypatch.setattr(llm, "user_turn", lambda t: ("user", t))
    monkeypatch.setattr(llm, "tool_results_turn", lambda r: ("tool", r))
    return seen


def script(monkeypatch, seen, turns):
    """turns: list of (calls, text) the fake Gemini returns in order."""
    it = iter(turns)

    def step(contents, system, tools, allow_tools=True):
        seen["contents"].append((list(contents), allow_tools))
        calls, text = next(it)
        return ("model", calls), calls, text
    monkeypatch.setattr(llm, "agent_step", step)


def test_tool_specs_match_session_methods():
    names = [t["name"] for t in agent.TOOLS]
    assert names == ["search_lectures", "list_syllabus_units", "suggest_web_videos"]
    for n in names:
        assert callable(getattr(agent.Session, n))
    assert all(t["parameters"]["type"] == "OBJECT" for t in agent.TOOLS)


def test_agent_searches_then_answers_with_linked_citations(monkeypatch, world):
    script(monkeypatch, world, [
        ([("search_lectures", {"query": "deadlock conditions"})], ""),
        ([], "Four conditions must hold together [S1], including circular wait [S2]."),
    ])
    r = agent.answer("what are the conditions for deadlock", "PCC203COM")
    assert not r["refused"] and r["mode"] == "agent" and r["steps"] == 2
    assert [s["yt_id"] for s in r["sources"]] == ["YT00000001", "YT00000002"]
    assert "[[1]](https://www.youtube.com/watch?v=YT00000001&t=60s)" in r["answer"]
    assert r["unit"]["unit"] == "III"
    assert world["filters"] == [{"subject": "PCC203COM"}]        # subject passed to the search
    assert r["trace"][0]["tool"] == "search_lectures" and "best match 0.82" in r["trace"][0]["summary"]
    # the tool result went back to the model before it answered
    assert world["contents"][1][0][-1][0] == "tool"


def test_agent_refines_query_and_keeps_tags_unique(monkeypatch, world):
    script(monkeypatch, world, [
        ([("search_lectures", {"query": "weather in os"})], ""),
        ([("list_syllabus_units", {"subject": "PCC203COM"})], ""),
        ([("search_lectures", {"query": "deadlock"}), ("search_lectures", {"query": "deadlock"})], ""),
        ([], "Circular wait is one condition [S3]."),
    ])
    r = agent.answer("deadlock thing?", None)
    assert [t["tool"] for t in r["trace"]] == ["search_lectures", "list_syllabus_units",
                                               "search_lectures", "search_lectures"]
    assert r["sources"][0]["yt_id"] == "YT00000002"     # weak hit was S1, deadlock hits S2, S3
    assert not r["refused"]


def test_unknown_or_invented_tags_are_refused(monkeypatch, world):
    script(monkeypatch, world, [
        ([("search_lectures", {"query": "deadlock"})], ""),
        ([], "Deadlock is bad [S7]."),                    # tag never given -> not trusted
    ])
    r = agent.answer("deadlock?")
    assert r["refused"] and r["answer"] == agent.NOT_COVERED


def test_not_covered_suggests_web_videos(monkeypatch, world):
    script(monkeypatch, world, [
        ([("search_lectures", {"query": "weather"})], ""),
        ([("suggest_web_videos", {"query": "quantum computing"})], ""),
        ([], f"{agent.NOT_COVERED} Try: OS lecture (NPTEL)."),
    ])
    r = agent.answer("explain quantum computing")
    assert r["refused"] and r["web_videos"][0]["url"].endswith("WEB00000001")
    assert r["trace"][0]["summary"].endswith("best match 0.12")


def test_step_cap_forces_final_answer_without_tools(monkeypatch, world):
    loop = [([("search_lectures", {"query": "deadlock"})], "")] * agent.MAX_STEPS
    script(monkeypatch, world, loop + [([], "Circular wait [S1].")])
    r = agent.answer("deadlock")
    assert r["steps"] == agent.MAX_STEPS + 1
    assert [allow for _, allow in world["contents"]] == [True] * agent.MAX_STEPS + [False]
    assert not r["refused"]


def test_failing_tool_becomes_readable_error(monkeypatch, world):
    def boom(*a, **k):
        raise RuntimeError("Pinecone down")
    monkeypatch.setattr(store, "query_filtered", boom)
    script(monkeypatch, world, [([("search_lectures", {"query": "deadlock"})], ""),
                                ([], agent.NOT_COVERED)])
    r = agent.answer("deadlock")
    assert r["refused"] and "Pinecone down" in r["trace"][0]["summary"]


def test_list_units_uses_real_syllabus():
    s = agent.Session("PCC203COM")
    res = s.run("list_syllabus_units", {})
    assert [x["code"] for x in res["subjects"]] == ["PCC203COM"]
    assert len(res["subjects"][0]["units"]) == 5
    assert s.run("nope", {}) == {"error": "unknown tool nope"}


def test_agent_step_builds_real_sdk_request(monkeypatch):
    """The real llm.agent_step with a fake client: tool declarations, mode, and call parsing."""
    from types import SimpleNamespace as NS
    from google.genai import types
    sent = {}

    class Models:
        def generate_content(self, model, contents, config):
            sent.update(model=model, contents=contents, config=config)
            fc = types.FunctionCall(name="search_lectures", args={"query": "deadlock"})
            content = types.Content(role="model", parts=[types.Part(function_call=fc)])
            return NS(candidates=[NS(content=content)], function_calls=[fc], text=None)
    monkeypatch.setattr(llm, "_client", lambda: NS(models=Models()))

    turn = llm.user_turn("q")
    content, calls, text = llm.agent_step([turn], agent.SYSTEM, agent.TOOLS)
    assert calls == [("search_lectures", {"query": "deadlock"})] and text == ""
    decl = sent["config"].tools[0].function_declarations
    assert [d.name for d in decl] == ["search_lectures", "list_syllabus_units", "suggest_web_videos"]
    assert sent["config"].tool_config.function_calling_config.mode.value == "AUTO"
    llm.agent_step([turn], agent.SYSTEM, agent.TOOLS, allow_tools=False)
    assert sent["config"].tool_config.function_calling_config.mode.value == "NONE"
    tr = llm.tool_results_turn([("search_lectures", {"passages": []})])
    assert tr.parts[0].function_response.name == "search_lectures"
