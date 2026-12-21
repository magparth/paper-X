"""Compare local models as author and as solver. Run from the repository root.

    python experiments/compare_models.py author 5 research/data/authors.jsonl qwen3:4b qwen3.5:4b
    python experiments/compare_models.py solver research/data/solvers.jsonl qwen3:4b qwen3:8b

author: each model writes 5 questions for each of the 6 demo topics (up to 2 repairs each).
solver: each model answers 12 questions with known answers (1 repair each).

Models run one after another: they share one 4 GB GPU. Results are appended as they arrive.
"""
import contextlib
import io
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from app.exam.agents import AuthorAgent, SolverAgent
from app.exam.calc import CalcError
from app.exam.checks import apply_constants, author_defects, build_item, judge_solver
from app.exam.models import ExamConfig
from app.exam.pipeline import local_client as standard_client, plan_slots


class RawChat:
    """Nanbeige: Ollama's chat endpoint fails with a JSON schema, but raw prompts accept one."""

    def __init__(self, client):
        self.client = client

    def chat(self, model, messages, format, think, keep_alive, options):
        prompt = (f"<|im_start|>user\n{messages[0]['content']}<|im_end|>\n"
                  "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        r = self.client.generate(model=model, prompt=prompt, raw=True, format=format,
                                 keep_alive=keep_alive, options=options)
        return SimpleNamespace(message=SimpleNamespace(content=r.response), done_reason=r.done_reason,
                               prompt_eval_count=r.prompt_eval_count, eval_count=r.eval_count)


def local_client(model, temperature, seed):
    client = standard_client(model, temperature, seed)
    if "anbeige" in model:
        client.client = RawChat(client.client)
    return client



def record(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def author(samples, out, models):
    config = ExamConfig.model_validate_json(Path("configs/demo_exam.json").read_text(encoding="utf-8"))
    slots = plan_slots(config)
    for model in models:
        for slot in slots:
            passed = 0
            for i in range(samples):
                started, stem, steps, answer, log = time.perf_counter(), "", [], "", io.StringIO()
                try:
                    with contextlib.redirect_stdout(log):
                        agent = AuthorAgent(local_client(model, 0.8, 5000 + i))
                        d = apply_constants(agent.write(slot, []), slot.constants)
                        for left in (2, 1, 0):
                            try:
                                item = build_item(d, slot)
                                break
                            except CalcError as exc:
                                if not left:
                                    raise
                                d = apply_constants(agent.repair(d, str(exc)), slot.constants)
                    stem, steps, answer = d.stem, [s.expression for s in d.steps], item.answer
                    defects = author_defects(d, slot.difficulty)
                    why = defects[0] if defects else "PASS"
                except CalcError as exc:
                    stem, steps, why = d.stem, [s.expression for s in d.steps], f"CALC {exc}"
                except Exception as exc:
                    why = f"ERROR {type(exc).__name__}: {exc} | {exc.__cause__}"
                passed += why == "PASS"
                record(out, dict(model=model, topic=slot.topic.name, i=i, why=why, stem=stem, steps=steps,
                                 answer=answer, seconds=round(time.perf_counter() - started, 1),
                                 log=log.getvalue()[-600:]))
            print(f"{model:36} {slot.topic.name:22} {passed}/{samples}", flush=True)


def solver(out, models):
    from experiments.fault_benchmark import cases
    clean = [(slot, build_item(draft, slot)) for kind, slot, draft in cases() if kind == "clean"]
    for model in models:
        tally = {}
        for slot, item in clean:
            started, log = time.perf_counter(), io.StringIO()
            try:
                with contextlib.redirect_stdout(log):
                    agent = SolverAgent(local_client(model, 0.0, 0))
                    e = judge_solver("s", model, agent.solve(item.stem), item)
                    if e.status == "unusable":
                        e = judge_solver("s", model, agent.repair(item.stem, e.draft, e.detail), item)
                status, detail = e.status, e.detail
            except Exception as exc:
                status, detail = "error", f"{exc} | {exc.__cause__}"
            tally[status] = tally.get(status, 0) + 1
            record(out, dict(model=model, stem=item.stem, key=item.answer, status=status, detail=detail,
                             seconds=round(time.perf_counter() - started, 1), log=log.getvalue()[-600:]))
        print(f"{model:36} {tally}", flush=True)


if sys.argv[1] == "author":
    author(int(sys.argv[2]), sys.argv[3], sys.argv[4:])
else:
    solver(sys.argv[2], sys.argv[3:])
