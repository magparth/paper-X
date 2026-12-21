"""Autonomous exam builder: generate, verify, retry, and only then issue a paper."""

import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from app.exam.agents import AuthorAgent, CriticAgent, SolverAgent, TopicAgent
from app.exam.calc import CalcError
from app.exam.checks import (
    POLICY_VERSION,
    apply_constants,
    author_defects,
    build_item,
    decide,
    is_duplicate,
    judge_solver,
)
from app.exam.models import (
    Attempt,
    Decision,
    ExamConfig,
    Item,
    Slot,
    SolverEvidence,
    Topic,
    Verdict,
)
from app.exam.render import write_exam, write_partial, write_results
from app.llm.client import LocalLLMClient

# make_client(model, temperature, seed) -> object with generate_structured()
ClientFactory = Callable[[str, float, int], object]


def local_client(model: str, temperature: float, seed: int) -> LocalLLMClient:
    return LocalLLMClient(model=model, temperature=temperature, seed=seed, num_ctx=6144)


def plan_slots(config: ExamConfig) -> list[Slot]:
    """Expand the blueprint into one slot per question, rotating through topics."""
    slots = []
    for section_number, section in enumerate(config.sections, start=1):
        for i, difficulty in enumerate(section.difficulties()):
            slots.append(Slot(
                slot_id=f"S{section_number}-Q{i + 1:03d}",
                section=section.name,
                subject=section.subject,
                level=section.level,
                topic=section.topics[i % len(section.topics)],
                question_type=section.question_type,
                difficulty=difficulty,
                marks=section.marks,
                negative_marks=section.negative_marks,
                constants=section.constants,
            ))
    return slots


def _raise_if_offline(exc: Exception) -> None:
    """A dead model server is an outage, not evidence about a question."""
    if isinstance(exc, ConnectionError) or isinstance(exc.__cause__, ConnectionError):
        raise ConnectionError("The Ollama server is not reachable. Start it and rerun; "
                              "finished questions are kept.") from exc


def verify_item(item: Item, slot: Slot, topics: list[Topic], models,
                make_client: ClientFactory, seed: int, stop_early: bool = True):
    """Run the blind solvers, topic check and critic.

    Returns (solver evidence, topic found or None, critic report or None).
    """
    solvers: list[SolverEvidence] = []
    # Small model first: most bad questions are then discarded cheaply.
    for label, model in (("solver_b", models.solver_b), ("solver_a", models.solver_a)):
        try:
            agent = SolverAgent(make_client(model, 0.0, seed))
            evidence = judge_solver(label, model, agent.solve(item.stem), item)
            if evidence.status == "unusable":
                repaired = agent.repair(item.stem, evidence.draft, evidence.detail)
                evidence = judge_solver(label, model, repaired, item)
            solvers.append(evidence)
        except Exception as exc:
            _raise_if_offline(exc)
            solvers.append(SolverEvidence(
                solver=label, model=model, status="unusable",
                detail=f"no valid response: {exc}"))
        if stop_early and solvers[-1].status != "agrees":
            return solvers, None, None
    try:
        found = TopicAgent(make_client(models.critic, 0.0, seed)).identify(item.stem, topics)
    except Exception as exc:
        _raise_if_offline(exc)
        found = None
    if stop_early and found != slot.topic.name:
        return solvers, found, None
    try:
        critic = CriticAgent(make_client(models.critic, 0.0, seed)).review(item.stem, slot)
    except Exception as exc:
        _raise_if_offline(exc)
        critic = None
    return solvers, found, critic


class ExamBuilder:
    def __init__(self, config: ExamConfig, root: Path | str = "data/exams",
                 make_client: ClientFactory = local_client, log: Callable = print,
                 should_stop: Callable[[], bool] = lambda: False):
        self.config = config
        self.root = Path(root)
        self.folder = self.root / config.exam_id
        self.make_client = make_client
        self.log = log
        self.should_stop = should_stop
        self.slots = plan_slots(config)
        self.topics = list({t.name: t for s in config.sections for t in s.topics}.values())
        self.attempts: list[Attempt] = []

    # ---- persistence ---------------------------------------------------------

    def _open(self) -> None:
        """Create the run folder, or resume one that has the same configuration."""
        self.folder.mkdir(parents=True, exist_ok=True)
        saved = self.folder / "config.json"
        content = self.config.model_dump_json(indent=2)
        if not saved.exists():
            saved.write_text(content, encoding="utf-8")
        else:
            # The retry budget may change between runs; the exam itself may not.
            ignore = {"max_attempts_per_question"}
            earlier = ExamConfig.model_validate_json(saved.read_text(encoding="utf-8"))
            if earlier.model_dump(exclude=ignore) != self.config.model_dump(exclude=ignore):
                raise ValueError(f"'{self.config.exam_id}' already exists with a different "
                                 "configuration. Choose a new exam_id.")
        self.attempts = self.read_attempts(self.folder)
        if any(a.policy_version != POLICY_VERSION for a in self.attempts):
            raise ValueError(f"'{self.config.exam_id}' was started with older checking rules. "
                             "Its files are kept; build a new exam instead.")

    @staticmethod
    def read_attempts(folder: Path) -> list[Attempt]:
        path = folder / "attempts.jsonl"
        if not path.exists():
            return []
        return [Attempt.model_validate_json(line)
                for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _record(self, attempt: Attempt) -> None:
        with (self.folder / "attempts.jsonl").open("a", encoding="utf-8") as file:
            file.write(attempt.model_dump_json() + "\n")
        self.attempts.append(attempt)
        write_results(self.folder, self.config, self.slots, self.attempts)
        if attempt.verdict.decision == Decision.ACCEPT:
            write_partial(self.folder, self.config, self.slots, self.accepted())

    def _earlier_exam_stems(self) -> list[str]:
        return [a.item.stem for path in self.root.glob("*/attempts.jsonl")
                if path.parent != self.folder
                for a in self.read_attempts(path.parent)
                if a.verdict.decision == Decision.ACCEPT]

    # ---- building ------------------------------------------------------------

    def accepted(self) -> dict[str, Attempt]:
        return {a.slot_id: a for a in self.attempts if a.verdict.decision == Decision.ACCEPT}

    def run(self) -> bool:
        """Fill every slot, then issue the paper. Returns False if any slot is empty."""
        self._open()
        self.old_stems = self._earlier_exam_stems()
        for slot in self.slots:
            if slot.slot_id not in self.accepted() and not self.should_stop():
                self._fill(slot)

        accepted = self.accepted()
        empty = [s.slot_id for s in self.slots if s.slot_id not in accepted]
        if not empty:
            self._final_audit(accepted)
            write_exam(self.folder, self.config,
                       [(slot, accepted[slot.slot_id].item) for slot in self.slots])
        self._write_report(empty)
        return not empty

    def _fill(self, slot: Slot) -> None:
        feedback = ""
        done = sum(a.slot_id == slot.slot_id for a in self.attempts)
        for number in range(done + 1, done + 1 + self.config.max_attempts_per_question):
            if self.should_stop():
                return
            attempt = self._attempt(slot, number, feedback)
            self._record(attempt)
            verdict = attempt.verdict
            why = (verdict.failures + verdict.missing + [""])[0]
            self.log(f"{slot.slot_id} [{slot.topic.name}] attempt {number}: "
                     f"{verdict.decision.value.upper()} ({attempt.seconds:.0f}s) {why[:150]}")
            if verdict.decision == Decision.ACCEPT:
                return
            # Solver results are never shown to the author, which must not tune to them.
            feedback = ("The verifiers could not confirm it. Write a different, clearer question."
                        if attempt.solvers else why[:300])

    def _attempt(self, slot: Slot, number: int, feedback: str) -> Attempt:
        started = time.perf_counter()
        seed = self.slots.index(slot) * 1000 + number
        draft = item = found = critic = None
        solvers: list[SolverEvidence] = []
        taken = [a.item.stem for a in self.accepted().values()]
        try:
            author = AuthorAgent(self.make_client(self.config.models.author, 0.8, seed))
            draft = apply_constants(author.write(slot, taken, feedback), slot.constants)
            for repairs_left in (2, 1, 0):
                try:
                    item = build_item(draft, slot)
                    defects = author_defects(draft, slot.difficulty)
                    break
                except CalcError as exc:
                    if not repairs_left:
                        raise
                    draft = apply_constants(author.repair(draft, str(exc)), slot.constants)
            if is_duplicate(item.stem, taken + self.old_stems):
                defects.append("Too similar to a question that was already used.")
            if not defects:
                solvers, found, critic = verify_item(
                    item, slot, self.topics, self.config.models, self.make_client, seed)
            verdict = decide(defects, solvers, slot.topic.name, found, critic)
        except CalcError as exc:
            verdict = Verdict(decision=Decision.REJECT,
                              failures=[f"The solution program failed: {exc}"])
        except Exception as exc:
            _raise_if_offline(exc)
            verdict = Verdict(decision=Decision.ABSTAIN,
                              missing=[f"The author gave no valid response: {exc}"])
        return Attempt(
            slot_id=slot.slot_id, number=number, policy_version=POLICY_VERSION,
            recorded_at=datetime.now(timezone.utc).isoformat(), models=self.config.models,
            seed=seed, draft=draft, item=item, solvers=solvers,
            topic_found=found, critic=critic,
            verdict=verdict, seconds=time.perf_counter() - started,
        )

    # ---- issuing -------------------------------------------------------------

    def _final_audit(self, accepted: dict[str, Attempt]) -> None:
        """Recompute every key and verdict from the stored record before printing."""
        for slot in self.slots:
            record = accepted[slot.slot_id]
            item = build_item(record.draft, slot)
            solvers = [judge_solver(e.solver, e.model, e.draft, item) for e in record.solvers]
            verdict = decide(author_defects(record.draft, slot.difficulty), solvers,
                             slot.topic.name, record.topic_found, record.critic)
            if item != record.item or verdict.decision != Decision.ACCEPT:
                raise RuntimeError(f"Final audit failed for {slot.slot_id}; no paper issued.")

    def _write_report(self, empty: list[str]) -> None:
        decisions = Counter(a.verdict.decision.value for a in self.attempts)
        report = {
            "exam_id": self.config.exam_id,
            "status": "incomplete" if empty else "issued",
            "questions_required": len(self.slots),
            "questions_accepted": len(self.slots) - len(empty),
            "unfilled_slots": empty,
            "attempts": len(self.attempts),
            "decisions": dict(decisions),
            "generation_seconds": round(sum(a.seconds for a in self.attempts)),
            "policy_version": POLICY_VERSION,
            "models": self.config.models.model_dump(),
            "human_review": False,
        }
        (self.folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
