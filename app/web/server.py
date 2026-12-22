"""Local web interface.

    python -m app.web

Standard library only. It listens on this computer alone, because the pages it serves
include confidential answer keys.
"""

import argparse
import io
import json
import re
import sys
import threading
import zipfile
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from pydantic import ValidationError

from app.exam.calc import CalcError, parse_unit
from app.exam.models import AgentModels, Constant, Decision, ExamConfig, Topic
from app.exam.pipeline import ClientFactory, ExamBuilder, local_client
from app.llm.client import LocalLLMClient
from app.web import ollama

STATIC = Path(__file__).with_name("static")  # built from frontend/ (npm run build)
ASSET = re.compile(r"[A-Za-z0-9_.-]+\.(js|css|woff2|svg|png)")
TYPES = {"js": "text/javascript", "css": "text/css", "woff2": "font/woff2", "svg": "image/svg+xml",
         "png": "image/png", "json": "application/json", "html": "text/html", "zip": "application/zip"}
FILES = {"paper.html", "CONFIDENTIAL_solutions.html", "CONFIDENTIAL_results.html",
         "CONFIDENTIAL_key.json", "INCOMPLETE_paper.html",
         "CONFIDENTIAL_INCOMPLETE_solutions.html"}
EXAM_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
MAX_QUESTIONS = 200


class BadRequest(ValueError):
    """The user's input needs correcting."""


# ---- turning the form into an exam configuration -----------------------------

def parse_syllabus(text: str) -> list[Topic]:
    """One topic per line: "Kinematics: free fall, projectile motion"."""
    topics: dict[str, Topic] = {}
    for line in text.splitlines():
        name, _, scope = line.strip().lstrip("-*• ").partition(":")
        if name.strip():
            topics[name.strip()] = Topic(name=name.strip(), scope=scope.strip() or name.strip())
    if not topics:
        raise BadRequest("Enter at least one syllabus topic for every subject.")
    return list(topics.values())


def parse_constants(text: str) -> list[Constant]:
    """One constant per line: "g = 10 m/s^2"."""
    constants = []
    for line in filter(None, map(str.strip, text.splitlines())):
        match = re.fullmatch(r"([A-Za-z_]\w*)\s*=\s*([-+\d.eE]+)\s*(.*)", line)
        try:
            constant = Constant(name=match[1], value=float(match[2]), unit=match[3])
            parse_unit(constant.unit)
        except (TypeError, ValueError, CalcError):
            raise BadRequest(f"Cannot read the constant '{line}'. Use a form like "
                             "g = 10 m/s^2.") from None
        constants.append(constant)
    return constants


def config_from_form(form: dict) -> ExamConfig:
    title = str(form.get("title", "")).strip()
    if not title:
        raise BadRequest("Enter an exam title.")
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40] or "exam"
    sections = []
    for subject in form.get("subjects", []):
        mix = {level: int(subject.get(level) or 0) for level in ("easy", "medium", "hard")}
        if min(mix.values()) < 0 or not sum(mix.values()):
            raise BadRequest("Every subject needs at least one question.")
        sections.append({
            "name": str(subject["subject"]).capitalize(),
            "subject": subject["subject"],
            "level": str(subject.get("level", "")),
            "question_type": subject["question_type"],
            "difficulty_mix": mix,
            "marks": subject["marks"],
            "negative_marks": subject.get("negative_marks") or 0,
            "topics": parse_syllabus(str(subject.get("syllabus", ""))),
            "constants": parse_constants(str(subject.get("constants", ""))),
        })
    if not sections:
        raise BadRequest("Add at least one subject.")
    config = ExamConfig(
        exam_id=f"{slug}-{datetime.now():%Y%m%d-%H%M%S}", title=title,
        duration_minutes=form.get("duration_minutes"), sections=sections,
        instructions=["All questions are compulsory.",
                      "Use only the constants stated in each question."])
    if sum(s.count for s in config.sections) > MAX_QUESTIONS:
        raise BadRequest(f"An exam can have at most {MAX_QUESTIONS} questions.")
    return config


# ---- running exams -------------------------------------------------------------

def installed_models() -> set[str] | None:
    """Names of local models, or None if Ollama is not reachable."""
    try:
        return {m.model for m in LocalLLMClient().client.list().models}
    except Exception:
        return None


class ExamService:
    """Runs one exam at a time, because all agents share one GPU."""

    def __init__(self, root: Path | str = "data/exams",
                 make_client: ClientFactory = local_client, list_models=installed_models):
        self.root = Path(root)
        self.make_client = make_client
        self.list_models = list_models
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None
        self.running: str | None = None
        self.errors: dict[str, str] = {}

    def system(self) -> dict:
        needed = set(AgentModels().model_dump().values())
        found = self.list_models()
        return {"ollama": found is not None, "missing_models": sorted(needed - (found or set()))}

    def _config(self, exam_id: str) -> ExamConfig:
        path = self.root / exam_id / "config.json"
        if not EXAM_ID.fullmatch(exam_id) or not path.exists():
            raise BadRequest("That exam does not exist.")
        return ExamConfig.model_validate_json(path.read_text(encoding="utf-8"))

    def start(self, config: ExamConfig) -> str:
        with self.lock:
            if self.running:
                raise BadRequest("Another exam is being built. Stop it or wait for it to finish.")
            state = self.system()
            if not state["ollama"]:
                raise BadRequest("Ollama is not running. Start it, then try again.")
            if state["missing_models"]:
                raise BadRequest("Missing models. Run: " + " ; ".join(
                    f"ollama pull {name}" for name in state["missing_models"]))
            self.running = config.exam_id
            self.stop.clear()
            self.errors.pop(config.exam_id, None)
            self.thread = threading.Thread(target=self._run, args=(config,), daemon=True)
            self.thread.start()
        return config.exam_id

    def resume(self, exam_id: str) -> str:
        return self.start(self._config(exam_id))

    def _run(self, config: ExamConfig) -> None:
        try:
            ExamBuilder(config, root=self.root, make_client=self.make_client,
                        should_stop=self.stop.is_set).run()
        except Exception as exc:
            self.errors[config.exam_id] = str(exc)
        finally:
            self.running = None

    def exams(self) -> list[dict]:
        folders = sorted((p.parent for p in self.root.glob("*/config.json")),
                         key=lambda f: f.joinpath("config.json").stat().st_mtime, reverse=True)
        return [self.detail(folder.name, brief=True) for folder in folders]

    def content(self, exam_id: str) -> dict:
        """The verified questions with answers, for the page to preview and turn into PDFs."""
        config = self._config(exam_id)
        builder = ExamBuilder(config, root=self.root)
        accepted = {a.slot_id: a.item for a in builder.read_attempts(builder.folder)
                    if a.verdict.decision == Decision.ACCEPT}
        questions = [(slot, accepted[slot.slot_id]) for slot in builder.slots
                     if slot.slot_id in accepted]
        return {
            "exam_id": exam_id,
            "title": config.title,
            "duration_minutes": config.duration_minutes,
            "instructions": config.instructions,
            "complete": (builder.folder / "paper.html").exists(),
            "required": len(builder.slots),
            "questions": [{
                "number": number,
                "section": slot.section,
                "subject": slot.subject.value,
                "topic": slot.topic.name,
                "difficulty": slot.difficulty.value,
                "marks": slot.marks,
                "negative_marks": slot.negative_marks,
                "stem": item.stem,
                "options": item.options,
                "correct_option": item.correct_option,
                "answer": item.answer,
                "solution": item.solution,
            } for number, (slot, item) in enumerate(questions, start=1)],
        }

    def archive(self, exam_id: str) -> bytes:
        """Every finished file of one exam, as a ZIP."""
        folder = self.root / exam_id
        if not EXAM_ID.fullmatch(exam_id) or not folder.is_dir():
            raise BadRequest("That exam does not exist.")
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for name in sorted(FILES | {"report.json", "sha256.json"}):
                if (folder / name).is_file():
                    archive.write(folder / name, f"{exam_id}/{name}")
        return buffer.getvalue()

    def detail(self, exam_id: str, brief: bool = False) -> dict:
        config = self._config(exam_id)
        builder = ExamBuilder(config, root=self.root)
        attempts = builder.read_attempts(builder.folder)
        accepted = {a.slot_id for a in attempts if a.verdict.decision == Decision.ACCEPT}
        running = self.running == exam_id
        issued = (builder.folder / "paper.html").exists()
        result = {
            "exam_id": exam_id,
            "title": config.title,
            "status": ("stopping" if self.stop.is_set() else "running") if running
                      else "issued" if issued else "incomplete",
            "accepted": len(accepted),
            "required": len(builder.slots),
            "attempts": len(attempts),
            "error": self.errors.get(exam_id),
            "files": sorted(f.name for f in builder.folder.iterdir() if f.name in FILES),
        }
        if not brief:
            result["slots"] = [{
                "number": number,
                "topic": slot.topic.name,
                "subject": slot.subject.value,
                "difficulty": slot.difficulty.value,
                "attempts": sum(a.slot_id == slot.slot_id for a in attempts),
                "accepted": slot.slot_id in accepted,
                "last_reason": next(
                    ((a.verdict.failures + a.verdict.missing + [""])[0][:300]
                     for a in reversed(attempts) if a.slot_id == slot.slot_id), ""),
            } for number, slot in enumerate(builder.slots, start=1)]
        return result


# ---- HTTP ----------------------------------------------------------------------

def make_handler(service: ExamService):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, status: int, body: bytes, kind: str, download: str = "") -> None:
            self.send_response(status)
            text = kind.startswith("text/") or kind == "application/json"
            self.send_header("Content-Type", f"{kind}; charset=utf-8" if text else kind)
            if download:
                self.send_header("Content-Disposition", f'attachment; filename="{download}"')
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data, status: int = 200) -> None:
            self._send(status, json.dumps(data).encode(), "application/json")

        def _is_local(self) -> bool:
            """Refuse other hostnames, so a website cannot reach the keys via DNS tricks."""
            host = self.headers.get("Host", "").rsplit(":", 1)[0]
            if host in ("localhost", "127.0.0.1"):
                return True
            self._json({"error": "Open this page as http://localhost."}, 403)
            return False

        def _answer(self, action) -> None:
            try:
                self._json(action())
            except BadRequest as exc:
                self._json({"error": str(exc)}, 400)
            except ValidationError as exc:
                first = exc.errors()[0]
                field = " ".join(str(p) for p in first["loc"] if not isinstance(p, int))
                self._json({"error": f"{field}: {first['msg']}".replace("_", " ")}, 400)
            except (KeyError, TypeError, ValueError, AttributeError):
                self._json({"error": "The form has a missing or invalid value."}, 400)

        def do_GET(self):
            if not self._is_local():
                return
            path, _, query = self.path.partition("?")
            parts = path.strip("/").split("/")
            download = "download=1" in query.split("&")
            if parts == [""]:
                page = STATIC / "index.html"
                if page.is_file():
                    self._send(200, page.read_bytes(), "text/html")
                else:
                    self._send(500, b"The page has not been built. See frontend/README.md.",
                               "text/plain")
            elif (len(parts) == 2 and parts[0] == "assets" and ASSET.fullmatch(parts[1])
                  and (STATIC / "assets" / parts[1]).is_file()):
                self._send(200, (STATIC / "assets" / parts[1]).read_bytes(),
                           TYPES[parts[1].rsplit(".", 1)[1]])
            elif parts == ["api", "state"]:
                self._answer(lambda: {"system": service.system(), "running": service.running,
                                      "exams": service.exams()})
            elif len(parts) == 3 and parts[:2] == ["api", "exams"]:
                self._answer(lambda: service.detail(parts[2]))
            elif len(parts) == 4 and parts[:2] == ["api", "exams"] and parts[3] == "content":
                self._answer(lambda: service.content(parts[2]))
            elif len(parts) == 3 and parts[0] == "files" and parts[2] == "exam.zip":
                try:
                    self._send(200, service.archive(parts[1]), TYPES["zip"], f"{parts[1]}.zip")
                except BadRequest as exc:
                    self._json({"error": str(exc)}, 404)
            elif (len(parts) == 3 and parts[0] == "files" and EXAM_ID.fullmatch(parts[1])
                  and parts[2] in FILES and (service.root / parts[1] / parts[2]).is_file()):
                kind = TYPES[parts[2].rsplit(".", 1)[1]]
                name = f"{parts[1]}-{parts[2]}" if download else ""
                self._send(200, (service.root / parts[1] / parts[2]).read_bytes(), kind, name)
            else:
                self._json({"error": "Not found."}, 404)

        def do_POST(self):
            if not self._is_local():
                return
            # A JSON content type cannot be sent by another site's form without permission.
            length = int(self.headers.get("Content-Length") or 0)
            if self.headers.get("Content-Type") != "application/json" or length > 200_000:
                self._json({"error": "Invalid request."}, 400)
                return
            body = self.rfile.read(length)
            parts = self.path.strip("/").split("/")
            if parts == ["api", "exams"]:
                self._answer(lambda: {
                    "exam_id": service.start(config_from_form(json.loads(body)))})
            elif len(parts) == 4 and parts[:2] == ["api", "exams"] and parts[3] == "resume":
                self._answer(lambda: {"exam_id": service.resume(parts[2])})
            elif parts == ["api", "stop"]:
                service.stop.set()
                self._json({"ok": True})
            else:
                self._json({"error": "Not found."}, 404)

    return Handler


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Exam builder web interface")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-ollama", action="store_true",
                        help="do not start Ollama automatically")
    args = parser.parse_args()
    started = None if args.no_ollama else ollama.start()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(ExamService()))
    print(f"Open http://localhost:{args.port}  (Ctrl+C to quit)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped. Unfinished exams can be resumed.")
    finally:
        if started:
            ollama.stop(started)
            print("Stopped Ollama.", flush=True)
