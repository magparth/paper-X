import http.client
import io
import json
import zipfile
import threading
from http.server import ThreadingHTTPServer

import pytest

from app.web.server import (
    BadRequest,
    ExamService,
    config_from_form,
    make_handler,
    parse_constants,
    parse_syllabus,
)
from tests.test_exam_system import Script

MODELS = {"qwen3:4b", "qwen3:8b"}


def form(**subject):
    fields = {"subject": "physics", "level": "Class 11-12", "question_type": "single_mcq",
              "syllabus": "Kinematics: motion", "constants": "g = 10 m/s^2",
              "easy": "2", "medium": "0", "hard": "0", "marks": "4", "negative_marks": "1"}
    return {"title": "My Exam!", "duration_minutes": 30, "subjects": [{**fields, **subject}]}


@pytest.fixture
def service(tmp_path):
    return ExamService(tmp_path, make_client=Script(), list_models=lambda: MODELS)


@pytest.fixture
def call(service):
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(service))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def request(method, path, body=None, **headers):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
        connection.request(method, path, None if body is None else json.dumps(body),
                           {"Content-Type": "application/json", **headers})
        response = connection.getresponse()
        return response.status, response.read().decode("utf-8")

    request.port = server.server_port
    yield request
    server.shutdown()
    server.server_close()


def test_form_becomes_a_configuration():
    section = config_from_form(form(easy="1", hard="1")).sections[0]
    assert [d.value for d in section.difficulties()] == ["easy", "hard"]
    assert section.level == "Class 11-12" and section.constants[0].value == 10


def test_syllabus_lines():
    topics = parse_syllabus("- Kinematics: free fall, speed\n\nOptics\nOptics")
    assert [(t.name, t.scope) for t in topics] == [
        ("Kinematics", "free fall, speed"), ("Optics", "Optics")]


@pytest.mark.parametrize("text", ["g", "g = ten", "g = 10 bananas"])
def test_bad_constants_are_refused(text):
    with pytest.raises(BadRequest):
        parse_constants(text)


@pytest.mark.parametrize("change", [
    {"syllabus": " "}, {"easy": "0", "hard": "0"}, {"easy": "-1"}, {"easy": "999"},
    {"subject": "history"}, {"marks": "x"},
])
def test_bad_forms_get_a_readable_error(call, change):
    status, body = call("POST", "/api/exams", form(**change))
    assert status == 400 and json.loads(body)["error"]


def test_exam_can_be_built_and_opened(call, service):
    status, body = call("POST", "/api/exams", form())
    exam_id = json.loads(body)["exam_id"]
    service.thread.join(30)
    detail = json.loads(call("GET", f"/api/exams/{exam_id}")[1])
    assert status == 200 and detail["status"] == "issued" and detail["accepted"] == 2
    assert "My Exam!" in call("GET", f"/files/{exam_id}/paper.html")[1]
    assert json.loads(call("GET", "/api/state")[1])["exams"][0]["exam_id"] == exam_id


def test_page_and_its_assets_are_served(call):
    status, page = call("GET", "/")
    assert status == 200 and '<div id="root">' in page
    asset = page.split('src="/assets/')[1].split('"')[0]
    assert call("GET", f"/assets/{asset}")[0] == 200
    assert call("GET", "/assets/..%2Fserver.py")[0] == 404
    assert call("GET", "/assets/missing.js")[0] == 404


def test_finished_exam_content_and_downloads(call, service):
    exam_id = json.loads(call("POST", "/api/exams", form())[1])["exam_id"]
    service.thread.join(30)
    content = json.loads(call("GET", f"/api/exams/{exam_id}/content")[1])
    assert content["complete"] and len(content["questions"]) == 2
    first = content["questions"][0]
    assert first["answer"] == "96 m" and first["options"][first["correct_option"] - 1] == "96 m"

    connection = http.client.HTTPConnection("127.0.0.1", call.port)
    connection.request("GET", f"/files/{exam_id}/exam.zip")
    response = connection.getresponse()
    names = zipfile.ZipFile(io.BytesIO(response.read())).namelist()
    assert response.getheader("Content-Disposition") == f'attachment; filename="{exam_id}.zip"'
    assert f"{exam_id}/paper.html" in names and f"{exam_id}/CONFIDENTIAL_key.json" in names
    assert not any(n.endswith(("attempts.jsonl", "config.json")) for n in names)

    connection.request("GET", f"/files/{exam_id}/paper.html?download=1")
    response = connection.getresponse()
    response.read()
    assert response.getheader("Content-Disposition") == f'attachment; filename="{exam_id}-paper.html"'
    assert call("GET", "/files/nope/exam.zip")[0] == 404
    assert call("GET", "/api/exams/nope/content")[0] == 400


def test_unfinished_exam_content_has_only_verified_questions(service):
    service.stop.is_set, original = (lambda: True), service.stop.is_set
    exam_id = service.start(config_from_form(form()))
    service.thread.join(30)
    content = service.content(exam_id)
    assert not content["complete"] and content["questions"] == [] and content["required"] == 2
    service.stop.is_set = original


def test_stopped_exam_can_continue(service):
    service.stop.is_set, original = (lambda: True), service.stop.is_set
    exam_id = service.start(config_from_form(form()))
    service.thread.join(30)
    assert service.detail(exam_id)["accepted"] == 0
    service.stop.is_set = original
    service.resume(exam_id)
    service.thread.join(30)
    assert service.detail(exam_id)["status"] == "issued"


def test_only_one_exam_at_a_time(service):
    service.running = "other"
    with pytest.raises(BadRequest, match="Another exam"):
        service.start(config_from_form(form()))


def test_missing_ollama_or_model_is_explained(tmp_path):
    for found, message in ((None, "not running"), ({"qwen3:4b"}, "ollama pull qwen3:8b")):
        with pytest.raises(BadRequest, match=message):
            ExamService(tmp_path, list_models=lambda: found).start(config_from_form(form()))


def test_other_sites_and_paths_are_refused(call, service, tmp_path):
    (tmp_path / "secret.txt").write_text("secret")
    assert call("GET", "/api/state", Host="evil.example")[0] == 403
    assert call("POST", "/api/stop", {}, **{"Content-Type": "text/plain"})[0] == 400
    assert call("GET", "/files/../secret.txt")[0] == 404
    assert call("GET", "/files/%2e%2e/secret.txt")[0] == 404
    assert call("GET", "/api/exams/..")[0] == 400


# ---- starting Ollama with the page -----------------------------------------------

class FakeProcess:
    pid = 1

    def __init__(self, exits=False):
        self.exits = exits

    def poll(self):
        return 1 if self.exits else None


def test_ollama_is_started_only_when_it_is_not_running(tmp_path, monkeypatch):
    from app.web import ollama

    monkeypatch.setattr(ollama, "find_ollama", lambda: "ollama")
    monkeypatch.setattr(ollama, "stop", lambda process: None)
    launched = []

    def launch(command, **_):
        launched.append(command)
        return FakeProcess()

    common = dict(log_dir=tmp_path, launch=launch, sleep=lambda _: None)
    assert ollama.start(running=lambda _: True, **common) is None and not launched
    answers = iter([False, False, True])
    assert ollama.start(running=lambda _: next(answers), **common) is not None
    assert launched == [["ollama", "serve"]]
    # A remote server or a crashing one is never waited on forever.
    assert ollama.start("http://example.com:11434", running=lambda _: False, **common) is None
    crash = dict(common, launch=lambda command, **_: FakeProcess(exits=True))
    assert ollama.start(running=lambda _: False, **crash) is None
