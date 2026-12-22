import { useCallback, useEffect, useState } from "react";
import { api, type State } from "./api";
import ExamView from "./ExamView";
import NewExam from "./NewExam";
import { STATUS_LABEL } from "./format";

type View = { name: "new" } | { name: "exam"; id: string };

function viewFromHash(): View {
  const match = /^#\/exam\/([A-Za-z0-9_-]+)$/.exec(window.location.hash);
  return match ? { name: "exam", id: match[1] } : { name: "new" };
}

export default function App() {
  const [state, setState] = useState<State | null>(null);
  const [offline, setOffline] = useState(false);
  const [view, setViewState] = useState<View>(viewFromHash);

  const setView = useCallback((next: View) => {
    window.location.hash = next.name === "exam" ? `#/exam/${next.id}` : "";
    setViewState(next);
  }, []);

  useEffect(() => {
    const onHash = () => setViewState(viewFromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const refresh = useCallback(async () => {
    try {
      setState(await api.state());
      setOffline(false);
    } catch {
      setOffline(true);
    }
  }, []);

  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, 4000);
    return () => clearInterval(timer);
  }, [refresh]);

  const open = (id: string) => {
    setView({ name: "exam", id });
    refresh();
  };

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <img src="/assets/favicon.svg" alt="" width={30} height={30} />
          <div>
            <h1>Exam Builder</h1>
            <p>AI-written, independently verified exam papers, made on this computer</p>
          </div>
        </div>
        <SystemStatus state={state} offline={offline} />
      </header>

      <div className="layout">
        <aside className="sidebar" aria-label="Your exams">
          <button className={`new-button ${view.name === "new" ? "active" : ""}`} onClick={() => setView({ name: "new" })}>
            <span aria-hidden="true">+</span> New exam
          </button>
          <h2 className="sidebar-title">Your exams</h2>
          {!state ? (
            <p className="muted small">{offline ? "Not connected." : "Loading…"}</p>
          ) : state.exams.length === 0 ? (
            <p className="muted small">No exams yet. Create one to get started.</p>
          ) : (
            <ul className="exam-list">
              {state.exams.map((exam) => (
                <li key={exam.exam_id}>
                  <button
                    className={view.name === "exam" && view.id === exam.exam_id ? "active" : ""}
                    onClick={() => open(exam.exam_id)}
                    aria-current={view.name === "exam" && view.id === exam.exam_id ? "page" : undefined}
                  >
                    <span className="exam-title">{exam.title}</span>
                    <span className="exam-id">{exam.exam_id}</span>
                    <span className="exam-meta">
                      <span className={`badge ${exam.status}`}>{STATUS_LABEL[exam.status]}</span>
                      <span>{exam.accepted}/{exam.required}</span>
                    </span>
                    <span className="mini-bar" aria-hidden="true">
                      <span style={{ width: `${(100 * exam.accepted) / Math.max(1, exam.required)}%` }} />
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </aside>

        <main className="content">
          {view.name === "new" ? (
            <NewExam state={state} onCreated={open} />
          ) : (
            <ExamView key={view.id} id={view.id} state={state} onChange={refresh} />
          )}
        </main>
      </div>
    </div>
  );
}

function SystemStatus({ state, offline }: { state: State | null; offline: boolean }) {
  let tone = "good";
  let text = "Models ready";
  let help = "";
  if (offline) {
    tone = "bad";
    text = "Server not running";
    help = "Start it with: python -m app.web";
  } else if (!state) {
    tone = "neutral";
    text = "Connecting…";
  } else if (!state.system.ollama) {
    tone = "bad";
    text = "Ollama not running";
    help = "Start it with: ollama serve";
  } else if (state.system.missing_models.length) {
    tone = "warn";
    text = "Models missing";
    help = state.system.missing_models.map((m) => `ollama pull ${m}`).join("  ·  ");
  } else if (state.running) {
    text = "Building an exam";
  }
  return (
    <div className="status" role="status">
      <span className={`pill ${tone}`}><span className="dot" aria-hidden="true" />{text}</span>
      {help && <code className="status-help">{help}</code>}
    </div>
  );
}
