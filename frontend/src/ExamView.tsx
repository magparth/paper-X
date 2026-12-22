import { useCallback, useEffect, useState } from "react";
import { api, ApiError, fileUrl, type ExamContent, type ExamDetail, type State } from "./api";
import { downloadPdf, mathRuns } from "./pdf";
import { STATUS_LABEL } from "./format";

export default function ExamView({ id, state, onChange }: { id: string; state: State | null; onChange: () => void }) {
  const [detail, setDetail] = useState<ExamDetail | null>(null);
  const [content, setContent] = useState<ExamContent | null>(null);
  const [tab, setTab] = useState<"progress" | "preview">("progress");
  const [error, setError] = useState("");
  const [working, setWorking] = useState("");

  const summary = state?.exams.find((e) => e.exam_id === id);
  const version = summary ? `${summary.status}-${summary.accepted}-${summary.attempts}` : "";

  const load = useCallback(async () => {
    try {
      const [d, c] = await Promise.all([api.detail(id), api.content(id)]);
      setDetail(d);
      setContent(c);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Could not load this exam.");
    }
  }, [id]);

  useEffect(() => { load(); }, [load, version]);  // Reload whenever progress changes.

  async function run(label: string, action: () => Promise<unknown>) {
    setError("");
    setWorking(label);
    try {
      await action();
      onChange();
      await load();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : e instanceof Error ? e.message : "Something went wrong.");
    } finally {
      setWorking("");
    }
  }

  if (!detail || !content) {
    return <div className="card"><p className="muted">{error || "Loading…"}</p></div>;
  }

  const status = summary?.status ?? detail.status;
  const done = detail.accepted;
  const percent = Math.round((100 * done) / Math.max(1, detail.required));
  const complete = content.complete;
  const anyQuestions = content.questions.length > 0;

  return (
    <div className="exam-view">
      <div className="page-head row">
        <div>
          <h2>{detail.title}</h2>
          <p className="muted small mono">{detail.exam_id}</p>
        </div>
        <div className="head-actions">
          <span className={`badge large ${status}`}>{STATUS_LABEL[status]}</span>
          {status === "running" && (
            <button className="secondary" disabled={Boolean(working)} onClick={() => run("stop", api.stop)}>Stop after this question</button>
          )}
          {status === "incomplete" && (
            <button className="primary" disabled={Boolean(working) || Boolean(state?.running)}
              onClick={() => run("resume", () => api.resume(id))}>Continue building</button>
          )}
        </div>
      </div>

      {(error || detail.error) && <p className="error banner" role="alert">{error || detail.error}</p>}

      <div className="overview">
        <section className="card progress-card">
          <div className="ring" style={{ "--p": percent } as React.CSSProperties} role="img" aria-label={`${percent}% verified`}>
            <span>{percent}%</span>
          </div>
          <div>
            <p className="big">{done} of {detail.required} questions verified</p>
            <p className="muted small">{detail.attempts} questions tried in total. Rejected ones are replaced automatically.</p>
            {status === "running" && <p className="muted small live"><span className="dot pulse" aria-hidden="true" />Working on the next question…</p>}
          </div>
        </section>

        <section className={`card downloads ${complete ? "ready" : ""}`} aria-label="Downloads">
          <h3>{complete ? "Your paper is ready" : "Downloads"}</h3>
          {complete ? (
            <>
              <button className="primary wide" disabled={Boolean(working)} onClick={() => run("paper", () => downloadPdf(content, "paper"))}>
                {working === "paper" ? "Preparing PDF…" : "Download question paper (PDF)"}
              </button>
              <div className="download-row">
                <button className="secondary" disabled={Boolean(working)} onClick={() => run("key", () => downloadPdf(content, "answer-key"))}>
                  {working === "key" ? "Preparing…" : "Answer key (PDF)"}
                </button>
                <a className="button secondary" href={fileUrl(id, "exam.zip")}>All files (ZIP)</a>
              </div>
              <p className="muted small">The answer key is confidential. Keep it separate from the paper.</p>
            </>
          ) : anyQuestions ? (
            <>
              <p className="muted small">The paper is not finished. You can download the questions verified so far, clearly marked as incomplete.</p>
              <div className="download-row">
                <button className="secondary" disabled={Boolean(working)} onClick={() => run("paper", () => downloadPdf(content, "paper"))}>
                  {working === "paper" ? "Preparing…" : "Questions so far (PDF)"}
                </button>
                <button className="secondary" disabled={Boolean(working)} onClick={() => run("key", () => downloadPdf(content, "answer-key"))}>
                  {working === "key" ? "Preparing…" : "Answers so far (PDF)"}
                </button>
              </div>
            </>
          ) : (
            <p className="muted small">Downloads appear here once questions are verified.</p>
          )}
          {detail.files.includes("CONFIDENTIAL_results.html") && (
            <a className="text-link small" href={fileUrl(id, "CONFIDENTIAL_results.html")} target="_blank" rel="noreferrer">
              See every attempt and why it was rejected ↗
            </a>
          )}
        </section>
      </div>

      <div className="tabs" role="tablist" aria-label="Exam">
        <button role="tab" aria-selected={tab === "progress"} onClick={() => setTab("progress")}>Questions</button>
        <button role="tab" aria-selected={tab === "preview"} onClick={() => setTab("preview")} disabled={!anyQuestions}>
          Preview paper
        </button>
      </div>

      {tab === "progress" ? (
        <section className="card flush" role="tabpanel" aria-label="Questions">
          <ol className="slot-list">
            {detail.slots.map((slot) => {
              const state = slot.accepted ? "done" : slot.attempts ? "trying" : "waiting";
              return (
                <li key={slot.number} className={state}>
                  <span className="slot-number">{slot.number}</span>
                  <div className="slot-body">
                    <p className="slot-topic">{slot.topic}</p>
                    <p className="muted small">
                      <span className="tag">{slot.subject}</span>
                      <span className={`tag ${slot.difficulty}`}>{slot.difficulty}</span>
                      {slot.attempts > 0 && <span>{slot.attempts} {slot.attempts === 1 ? "attempt" : "attempts"}</span>}
                    </p>
                    {!slot.accepted && slot.last_reason && <p className="reason small">Last problem: {slot.last_reason}</p>}
                  </div>
                  <span className={`state ${state}`}>{state === "done" ? "Verified" : state === "trying" ? "In progress" : "Waiting"}</span>
                </li>
              );
            })}
          </ol>
        </section>
      ) : (
        <Preview content={content} />
      )}
    </div>
  );
}

function MathText({ text }: { text: string }) {
  return <>{mathRuns(text).map((run, i) => (run.sup ? <sup key={i}>{run.text}</sup> : <span key={i}>{run.text}</span>))}</>;
}

function Preview({ content }: { content: ExamContent }) {
  const [answers, setAnswers] = useState(false);
  let previous = "";
  return (
    <section className="card paper" role="tabpanel" aria-label="Preview">
      <div className="paper-tools">
        <label className="toggle">
          <input type="checkbox" checked={answers} onChange={(e) => setAnswers(e.target.checked)} />
          <span>Show answers</span>
        </label>
      </div>
      {!content.complete && (
        <p className="warning-strip">Incomplete: {content.questions.length} of {content.required} questions verified. Not for use.</p>
      )}
      <h3 className="paper-title">{content.title}</h3>
      <p className="paper-facts">
        Time: {content.duration_minutes} minutes · Maximum marks: {content.questions.reduce((s, q) => s + q.marks, 0)} · Questions: {content.questions.length}
      </p>
      {content.questions.map((q) => {
        const heading = q.section !== previous;
        previous = q.section;
        return (
          <div key={q.number}>
            {heading && <h4 className="paper-section">{q.section}</h4>}
            <div className="paper-question">
              <p><b>{q.number}.</b> <MathText text={q.stem} /></p>
              {q.options.length > 0 && (
                <ol className="options">
                  {q.options.map((option, i) => (
                    <li key={i} className={answers && q.correct_option === i + 1 ? "correct" : ""}>
                      <span className="letter">{"ABCD"[i]}</span> <MathText text={option} />
                    </li>
                  ))}
                </ol>
              )}
              {answers && (
                <div className="answer">
                  <p><b>Answer: <MathText text={q.answer} /></b></p>
                  <ul>{q.solution.map((line, i) => <li key={i}><MathText text={line} /></li>)}</ul>
                </div>
              )}
            </div>
          </div>
        );
      })}
    </section>
  );
}
