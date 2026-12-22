import { useState } from "react";
import { api, ApiError, type State, type SubjectForm } from "./api";
import { duration, MINUTES_PER_QUESTION, number, questionCount, SUBJECT_LABEL, topics } from "./format";

const SAMPLES: Record<SubjectForm["subject"], { syllabus: string; constants: string }> = {
  physics: {
    syllabus: "Kinematics: constant acceleration, free fall, projectile motion\nNewton's laws: net force, friction, inclined planes",
    constants: "g = 10 m/s^2",
  },
  mathematics: {
    syllabus: "Probability: combinations, independent and conditional events\nSequences and series: arithmetic and geometric progressions",
    constants: "",
  },
  chemistry: {
    syllabus: "Mole concept: moles, mass and molar mass\nSolutions: molarity and dilution",
    constants: "",
  },
};
const LEVELS = ["Class 9-10", "Class 11-12", "Undergraduate"];
const DIFFICULTIES = [["easy", "Easy"], ["medium", "Medium"], ["hard", "Hard"]] as const;

const subject = (kind: SubjectForm["subject"]): SubjectForm => ({
  subject: kind, level: "Class 11-12", question_type: "single_mcq", ...SAMPLES[kind],
  easy: 1, medium: 1, hard: 0, marks: 4, negative_marks: 1,
});

export default function NewExam({ state, onCreated }: { state: State | null; onCreated: (id: string) => void }) {
  const [title, setTitle] = useState("Practice Examination");
  const [minutes, setMinutes] = useState(60);
  const [subjects, setSubjects] = useState<SubjectForm[]>([subject("physics")]);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const update = (i: number, change: Partial<SubjectForm>) =>
    setSubjects((all) => all.map((s, j) => (j === i ? { ...s, ...change } : s)));

  const total = subjects.reduce((sum, s) => sum + questionCount(s), 0);
  const marks = subjects.reduce((sum, s) => sum + questionCount(s) * s.marks, 0);
  const mix = DIFFICULTIES.map(([key]) => subjects.reduce((sum, s) => sum + s[key], 0));
  const blocked = !state || !state.system.ollama || state.system.missing_models.length > 0 || Boolean(state.running);

  async function build(event: React.FormEvent) {
    event.preventDefault();
    setError("");
    setBusy(true);
    try {
      const { exam_id } = await api.create({ title, duration_minutes: minutes, subjects });
      onCreated(exam_id);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Something went wrong.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <form className="new-exam" onSubmit={build}>
      <div className="page-head">
        <h2>New exam</h2>
        <p className="muted">Describe the paper. Each question is written by one model, solved blind by two others, and checked by code before it is accepted.</p>
      </div>

      <div className="form-grid">
        <div className="form-main">
          <section className="card">
            <h3>Exam details</h3>
            <div className="fields two">
              <label className="field">
                <span>Title</span>
                <input value={title} maxLength={120} required onChange={(e) => setTitle(e.target.value)} />
              </label>
              <label className="field">
                <span>Time allowed (minutes)</span>
                <input type="number" min={1} max={600} required value={minutes}
                  onChange={(e) => setMinutes(e.target.valueAsNumber || 0)} />
              </label>
            </div>
          </section>

          {subjects.map((s, i) => (
            <SubjectCard key={i} value={s} index={i} removable={subjects.length > 1}
              onChange={(change) => update(i, change)}
              onRemove={() => setSubjects((all) => all.filter((_, j) => j !== i))} />
          ))}

          <button type="button" className="add-subject" onClick={() => setSubjects((all) => [...all, subject("mathematics")])}>
            <span aria-hidden="true">+</span> Add another subject
          </button>
        </div>

        <aside className="summary card" aria-label="Summary">
          <h3>Summary</h3>
          <dl className="stats">
            <div><dt>Questions</dt><dd>{total}</dd></div>
            <div><dt>Total marks</dt><dd>{number(marks)}</dd></div>
            <div><dt>Time allowed</dt><dd>{duration(minutes)}</dd></div>
            <div><dt>Build time</dt><dd>~{duration(total * MINUTES_PER_QUESTION)}</dd></div>
          </dl>
          {total > 0 && (
            <div className="mix">
              <div className="mix-bar" role="img" aria-label={`Easy ${mix[0]}, medium ${mix[1]}, hard ${mix[2]}`}>
                {mix.map((count, i) => count > 0 && <span key={i} className={DIFFICULTIES[i][0]} style={{ flexGrow: count }} />)}
              </div>
              <ul className="mix-legend">
                {DIFFICULTIES.map(([key, label], i) => (
                  <li key={key}><span className={`swatch ${key}`} aria-hidden="true" />{label} {mix[i]}</li>
                ))}
              </ul>
            </div>
          )}
          <button className="primary wide" disabled={busy || blocked || total === 0}>
            {state?.running ? "Another exam is building" : busy ? "Starting…" : "Build exam"}
          </button>
          {error && <p className="error" role="alert">{error}</p>}
          <p className="muted small">Build time assumes a 4 GB GPU. If a question cannot be verified, it is replaced. No paper is issued until every question passes.</p>
        </aside>
      </div>
    </form>
  );
}

function SubjectCard({ value: s, index, removable, onChange, onRemove }: {
  value: SubjectForm; index: number; removable: boolean;
  onChange: (change: Partial<SubjectForm>) => void; onRemove: () => void;
}) {
  const id = `subject-${index}`;
  const found = topics(s.syllabus);
  const choose = (kind: SubjectForm["subject"]) => {
    const samples = Object.values(SAMPLES);
    // Replace sample text only, never something the user typed.
    onChange({
      subject: kind,
      ...(samples.some((x) => x.syllabus === s.syllabus) || !s.syllabus ? { syllabus: SAMPLES[kind].syllabus } : {}),
      ...(samples.some((x) => x.constants === s.constants) ? { constants: SAMPLES[kind].constants } : {}),
    });
  };

  return (
    <section className="card subject" aria-labelledby={`${id}-title`}>
      <div className="card-head">
        <h3 id={`${id}-title`}>
          <span className={`subject-mark ${s.subject}`} aria-hidden="true">{SUBJECT_LABEL[s.subject][0]}</span>
          {SUBJECT_LABEL[s.subject]}
        </h3>
        {removable && <button type="button" className="ghost" onClick={onRemove}>Remove</button>}
      </div>

      <div className="fields three">
        <fieldset className="field">
          <legend>Subject</legend>
          <div className="segmented">
            {(Object.keys(SUBJECT_LABEL) as SubjectForm["subject"][]).map((kind) => (
              <button type="button" key={kind} aria-pressed={s.subject === kind} onClick={() => choose(kind)}>
                {SUBJECT_LABEL[kind]}{kind === "chemistry" && <sup className="beta">beta</sup>}
              </button>
            ))}
          </div>
        </fieldset>
        <label className="field">
          <span>Student level</span>
          <select value={s.level} onChange={(e) => onChange({ level: e.target.value })}>
            {LEVELS.map((level) => <option key={level}>{level}</option>)}
          </select>
        </label>
        <fieldset className="field">
          <legend>Answer format</legend>
          <div className="segmented">
            <button type="button" aria-pressed={s.question_type === "single_mcq"} onClick={() => onChange({ question_type: "single_mcq" })}>Multiple choice</button>
            <button type="button" aria-pressed={s.question_type === "numerical"} onClick={() => onChange({ question_type: "numerical" })}>Numerical</button>
          </div>
        </fieldset>
      </div>

      <label className="field">
        <span>Syllabus <span className="muted">· one topic per line, then a colon and what it covers</span></span>
        <textarea rows={3} value={s.syllabus} onChange={(e) => onChange({ syllabus: e.target.value })} required />
      </label>
      <div className="chips" aria-label="Topics found">
        {found.length ? found.map((t) => <span className="chip" key={t}>{t}</span>)
          : <span className="error small">Add at least one topic.</span>}
      </div>

      <div className="fields split">
        <fieldset className="field">
          <legend>Questions by difficulty</legend>
          <div className="steppers">
            {DIFFICULTIES.map(([key, label]) => (
              <Stepper key={key} label={label} tone={key} value={s[key]} onChange={(v) => onChange({ [key]: v })} />
            ))}
          </div>
        </fieldset>
        <div className="fields two">
          <label className="field">
            <span>Marks if correct</span>
            <input type="number" min={0.25} step={0.25} required value={s.marks}
              onChange={(e) => onChange({ marks: e.target.valueAsNumber || 0 })} />
          </label>
          <label className="field">
            <span>Marks lost if wrong</span>
            <input type="number" min={0} step={0.25} value={s.negative_marks}
              onChange={(e) => onChange({ negative_marks: e.target.valueAsNumber || 0 })} />
          </label>
        </div>
      </div>

      <details className="more">
        <summary>Constants students may use {s.constants && <span className="muted">· {s.constants.split("\n").filter(Boolean).length} set</span>}</summary>
        <label className="field">
          <span>One per line, for example g = 10 m/s^2. Code prints each into any question that needs it.</span>
          <textarea rows={2} value={s.constants} onChange={(e) => onChange({ constants: e.target.value })} />
        </label>
      </details>
    </section>
  );
}

function Stepper({ label, tone, value, onChange }: { label: string; tone: string; value: number; onChange: (v: number) => void }) {
  const set = (v: number) => onChange(Math.max(0, Math.min(100, v)));
  return (
    <div className={`stepper ${tone}`}>
      <span className="stepper-label">{label}</span>
      <div className="stepper-box">
        <button type="button" aria-label={`Fewer ${label.toLowerCase()} questions`} onClick={() => set(value - 1)} disabled={value <= 0}>−</button>
        <input type="number" min={0} max={100} aria-label={`${label} questions`} value={value}
          onChange={(e) => set(e.target.valueAsNumber || 0)} />
        <button type="button" aria-label={`More ${label.toLowerCase()} questions`} onClick={() => set(value + 1)}>+</button>
      </div>
    </div>
  );
}
