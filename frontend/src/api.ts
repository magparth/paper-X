export type Status = "running" | "stopping" | "issued" | "incomplete";

export interface ExamSummary {
  exam_id: string;
  title: string;
  status: Status;
  accepted: number;
  required: number;
  attempts: number;
  error: string | null;
  files: string[];
}

export interface Slot {
  number: number;
  topic: string;
  subject: string;
  difficulty: string;
  attempts: number;
  accepted: boolean;
  last_reason: string;
}

export interface ExamDetail extends ExamSummary {
  slots: Slot[];
}

export interface Question {
  number: number;
  section: string;
  subject: string;
  topic: string;
  difficulty: string;
  marks: number;
  negative_marks: number;
  stem: string;
  options: string[];
  correct_option: number | null;
  answer: string;
  solution: string[];
}

export interface ExamContent {
  exam_id: string;
  title: string;
  duration_minutes: number;
  instructions: string[];
  complete: boolean;
  required: number;
  questions: Question[];
}

export interface State {
  system: { ollama: boolean; missing_models: string[] };
  running: string | null;
  exams: ExamSummary[];
}

export interface SubjectForm {
  subject: "physics" | "mathematics" | "chemistry";
  level: string;
  question_type: "single_mcq" | "numerical";
  syllabus: string;
  constants: string;
  easy: number;
  medium: number;
  hard: number;
  marks: number;
  negative_marks: number;
}

export interface ExamForm {
  title: string;
  duration_minutes: number;
  subjects: SubjectForm[];
}

export class ApiError extends Error {}

async function call<T>(path: string, body?: unknown): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, body === undefined ? {} : {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new ApiError("The exam builder is not running. Start it with: python -m app.web");
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new ApiError(data.error ?? `Request failed (${response.status}).`);
  return data as T;
}

export const api = {
  state: () => call<State>("/api/state"),
  detail: (id: string) => call<ExamDetail>(`/api/exams/${encodeURIComponent(id)}`),
  content: (id: string) => call<ExamContent>(`/api/exams/${encodeURIComponent(id)}/content`),
  create: (form: ExamForm) => call<{ exam_id: string }>("/api/exams", form),
  resume: (id: string) => call<{ exam_id: string }>(`/api/exams/${encodeURIComponent(id)}/resume`, {}),
  stop: () => call<{ ok: boolean }>("/api/stop", {}),
};

export const fileUrl = (id: string, file: string, download = false) =>
  `/files/${encodeURIComponent(id)}/${file}${download ? "?download=1" : ""}`;
