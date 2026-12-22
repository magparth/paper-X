import type { Status, SubjectForm } from "./api";

export const MINUTES_PER_QUESTION = 5;

export const STATUS_LABEL: Record<Status, string> = {
  running: "Building",
  stopping: "Stopping",
  issued: "Paper ready",
  incomplete: "Not finished",
};

export const SUBJECT_LABEL: Record<SubjectForm["subject"], string> = {
  physics: "Physics",
  mathematics: "Mathematics",
  chemistry: "Chemistry",
};

export const questionCount = (s: SubjectForm) => s.easy + s.medium + s.hard;

export function duration(minutes: number): string {
  if (minutes < 60) return `${Math.max(1, Math.round(minutes))} min`;
  const hours = minutes / 60;
  return `${hours < 10 ? hours.toFixed(1).replace(/\.0$/, "") : Math.round(hours)} h`;
}

/** Topic names from "Name: scope" lines, as the server reads them. */
export function topics(syllabus: string): string[] {
  const names = syllabus.split("\n")
    .map((line) => line.trim().replace(/^[-*•\s]+/, "").split(":")[0].trim())
    .filter(Boolean);
  return [...new Set(names)];
}

export const number = (value: number) => (Number.isInteger(value) ? String(value) : value.toFixed(2).replace(/0$/, ""));
