import { describe, expect, it } from "vitest";
import type { ExamContent } from "./api";
import { keyDocument, mathRuns, paperDocument, pdfName } from "./pdf";
import { topics } from "./format";

const exam: ExamContent = {
  exam_id: "demo-1", title: "Test", duration_minutes: 30, instructions: ["All questions are compulsory."],
  complete: true, required: 2,
  questions: [
    { number: 1, section: "Physics", subject: "physics", topic: "Kinematics", difficulty: "easy", marks: 4,
      negative_marks: 1, stem: "Find x^2 when x = 3.", options: ["3", "6", "9", "12"], correct_option: 3,
      answer: "9", solution: ["WORKING-x = 3", "y = x**2 = 9"] },
    { number: 2, section: "Maths", subject: "mathematics", topic: "Series", difficulty: "medium", marks: 4,
      negative_marks: 0, stem: "Sum 1 to 4.", options: [], correct_option: null, answer: "SECRET-10",
      solution: ["total = SECRET-10"] },
  ],
};
const text = (value: unknown) => JSON.stringify(value);

describe("mathRuns", () => {
  it("raises exponents", () => {
    expect(mathRuns("x^2 + 10**-3 m^{2}")).toEqual([
      { text: "x" }, { text: "2", sup: true }, { text: " + 10" }, { text: "-3", sup: true },
      { text: " m" }, { text: "2", sup: true }]);
  });
  it("leaves plain text alone", () => expect(mathRuns("no maths")).toEqual([{ text: "no maths" }]));
});

describe("paper PDF", () => {
  it("never contains answers or solutions", () => {
    const paper = text(paperDocument(exam).content);
    expect(paper).not.toContain("SECRET");
    expect(paper).not.toContain("WORKING");
    expect(paper).toContain("Maximum marks: 8");
    expect(paper).toContain("(C)  ");
  });
  it("marks an unfinished exam on every page", () => {
    const partial = { ...exam, complete: false };
    expect(text(paperDocument(partial).content)).toContain("INCOMPLETE, NOT FOR USE: only 2 of 2");
    expect(pdfName(partial, "paper")).toBe("INCOMPLETE-demo-1-question-paper.pdf");
  });
});

describe("answer key PDF", () => {
  it("lists the right option, answer and working", () => {
    const key = text(keyDocument(exam).content);
    expect(key).toContain("1.  (C) ");
    expect(key).toContain("SECRET-10");
    expect(pdfName(exam, "answer-key")).toBe("demo-1-answer-key-CONFIDENTIAL.pdf");
  });
});

describe("topics", () => {
  it("reads topic names like the server", () => {
    expect(topics("- Kinematics: motion\n\nOptics\nOptics")).toEqual(["Kinematics", "Optics"]);
  });
});
