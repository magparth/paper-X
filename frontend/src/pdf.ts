import type { Content, TDocumentDefinitions } from "pdfmake/interfaces";
import type { ExamContent, Question } from "./api";

type Run = { text: string; sup?: boolean };

/** "x^2 + 10**-3" -> runs with real superscripts, as on the printed paper. */
export function mathRuns(text: string): Run[] {
  const runs: Run[] = [];
  let last = 0;
  for (const match of text.matchAll(/(?:\^|\*\*)\{?(-?\d+)\}?/g)) {
    if (match.index > last) runs.push({ text: text.slice(last, match.index) });
    runs.push({ text: match[1], sup: true });
    last = match.index + match[0].length;
  }
  if (last < text.length) runs.push({ text: text.slice(last) });
  return runs;
}

const number = (value: number) => (Number.isInteger(value) ? String(value) : String(+value.toFixed(2)));
const LETTERS = "ABCD";

function sections(questions: Question[]): [string, Question[]][] {
  const groups: [string, Question[]][] = [];
  for (const question of questions) {
    const current = groups.at(-1);
    if (current && current[0] === question.section) current[1].push(question);
    else groups.push([question.section, [question]]);
  }
  return groups;
}

function header(exam: ExamContent, facts: string): Content[] {
  const parts: Content[] = [{ text: exam.title, style: "title" }, { text: facts, style: "facts" }];
  if (!exam.complete) {
    parts.push({
      table: {
        widths: ["*"],
        body: [[{
          text: `INCOMPLETE, NOT FOR USE: only ${exam.questions.length} of ${exam.required} questions ` +
            "have been verified. The exam has not been issued.",
          style: "warning",
        }]],
      },
      layout: "noBorders",
      margin: [0, 6, 0, 4],
    });
  }
  return parts;
}

const styles = {
  title: { fontSize: 17, bold: true, alignment: "center" as const, margin: [0, 0, 0, 4] as [number, number, number, number] },
  facts: { fontSize: 10, alignment: "center" as const, color: "#333333", margin: [0, 0, 0, 10] as [number, number, number, number] },
  warning: { fontSize: 10, bold: true, color: "#ffffff", fillColor: "#b3261e", margin: [8, 6, 8, 6] as [number, number, number, number] },
  section: { fontSize: 12.5, bold: true, margin: [0, 14, 0, 2] as [number, number, number, number] },
  note: { fontSize: 9, color: "#555555", margin: [0, 0, 0, 6] as [number, number, number, number] },
  small: { fontSize: 9, color: "#444444" },
};

function document(exam: ExamContent, content: Content[], footer: string): TDocumentDefinitions {
  return {
    pageSize: "A4",
    pageMargins: [50, 48, 50, 54],
    info: { title: exam.title, creator: "Exam Builder" },
    defaultStyle: { font: "Roboto", fontSize: 10.5, lineHeight: 1.25 },
    styles,
    content,
    footer: (page, pages) => ({
      columns: [
        { text: footer, style: "small" },
        { text: `Page ${page} of ${pages}`, style: "small", alignment: "right" },
      ],
      margin: [50, 16, 50, 0],
    }),
  };
}

/** The candidate's paper. It must never contain answers. */
export function paperDocument(exam: ExamContent): TDocumentDefinitions {
  const marks = exam.questions.reduce((sum, q) => sum + q.marks, 0);
  const content = header(exam, `Time: ${exam.duration_minutes} minutes    |    ` +
    `Maximum marks: ${number(marks)}    |    Questions: ${exam.questions.length}`);
  if (exam.instructions.length) content.push({ ol: exam.instructions, margin: [0, 0, 0, 6] });
  for (const [name, questions] of sections(exam.questions)) {
    const first = questions[0];
    const kind = first.options.length ? "Choose one option." : "Write the numerical answer.";
    const wrong = first.negative_marks ? `-${number(first.negative_marks)}` : "0";
    content.push({ text: name, style: "section" });
    content.push({ text: `${kind} Correct: +${number(first.marks)}. Wrong: ${wrong}.`, style: "note" });
    for (const question of questions) {
      const block: Content[] = [{ text: [{ text: `${question.number}.  `, bold: true }, ...mathRuns(question.stem)] }];
      if (question.options.length) {
        block.push({
          stack: question.options.map((option, i) => ({ text: [`(${LETTERS[i]})  `, ...mathRuns(option)] })),
          margin: [18, 4, 0, 0],
        });
      } else {
        block.push({ text: "Answer: ______________________", margin: [18, 6, 0, 0] });
      }
      content.push({ stack: block, margin: [0, 6, 0, 6], unbreakable: true });
    }
  }
  return document(exam, content, exam.complete ? exam.exam_id : "INCOMPLETE, NOT FOR USE");
}

/** The confidential answer key with worked solutions. */
export function keyDocument(exam: ExamContent): TDocumentDefinitions {
  const content = header(exam, "Answer key and worked solutions. CONFIDENTIAL");
  for (const question of exam.questions) {
    const option = question.correct_option ? `(${LETTERS[question.correct_option - 1]}) ` : "";
    content.push({
      stack: [
        {
          text: [
            { text: `${question.number}.  ${option}`, bold: true },
            { text: mathRuns(question.answer), bold: true },
            { text: `    ${question.topic}, ${question.difficulty}`, style: "small" },
          ],
        },
        { stack: question.solution.map((line) => ({ text: mathRuns(line) })), style: "small", margin: [18, 3, 0, 0] },
      ],
      margin: [0, 6, 0, 6],
      unbreakable: true,
    });
  }
  return document(exam, content, "CONFIDENTIAL: answer key");
}

const safe = (text: string) => text.replace(/[^A-Za-z0-9_-]+/g, "-").replace(/^-|-$/g, "");

export function pdfName(exam: ExamContent, kind: "paper" | "answer-key"): string {
  const prefix = exam.complete ? "" : "INCOMPLETE-";
  return `${prefix}${safe(exam.exam_id)}-${kind === "paper" ? "question-paper" : "answer-key-CONFIDENTIAL"}.pdf`;
}

/** Load the PDF library only when someone downloads, so the page itself stays small. */
export async function downloadPdf(exam: ExamContent, kind: "paper" | "answer-key"): Promise<void> {
  const [{ default: pdfMake }, { default: fonts }] = await Promise.all([
    import("pdfmake/build/pdfmake"),
    import("pdfmake/build/vfs_fonts"),
  ]);
  pdfMake.addVirtualFileSystem(fonts);
  const definition = kind === "paper" ? paperDocument(exam) : keyDocument(exam);
  await pdfMake.createPdf(definition).download(pdfName(exam, kind));
}
