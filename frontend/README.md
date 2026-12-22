# Web page

The page that `python -m app.web` serves. It is written in React and TypeScript and built
with Vite into `../app/web/static/`, which is committed so that users need only Python.

PDFs are made in the browser with pdfmake from the exam's verified questions
(`/api/exams/<id>/content`). The question paper never contains answers; the answer key is a
separate file. Fonts for the PDF load only when a PDF is first downloaded.

## Change the page

Needs Node.js 20 or later.

```powershell
cd frontend
npm install
npm run dev      # http://localhost:5173, with the Python server running on port 8000
npm test         # PDF content tests
npm run build    # writes ../app/web/static/
```

Commit the rebuilt `app/web/static/` with the source change.

| File | Purpose |
|---|---|
| `src/App.tsx` | Layout, system status, exam list, polling |
| `src/NewExam.tsx` | The exam form |
| `src/ExamView.tsx` | Progress, downloads, question list, paper preview |
| `src/pdf.ts` | Question paper and answer key PDFs |
| `src/api.ts` | Calls to the Python server |
| `src/styles.css` | Styles, light and dark |
