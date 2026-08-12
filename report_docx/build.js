/*
 * Builds the formal ESE-2 project report as a .docx, following the exact
 * structure in Format.docx (Running Title -> Title/Authors -> Abstract ->
 * numbered sections -> References) and the baked-in formatting extracted
 * from that template's own XML: US Letter, 1" margins, Times New Roman,
 * 12pt body. Content and numbers are pulled from the completed project's
 * own artifacts (metrics.json, gap_analysis.json) - nothing is invented.
 */

const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType,
  Table, TableRow, TableCell, WidthType, BorderStyle, ShadingType,
  Header, Footer, PageNumber, PageBreak, ImageRun, VerticalAlign,
  LevelFormat, convertInchesToTwip, UnderlineType, TabStopType, TabStopPosition,
} = require("docx");

// ------------------------------------------------------------- constants --

const FONT = "Times New Roman";
const SZ = { body: 24, h1: 28, h2: 24, h3: 24, h4: 24, running: 24, title: 32 };
// sizes in half-points: 24=12pt, 28=14pt, 32=16pt

const INK = "000000";
const LINE = { line: 276, lineRule: "auto" }; // ~1.15, matches the template's docDefaults

function P(children, opts = {}) {
  return new Paragraph({
    children: Array.isArray(children) ? children : [children],
    spacing: { after: 200, ...LINE, ...(opts.spacing || {}) },
    alignment: opts.align || AlignmentType.JUSTIFIED,
    ...opts,
  });
}

function T(text, opts = {}) {
  return new TextRun({ text, font: FONT, size: SZ.body, color: INK, ...opts });
}

function heading1(text) {
  return new Paragraph({
    children: [new TextRun({ text, font: FONT, size: SZ.h1, bold: true, color: INK })],
    spacing: { before: 360, after: 200 },
    alignment: AlignmentType.LEFT,
    keepNext: true,
  });
}

function heading2(text) {
  return new Paragraph({
    children: [new TextRun({ text, font: FONT, size: SZ.h2, bold: true, color: INK })],
    spacing: { before: 260, after: 160 },
    alignment: AlignmentType.LEFT,
    keepNext: true,
  });
}

function heading3(text) {
  return new Paragraph({
    children: [new TextRun({ text, font: FONT, size: SZ.h3, bold: true, italics: true, color: INK })],
    spacing: { before: 220, after: 140 },
    alignment: AlignmentType.LEFT,
    keepNext: true,
  });
}

function caption(text) {
  return new Paragraph({
    children: [new TextRun({ text, font: FONT, size: 22, bold: true, color: INK })],
    spacing: { before: 120, after: 200, ...LINE },
    alignment: AlignmentType.CENTER,
  });
}

function pageBreakPara() {
  return new Paragraph({ children: [new PageBreak()] });
}

function refPara(text) {
  // hanging indent, matching APA reference-list convention
  return new Paragraph({
    children: [T(text)],
    spacing: { after: 200, ...LINE },
    alignment: AlignmentType.JUSTIFIED,
    indent: { left: convertInchesToTwip(0.5), hanging: convertInchesToTwip(0.5) },
  });
}

// simple bordered table cell helper
function cell(text, opts = {}) {
  const runs = Array.isArray(text)
    ? text
    : [new TextRun({ text: String(text), font: FONT, size: opts.size || 20, bold: opts.bold, color: INK })];
  return new TableCell({
    width: { size: opts.width, type: WidthType.DXA },
    verticalAlign: VerticalAlign.CENTER,
    shading: opts.shade ? { type: ShadingType.CLEAR, fill: opts.shade } : undefined,
    margins: { top: 80, bottom: 80, left: 100, right: 100 },
    children: [new Paragraph({
      children: runs,
      alignment: opts.align || AlignmentType.LEFT,
      spacing: { line: 240, lineRule: "auto" },
    })],
  });
}

function headerRow(labels, widths) {
  return new TableRow({
    tableHeader: true,
    children: labels.map((l, i) => cell(l, { width: widths[i], bold: true, shade: "E8E8E8", align: AlignmentType.LEFT })),
  });
}

function dataRow(values, widths, aligns) {
  return new TableRow({
    children: values.map((v, i) => cell(v, { width: widths[i], align: aligns ? aligns[i] : AlignmentType.LEFT })),
  });
}

function bordered(rows, widths) {
  const total = widths.reduce((a, b) => a + b, 0);
  return new Table({
    width: { size: total, type: WidthType.DXA },
    columnWidths: widths,
    rows,
    borders: {
      top: { style: BorderStyle.SINGLE, size: 4, color: "444444" },
      bottom: { style: BorderStyle.SINGLE, size: 4, color: "444444" },
      left: { style: BorderStyle.SINGLE, size: 4, color: "444444" },
      right: { style: BorderStyle.SINGLE, size: 4, color: "444444" },
      insideHorizontal: { style: BorderStyle.SINGLE, size: 2, color: "AAAAAA" },
      insideVertical: { style: BorderStyle.SINGLE, size: 2, color: "AAAAAA" },
    },
  });
}

function equationNumbered(text, n) {
  // Usable width with 1" margins on US Letter (12240 twips) is 9360 twips;
  // centre stop at half that, right stop at the far margin.
  return new Paragraph({
    tabStops: [
      { type: TabStopType.CENTER, position: 4680 },
      { type: TabStopType.RIGHT, position: 9360 },
    ],
    spacing: { before: 160, after: 160, ...LINE },
    children: [
      new TextRun({ text: "\t", font: FONT }),
      new TextRun({ text, font: "Cambria Math", size: SZ.body, color: INK }),
      new TextRun({ text: `\t(${n})`, font: FONT, size: SZ.body, color: INK }),
    ],
  });
}

const IMG_DIR = "C:/Users/nebin/Desktop/NLP Project/artifacts/diagrams";

module.exports = {
  fs, Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType,
  Table, TableRow, TableCell, WidthType, BorderStyle, ShadingType,
  Header, Footer, PageNumber, ImageRun, VerticalAlign, LevelFormat,
  convertInchesToTwip, UnderlineType,
  FONT, SZ, INK, LINE, P, T, heading1, heading2, heading3, caption,
  pageBreakPara, refPara, cell, headerRow, dataRow, bordered, equationNumbered,
  IMG_DIR,
};
