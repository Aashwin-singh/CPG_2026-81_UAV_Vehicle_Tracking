// Builds the capstone poster as one A1 portrait slide (594 x 841 mm).
//   node build_poster.js <skill dir> <report figures dir> <output .pptx>
const pptxgen = require("pptxgenjs");
const path = require("path");
const [SKILL, FIGS, OUT] = process.argv.slice(2);
const { applyTheme } = require(path.join(SKILL, "scripts", "apply_theme.js"));

const THEME = {
  name: "UAV Tracking",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2428", lt1: "FFFFFF", dk2: "3D4F58", lt2: "EDF1F2",
    accent1: "E9A100", accent2: "1F8A70", accent3: "C8553D", accent4: "3A7CA5",
    accent5: "7A8891", accent6: "9BC53D", hlink: "3A7CA5", folHlink: "7A8891",
  },
};
const H = THEME.colors;
const pres = new pptxgen();
const PW = 23.39, PH = 33.11;
pres.defineLayout({ name: "A1_PORTRAIT", width: PW, height: PH });
pres.layout = "A1_PORTRAIT";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Multi-Vehicle Tracking from UAV Video (poster)";
const C = pres.SchemeColor;

const M = 0.8, GUT = 0.6, CW = (PW - 2 * M - GUT) / 2; // 10.595
const LX = M, RX = M + CW + GUT;
const UAV = H.accent1, VIS = H.accent2, MUTED = "B4BEC4";

pres.defineSlideMaster({
  title: "POSTER",
  background: { color: H.lt1 },
  objects: [
    { rect: { x: 0, y: 0, w: PW, h: 4.4, fill: { color: H.dk1 } } },
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.55, w: PW - 2 * M, h: 1.5, fontSize: 66, bold: true, color: C.background1, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 2.1, w: PW - 2 * M, h: 0.8, fontSize: 32, color: C.accent1, align: "left", valign: "middle", margin: 0 }, text: "" } },
  ],
});

const s = pres.addSlide({ masterName: "POSTER" });
let uid = 0;
const nm = (t) => `${t} ${++uid}`;
function T(text, o) {
  s.addText(text, { isTextBox: true, margin: 0, fontSize: 22, color: C.text1, valign: "top", objectName: nm("Text"), ...o });
}
function card(x, y, w, h, color) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: color || C.background2 }, objectName: nm("Card") });
}
function badge(x, y, label, color, d) {
  d = d || 0.62;
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: color || C.accent1 }, objectName: nm("Badge") });
  T(label, { x, y, w: d, h: d, align: "center", valign: "middle", bold: true, fontSize: 22 });
}
function arrow(x1, y1, x2, y2) {
  const o = { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1),
    line: { color: H.dk2, width: 3, endArrowType: "triangle" }, objectName: nm("Arrow") };
  if (x2 < x1) o.flipH = true;
  if (y2 < y1) o.flipV = true;
  s.addShape(pres.shapes.LINE, o);
}
function box(x, y, w, h, text, fill, light, size) {
  card(x, y, w, h, fill);
  T(text, { x: x + 0.15, y, w: w - 0.3, h, bold: true, fontSize: size || 20, color: light ? C.background1 : C.text1, align: "center", valign: "middle" });
}
function header(x, y, n, text) {
  s.addShape(pres.shapes.OVAL, { x, y: y + 0.04, w: 0.66, h: 0.66, fill: { color: C.text1 }, objectName: nm("Section badge") });
  s.addText(String(n), { isTextBox: true, margin: 0, x, y: y + 0.04, w: 0.66, h: 0.66, align: "center", valign: "middle", bold: true, fontSize: 24, color: C.accent1, objectName: nm("Section number") });
  T(text, { x: x + 0.9, y, w: CW - 0.9, h: 0.75, bold: true, fontSize: 36, valign: "middle", fontFace: THEME.headFontFace });
}
const chartBase = () => ({
  catAxisLabelColor: H.dk2, valAxisLabelColor: H.dk2, catAxisLabelFontSize: 16, valAxisLabelFontSize: 16,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  valGridLine: { color: "D9DFE2", size: 0.75 }, catGridLine: { style: "none" },
  legendFontSize: 16, legendColor: H.dk2, dataLabelColor: H.dk1, dataLabelFontSize: 14,
  showTitle: true, titleFontSize: 18, titleColor: H.dk1, showLegend: true, legendPos: "b",
});

// ------------------------------------------------------------------ header
s.addText("Multi-Vehicle Tracking from UAV Video", { placeholder: "title" });
s.addText("Periodic detection, motion-predicted tracking frames, and an edge-ground deployment study", { placeholder: "body" });
T("Team: add the five names here     |     Mentor: add name here", { x: M, y: 3.05, w: PW - 2 * M, h: 0.5, fontSize: 26, color: C.background1, valign: "middle" });
T("Department and institution: add here     |     Capstone project, 2026", { x: M, y: 3.6, w: PW - 2 * M, h: 0.45, fontSize: 22, color: C.background2, valign: "middle" });

// ================================================================== LEFT
// 1 Problem
header(LX, 5.0, 1, "Why tracking from a drone is hard");
[
  ["Vehicles are small", "Median box in our data: 47 x 39 pixels"],
  ["The camera moves", "A parked car can slide across the image faster than a driving one"],
  ["The computer is weak", "No desktop graphics card on board"],
].forEach((r, i) => {
  const y = 5.95 + i * 1.07;
  card(LX, y, CW, 0.95);
  T(r[0], { x: LX + 0.3, y, w: 3.6, h: 0.95, bold: true, fontSize: 24, valign: "middle" });
  T(r[1], { x: LX + 4.0, y, w: CW - 4.3, h: 0.95, fontSize: 20, color: C.text2, valign: "middle" });
});

// 2 Approach
header(LX, 9.5, 2, "Approach: detect on one frame in three");
{
  const n = 9, gap = 0.18, bw = (CW - (n - 1) * gap) / n;
  for (let i = 0; i < n; i++) {
    const det = i % 3 === 0, x = LX + i * (bw + gap);
    card(x, 10.45, bw, 0.95, det ? C.accent1 : C.background2);
    T(det ? "DETECT" : "TRACK", { x, y: 10.45, w: bw, h: 0.95, align: "center", valign: "middle", bold: true, fontSize: 18 });
  }
  const bw2 = 5.0, lx = LX, rx = LX + CW - bw2, bh = 0.9, cx = LX + CW / 2;
  box(cx - 3.3, 11.8, 6.6, 0.85, "Camera-motion compensation, every frame", C.text1, true);
  T("Detection branch (1 frame in 3)", { x: lx, y: 12.82, w: 3.7, h: 0.4, align: "left", fontSize: 18, italic: true, color: C.text2, valign: "middle" });
  T("Tracking branch (2 frames in 3)", { x: rx + bw2 - 3.7, y: 12.82, w: 3.7, h: 0.4, align: "right", fontSize: 18, italic: true, color: C.text2, valign: "middle" });
  const ys = [13.3, 14.4, 15.5];
  ["YOLOv11m detector", "Predict, then match by box overlap", "Kalman update; start or delete tracks"].forEach((t, i) => box(lx, ys[i], bw2, bh, t, C.accent1));
  ["Kalman predict", "FELNet presence check on 64 x 64 crops", "Keep the predicted box"].forEach((t, i) => box(rx, ys[i], bw2, bh, t, C.background2));
  box(cx - 3.3, 16.75, 6.6, 0.85, "Confirmed tracks: identity + box", C.text1, true);
  arrow(cx - 1.0, 12.65, lx + bw2 / 2 + 1.4, 13.3);
  arrow(cx + 1.0, 12.65, rx + bw2 / 2 - 1.4, 13.3);
  [0, 1].forEach((i) => { arrow(lx + bw2 / 2, ys[i] + bh, lx + bw2 / 2, ys[i + 1]); arrow(rx + bw2 / 2, ys[i] + bh, rx + bw2 / 2, ys[i + 1]); });
  arrow(lx + bw2 / 2 + 1.4, ys[2] + bh, cx - 1.0, 16.75);
  arrow(rx + bw2 / 2 - 1.4, ys[2] + bh, cx + 1.0, 16.75);
}

// 3 Changes
header(LX, 18.0, 3, "What we added to the base framework");
{
  const tr = [
    ["Stronger detector", "YOLOv11m, lower learning rate"],
    ["IoU-only matching", "Appearance matching was worse"],
    ["NSA Kalman update", "Trust confident detections more"],
    ["Camera-motion compensation", "ECC alignment of frames"],
    ["BYTE second round", "Weak detections continue tracks"],
    ["Predicted box on tracking frames", "Largest single gain"],
  ];
  const w = (CW - 0.2) / 2;
  tr.forEach((t, i) => {
    const x = LX + (i % 2) * (w + 0.2), y = 18.95 + Math.floor(i / 2) * 1.2;
    card(x, y, w, 1.05);
    badge(x + 0.18, y + 0.22, String(i + 1), C.accent1, 0.6);
    T(t[0], { x: x + 0.95, y: y + 0.08, w: w - 1.1, h: 0.48, bold: true, fontSize: 20, valign: "middle" });
    T(t[1], { x: x + 0.95, y: y + 0.55, w: w - 1.1, h: 0.42, fontSize: 18, color: C.text2, valign: "middle" });
  });
  const dw = (CW - 0.4) / 3;
  ["UAV-to-ground simulation", "Forward error correction", "Asynchronous detection"].forEach((t, i) => {
    const x = LX + i * (dw + 0.2);
    card(x, 22.6, dw, 1.15, C.text1);
    T(t, { x: x + 0.15, y: 22.6, w: dw - 0.3, h: 1.15, bold: true, fontSize: 20, color: C.accent1, align: "center", valign: "middle" });
  });
}

// 4 Verification and limits
header(LX, 24.2, 4, "Verification and limitations");
{
  const w = (CW - 0.2) / 2, y = 25.15, h = 4.35;
  card(LX, y, w, h);
  T("How we verified", { x: LX + 0.3, y: y + 0.15, w: w - 0.6, h: 0.5, bold: true, fontSize: 24 });
  [["251", "automated tests"], ["29 / 29", "link calibration checks"], ["13 / 13", "sequences byte-identical, split vs single process"], ["Once", "test split used, after freezing on validation"]].forEach((r, i) => {
    const yy = y + 0.8 + i * 0.86;
    T(r[0], { x: LX + 0.3, y: yy, w: 1.75, h: 0.78, bold: true, fontSize: 28, color: C.accent2, fontFace: THEME.headFontFace, valign: "middle" });
    T(r[1], { x: LX + 2.1, y: yy, w: w - 2.35, h: 0.78, fontSize: 18, color: C.text2, valign: "middle" });
  });
  const x2 = LX + w + 0.2;
  card(x2, y, w, h);
  T("Limitations", { x: x2 + 0.3, y: y + 0.15, w: w - 0.6, h: 0.5, bold: true, fontSize: 24 });
  T([
    { text: "Splits are seeded random, not the official ones", options: { bullet: true, breakLine: true } },
    { text: "Vehicles only; no pedestrians yet", options: { bullet: true, breakLine: true } },
    { text: "Deployment is simulated on one laptop", options: { bullet: true, breakLine: true } },
    { text: "HOTA not yet cross-checked with TrackEval", options: { bullet: true, breakLine: true } },
    { text: "On-board baseline measured with the earlier tracker only", options: { bullet: true } },
  ], { x: x2 + 0.3, y: y + 0.8, w: w - 0.6, h: h - 1.0, fontSize: 19, color: C.text2, paraSpaceAfter: 8 });
}

// ================================================================== RIGHT
// 5 Key finding
header(RX, 5.0, 5, "Key finding: prediction beats FELNet");
{
  const lab = ["1", "2", "3", "4", "5", "6"];
  s.addChart(pres.charts.LINE, [
    { name: "VisDrone, ours", labels: lab, values: [60.6, 61.0, 59.9, 58.7, 57.4, 56.2] },
    { name: "VisDrone, base", labels: lab, values: [60.6, 55.2, 51.8, 47.7, 46.1, 42.8] },
    { name: "UAVDT, ours", labels: lab, values: [51.2, 50.2, 49.6, 48.6, 47.5, 46.5] },
    { name: "UAVDT, base", labels: lab, values: [51.2, 48.4, 46.6, 44.4, 42.9, 41.6] },
  ], {
    ...chartBase(), x: RX, y: 5.9, w: 6.8, h: 4.3, chartColors: [VIS, "8FC4B7", UAV, "F4D080"], lineSize: 3, lineDataSymbolSize: 9,
    title: "Validation HOTA against detection interval (frames)", valAxisMinVal: 40, valAxisMaxVal: 65, valAxisMajorUnit: 5, objectName: "Interval chart",
  });
  T("Ours: the predicted box is kept. Base: FELNet's box is fused into the motion state.", { x: RX, y: 10.25, w: 6.8, h: 0.7, fontSize: 18, color: C.text2, valign: "middle" });
  const x = RX + 7.0, w = CW - 7.0;
  card(x, 5.9, w, 2.2);
  T("637 to 42", { x: x + 0.25, y: 6.0, w: w - 0.5, h: 1.0, bold: true, fontSize: 44, color: C.accent1, fontFace: THEME.headFontFace, valign: "middle" });
  T("ID switches, UAVDT test", { x: x + 0.25, y: 7.0, w: w - 0.5, h: 0.45, bold: true, fontSize: 20 });
  T("VisDrone: 317 to 59", { x: x + 0.25, y: 7.5, w: w - 0.5, h: 0.45, fontSize: 18, color: C.text2 });
  card(x, 8.3, w, 2.6);
  T("Between detections a car moves almost in a straight line. FELNet's box is noisier than the prediction and disturbs the velocity estimate.", { x: x + 0.25, y: 8.45, w: w - 0.5, h: 2.3, fontSize: 18, color: C.text2, valign: "middle" });
}

// 6 Results
header(RX, 11.3, 6, "Results on the held-out test split");
{
  const st = [["61.4 / 54.7", "HOTA"], ["80.3 / 68.3", "IDF1"], ["42 / 59", "ID switches"], ["66 / 33", "Frames per second"]];
  const bw = (CW - 0.6) / 4;
  st.forEach((a, i) => {
    const x = RX + i * (bw + 0.2);
    card(x, 12.25, bw, 1.6);
    T(a[0], { x: x + 0.15, y: 12.3, w: bw - 0.3, h: 0.9, bold: true, fontSize: 30, color: C.accent2, fontFace: THEME.headFontFace, valign: "middle" });
    T(a[1], { x: x + 0.15, y: 13.2, w: bw - 0.3, h: 0.5, bold: true, fontSize: 18, valign: "middle" });
  });
  T("Each value: UAVDT / VisDrone2019, final system, RTX 4070 Laptop GPU.", { x: RX, y: 13.92, w: CW, h: 0.4, fontSize: 18, color: C.text2, valign: "middle" });
  s.addImage({ path: path.join(FIGS, "qualitative_uavdt.jpg"), x: RX, y: 14.45, w: 5.3, h: 2.795, altText: "UAVDT junction with tracked vehicles in numbered boxes", objectName: "UAVDT frame" });
  s.addImage({ path: path.join(FIGS, "qualitative_visdrone.jpg"), x: RX + 5.5, y: 14.45, w: 4.975, h: 2.795, altText: "VisDrone street with tracked vehicles in numbered boxes", objectName: "VisDrone frame" });

  const hdr = (t, al) => ({ text: t, options: { bold: true, color: H.lt1, fill: { color: H.dk1 }, align: al || "center", valign: "middle" } });
  const rows = [[hdr("Method", "left"), hdr("HOTA"), hdr("IDF1"), hdr("IDs"), hdr("FPS"), hdr("HOTA"), hdr("IDF1"), hdr("IDs"), hdr("FPS")]];
  const data = [
    ["SORT", "37.0", "46.9", "161", "25.9", "38.4", "47.2", "944", "16.8"],
    ["DeepSORT", "38.4", "48.3", "200", "15.8", "38.7", "47.9", "905", "12.2"],
    ["ByteTrack", "39.2", "49.8", "165", "22.9", "41.5", "53.6", "457", "16.9"],
    ["DiffusionTrack", "46.5", "62.3", "129", "9.6", "43.2", "55.0", "652", "13.2"],
    ["QDTrack", "62.9", "76.5", "179", "13.0", "49.0", "66.0", "161", "11.3"],
    ["JMDST (base paper)", "60.1", "73.5", "170", "26.6", "46.4", "62.4", "178", "18.6"],
    ["Ours (final)", "61.4", "80.3", "42", "66.1", "54.7", "68.3", "59", "33.5"],
  ];
  data.forEach((r, ri) => {
    const ours = ri === data.length - 1;
    rows.push(r.map((v, ci) => ({ text: v, options: { bold: ours, align: ci === 0 ? "left" : "center", valign: "middle", color: H.dk1, fill: { color: ours ? "F8E3A8" : (ri % 2 ? H.lt2 : H.lt1) } } })));
  });
  const c0 = 3.0, cw = (CW - c0) / 8;
  T("UAVDT", { x: RX + c0, y: 17.45, w: 4 * cw, h: 0.42, align: "center", bold: true, fontSize: 20, color: C.text2, valign: "middle" });
  T("VisDrone2019", { x: RX + c0 + 4 * cw, y: 17.45, w: 4 * cw, h: 0.42, align: "center", bold: true, fontSize: 20, color: C.text2, valign: "middle" });
  s.addTable(rows, { x: RX, y: 17.9, w: CW, colW: [c0, cw, cw, cw, cw, cw, cw, cw, cw], rowH: 0.5, fontSize: 18, border: { type: "solid", pt: 0.75, color: "CBD3D7" }, margin: [0.04, 0.1, 0.04, 0.1], objectName: "Comparison table" });
  T("Other rows are copied from the JMDST paper, whose test split is unpublished; ours is our own held-out split. The comparison is indicative, not like-for-like.", { x: RX, y: 22.0, w: CW, h: 0.75, fontSize: 18, color: C.text2, valign: "middle" });
}

// 7 Deployment
header(RX, 23.0, 7, "Deployment: detector on the ground");
{
  const y = 23.95, h = 1.05;
  box(RX, y, 1.9, h, "Camera 30 fps", C.background2, false, 18);
  box(RX + 2.4, y, 3.0, h, "Edge (UAV): tracker", C.accent1, false, 18);
  box(RX + 5.9, y, 1.9, h, "Radio link", C.background2, false, 18);
  box(RX + 8.3, y, 2.295, h, "Ground: YOLO", C.text1, true, 18);
  arrow(RX + 1.9, y + h / 2, RX + 2.4, y + h / 2);
  arrow(RX + 5.4, y + 0.33, RX + 5.9, y + 0.33); arrow(RX + 5.9, y + 0.72, RX + 5.4, y + 0.72);
  arrow(RX + 7.8, y + 0.33, RX + 8.3, y + 0.33); arrow(RX + 8.3, y + 0.72, RX + 7.8, y + 0.72);
  const cwid = (CW - 0.2) / 2;
  const lab = ["0%", "0.5%", "2%", "5%"];
  s.addChart(pres.charts.BAR, [
    { name: "No protection", labels: lab, values: [36.3, 25.1, 8.2, 2.6] },
    { name: "10% Reed-Solomon parity", labels: lab, values: [36.0, 36.6, 36.6, 35.5] },
  ], {
    ...chartBase(), x: RX, y: 25.2, w: cwid, h: 4.3, barDir: "col", barGrouping: "clustered", chartColors: [MUTED, H.accent1], barGapWidthPct: 60,
    title: "HOTA against packet loss (UAVDT)", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0",
    valAxisMinVal: 0, valAxisMaxVal: 45, valAxisMajorUnit: 15, objectName: "FEC chart",
  });
  const dl = ["10 ms", "50 ms", "100 ms"];
  s.addChart(pres.charts.LINE, [
    { name: "UAVDT async", labels: dl, values: [45.9, 41.3, 34.1] },
    { name: "UAVDT waiting", labels: dl, values: [39.5, 28.1, 0.0] },
    { name: "VisDrone async", labels: dl, values: [44.7, 39.1, 31.5] },
    { name: "VisDrone waiting", labels: dl, values: [33.9, 1.0, 0.0] },
  ], {
    ...chartBase(), x: RX + cwid + 0.2, y: 25.2, w: cwid, h: 4.3, chartColors: [UAV, "F4D080", VIS, "8FC4B7"], lineSize: 3, lineDataSymbolSize: 9,
    title: "HOTA against one-way link delay", valAxisMinVal: 0, valAxisMaxVal: 50, valAxisMajorUnit: 10, objectName: "Delay chart",
  });
}

// ================================================================== conclusion band
card(M, 29.9, PW - 2 * M, 2.15, C.text1);
T("Conclusion", { x: M + 0.4, y: 30.02, w: 12.6, h: 0.55, bold: true, fontSize: 28, color: C.accent1, fontFace: THEME.headFontFace, valign: "middle" });
T("On frames without a detector, the camera-compensated Kalman prediction is a better position estimate than the crop network. With it the system reaches HOTA 61.4 / 54.7 at 66 / 33 FPS. Error correction and asynchronous detection keep the split deployment working under packet loss and delay.",
  { x: M + 0.4, y: 30.6, w: 12.6, h: 1.35, fontSize: 20, color: C.background1 });
T("Next steps", { x: M + 13.6, y: 30.02, w: 7.8, h: 0.55, bold: true, fontSize: 28, color: C.accent1, fontFace: THEME.headFontFace, valign: "middle" });
T([
  { text: "Official splits: retrain, tune, test once", options: { bullet: true, breakLine: true } },
  { text: "Pedestrians (five-class VisDrone protocol)", options: { bullet: true, breakLine: true } },
  { text: "Embedded computer and a real radio link", options: { bullet: true } },
], { x: M + 13.6, y: 30.6, w: 7.8, h: 1.35, fontSize: 20, color: C.background1, paraSpaceAfter: 4 });

T("Base framework: J. She, Y. Liu, R. Zhou, N. Qi, \"Joint multi-target detection and single-target tracking framework for vehicles tracking based on UAV,\" Aerospace Science and Technology 171 (2026) 111625. Datasets: VisDrone2019-MOT, UAVDT.",
  { x: M, y: 32.2, w: PW - 2 * M, h: 0.7, fontSize: 16, color: C.text2, valign: "middle" });

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})().catch((e) => { console.error("BUILD FAILED:", e.message); process.exit(1); });
