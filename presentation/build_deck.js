// Builds the capstone presentation. Run with NODE_PATH pointing at this folder's node_modules:
//   node build_deck.js <skill dir> <report figures dir> <prepared images dir> <output .pptx>
const pptxgen = require("pptxgenjs");
const path = require("path");
const [SKILL, FIGS, PREP, OUT] = process.argv.slice(2);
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
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Multi-Vehicle Tracking from UAV Video";
pres.subject = "Capstone final evaluation";
const C = pres.SchemeColor;

const W = 13.33, M = 0.6, CW = W - 2 * M;
const FOOT = "UAV multi-vehicle tracking  |  Capstone 2026";

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: H.dk1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.9, w: 6.4, h: 2.3, fontSize: 40, bold: true, color: C.background1, align: "left", valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 4.4, w: 6.4, h: 1.2, fontSize: 18, color: C.background2, align: "left", valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "SECTION_DARK",
  background: { color: H.dk1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.9, y: 2.5, w: 11.5, h: 1.3, fontSize: 44, bold: true, color: C.background1, align: "left", valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.9, y: 4.0, w: 11.5, h: 1.0, fontSize: 20, color: C.accent1, align: "left", valign: "top", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.2, y: 6.95, w: 0.6, h: 0.3, fontSize: 10, color: H.accent5, align: "right" },
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: H.lt1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.4, w: CW, h: 0.9, fontSize: 34, bold: true, color: C.text1, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { text: { text: FOOT, options: { x: M, y: 6.95, w: 7, h: 0.3, fontSize: 10, color: C.accent5, align: "left", margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 6.95, w: 0.53, h: 0.3, fontSize: 10, color: H.accent5, align: "right" },
});

// ---------------------------------------------------------------- helpers
let uid = 0;
const nm = (s) => `${s} ${++uid}`;
function T(slide, text, o) {
  slide.addText(text, { isTextBox: true, margin: 0, fontSize: 16, color: C.text1, valign: "top", objectName: nm("Text"), ...o });
}
function card(slide, x, y, w, h, color) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: color || C.background2 }, objectName: nm("Card") });
}
function badge(slide, x, y, label, color, d) {
  d = d || 0.5;
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: color || C.accent1 }, objectName: nm("Badge") });
  T(slide, label, { x, y, w: d, h: d, align: "center", valign: "middle", bold: true, fontSize: 16, color: C.text1 });
}
function arrow(slide, x1, y1, x2, y2) {
  const o = { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1),
    line: { color: H.dk2, width: 1.75, endArrowType: "triangle" }, objectName: nm("Arrow") };
  if (x2 < x1) o.flipH = true;
  if (y2 < y1) o.flipV = true;
  slide.addShape(pres.shapes.LINE, o);
}
function box(slide, x, y, w, h, title, sub, fill, light) {
  card(slide, x, y, w, h, fill);
  const col = light ? C.background1 : C.text1;
  if (sub) {
    T(slide, title, { x: x + 0.15, y: y + 0.1, w: w - 0.3, h: 0.35, bold: true, fontSize: 15, color: col, align: "center", valign: "middle" });
    T(slide, sub, { x: x + 0.15, y: y + 0.45, w: w - 0.3, h: h - 0.55, fontSize: 14, color: col, align: "center", valign: "top" });
  } else {
    T(slide, title, { x: x + 0.15, y, w: w - 0.3, h, bold: true, fontSize: 15, color: col, align: "center", valign: "middle" });
  }
}
function stat(slide, x, y, w, h, big, label, sub, bigColor) {
  card(slide, x, y, w, h);
  T(slide, big, { x: x + 0.2, y: y + 0.15, w: w - 0.4, h: h * 0.5, fontSize: 40, bold: true, color: bigColor || C.accent2, align: "left", valign: "middle", fontFace: THEME.headFontFace });
  T(slide, label, { x: x + 0.2, y: y + 0.15 + h * 0.5, w: w - 0.4, h: 0.35, fontSize: 15, bold: true, align: "left" });
  if (sub) T(slide, sub, { x: x + 0.2, y: y + 0.5 + h * 0.5, w: w - 0.4, h: h * 0.5 - 0.6, fontSize: 12, color: C.text2, align: "left" });
}
const chartBase = () => ({
  catAxisLabelColor: H.dk2, valAxisLabelColor: H.dk2, catAxisLabelFontSize: 12, valAxisLabelFontSize: 12,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  valGridLine: { color: "D9DFE2", size: 0.75 }, catGridLine: { style: "none" },
  legendFontSize: 12, legendColor: H.dk2, dataLabelColor: H.dk1, dataLabelFontSize: 11,
  showTitle: true, titleFontSize: 14, titleColor: H.dk1,
});
function content(section, title, notes) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  s.addNotes(notes);
  return s;
}
const UAV = H.accent1, VIS = H.accent2, MUTED = "B4BEC4";

// ================================================================ 1 Title
pres.addSection({ title: "Introduction" });
{
  const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Introduction" });
  s.addImage({ path: path.join(PREP, "title_crop.jpg"), x: 7.6, y: 0, w: 5.73, h: 7.5, altText: "Aerial view of a road junction with tracked vehicles, each in a numbered box", objectName: "Title image" });
  s.addText("Multi-Vehicle Tracking from UAV Video", { placeholder: "title" });
  s.addText("Periodic detection, motion-predicted tracking frames, and an edge-ground deployment study", { placeholder: "body" });
  T(s, "Capstone project  |  Final evaluation, December 2026", { x: 0.7, y: 5.9, w: 6.4, h: 0.35, fontSize: 14, color: C.accent1 });
  T(s, "Team: add the five names here      Mentor: add name here", { x: 0.7, y: 6.3, w: 6.4, h: 0.35, fontSize: 14, color: C.background2 });
  s.addNotes("Introduce the team and the mentor. One sentence on the project: we built a system that detects vehicles in drone video and keeps the same identity number on each one over time. We then studied how it would behave on a real drone, where the detector may sit on a ground station behind a radio link. The picture on the right is real output from our system on a UAVDT sequence.");
}

// ================================================================ 2 Problem
{
  const s = content("Introduction", "Why tracking from a drone is hard",
    "Three difficulties. First, vehicles are small: across our data the median box is only 47 by 39 pixels. Second, the camera moves with the drone, so even a parked car slides across the image. Third, a drone cannot carry a desktop graphics card, so the on-board computer is weak. Every design choice later in the talk answers one of these three.");
  const items = [
    ["1", "Vehicles are small", "Median box in our data: 47 x 39 pixels"],
    ["2", "The camera moves", "A parked car can slide across the image faster than a driving one"],
    ["3", "The computer is weak", "No desktop graphics card on board"],
  ];
  items.forEach((it, i) => {
    const y = 1.7 + i * 1.6;
    card(s, M, y, 5.9, 1.35);
    badge(s, M + 0.25, y + 0.42, it[0]);
    T(s, it[1], { x: M + 1.0, y: y + 0.2, w: 4.7, h: 0.4, bold: true, fontSize: 20 });
    T(s, it[2], { x: M + 1.0, y: y + 0.65, w: 4.7, h: 0.6, fontSize: 14, color: C.text2 });
  });
  s.addImage({ path: path.join(FIGS, "qualitative_visdrone.jpg"), x: 6.9, y: 1.7, w: 5.83, h: 3.28, altText: "Street seen from a drone with small vehicles, each in a numbered tracking box", objectName: "VisDrone frame" });
  T(s, "Output of our system on a VisDrone sequence. Each box carries a track identity.", { x: 6.9, y: 5.1, w: 5.83, h: 0.6, fontSize: 12, color: C.text2 });
}

// ================================================================ 3 Idea
{
  const s = content("Introduction", "The idea we build on: detect every third frame",
    "Most trackers run the detector on every frame, and the detector is the expensive part. The JMDST framework by She and co-authors, published in 2026, runs it only on every third frame. On the two frames in between, a Kalman filter predicts where each vehicle should be and a small network called FELNet looks at a 64 by 64 crop around that position. We implemented this framework ourselves from the paper and used it as our starting point. We always cite it, and we describe our work as our own system built on it.");
  const n = 9, bw = 1.15, gap = 0.2, x0 = M + (CW - (n * bw + (n - 1) * gap)) / 2;
  for (let i = 0; i < n; i++) {
    const det = i % 3 === 0, x = x0 + i * (bw + gap);
    card(s, x, 1.75, bw, 1.15, det ? C.accent1 : C.background2);
    T(s, det ? "DETECT" : "TRACK", { x, y: 1.85, w: bw, h: 0.4, align: "center", valign: "middle", bold: true, fontSize: 14 });
    T(s, `frame ${i}`, { x, y: 2.3, w: bw, h: 0.4, align: "center", valign: "middle", fontSize: 12, color: det ? C.text1 : C.text2 });
  }
  card(s, M, 3.4, 5.9, 2.2);
  T(s, "Detection frame (1 in 3)", { x: M + 0.3, y: 3.6, w: 5.3, h: 0.4, bold: true, fontSize: 20 });
  T(s, "The YOLO detector finds every vehicle. Its boxes are matched to the existing tracks.", { x: M + 0.3, y: 4.1, w: 5.3, h: 1.3, fontSize: 16, color: C.text2 });
  card(s, M + 6.23, 3.4, 5.9, 2.2);
  T(s, "Tracking frame (2 in 3)", { x: M + 6.53, y: 3.6, w: 5.3, h: 0.4, bold: true, fontSize: 20 });
  T(s, "No detector. A Kalman filter predicts each vehicle's position, and a small network (FELNet) looks at a 64 x 64 crop around it.", { x: M + 6.53, y: 4.1, w: 5.3, h: 1.3, fontSize: 16, color: C.text2 });
  T(s, "Base framework: JMDST. She, Liu, Zhou, Qi, Aerospace Science and Technology 171 (2026) 111625.", { x: M, y: 6.0, w: CW, h: 0.4, fontSize: 12, color: C.text2 });
}

// ================================================================ 4 Pipeline
{
  const s = content("Introduction", "Our system: every frame takes one of two paths",
    "This is the processing of one frame in our final system. Every frame is first corrected for camera motion. Then one frame in three goes left, through the detector: predict, match by box overlap, update. The other two go right: predict, let FELNet check that the vehicle is still there, and keep the predicted box. Both paths end with the list of confirmed tracks, an identity and a box for each. The right-hand path is where our system differs most from the base framework, and we come back to it.");
  const cx = 4.35, bw = 3.5, bh = 0.72;
  box(s, cx - 2.5, 1.55, 5.0, bh, "Camera-motion compensation, every frame", null, C.text1, true);
  const lx = cx - 3.75, rx = cx + 0.25;
  T(s, "Detection branch", { x: lx, y: 2.5, w: bw, h: 0.3, align: "center", fontSize: 14, italic: true, color: C.text2 });
  T(s, "Tracking branch", { x: rx, y: 2.5, w: bw, h: 0.3, align: "center", fontSize: 14, italic: true, color: C.text2 });
  const ys = [2.9, 3.95, 5.0];
  [["YOLOv11m detector"], ["Predict, then match by box overlap"], ["Kalman update, start or delete tracks"]].forEach((t, i) => box(s, lx, ys[i], bw, bh, t[0], null, C.accent1));
  [["Kalman predict"], ["FELNet presence check on crops"], ["Keep the predicted box"]].forEach((t, i) => box(s, rx, ys[i], bw, bh, t[0], null, C.background2));
  box(s, cx - 2.0, 6.05, 4.0, bh, "Confirmed tracks: identity + box", null, C.text1, true);
  arrow(s, cx - 1.0, 1.55 + bh, lx + bw / 2 + 0.6, 2.5);
  arrow(s, cx + 1.0, 1.55 + bh, rx + bw / 2 - 0.6, 2.5);
  [0, 1].forEach((i) => { arrow(s, lx + bw / 2, ys[i] + bh, lx + bw / 2, ys[i + 1]); arrow(s, rx + bw / 2, ys[i] + bh, rx + bw / 2, ys[i + 1]); });
  arrow(s, lx + bw / 2 + 0.6, ys[2] + bh, cx - 1.0, 6.05);
  arrow(s, rx + bw / 2 - 0.6, ys[2] + bh, cx + 1.0, 6.05);
  stat(s, 9.0, 1.55, 3.73, 2.35, "1 in 3", "frames reach the detector", "Detection interval of 3, as in the base framework", C.accent1);
  stat(s, 9.0, 4.2, 3.73, 2.57, "66 / 33", "frames per second", "UAVDT / VisDrone test split, RTX 4070 Laptop GPU");
}

// ================================================================ 5 Contributions
{
  const s = content("Introduction", "What we added to the base framework",
    "These are our own contributions. Six changes to the tracker, each adopted only after it was measured against the same system without it. And three extensions for deployment, which the base paper does not cover at all. The rest of the talk goes through the most important ones. The sixth tracker change, using the predicted box on tracking frames, gave the largest single gain of the project.");
  T(s, "Six measured changes to the tracker", { x: M, y: 1.5, w: 7.9, h: 0.4, bold: true, fontSize: 18, color: C.text2 });
  const tr = [
    ["Stronger detector", "YOLOv11m with a lower learning rate"],
    ["IoU-only matching", "Appearance features made matching worse"],
    ["NSA Kalman update", "Confident detections are trusted more"],
    ["Camera-motion compensation", "ECC alignment of consecutive frames"],
    ["BYTE second round", "Weak detections can continue a track"],
    ["Predicted box on tracking frames", "Largest single gain"],
  ];
  tr.forEach((t, i) => {
    const x = M + (i % 2) * 4.05, y = 2.0 + Math.floor(i / 2) * 1.55;
    card(s, x, y, 3.85, 1.35);
    badge(s, x + 0.2, y + 0.2, String(i + 1), C.accent1, 0.42);
    T(s, t[0], { x: x + 0.78, y: y + 0.18, w: 2.95, h: 0.5, bold: true, fontSize: 15, valign: "middle" });
    T(s, t[1], { x: x + 0.2, y: y + 0.75, w: 3.5, h: 0.5, fontSize: 14, color: C.text2 });
  });
  T(s, "Three deployment extensions", { x: 8.9, y: 1.5, w: 3.83, h: 0.4, bold: true, fontSize: 18, color: C.text2 });
  const dp = [
    ["UAV-to-ground simulation", "Real UDP packets over a calibrated link model"],
    ["Forward error correction", "Reed-Solomon parity packets"],
    ["Asynchronous detection", "Keep tracking, then rewind and replay"],
  ];
  dp.forEach((t, i) => {
    const y = 2.0 + i * 1.55;
    card(s, 8.9, y, 3.83, 1.35, C.text1);
    T(s, t[0], { x: 9.1, y: y + 0.18, w: 3.45, h: 0.5, bold: true, fontSize: 15, color: C.accent1, valign: "middle" });
    T(s, t[1], { x: 9.1, y: y + 0.75, w: 3.45, h: 0.5, fontSize: 14, color: C.background1 });
  });
}

// ================================================================ 6 Detector
pres.addSection({ title: "Tracker" });
{
  const s = content("Tracker", "The detector mattered most",
    "Our first lesson: the detector matters more than the tracker. We moved from the smallest YOLO model to the medium one, the largest that trains on our 8 gigabyte graphics card. Then we found that at the default learning rate it overfitted within the first epochs, so we lowered the rate to 0.0025. Detector accuracy, mAP at IoU 0.5, went from 0.50 to 0.67. End to end, tracking HOTA on UAVDT validation rose from 38.7 to 44.3 before we changed anything in the tracker. We also found that the library's automatic optimiser setting silently ignores the learning rate you pass, which cost us a wasted training run.");
  s.addChart(pres.charts.BAR, [{ name: "mAP50", labels: ["YOLOv11n", "YOLOv11m", "YOLOv11m, low LR"], values: [0.498, 0.587, 0.669] }], {
    ...chartBase(), x: M, y: 1.55, w: 7.2, h: 5.1, barDir: "col", chartColors: [H.accent1], showLegend: false,
    title: "Detector accuracy on validation data (mAP at IoU 0.5)", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000",
    valAxisMinVal: 0, valAxisMaxVal: 0.8, valAxisMajorUnit: 0.2, valAxisLabelFormatCode: "0.0", barGapWidthPct: 80, objectName: "Detector chart",
  });
  stat(s, 8.2, 1.55, 4.53, 2.4, "38.7 to 44.3", "HOTA on UAVDT validation", "From the detector alone, before any tracker change");
  card(s, 8.2, 4.25, 4.53, 2.4);
  T(s, "What we changed", { x: 8.4, y: 4.4, w: 4.13, h: 0.4, bold: true, fontSize: 16 });
  T(s, [
    { text: "Nano model to medium model", options: { bullet: true, breakLine: true } },
    { text: "Learning rate lowered to 0.0025", options: { bullet: true, breakLine: true } },
    { text: "Stronger augmentation and early stopping", options: { bullet: true } },
  ], { x: 8.4, y: 4.85, w: 4.13, h: 1.7, fontSize: 14, color: C.text2, paraSpaceAfter: 6 });
}

// ================================================================ 7 Tracking core
{
  const s = content("Tracker", "Tracking core: predict, match, update",
    "Every track follows the same three steps. Predict: a Kalman filter with a constant-velocity model says where the vehicle should be now. Match: we build a cost for every track and detection pair, one minus their overlap, and the Hungarian algorithm finds the best overall pairing. Update: the filter blends its prediction with the matched detection, trusting whichever is more certain. On top of this standard core we added three known improvements, each measured on validation data. NSA scales the measurement noise by one minus the detection confidence. Camera-motion compensation aligns consecutive frames and moves all tracks accordingly; it helps most on VisDrone, where the camera moves more. BYTE gives weak detections a second chance to continue an existing track.");
  const steps = [
    ["Predict", "Kalman filter with a constant-velocity model: where should each vehicle be now?"],
    ["Match", "Cost = 1 - IoU between predicted boxes and detections; Hungarian algorithm picks the pairs"],
    ["Update", "Blend prediction and detection, weighted by how certain each one is"],
  ];
  const bw = 3.6, g = 0.67;
  steps.forEach((t, i) => {
    const x = M + i * (bw + g);
    card(s, x, 1.6, bw, 2.2, C.text1);
    T(s, t[0], { x: x + 0.25, y: 1.75, w: bw - 0.5, h: 0.5, bold: true, fontSize: 24, color: C.accent1, fontFace: THEME.headFontFace });
    T(s, t[1], { x: x + 0.25, y: 2.35, w: bw - 0.5, h: 1.35, fontSize: 15, color: C.background1 });
    if (i < 2) arrow(s, x + bw + 0.08, 2.7, x + bw + g - 0.08, 2.7);
  });
  T(s, "Three additions, each measured alone (validation HOTA gain, UAVDT / VisDrone)", { x: M, y: 4.15, w: CW, h: 0.4, bold: true, fontSize: 16, color: C.text2 });
  const adds = [
    ["+1.1 / +1.2", "NSA Kalman update", "Measurement noise scaled by (1 - confidence)"],
    ["+0.3 / +4.5", "Camera-motion compensation", "ECC alignment, rotation + shift"],
    ["+0.9 / +0.7", "BYTE second round", "Weak detections, confidence 0.1 to 0.55"],
  ];
  adds.forEach((a, i) => {
    const x = M + i * (bw + g);
    card(s, x, 4.65, bw, 2.05);
    T(s, a[0], { x: x + 0.25, y: 4.75, w: bw - 0.5, h: 0.65, bold: true, fontSize: 28, color: C.accent2, fontFace: THEME.headFontFace, valign: "middle" });
    T(s, a[1], { x: x + 0.25, y: 5.45, w: bw - 0.5, h: 0.35, bold: true, fontSize: 15 });
    T(s, a[2], { x: x + 0.25, y: 5.85, w: bw - 0.5, h: 0.7, fontSize: 13, color: C.text2 });
  });
}

// ================================================================ 8 Finding 1
{
  const s = content("Tracker", "Finding 1: box overlap beats appearance matching",
    "The base framework matches detections to tracks first by appearance, using a 16-number feature from FELNet, and only then by overlap. We measured both on the test split with our August configuration. Matching by overlap alone was better on both datasets: 7.2 HOTA higher on UAVDT and 3.3 on VisDrone, with less than half the identity switches. Our explanation is the input: a 64 by 64 crop of a tiny car, seen from above, does not contain enough detail to tell two similar cars apart. We tried to improve the features by rebalancing FELNet's training loss. The features did separate vehicles better, but matching still did not beat plain overlap, so the final system matches by overlap only.");
  s.addChart(pres.charts.BAR, [
    { name: "Appearance first (base)", labels: ["UAVDT", "VisDrone"], values: [40.6, 46.0] },
    { name: "Box overlap only (ours)", labels: ["UAVDT", "VisDrone"], values: [47.8, 49.3] },
  ], {
    ...chartBase(), x: M, y: 1.55, w: 7.2, h: 5.1, barDir: "col", barGrouping: "clustered", chartColors: [MUTED, H.accent1],
    title: "Test HOTA by matching method (August configuration)", showLegend: true, legendPos: "b", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0",
    valAxisMinVal: 0, valAxisMaxVal: 60, valAxisMajorUnit: 20, barGapWidthPct: 70, objectName: "Matching chart",
  });
  stat(s, 8.2, 1.55, 4.53, 2.4, "2258 to 637", "ID switches, UAVDT test", "VisDrone: 734 to 317");
  card(s, 8.2, 4.25, 4.53, 2.4);
  T(s, "Why", { x: 8.4, y: 4.4, w: 4.13, h: 0.4, bold: true, fontSize: 16 });
  T(s, "A 16-number feature from a 64 x 64 crop of a tiny vehicle cannot tell two similar cars apart. Overlap with a good motion prediction can.", { x: 8.4, y: 4.85, w: 4.13, h: 1.7, fontSize: 14, color: C.text2 });
}

// ================================================================ 9 Finding 2
{
  const s = content("Tracker", "Finding 2: the predicted box beats the crop network",
    "This is the most important result of the project. In the base framework, on a tracking frame, FELNet's refined box is fused into the Kalman filter. We traced every identity switch and found that most happened after a track had lost its vehicle, not because two vehicles were confused. So we added a switch with three modes to test what FELNet's box does to the motion state. Using the pure Kalman prediction instead, shown by the solid lines, is better at every detection interval, and the advantage grows as detections get sparser. The reason: over two frames a car moves almost in a straight line, so the prediction is very accurate after camera-motion compensation. FELNet's box is noisier, and each fused box disturbs the velocity estimate. FELNet now only decides whether a missed vehicle is still present. On the test split, identity switches on UAVDT fell from 637 to 42.");
  const lab = ["1", "2", "3", "4", "5", "6"];
  s.addChart(pres.charts.LINE, [
    { name: "VisDrone, predicted box (ours)", labels: lab, values: [60.6, 61.0, 59.9, 58.7, 57.4, 56.2] },
    { name: "VisDrone, FELNet box fused (base)", labels: lab, values: [60.6, 55.2, 51.8, 47.7, 46.1, 42.8] },
    { name: "UAVDT, predicted box (ours)", labels: lab, values: [51.2, 50.2, 49.6, 48.6, 47.5, 46.5] },
    { name: "UAVDT, FELNet box fused (base)", labels: lab, values: [51.2, 48.4, 46.6, 44.4, 42.9, 41.6] },
  ], {
    ...chartBase(), x: M, y: 1.55, w: 7.6, h: 5.1, chartColors: [VIS, "8FC4B7", UAV, "F4D080"], lineSize: 2.5, lineDataSymbolSize: 7,
    title: "Validation HOTA against detection interval", showLegend: true, legendPos: "b", showCatAxisTitle: true, catAxisTitle: "Detection interval (frames)", catAxisTitleFontSize: 12, catAxisTitleColor: H.dk2,
    valAxisMinVal: 40, valAxisMaxVal: 65, valAxisMajorUnit: 5, objectName: "Interval chart",
  });
  stat(s, 8.6, 1.55, 4.13, 2.4, "637 to 42", "ID switches, UAVDT test", "VisDrone: 317 to 59", C.accent1);
  card(s, 8.6, 4.25, 4.13, 2.4);
  T(s, "Why", { x: 8.8, y: 4.4, w: 3.73, h: 0.4, bold: true, fontSize: 16 });
  T(s, "Between detections a car moves almost in a straight line. FELNet's box is noisier than the prediction and disturbs the velocity estimate each time it is fused.", { x: 8.8, y: 4.85, w: 3.73, h: 1.7, fontSize: 14, color: C.text2 });
}

// ================================================================ 10 Steps
{
  const s = content("Tracker", "Each step, measured on validation data",
    "This chart is the whole development in one picture: HOTA on the validation split after each change we adopted. Every point is one change, switched on alone and compared with the system before it. The two biggest jumps are at the two ends, the detector at the start and the predicted box at the end. Camera-motion compensation shows up clearly on VisDrone. We never tuned on the test split: every setting was chosen here on validation, and the test split was used once, at the end. Ideas that failed are also on record in our project log.");
  const lab = ["Baseline", "+ YOLOv11m", "+ low LR", "+ NSA", "+ camera motion", "+ BYTE", "+ predicted box"];
  s.addChart(pres.charts.BAR, [
    { name: "VisDrone", labels: lab, values: [42.0, 43.5, 45.4, 46.6, 51.1, 51.8, 60.8] },
    { name: "UAVDT", labels: lab, values: [38.7, 41.5, 44.3, 45.4, 45.7, 46.6, 50.1] },
  ], {
    ...chartBase(), x: M, y: 1.55, w: 8.6, h: 5.1, chartColors: [VIS, UAV], barDir: "col", barGrouping: "clustered", barGapWidthPct: 60,
    title: "Validation HOTA after each adopted change", showLegend: true, legendPos: "b", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", dataLabelFontSize: 10,
    valAxisMinVal: 30, valAxisMaxVal: 65, valAxisMajorUnit: 5, objectName: "Progress chart",
  });
  stat(s, 9.5, 1.55, 3.23, 2.4, "+11.4", "HOTA on UAVDT", "38.7 to 50.1 on validation");
  stat(s, 9.5, 4.25, 3.23, 2.4, "+18.8", "HOTA on VisDrone", "42.0 to 60.8 on validation");
}

// ================================================================ 11 Final results
pres.addSection({ title: "Results" });
{
  const s = content("Results", "Final results on the held-out test split",
    "These are the final numbers, on test sequences the system never saw during training or tuning. We froze the configuration on validation data and ran the test split once, on the ninth of November. HOTA is our main metric because it balances finding the vehicles with keeping their identities. IDF1 measures identity only. The system runs at 66 frames per second on UAVDT and 33 on VisDrone, on a laptop graphics card. Results vary a lot between sequences: per-sequence MOTA on UAVDT ranges from 85 down to 20, so we do not read much into small differences.");
  const st = [["61.4 / 54.7", "HOTA"], ["80.3 / 68.3", "IDF1"], ["42 / 59", "ID switches"], ["66 / 33", "Frames per second"]];
  const bw = 2.88, g = 0.2;
  st.forEach((a, i) => {
    const x = M + i * (bw + g);
    card(s, x, 1.55, bw, 1.6);
    T(s, a[0], { x: x + 0.2, y: 1.65, w: bw - 0.4, h: 0.8, bold: true, fontSize: 30, color: C.accent2, fontFace: THEME.headFontFace, valign: "middle" });
    T(s, a[1], { x: x + 0.2, y: 2.5, w: bw - 0.4, h: 0.4, bold: true, fontSize: 15 });
  });
  T(s, "Each value: UAVDT / VisDrone2019. RTX 4070 Laptop GPU.", { x: M, y: 3.25, w: CW, h: 0.3, fontSize: 12, color: C.text2 });
  s.addImage({ path: path.join(FIGS, "qualitative_uavdt.jpg"), x: 1.0, y: 3.7, w: 5.69, h: 3.0, altText: "UAVDT junction with tracked vehicles in numbered boxes", objectName: "UAVDT frame" });
  s.addImage({ path: path.join(FIGS, "qualitative_visdrone.jpg"), x: 6.99, y: 3.7, w: 5.34, h: 3.0, altText: "VisDrone street with tracked vehicles in numbered boxes", objectName: "VisDrone frame" });
}

// ================================================================ 12 Comparison
{
  const s = content("Results", "Compared with published methods",
    "This table puts our result beside the numbers published in the base paper for itself and for five other trackers. We must be precise about what this shows. The other rows are copied from that paper; we did not run those trackers. And the paper never published which sequences it tested on, so our test split is not the same as theirs. With that caveat: on VisDrone our numbers are above every method in the table. On UAVDT we are above the published JMDST numbers on HOTA, IDF1 and identity switches, and slightly below on MOTA; QDTrack is still ahead on HOTA. Speed is also indicative, since our graphics card is newer. A like-for-like comparison needs the official splits, which is our first item of future work.");
  const hdr = (t) => ({ text: t, options: { bold: true, color: H.lt1, fill: { color: H.dk1 }, align: "center", valign: "middle" } });
  const rows = [[
    { text: "Method", options: { bold: true, color: H.lt1, fill: { color: H.dk1 }, align: "left", valign: "middle" } },
    hdr("HOTA"), hdr("IDF1"), hdr("ID sw."), hdr("FPS"), hdr("HOTA"), hdr("IDF1"), hdr("ID sw."), hdr("FPS"),
  ]];
  const data = [
    ["SORT", 37.0, 46.9, 161, 25.9, 38.4, 47.2, 944, 16.8],
    ["DeepSORT", 38.4, 48.3, 200, 15.8, 38.7, 47.9, 905, 12.2],
    ["ByteTrack", 39.2, 49.8, 165, 22.9, 41.5, 53.6, 457, 16.9],
    ["DiffusionTrack", 46.5, 62.3, 129, 9.6, 43.2, 55.0, 652, 13.2],
    ["QDTrack", 62.9, 76.5, 179, 13.0, 49.0, 66.0, 161, 11.3],
    ["JMDST (base paper)", 60.1, 73.5, 170, 26.6, 46.4, 62.4, 178, 18.6],
    ["Ours (final)", 61.4, 80.3, 42, 66.1, 54.7, 68.3, 59, 33.5],
  ];
  data.forEach((r, ri) => {
    const ours = ri === data.length - 1;
    rows.push(r.map((v, ci) => ({
      text: typeof v === "number" ? (Number.isInteger(v) && (ci === 3 || ci === 7) ? String(v) : v.toFixed(1)) : v,
      options: { bold: ours, align: ci === 0 ? "left" : "center", valign: "middle", color: H.dk1, fill: { color: ours ? "F8E3A8" : (ri % 2 ? H.lt2 : H.lt1) } },
    })));
  });
  T(s, "UAVDT", { x: M + 3.3, y: 1.45, w: 4.4, h: 0.35, align: "center", bold: true, fontSize: 16, color: C.text2 });
  T(s, "VisDrone2019", { x: M + 7.7, y: 1.45, w: 4.4, h: 0.35, align: "center", bold: true, fontSize: 16, color: C.text2 });
  s.addTable(rows, { x: M, y: 1.85, w: CW, colW: [3.33, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1], rowH: 0.47, fontSize: 15, border: { type: "solid", pt: 0.5, color: "CBD3D7" }, margin: [0.05, 0.1, 0.05, 0.1], objectName: "Comparison table" });
  card(s, M, 5.85, CW, 0.9);
  T(s, "Other rows are copied from the JMDST paper, whose test split is unpublished. Ours is our own held-out split, so this comparison is indicative, not like-for-like. FPS: ours on an RTX 4070 Laptop GPU, theirs on an RTX 3070.", { x: M + 0.25, y: 5.95, w: CW - 0.5, h: 0.7, fontSize: 13, color: C.text2, valign: "middle" });
}

// ================================================================ 13 Section
pres.addSection({ title: "Deployment" });
{
  const s = pres.addSlide({ masterName: "SECTION_DARK", sectionTitle: "Deployment" });
  s.addText("Deployment study", { placeholder: "title" });
  s.addText("Where should the detector run, and what does the network cost?", { placeholder: "body" });
  s.addNotes("So far the tracker ran on one computer, reading video from disk. A real drone is different. The camera does not wait, the on-board computer is small, and if the detector sits on a ground station, frames must cross a radio link that delays and loses data. The second half of our project studies this. It is entirely our own work; the base paper does not cover it.");
}

// ================================================================ 14 Split design
{
  const s = content("Deployment", "Tracker on the UAV, detector on the ground",
    "The detector is the heavy part and is needed on only one frame in three, so we put the whole tracker on the UAV and only the detector on the ground. In our simulation these are three separate programs exchanging real UDP packets, with a link emulator in between that applies delay, jitter, a bandwidth limit and packet loss. The camera delivers 30 frames per second whether the UAV is ready or not, and the UAV process is limited to a few CPU cores. Results on the right, with our August tracker: a UAV without a graphics card gains a lot from offloading, 37.5 against 20.4 HOTA on UAVDT with four cores. A UAV with a graphics card did better running the detector itself. Scoring is strict: each camera frame is compared with the newest result that was finished by then, so latency costs accuracy.");
  const y = 1.9, h = 1.5;
  box(s, M, y, 1.7, h, "Camera", "30 fps, does not wait", C.background2);
  box(s, M + 2.3, y, 2.6, h, "Edge: the UAV", "Tracker on a limited computer", C.accent1);
  box(s, M + 5.5, y, 1.9, h, "Link", "delay, rate, loss", C.background2);
  arrow(s, M + 1.7, y + h / 2, M + 2.3, y + h / 2);
  arrow(s, M + 4.9, y + 0.5, M + 5.5, y + 0.5);
  arrow(s, M + 5.5, y + 1.0, M + 4.9, y + 1.0);
  box(s, M + 8.0, y, 2.0, h, "Ground", "YOLOv11m detector", C.text1, true);
  arrow(s, M + 7.4, y + 0.5, M + 8.0, y + 0.5);
  arrow(s, M + 8.0, y + 1.0, M + 7.4, y + 1.0);
  T(s, "1 frame in 3 goes up as JPEG over UDP; boxes come back. If the reply is lost or late, the frame is handled by the tracking branch.", { x: M, y: 3.6, w: 10.0, h: 0.7, fontSize: 14, color: C.text2 });
  T(s, "Where should the detector run? Real-time HOTA, UAVDT / VisDrone (August tracker)", { x: M, y: 4.45, w: CW, h: 0.4, bold: true, fontSize: 16, color: C.text2 });
  const cmp = [
    ["UAV with a GPU", "39.7 / 33.0", "42.5 / 40.8", false],
    ["UAV with 4 CPU cores", "37.5 / 30.8", "20.4 / 18.9", true],
  ];
  cmp.forEach((c, i) => {
    const x = M + i * 6.17;
    card(s, x, 4.95, 5.96, 1.75);
    T(s, c[0], { x: x + 0.25, y: 5.05, w: 5.4, h: 0.4, bold: true, fontSize: 16 });
    T(s, c[1], { x: x + 0.25, y: 5.5, w: 2.7, h: 0.6, bold: true, fontSize: 26, color: c[3] ? C.accent2 : C.text2, fontFace: THEME.headFontFace, valign: "middle" });
    T(s, "detector on the ground", { x: x + 0.25, y: 6.15, w: 2.7, h: 0.4, fontSize: 13, color: C.text2 });
    T(s, c[2], { x: x + 3.0, y: 5.5, w: 2.7, h: 0.6, bold: true, fontSize: 26, color: c[3] ? C.text2 : C.accent2, fontFace: THEME.headFontFace, valign: "middle" });
    T(s, "detector on board", { x: x + 3.0, y: 6.15, w: 2.7, h: 0.4, fontSize: 13, color: C.text2 });
  });
  stat(s, 11.0, 1.7, 1.73, 1.9, "3", "programs", "real UDP, one clock", C.accent1);
}

// ================================================================ 15 Network cost
{
  const s = content("Deployment", "One lost packet loses the whole frame",
    "The surprise in the first experiments was how much the network costs. A detection frame is about 75 packets, sent over UDP with no retransmission, because a late answer is useless for live tracking. The frame is usable only if every packet arrives. With half a percent of packet loss, 0.995 to the power 75 is 69 percent, so almost a third of the frames are lost. Our measurements matched this formula. The chart shows the effect on tracking: half a percent of loss costs more accuracy than replacing the graphics card with four CPU cores. VisDrone suffers more because its frames are twice as large. Each lost reply also stalls the UAV for the whole 150 millisecond deadline.");
  card(s, M, 1.55, 4.6, 5.15, C.text1);
  T(s, "(1 - p)^n", { x: M + 0.3, y: 1.75, w: 4.0, h: 0.9, bold: true, fontSize: 40, color: C.accent1, fontFace: THEME.headFontFace, valign: "middle" });
  T(s, "Share of frames that arrive, for packet loss p and n packets per frame", { x: M + 0.3, y: 2.7, w: 4.0, h: 0.7, fontSize: 14, color: C.background2 });
  [["69%", "0.5% loss, 75 packets"], ["22%", "2% loss, 75 packets"], ["2%", "5% loss, 75 packets"]].forEach((r, i) => {
    const y = 3.6 + i * 0.98;
    T(s, r[0], { x: M + 0.3, y, w: 1.5, h: 0.8, bold: true, fontSize: 30, color: C.background1, fontFace: THEME.headFontFace, valign: "middle" });
    T(s, r[1], { x: M + 1.9, y, w: 2.5, h: 0.8, fontSize: 14, color: C.background2, valign: "middle" });
  });
  const lab = ["Base link", "20 Mbit/s uplink", "0.5% packet loss", "50 ms delay"];
  s.addChart(pres.charts.BAR, [
    { name: "UAVDT", labels: lab, values: [37.5, 35.6, 26.7, 25.6] },
    { name: "VisDrone", labels: lab, values: [30.8, 12.8, 10.1, 0.5] },
  ], {
    ...chartBase(), x: 5.5, y: 1.55, w: 7.23, h: 5.15, barDir: "col", barGrouping: "clustered", chartColors: [UAV, VIS],
    title: "Real-time HOTA, 4-core UAV, detector on the ground", showLegend: true, legendPos: "b", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0",
    valAxisMinVal: 0, valAxisMaxVal: 45, valAxisMajorUnit: 15, barGapWidthPct: 70, objectName: "Network chart",
  });
}

// ================================================================ 16 FEC
{
  const s = content("Deployment", "Forward error correction makes loss almost free",
    "Our first extension is forward error correction. For every frame we send extra parity packets, computed with a Reed-Solomon erasure code. If the frame has k data packets and m parity packets, any k of them are enough to rebuild it, whichever ones are lost. Nothing is sent again, so no time is lost. With 10 percent parity, random loss of up to 5 percent leaves accuracy within one point of the loss-free value, where without it the system collapses. The cost on a clean link is 0.3 HOTA and about 5 milliseconds. Bursty loss is harder, because a burst can remove more packets than the parity covers; 20 percent parity raises that case to 33.9. We wrote the code ourselves, about 200 lines, with arithmetic in the finite field GF 256.");
  const lab = ["No loss", "0.5%", "2%", "5%", "Bursty"];
  s.addChart(pres.charts.BAR, [
    { name: "No protection", labels: lab, values: [36.3, 25.1, 8.2, 2.6, 15.3] },
    { name: "10% Reed-Solomon parity", labels: lab, values: [36.0, 36.6, 36.6, 35.5, 31.5] },
  ], {
    ...chartBase(), x: M, y: 1.55, w: 7.6, h: 5.15, barDir: "col", barGrouping: "clustered", chartColors: [MUTED, H.accent1],
    title: "Real-time HOTA against packet loss (UAVDT, 4-core UAV)", showLegend: true, legendPos: "b", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0",
    valAxisMinVal: 0, valAxisMaxVal: 45, valAxisMajorUnit: 15, barGapWidthPct: 70, objectName: "FEC chart",
  });
  stat(s, 8.6, 1.55, 4.13, 2.4, "19% to 100%", "replies on time at 2% loss", "k data + m parity packets; any k rebuild the frame");
  card(s, 8.6, 4.25, 4.13, 2.45);
  T(s, "What it costs", { x: 8.8, y: 4.4, w: 3.73, h: 0.4, bold: true, fontSize: 16 });
  T(s, [
    { text: "10% more data on the link", options: { bullet: true, breakLine: true } },
    { text: "0.3 HOTA and about 5 ms on a clean link", options: { bullet: true, breakLine: true } },
    { text: "Bursty loss needs 20% parity (HOTA 33.9)", options: { bullet: true } },
  ], { x: 8.8, y: 4.85, w: 3.73, h: 1.75, fontSize: 14, color: C.text2, paraSpaceAfter: 6 });
}

// ================================================================ 17 Async
{
  const s = content("Deployment", "Asynchronous detection: do not wait for the reply",
    "Our second extension. In the simple design the UAV sends a frame and waits for the answer, processing nothing in the meantime. At 100 milliseconds of delay each way, no answer ever meets the deadline and the system tracks nothing: HOTA zero. In our asynchronous design the UAV sends the frame and keeps tracking. It saves a snapshot of the tracker and keeps a journal of the frames that follow. When the reply arrives, it rewinds to the snapshot, applies the detections to the frame they belong to, and replays the journal up to now. The idea of replaying cached frames comes from a 2015 system called Glimpse; our part is applying it to this tracker and one fix that made it work: the tracker's timing rules now follow the measured gap between detections instead of the nominal interval. With that, the system degrades gradually, and still reaches 34 HOTA at 100 milliseconds. One caution: the dashed lines also use our older tracker, so part of the gap at 10 milliseconds comes from the tracker change.");
  const steps = [
    ["1", "Send and keep tracking", "Save a snapshot; treat the frame as a tracking frame"],
    ["2", "Journal the frames", "Every later frame is recorded while the reply is in transit"],
    ["3", "Rewind, apply, replay", "Apply the detections to their own frame, then replay to the present"],
  ];
  steps.forEach((t, i) => {
    const y = 1.55 + i * 1.45;
    card(s, M, y, 4.9, 1.3);
    badge(s, M + 0.2, y + 0.4, t[0]);
    T(s, t[1], { x: M + 0.9, y: y + 0.15, w: 3.85, h: 0.4, bold: true, fontSize: 16 });
    T(s, t[2], { x: M + 0.9, y: y + 0.58, w: 3.85, h: 0.65, fontSize: 13, color: C.text2 });
  });
  T(s, "Key fix: the tracker's timing rules follow the measured gap between detections.", { x: M, y: 5.95, w: 4.9, h: 0.75, fontSize: 14, bold: true, color: C.accent3 });
  const lab = ["10 ms", "50 ms", "100 ms"];
  s.addChart(pres.charts.LINE, [
    { name: "UAVDT, asynchronous", labels: lab, values: [45.9, 41.3, 34.1] },
    { name: "UAVDT, waiting", labels: lab, values: [39.5, 28.1, 0.0] },
    { name: "VisDrone, asynchronous", labels: lab, values: [44.7, 39.1, 31.5] },
    { name: "VisDrone, waiting", labels: lab, values: [33.9, 1.0, 0.0] },
  ], {
    ...chartBase(), x: 5.8, y: 1.55, w: 6.93, h: 5.15, chartColors: [UAV, "F4D080", VIS, "8FC4B7"], lineSize: 2.5, lineDataSymbolSize: 7,
    title: "Real-time HOTA against one-way link delay (UAV with a GPU)", showLegend: true, legendPos: "b",
    valAxisMinVal: 0, valAxisMaxVal: 50, valAxisMajorUnit: 10, objectName: "Delay chart",
  });
}

// ================================================================ 18 Verification
pres.addSection({ title: "Wrap-up" });
{
  const s = content("Wrap-up", "How we know the numbers are right",
    "A result is only worth presenting if it can be trusted, so we held ourselves to a few rules. The code has 251 automated tests covering the tracker, the metrics, the network code and the data pipeline. The link emulator is checked against its own settings: delay, jitter, loss, burst length, throughput and buffer, 29 checks out of 29. Whenever we changed code for speed or tidiness, we required the tracking output to stay byte-identical to a saved reference. And the test split was used exactly once for the final configuration. We changed one thing at a time, and we kept the failed ideas on record with their numbers. Testing found real bugs that gave plausible but wrong numbers, for example a metric bug that made HOTA read 1.5 instead of 38.5.");
  const st = [
    ["251", "automated tests", "Tracker, metrics, network, data pipeline"],
    ["29 / 29", "link checks passed", "Delay, jitter, loss, bursts, throughput, buffer"],
    ["13 / 13", "byte-identical runs", "Split system over a perfect link equals the single-process tracker"],
    ["Once", "test split used", "After the configuration was frozen on validation data"],
  ];
  const bw = 2.88, g = 0.2;
  st.forEach((a, i) => stat(s, M + i * (bw + g), 1.55, bw, 3.0, a[0], a[1], a[2], i % 2 ? C.accent1 : C.accent2));
  card(s, M, 4.85, CW, 1.85, C.text1);
  T(s, "Our working rules", { x: M + 0.3, y: 5.0, w: 4, h: 0.4, bold: true, fontSize: 16, color: C.accent1 });
  T(s, [
    { text: "One change at a time, compared with the same system without it", options: { bullet: true, breakLine: true } },
    { text: "All settings chosen on validation data only", options: { bullet: true, breakLine: true } },
    { text: "Failed ideas kept on record with their numbers", options: { bullet: true } },
  ], { x: M + 0.3, y: 5.45, w: CW - 0.6, h: 1.15, fontSize: 14, color: C.background1, paraSpaceAfter: 4 });
}

// ================================================================ 19 Limitations
{
  const s = content("Wrap-up", "Limitations we state openly",
    "We want to state the limits of this work ourselves. One: our train, validation and test splits were drawn at random with a fixed seed, following the base paper's counts. They are not the official benchmark splits, and some official test sequences are in our training set, so the comparison with published numbers is indicative. Our own test split is clean. Two: we track vehicles only. Three: HOTA is our own implementation, unit-tested, but not yet cross-checked with the official TrackEval tool. Four: the deployment study is a simulation on one laptop, not a flight test. Five: the on-board baseline was measured only with our older tracker, so we do not claim that offloading beats on-board detection when a graphics card is available. Six: one module of the base paper, MSFP, is not implemented; its library could not be built on our machine, and it serves appearance matching, which our final system does not use.");
  const it = [
    ["Splits are not official", "Seeded random splits; comparison with published numbers is indicative"],
    ["Vehicles only", "Car, van, truck, bus. No pedestrians yet"],
    ["HOTA not cross-checked", "Our own implementation, unit-tested, not yet compared with TrackEval"],
    ["Simulation, not flight", "One laptop, a software link model, a CPU-limited process as the UAV"],
    ["On-board baseline is older", "Not repeated with the final tracker"],
    ["MSFP module not built", "About 1% in the base paper's ablation; serves appearance matching"],
  ];
  it.forEach((t, i) => {
    const x = M + (i % 3) * 4.11, y = 1.6 + Math.floor(i / 3) * 2.6;
    card(s, x, y, 3.91, 2.35);
    badge(s, x + 0.25, y + 0.25, String(i + 1), C.accent3, 0.45);
    T(s, t[0], { x: x + 0.25, y: y + 0.85, w: 3.4, h: 0.45, bold: true, fontSize: 17 });
    T(s, t[1], { x: x + 0.25, y: y + 1.33, w: 3.4, h: 0.9, fontSize: 14, color: C.text2 });
  });
}

// ================================================================ 20 Conclusion
{
  const s = content("Wrap-up", "Conclusion and next steps",
    "To conclude. We built a UAV vehicle tracker on the periodic-detection framework and improved it by measurement, one change at a time. The most effective change was also the simplest: on frames without a detector, keep the Kalman prediction. On our held-out test split the system reaches HOTA 61.4 and 54.7 at 66 and 33 frames per second. For deployment, we showed that an unprotected link is fragile, that 10 percent parity fixes random loss, and that asynchronous detection keeps the system working at delays where waiting fails completely. Next steps: retrain and evaluate on the official splits for a like-for-like comparison, add pedestrians, replace FELNet with a cheaper presence check, and test on a real embedded computer.");
  T(s, "What we showed", { x: M, y: 1.5, w: 6.4, h: 0.4, bold: true, fontSize: 18, color: C.text2 });
  const a = [
    ["The detector matters most", "38.7 to 44.3 HOTA before any tracker change"],
    ["Simpler was better", "Box overlap and plain prediction beat the learned components"],
    ["Timing dominates deployment", "Error correction and asynchronous detection keep the split design working"],
  ];
  a.forEach((t, i) => {
    const y = 2.0 + i * 1.57;
    card(s, M, y, 6.4, 1.4);
    badge(s, M + 0.25, y + 0.45, String(i + 1), C.accent2);
    T(s, t[0], { x: M + 1.0, y: y + 0.18, w: 5.2, h: 0.45, bold: true, fontSize: 18 });
    T(s, t[1], { x: M + 1.0, y: y + 0.68, w: 5.2, h: 0.6, fontSize: 14, color: C.text2 });
  });
  card(s, 7.4, 1.5, 5.33, 5.2, C.text1);
  T(s, "Next steps", { x: 7.7, y: 1.7, w: 4.7, h: 0.45, bold: true, fontSize: 20, color: C.accent1, fontFace: THEME.headFontFace });
  T(s, [
    { text: "Official splits: retrain, tune, test once", options: { bullet: true, breakLine: true } },
    { text: "Cross-check HOTA with TrackEval", options: { bullet: true, breakLine: true } },
    { text: "Pedestrians: the five-class VisDrone protocol", options: { bullet: true, breakLine: true } },
    { text: "A cheaper presence check in place of FELNet", options: { bullet: true, breakLine: true } },
    { text: "On-board baseline with the final tracker", options: { bullet: true, breakLine: true } },
    { text: "A real embedded computer and radio link", options: { bullet: true } },
  ], { x: 7.7, y: 2.3, w: 4.75, h: 4.2, fontSize: 16, color: C.background1, paraSpaceAfter: 12 });
}

// ================================================================ 21 Closing
{
  const s = pres.addSlide({ masterName: "SECTION_DARK", sectionTitle: "Wrap-up" });
  s.addText("Demonstration and questions", { placeholder: "title" });
  s.addText("Live: tests, tracker view, base against ours side by side, and the deployment comparison", { placeholder: "body" });
  s.addNotes("Move to the live demonstration. Start demo_package/final_demo.bat and follow demo_package/DEMO_SCRIPT.md: the 251 tests, the link calibration, the tracker view on two datasets, the side-by-side of the base mode against ours, and the deployment comparison under packet loss and delay. If anything fails live, press F in the menu to play the pre-rendered videos and show the saved table. Then take questions.");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})().catch((e) => { console.error("BUILD FAILED:", e.message); process.exit(1); });
