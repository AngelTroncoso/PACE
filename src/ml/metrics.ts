import type {
  CalibrationBin,
  ColumnStats,
  CurvePoint,
  DecisionCurvePoint,
  OptimizationMetric,
  OptimalThresholdSuggestion,
  RawRow,
  SubgroupMetricRow,
  ThresholdMetrics,
  TrainedModelResult,
} from '../types/pace';
import { isCellNull, toNumericOrNull } from './dataset';

export function evaluateAtThreshold(
  yTrue: number[],
  yProb: number[],
  threshold: number
): ThresholdMetrics {
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let tn = 0;

  for (let i = 0; i < yTrue.length; i++) {
    const actual = yTrue[i];
    const pred = yProb[i] >= threshold ? 1 : 0;
    if (actual === 1 && pred === 1) tp++;
    else if (actual === 0 && pred === 1) fp++;
    else if (actual === 1 && pred === 0) fn++;
    else tn++;
  }

  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const specificity = tn + fp > 0 ? tn / (tn + fp) : 0;
  const totalTest = yTrue.length;
  const accuracy = totalTest > 0 ? (tp + tn) / totalTest : 0;
  const referralRate = totalTest > 0 ? (tp + fp) / totalTest : 0;

  return {
    threshold,
    confusion: { tp, fp, fn, tn },
    recall,
    precision,
    f1,
    specificity,
    accuracy,
    referralRate,
    totalTest,
  };
}

export function computeRocCurve(yTrue: number[], yProb: number[]): CurvePoint[] {
  const thresholds = Array.from({ length: 101 }, (_, i) => Number((1 - i * 0.01).toFixed(2)));
  const points: CurvePoint[] = [];

  for (const t of thresholds) {
    const m = evaluateAtThreshold(yTrue, yProb, t);
    points.push({ x: 1 - m.specificity, y: m.recall, threshold: t });
  }

  points.sort((a, b) => (a.x !== b.x ? a.x - b.x : a.y - b.y));
  return points;
}

export function computeRocAuc(rocCurve: CurvePoint[]): number {
  let area = 0;
  for (let i = 1; i < rocCurve.length; i++) {
    const dx = rocCurve[i].x - rocCurve[i - 1].x;
    const avgY = (rocCurve[i].y + rocCurve[i - 1].y) / 2;
    area += dx * avgY;
  }
  return Math.max(0, Math.min(1, area));
}

export function computePrCurve(yTrue: number[], yProb: number[]): CurvePoint[] {
  const thresholds = Array.from({ length: 99 }, (_, i) => Number((0.99 - i * 0.01).toFixed(2)));
  const points: CurvePoint[] = [];

  for (const t of thresholds) {
    const m = evaluateAtThreshold(yTrue, yProb, t);
    const hasPred = m.confusion.tp + m.confusion.fp > 0;
    points.push({
      x: m.recall,
      y: hasPred ? m.precision : 1,
      threshold: t,
    });
  }

  points.sort((a, b) => (a.x !== b.x ? a.x - b.x : a.y - b.y));
  return points;
}

export function computePrAuc(prCurve: CurvePoint[]): number {
  let area = 0;
  for (let i = 1; i < prCurve.length; i++) {
    const dx = prCurve[i].x - prCurve[i - 1].x;
    const avgY = (prCurve[i].y + prCurve[i - 1].y) / 2;
    area += dx * avgY;
  }
  return Math.max(0, Math.min(1, area));
}

export function computeBrierScore(yTrue: number[], yProb: number[]): number {
  if (yTrue.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < yTrue.length; i++) {
    const diff = yProb[i] - yTrue[i];
    sum += diff * diff;
  }
  return sum / yTrue.length;
}

export function computeCalibrationCurve(
  yTrue: number[],
  yProb: number[],
  numBins = 8
): CalibrationBin[] {
  const bins: Array<{ sumP: number; sumY: number; count: number; start: number; end: number }> =
    Array.from({ length: numBins }, (_, i) => ({
      sumP: 0,
      sumY: 0,
      count: 0,
      start: i / numBins,
      end: (i + 1) / numBins,
    }));

  for (let i = 0; i < yTrue.length; i++) {
    const p = Math.min(0.9999, Math.max(0, yProb[i]));
    const idx = Math.min(numBins - 1, Math.floor(p * numBins));
    bins[idx].sumP += yProb[i];
    bins[idx].sumY += yTrue[i];
    bins[idx].count++;
  }

  return bins
    .filter((b) => b.count > 0)
    .map((b) => ({
      binLabel: `${Math.round(b.start * 100)}–${Math.round(b.end * 100)}%`,
      meanPredicted: Number((b.sumP / b.count).toFixed(3)),
      observedPositiveRate: Number((b.sumY / b.count).toFixed(3)),
      count: b.count,
    }));
}

export interface PlattParameters {
  a: number;
  b: number;
}

function sigmoidScalar(z: number): number {
  if (z >= 0) return 1 / (1 + Math.exp(-Math.min(z, 30)));
  const ez = Math.exp(Math.max(z, -30));
  return ez / (1 + ez);
}

function logitScalar(p: number): number {
  const clamped = Math.min(0.999, Math.max(0.001, p));
  return Math.log(clamped / (1 - clamped));
}

export function fitPlattScaling(rawProbs: number[], yTrue: number[]): PlattParameters {
  const n = rawProbs.length;
  if (n < 10) return { a: 1, b: 0 };

  const logits = rawProbs.map(logitScalar);
  let a = 1.0;
  let b = 0.0;
  const lr = 0.1;
  const reg = 0.01;

  for (let iter = 0; iter < 150; iter++) {
    let gradA = 0;
    let gradB = 0;
    for (let i = 0; i < n; i++) {
      const p = sigmoidScalar(a * logits[i] + b);
      const err = p - yTrue[i];
      gradA += err * logits[i];
      gradB += err;
    }
    a -= lr * (gradA / n + reg * (a - 1));
    b -= lr * (gradB / n);
  }

  return { a: Math.max(0.2, Math.min(4.0, a)), b };
}

export function applyPlattScaling(prob: number, params: PlattParameters): number {
  return sigmoidScalar(params.a * logitScalar(prob) + params.b);
}

export function computeDecisionCurve(yTrue: number[], yProb: number[]): DecisionCurvePoint[] {
  const n = yTrue.length;
  if (n === 0) return [];
  const totalPos = yTrue.reduce((a, b) => a + (b === 1 ? 1 : 0), 0);
  const prevalence = totalPos / n;

  const points: DecisionCurvePoint[] = [];
  for (let pt = 0.05; pt <= 0.751; pt += 0.05) {
    const t = Number(pt.toFixed(2));
    const odds = t / (1 - t);
    const ev = evaluateAtThreshold(yTrue, yProb, t);
    const modelNB = ev.confusion.tp / n - (ev.confusion.fp / n) * odds;
    const treatAllNB = prevalence - (1 - prevalence) * odds;

    points.push({
      threshold: t,
      modelNetBenefit: Number(modelNB.toFixed(4)),
      treatAllNetBenefit: Number(treatAllNB.toFixed(4)),
      treatNoneNetBenefit: 0,
    });
  }
  return points;
}

export function suggestOptimalThresholds(
  yTrue: number[],
  yProb: number[]
): OptimalThresholdSuggestion[] {
  let bestF2 = -1;
  let bestF2Thresh = 0.35;

  let bestYouden = -Infinity;
  let bestYoudenThresh = 0.5;

  let bestCapThresh = 0.5;
  let bestCapRecall = -1;

  for (let i = 5; i <= 95; i++) {
    const t = Number((i / 100).toFixed(2));
    const m = evaluateAtThreshold(yTrue, yProb, t);

    // F2-Score weights Recall 2x over Precision
    const f2Denom = 4 * m.precision + m.recall;
    const f2 = f2Denom > 0 ? (5 * m.precision * m.recall) / f2Denom : 0;
    if (f2 > bestF2) {
      bestF2 = f2;
      bestF2Thresh = t;
    }

    // Youden's J = Sensitivity + Specificity - 1
    const youden = m.recall + m.specificity - 1;
    if (youden > bestYouden) {
      bestYouden = youden;
      bestYoudenThresh = t;
    }

    // Capacity constraint: <= 25% of patients referred, maximizing Recall
    if (m.referralRate <= 0.25 && m.recall > bestCapRecall) {
      bestCapRecall = m.recall;
      bestCapThresh = t;
    }
  }

  return [
    {
      key: 'f2',
      label: `Óptimo F2 (${bestF2Thresh.toFixed(2)})`,
      threshold: bestF2Thresh,
      description: 'Maximiza F2-Score (pondera Recall 2× sobre Precisión)',
    },
    {
      key: 'youden',
      label: `Youden J (${bestYoudenThresh.toFixed(2)})`,
      threshold: bestYoudenThresh,
      description: 'Equilibrio óptimo Sensibilidad + Especificidad',
    },
    {
      key: 'capacity25',
      label: `Tope ≤25% (${bestCapThresh.toFixed(2)})`,
      threshold: bestCapThresh,
      description: 'Máximo Recall sin derivar más del 25% de pacientes',
    },
  ];
}

export function computeSubgroupAudit(
  testRows: RawRow[],
  yTrue: number[],
  yProb: number[],
  threshold: number,
  columnStats: ColumnStats[],
  targetColumn: string
): SubgroupMetricRow[] {
  if (testRows.length === 0) return [];
  const overall = evaluateAtThreshold(yTrue, yProb, threshold);
  const overallRecall = overall.recall;

  const results: SubgroupMetricRow[] = [];

  const evaluateBucket = (dimension: string, name: string, indices: number[]) => {
    if (indices.length === 0) return;
    const subY = indices.map((idx) => yTrue[idx]);
    const subP = indices.map((idx) => yProb[idx]);
    const positives = subY.filter((y) => y === 1).length;
    const ev = evaluateAtThreshold(subY, subP, threshold);
    const isDisparityAlert = positives >= 3 && ev.recall < overallRecall - 0.15;

    results.push({
      groupDimension: dimension,
      subgroupName: name,
      total: indices.length,
      positives,
      recall: ev.recall,
      precision: ev.precision,
      fn: ev.confusion.fn,
      fp: ev.confusion.fp,
      isDisparityAlert,
    });
  };

  // 1. Numeric age/primary feature split
  const ageCol = columnStats.find(
    (s) => s.inferredType === 'numeric' && s.name !== targetColumn && /edad|age/i.test(s.name)
  );
  const numericSplitCol =
    ageCol ??
    columnStats.find((s) => s.inferredType === 'numeric' && s.name !== targetColumn);

  if (numericSplitCol) {
    const cutoff = ageCol ? 60 : (numericSplitCol.median ?? 0);
    const lowIdx: number[] = [];
    const highIdx: number[] = [];
    testRows.forEach((row, idx) => {
      const val = toNumericOrNull(row[numericSplitCol.name]);
      if (val !== null) {
        if (val >= cutoff) highIdx.push(idx);
        else lowIdx.push(idx);
      }
    });
    const labelCutoff = Number.isInteger(cutoff) ? String(cutoff) : cutoff.toFixed(1);
    evaluateBucket(numericSplitCol.name, `< ${labelCutoff}`, lowIdx);
    evaluateBucket(numericSplitCol.name, `≥ ${labelCutoff}`, highIdx);
  }

  // 2. Categorical column groups (e.g. comorbilidades)
  const catCol = columnStats.find(
    (s) => s.inferredType === 'categorical' && s.name !== targetColumn
  );
  if (catCol) {
    const buckets = new Map<string, number[]>();
    testRows.forEach((row, idx) => {
      const raw = row[catCol.name];
      const key = isCellNull(raw) ? 'Sin dato' : String(raw).trim();
      const arr = buckets.get(key) ?? [];
      arr.push(idx);
      buckets.set(key, arr);
    });
    for (const [name, indices] of buckets.entries()) {
      if (indices.length >= 4) {
        evaluateBucket(catCol.name, name, indices);
      }
    }
  }

  return results;
}

export function buildTestPredictionsCsv(
  model: TrainedModelResult,
  threshold: number
): string {
  const rowKeys = model.testRows[0] ? Object.keys(model.testRows[0]) : [];
  const headers = [...rowKeys, 'probabilidad_riesgo', 'prediccion_umbral', 'estado_triaje'];
  const lines = [headers.join(',')];

  model.testRows.forEach((row, idx) => {
    const prob = model.yProb[idx] ?? 0;
    const actual = model.yTest[idx] ?? 0;
    const pred = prob >= threshold ? 1 : 0;
    const status =
      actual === 1 && pred === 1
        ? 'VP'
        : actual === 0 && pred === 1
          ? 'FP'
          : actual === 1 && pred === 0
            ? 'FN'
            : 'VN';
    const cells = rowKeys.map((k) => {
      const v = row[k];
      if (v === null || v === undefined) return '';
      const str = String(v);
      return str.includes(',') ? `"${str.replace(/"/g, '""')}"` : str;
    });
    cells.push(prob.toFixed(4), String(pred), status);
    lines.push(cells.join(','));
  });

  return lines.join('\n');
}

export function buildExecutiveMarkdown(params: {
  datasetName: string;
  targetColumn: string;
  model: TrainedModelResult;
  threshold: number;
  reportText: string | null;
}): string {
  const ev = evaluateAtThreshold(params.model.yTest, params.model.yProb, params.threshold);
  return [
    `# Reporte Clínico PACE — ${params.datasetName}`,
    ``,
    `- **Modelo evaluado:** ${params.model.modelName} (${params.model.runLabel})`,
    `- **Variable Objetivo:** \`${params.targetColumn}\``,
    `- **Umbral de Decisión Activo:** ${params.threshold.toFixed(2)}`,
    `- **Métricas en Test (n=${ev.totalTest}):** Recall ${(ev.recall * 100).toFixed(1)}% | Precision ${(ev.precision * 100).toFixed(1)}% | F1 ${(ev.f1 * 100).toFixed(1)}% | ROC-AUC ${params.model.rocAuc.toFixed(3)} | PR-AUC ${params.model.prAuc.toFixed(3)} | Brier ${params.model.brierScore.toFixed(3)}`,
    `- **Matriz de Confusión:** VP=${ev.confusion.tp}, FN=${ev.confusion.fn}, FP=${ev.confusion.fp}, VN=${ev.confusion.tn}`,
    ``,
    params.reportText ? `## Dictamen Ejecutivo\n\n${params.reportText}` : '',
  ]
    .filter(Boolean)
    .join('\n');
}

export function getMetricScoreForModel(
  model: TrainedModelResult,
  metric: OptimizationMetric
): number {
  switch (metric) {
    case 'recall':
      return model.defaultMetrics.recall;
    case 'f1':
      return model.defaultMetrics.f1;
    case 'pr_auc':
      return model.prAuc;
    case 'roc_auc':
      return model.rocAuc;
  }
}

export function selectBestModel(
  models: TrainedModelResult[],
  metric: OptimizationMetric
): TrainedModelResult | null {
  if (models.length === 0) return null;
  return models.reduce((best, curr) =>
    getMetricScoreForModel(curr, metric) > getMetricScoreForModel(best, metric) ? curr : best
  );
}
