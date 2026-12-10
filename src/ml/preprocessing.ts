import type { ColumnStats, PreprocessingConfig, RawCell, RawRow } from '../types/pace';
import { createSeededRng, detectBinaryTargetInfo, isCellNull, toNumericOrNull } from './dataset';

export function parseBinaryTarget(val: RawCell, positiveLabel: string): number | null {
  if (isCellNull(val)) return null;
  const s = String(val).trim();
  return s === positiveLabel ? 1 : 0;
}

export function stratifiedTrainTestSplit(
  rows: RawRow[],
  targetColumn: string,
  testRatio = 0.2,
  seed = 42
): {
  trainRows: RawRow[];
  testRows: RawRow[];
  positiveLabel: string;
  negativeLabel: string;
} {
  const info = detectBinaryTargetInfo(rows, targetColumn);
  const posRows: RawRow[] = [];
  const negRows: RawRow[] = [];

  for (const row of rows) {
    const y = parseBinaryTarget(row[targetColumn], info.positiveLabel);
    if (y === 1) posRows.push(row);
    else if (y === 0) negRows.push(row);
  }

  const rng = createSeededRng(seed);
  const shuffle = <T>(arr: T[]): T[] => {
    const copy = [...arr];
    for (let i = copy.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [copy[i], copy[j]] = [copy[j], copy[i]];
    }
    return copy;
  };

  const shuffledPos = shuffle(posRows);
  const shuffledNeg = shuffle(negRows);

  const posTestCount = Math.max(1, Math.round(shuffledPos.length * testRatio));
  const negTestCount = Math.max(1, Math.round(shuffledNeg.length * testRatio));

  const testRows = shuffle([
    ...shuffledPos.slice(0, posTestCount),
    ...shuffledNeg.slice(0, negTestCount),
  ]);
  const trainRows = shuffle([
    ...shuffledPos.slice(posTestCount),
    ...shuffledNeg.slice(negTestCount),
  ]);

  return {
    trainRows,
    testRows,
    positiveLabel: info.positiveLabel,
    negativeLabel: info.negativeLabel,
  };
}

export function stratifiedKFoldSplit(
  rows: RawRow[],
  targetColumn: string,
  k = 5,
  seed = 42
): Array<{ trainRows: RawRow[]; testRows: RawRow[]; positiveLabel: string }> {
  const info = detectBinaryTargetInfo(rows, targetColumn);
  const posRows: RawRow[] = [];
  const negRows: RawRow[] = [];

  for (const row of rows) {
    const y = parseBinaryTarget(row[targetColumn], info.positiveLabel);
    if (y === 1) posRows.push(row);
    else if (y === 0) negRows.push(row);
  }

  const rng = createSeededRng(seed);
  const shuffle = <T>(arr: T[]): T[] => {
    const copy = [...arr];
    for (let i = copy.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [copy[i], copy[j]] = [copy[j], copy[i]];
    }
    return copy;
  };

  const sPos = shuffle(posRows);
  const sNeg = shuffle(negRows);

  const posFolds: RawRow[][] = Array.from({ length: k }, () => []);
  const negFolds: RawRow[][] = Array.from({ length: k }, () => []);

  sPos.forEach((row, idx) => posFolds[idx % k].push(row));
  sNeg.forEach((row, idx) => negFolds[idx % k].push(row));

  const folds: Array<{ trainRows: RawRow[]; testRows: RawRow[]; positiveLabel: string }> = [];
  for (let f = 0; f < k; f++) {
    const testRows = shuffle([...posFolds[f], ...negFolds[f]]);
    const trainRows: RawRow[] = [];
    for (let other = 0; other < k; other++) {
      if (other !== f) {
        trainRows.push(...posFolds[other], ...negFolds[other]);
      }
    }
    folds.push({
      trainRows: shuffle(trainRows),
      testRows,
      positiveLabel: info.positiveLabel,
    });
  }

  return folds;
}

export function applySmoteOversampling(
  XTrain: number[][],
  yTrain: number[],
  numNumericDims: number,
  seed = 42,
  kNeighbors = 5
): { X: number[][]; y: number[] } {
  const posIndices: number[] = [];
  const negIndices: number[] = [];
  for (let i = 0; i < yTrain.length; i++) {
    if (yTrain[i] === 1) posIndices.push(i);
    else negIndices.push(i);
  }

  if (posIndices.length < 3 || posIndices.length >= negIndices.length) {
    return { X: XTrain, y: yTrain };
  }

  const nSynthetic = negIndices.length - posIndices.length;
  const rng = createSeededRng(seed);
  const p = XTrain[0]?.length ?? 0;
  const kEff = Math.min(kNeighbors, posIndices.length - 1);

  // Precompute feature scales so Euclidean NN works fairly even when scaling === 'none'
  const scales = Array(p).fill(1);
  for (let j = 0; j < p; j++) {
    let minV = Infinity;
    let maxV = -Infinity;
    for (let i = 0; i < XTrain.length; i++) {
      const v = XTrain[i][j];
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
    scales[j] = maxV - minV > 1e-8 ? maxV - minV : 1;
  }

  // Compute k nearest minority neighbors for each minority sample
  const neighborsMap: number[][] = posIndices.map((idxA) => {
    const dists: Array<{ idx: number; dist: number }> = [];
    for (const idxB of posIndices) {
      if (idxB === idxA) continue;
      let d2 = 0;
      for (let j = 0; j < p; j++) {
        const diff = (XTrain[idxA][j] - XTrain[idxB][j]) / scales[j];
        d2 += diff * diff;
      }
      dists.push({ idx: idxB, dist: d2 });
    }
    dists.sort((a, b) => a.dist - b.dist);
    return dists.slice(0, kEff).map((d) => d.idx);
  });

  const synthX: number[][] = [];
  const synthY: number[] = [];

  for (let s = 0; s < nSynthetic; s++) {
    const basePosOffset = Math.floor(rng() * posIndices.length);
    const baseIdx = posIndices[basePosOffset];
    const nnPool = neighborsMap[basePosOffset];
    const nnIdx = nnPool[Math.floor(rng() * nnPool.length)];
    const alpha = rng();

    const sample = Array(p);
    for (let j = 0; j < p; j++) {
      if (j < numNumericDims) {
        sample[j] = XTrain[baseIdx][j] + alpha * (XTrain[nnIdx][j] - XTrain[baseIdx][j]);
      } else {
        // Categorical one-hot indicator: choose from base or neighbor
        sample[j] = alpha < 0.5 ? XTrain[baseIdx][j] : XTrain[nnIdx][j];
      }
    }
    synthX.push(sample);
    synthY.push(1);
  }

  return {
    X: [...XTrain, ...synthX],
    y: [...yTrain, ...synthY],
  };
}

export interface PreparedDataset {
  XTrain: number[][];
  yTrain: number[];
  XTest: number[][];
  yTest: number[];
  featureNames: string[];
  numNumericDims: number;
  logTransformedFeatures: string[];
  imputedColumnCount: number;
  smoteSyntheticCount: number;
  transformSingleRow: (row: RawRow) => number[];
  baselineVector: number[];
}

export function fitTransformPipeline(
  trainRows: RawRow[],
  testRows: RawRow[],
  featureColumns: string[],
  targetColumn: string,
  positiveLabel: string,
  columnStats: ColumnStats[],
  config: PreprocessingConfig
): PreparedDataset {
  const statsMap = new Map(columnStats.map((s) => [s.name, s]));

  const numericCols: string[] = [];
  const categoricalCols: string[] = [];

  for (const col of featureColumns) {
    if (col === targetColumn) continue;
    const st = statsMap.get(col);
    if (st?.inferredType === 'categorical') {
      categoricalCols.push(col);
    } else {
      numericCols.push(col);
    }
  }

  // 1. Fit medians on Train only for numeric columns
  const numericMedians = new Map<string, number>();
  const shouldLogTransform = new Set<string>();
  let imputedColumnCount = 0;

  for (const col of numericCols) {
    const vals: number[] = [];
    let hasNull = false;
    for (const r of trainRows) {
      const num = toNumericOrNull(r[col]);
      if (num === null) hasNull = true;
      else vals.push(num);
    }
    if (hasNull) imputedColumnCount++;

    vals.sort((a, b) => a - b);
    const median =
      vals.length === 0
        ? 0
        : vals.length % 2 === 1
          ? vals[(vals.length - 1) / 2]
          : (vals[vals.length / 2 - 1] + vals[vals.length / 2]) / 2;
    numericMedians.set(col, median);

    const st = statsMap.get(col);
    if (
      config.logTransformSkewed &&
      vals.length > 5 &&
      vals[0] >= 0 &&
      Math.abs(st?.skewness ?? 0) >= 0.75
    ) {
      shouldLogTransform.add(col);
    }
  }

  // 2. Fit modes and categories on Train only for categorical columns
  const catModes = new Map<string, string>();
  const catCategories = new Map<string, string[]>();

  for (const col of categoricalCols) {
    const freq = new Map<string, number>();
    let hasNull = false;
    for (const r of trainRows) {
      const v = r[col];
      if (isCellNull(v)) {
        hasNull = true;
      } else {
        const s = String(v).trim();
        freq.set(s, (freq.get(s) ?? 0) + 1);
      }
    }
    if (hasNull) imputedColumnCount++;

    const sortedCats = Array.from(freq.entries()).sort((a, b) => b[1] - a[1]);
    const mode = sortedCats[0]?.[0] ?? 'Desconocido';
    catModes.set(col, mode);
    catCategories.set(
      col,
      sortedCats.slice(0, 8).map((x) => x[0])
    );
  }

  const featureNames: string[] = [...numericCols];
  for (const col of categoricalCols) {
    const cats = catCategories.get(col) ?? [];
    for (const cat of cats) {
      featureNames.push(`${col}=${cat}`);
    }
  }

  const encodeRow = (row: RawRow): number[] => {
    const vec: number[] = [];

    for (const col of numericCols) {
      const rawNum = toNumericOrNull(row[col]);
      let val = rawNum !== null ? rawNum : config.imputeMissing ? (numericMedians.get(col) ?? 0) : 0;
      if (shouldLogTransform.has(col)) {
        val = Math.log1p(Math.max(0, val));
      }
      vec.push(val);
    }

    for (const col of categoricalCols) {
      const rawVal = row[col];
      const strVal = isCellNull(rawVal)
        ? config.imputeMissing
          ? (catModes.get(col) ?? 'Desconocido')
          : '__MISSING__'
        : String(rawVal).trim();
      const cats = catCategories.get(col) ?? [];
      for (const cat of cats) {
        vec.push(strVal === cat ? 1 : 0);
      }
    }

    return vec;
  };

  const rawXTrain = trainRows.map(encodeRow);
  const rawXTest = testRows.map(encodeRow);
  const yTrainRaw = trainRows.map((r) => parseBinaryTarget(r[targetColumn], positiveLabel) ?? 0);
  const yTest = testRows.map((r) => parseBinaryTarget(r[targetColumn], positiveLabel) ?? 0);

  // 3. Fit scaler ONLY on Train
  const numDims = numericCols.length;
  const totalDims = featureNames.length;
  const means = Array(totalDims).fill(0);
  const stds = Array(totalDims).fill(1);
  const mins = Array(totalDims).fill(0);
  const spans = Array(totalDims).fill(1);

  if (config.scaling !== 'none' && rawXTrain.length > 0) {
    for (let j = 0; j < numDims; j++) {
      let sum = 0;
      let minV = Infinity;
      let maxV = -Infinity;
      for (let i = 0; i < rawXTrain.length; i++) {
        const v = rawXTrain[i][j];
        sum += v;
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
      const mean = sum / rawXTrain.length;
      let varSum = 0;
      for (let i = 0; i < rawXTrain.length; i++) {
        varSum += (rawXTrain[i][j] - mean) ** 2;
      }
      const std = Math.sqrt(varSum / Math.max(1, rawXTrain.length));
      means[j] = mean;
      stds[j] = std > 1e-8 ? std : 1;
      mins[j] = minV;
      spans[j] = maxV - minV > 1e-8 ? maxV - minV : 1;
    }
  }

  const scaleVec = (rowVec: number[]): number[] => {
    if (config.scaling === 'none') return rowVec;
    return rowVec.map((val, j) => {
      if (j >= numDims) return val;
      if (config.scaling === 'standard') {
        return (val - means[j]) / stds[j];
      }
      return (val - mins[j]) / spans[j];
    });
  };

  const scaledXTrain = rawXTrain.map(scaleVec);
  const scaledXTest = rawXTest.map(scaleVec);

  // Baseline reference vector (feature means on scaled Train) for local explainability
  const baselineVector = Array(totalDims).fill(0);
  if (scaledXTrain.length > 0) {
    for (let j = 0; j < totalDims; j++) {
      let s = 0;
      for (let i = 0; i < scaledXTrain.length; i++) s += scaledXTrain[i][j];
      baselineVector[j] = s / scaledXTrain.length;
    }
  }

  // 4. Optional SMOTE strictly inside Train
  let XTrainFinal = scaledXTrain;
  let yTrainFinal = yTrainRaw;
  let smoteSyntheticCount = 0;

  if (config.imbalanceStrategy === 'smote') {
    const smoteRes = applySmoteOversampling(scaledXTrain, yTrainRaw, numDims, 42, 5);
    smoteSyntheticCount = smoteRes.X.length - scaledXTrain.length;
    XTrainFinal = smoteRes.X;
    yTrainFinal = smoteRes.y;
  }

  return {
    XTrain: XTrainFinal,
    yTrain: yTrainFinal,
    XTest: scaledXTest,
    yTest,
    featureNames,
    numNumericDims: numDims,
    logTransformedFeatures: Array.from(shouldLogTransform),
    imputedColumnCount,
    smoteSyntheticCount,
    transformSingleRow: (row: RawRow) => scaleVec(encodeRow(row)),
    baselineVector,
  };
}
