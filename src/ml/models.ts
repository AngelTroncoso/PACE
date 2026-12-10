import type { FeatureImportanceItem } from '../types/pace';
import { createSeededRng } from './dataset';

function sigmoid(z: number): number {
  if (z >= 0) return 1 / (1 + Math.exp(-Math.min(z, 30)));
  const ez = Math.exp(Math.max(z, -30));
  return ez / (1 + ez);
}

function normalizeImportances(raw: number[], featureNames: string[]): FeatureImportanceItem[] {
  const total = raw.reduce((a, b) => a + Math.abs(b), 0);
  const items = featureNames.map((feature, idx) => ({
    feature,
    importance: total > 1e-12 ? Math.abs(raw[idx]) / total : 1 / Math.max(1, featureNames.length),
  }));
  return items.sort((a, b) => b.importance - a.importance);
}

function computeStandardization(X: number[][]): { means: number[]; stds: number[] } {
  const n = X.length;
  const p = X[0]?.length ?? 0;
  const means = Array(p).fill(0);
  const stds = Array(p).fill(1);
  if (n === 0 || p === 0) return { means, stds };

  for (let j = 0; j < p; j++) {
    let s = 0;
    for (let i = 0; i < n; i++) s += X[i][j];
    means[j] = s / n;
    let v = 0;
    for (let i = 0; i < n; i++) v += (X[i][j] - means[j]) ** 2;
    const sd = Math.sqrt(v / n);
    stds[j] = sd > 1e-8 ? sd : 1;
  }
  return { means, stds };
}

export interface TrainedModelArtifact {
  yProb: number[];
  yTrainProb: number[];
  predictVector: (vec: number[]) => number;
  featureImportances: FeatureImportanceItem[];
}

export function trainLogisticRegression(
  XTrain: number[][],
  yTrain: number[],
  XTest: number[][],
  featureNames: string[],
  options: { c: number; iterations: number; balancedClassWeights: boolean }
): TrainedModelArtifact {
  const n = XTrain.length;
  const p = featureNames.length;
  if (n === 0 || p === 0) {
    return {
      yProb: XTest.map(() => 0.5),
      yTrainProb: XTrain.map(() => 0.5),
      predictVector: () => 0.5,
      featureImportances: [],
    };
  }

  const { means, stds } = computeStandardization(XTrain);
  const XsTrain = XTrain.map((row) => row.map((v, j) => (v - means[j]) / stds[j]));

  const posCount = yTrain.reduce((a, b) => a + (b === 1 ? 1 : 0), 0);
  const negCount = n - posCount;
  const wPos = options.balancedClassWeights && posCount > 0 ? n / (2 * posCount) : 1;
  const wNeg = options.balancedClassWeights && negCount > 0 ? n / (2 * negCount) : 1;

  const weights = Array(p).fill(0);
  let bias = Math.log((posCount + 1) / (negCount + 1));

  const regLambda = 1 / Math.max(0.01, options.c);
  const lr = 0.15;

  const mW = Array(p).fill(0);
  const vW = Array(p).fill(0);
  let mB = 0;
  let vB = 0;
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;

  for (let iter = 1; iter <= options.iterations; iter++) {
    const gradW = Array(p).fill(0);
    let gradB = 0;
    let totalW = 0;

    for (let i = 0; i < n; i++) {
      let z = bias;
      const row = XsTrain[i];
      for (let j = 0; j < p; j++) z += weights[j] * row[j];
      const pred = sigmoid(z);
      const sw = yTrain[i] === 1 ? wPos : wNeg;
      const err = (pred - yTrain[i]) * sw;
      gradB += err;
      for (let j = 0; j < p; j++) gradW[j] += err * row[j];
      totalW += sw;
    }

    const invN = 1 / Math.max(1, totalW);
    gradB *= invN;

    mB = beta1 * mB + (1 - beta1) * gradB;
    vB = beta2 * vB + (1 - beta2) * (gradB * gradB);
    const mBHat = mB / (1 - Math.pow(beta1, iter));
    const vBHat = vB / (1 - Math.pow(beta2, iter));
    bias -= (lr * mBHat) / (Math.sqrt(vBHat) + eps);

    for (let j = 0; j < p; j++) {
      const g = gradW[j] * invN + (regLambda / n) * weights[j];
      mW[j] = beta1 * mW[j] + (1 - beta1) * g;
      vW[j] = beta2 * vW[j] + (1 - beta2) * (g * g);
      const mHat = mW[j] / (1 - Math.pow(beta1, iter));
      const vHat = vW[j] / (1 - Math.pow(beta2, iter));
      weights[j] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
    }
  }

  const predictVector = (vec: number[]): number => {
    let z = bias;
    for (let j = 0; j < p; j++) {
      z += weights[j] * ((vec[j] - means[j]) / stds[j]);
    }
    return sigmoid(z);
  };

  return {
    yProb: XTest.map(predictVector),
    yTrainProb: XTrain.map(predictVector),
    predictVector,
    featureImportances: normalizeImportances(weights, featureNames),
  };
}

// ---------- CART Tree for Random Forest ----------

interface RfTreeNode {
  isLeaf: boolean;
  prob?: number;
  featureIdx?: number;
  threshold?: number;
  left?: RfTreeNode;
  right?: RfTreeNode;
}

function buildRfTree(
  X: number[][],
  y: number[],
  sampleWeights: number[],
  indices: number[],
  depth: number,
  maxDepth: number,
  maxFeatures: number,
  totalFeatures: number,
  rng: () => number,
  importances: number[]
): RfTreeNode {
  let wPos = 0;
  let wTotal = 0;
  for (let k = 0; k < indices.length; k++) {
    const idx = indices[k];
    const sw = sampleWeights[idx];
    wTotal += sw;
    if (y[idx] === 1) wPos += sw;
  }

  const prob = wTotal > 0 ? wPos / wTotal : 0.5;
  const parentGini = 1 - prob * prob - (1 - prob) * (1 - prob);

  if (depth >= maxDepth || indices.length < 8 || parentGini < 1e-6) {
    return { isLeaf: true, prob };
  }

  const featPool = Array.from({ length: totalFeatures }, (_, i) => i);
  for (let i = featPool.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [featPool[i], featPool[j]] = [featPool[j], featPool[i]];
  }
  const selectedFeats = featPool.slice(0, maxFeatures);

  let bestGain = 0;
  let bestFeature = -1;
  let bestThreshold = 0;
  const bestLeft: number[] = [];
  const bestRight: number[] = [];

  for (const fIdx of selectedFeats) {
    const vals = indices.map((idx) => X[idx][fIdx]).sort((a, b) => a - b);
    if (vals[0] === vals[vals.length - 1]) continue;

    const numCandidates = Math.min(12, vals.length - 1);
    const thresholds: number[] = [];
    for (let c = 1; c <= numCandidates; c++) {
      const pos = Math.floor((c / (numCandidates + 1)) * vals.length);
      const t = vals[pos];
      if (thresholds.length === 0 || t !== thresholds[thresholds.length - 1]) {
        thresholds.push(t);
      }
    }

    for (const thresh of thresholds) {
      let lPos = 0;
      let lTot = 0;
      let rPos = 0;
      let rTot = 0;

      for (let k = 0; k < indices.length; k++) {
        const idx = indices[k];
        const sw = sampleWeights[idx];
        if (X[idx][fIdx] <= thresh) {
          lTot += sw;
          if (y[idx] === 1) lPos += sw;
        } else {
          rTot += sw;
          if (y[idx] === 1) rPos += sw;
        }
      }

      if (lTot === 0 || rTot === 0) continue;
      const pL = lPos / lTot;
      const pR = rPos / rTot;
      const gL = 1 - pL * pL - (1 - pL) * (1 - pL);
      const gR = 1 - pR * pR - (1 - pR) * (1 - pR);
      const weightedGini = (lTot / wTotal) * gL + (rTot / wTotal) * gR;
      const gain = parentGini - weightedGini;

      if (gain > bestGain) {
        bestGain = gain;
        bestFeature = fIdx;
        bestThreshold = thresh;
      }
    }
  }

  if (bestFeature === -1 || bestGain <= 1e-6) {
    return { isLeaf: true, prob };
  }

  for (let k = 0; k < indices.length; k++) {
    const idx = indices[k];
    if (X[idx][bestFeature] <= bestThreshold) bestLeft.push(idx);
    else bestRight.push(idx);
  }

  if (bestLeft.length < 2 || bestRight.length < 2) {
    return { isLeaf: true, prob };
  }

  importances[bestFeature] += bestGain * wTotal;

  return {
    isLeaf: false,
    featureIdx: bestFeature,
    threshold: bestThreshold,
    left: buildRfTree(
      X,
      y,
      sampleWeights,
      bestLeft,
      depth + 1,
      maxDepth,
      maxFeatures,
      totalFeatures,
      rng,
      importances
    ),
    right: buildRfTree(
      X,
      y,
      sampleWeights,
      bestRight,
      depth + 1,
      maxDepth,
      maxFeatures,
      totalFeatures,
      rng,
      importances
    ),
  };
}

function predictRfTree(node: RfTreeNode, x: number[]): number {
  let curr = node;
  while (!curr.isLeaf) {
    if (x[curr.featureIdx!] <= curr.threshold!) {
      curr = curr.left!;
    } else {
      curr = curr.right!;
    }
  }
  return curr.prob ?? 0.5;
}

export function trainRandomForest(
  XTrain: number[][],
  yTrain: number[],
  XTest: number[][],
  featureNames: string[],
  options: { nEstimators: number; maxDepth: number; balancedClassWeights: boolean; seed?: number }
): TrainedModelArtifact {
  const n = XTrain.length;
  const p = featureNames.length;
  if (n === 0 || p === 0) {
    return {
      yProb: XTest.map(() => 0.5),
      yTrainProb: XTrain.map(() => 0.5),
      predictVector: () => 0.5,
      featureImportances: [],
    };
  }

  const rng = createSeededRng(options.seed ?? 101);
  const posCount = yTrain.reduce((a, b) => a + (b === 1 ? 1 : 0), 0);
  const negCount = n - posCount;
  const wPos = options.balancedClassWeights && posCount > 0 ? n / (2 * posCount) : 1;
  const wNeg = options.balancedClassWeights && negCount > 0 ? n / (2 * negCount) : 1;
  const sampleWeights = yTrain.map((y) => (y === 1 ? wPos : wNeg));

  const maxFeatures = Math.max(1, Math.round(Math.sqrt(p)));
  const importances = Array(p).fill(0);
  const trees: RfTreeNode[] = [];

  for (let t = 0; t < options.nEstimators; t++) {
    const bootIndices: number[] = Array.from({ length: n }, () => Math.floor(rng() * n));
    const tree = buildRfTree(
      XTrain,
      yTrain,
      sampleWeights,
      bootIndices,
      0,
      options.maxDepth,
      maxFeatures,
      p,
      rng,
      importances
    );
    trees.push(tree);
  }

  const predictVector = (vec: number[]): number => {
    let sum = 0;
    for (let t = 0; t < trees.length; t++) {
      sum += predictRfTree(trees[t], vec);
    }
    return sum / trees.length;
  };

  return {
    yProb: XTest.map(predictVector),
    yTrainProb: XTrain.map(predictVector),
    predictVector,
    featureImportances: normalizeImportances(importances, featureNames),
  };
}

// ---------- Second-Order Gradient Boosted Trees (XGBoost-style) ----------

interface XgbNode {
  isLeaf: boolean;
  leafWeight?: number;
  featureIdx?: number;
  threshold?: number;
  left?: XgbNode;
  right?: XgbNode;
}

function buildXgbTree(
  X: number[][],
  grad: number[],
  hess: number[],
  indices: number[],
  depth: number,
  maxDepth: number,
  regLambda: number,
  totalFeatures: number,
  importances: number[]
): XgbNode {
  let G = 0;
  let H = 0;
  for (let k = 0; k < indices.length; k++) {
    const idx = indices[k];
    G += grad[idx];
    H += hess[idx];
  }

  const leafWeight = -G / (H + regLambda);
  if (depth >= maxDepth || indices.length < 10) {
    return { isLeaf: true, leafWeight };
  }

  const parentScore = (G * G) / (H + regLambda);
  let bestGain = 0;
  let bestFeature = -1;
  let bestThreshold = 0;

  for (let fIdx = 0; fIdx < totalFeatures; fIdx++) {
    const vals = indices.map((idx) => X[idx][fIdx]).sort((a, b) => a - b);
    if (vals[0] === vals[vals.length - 1]) continue;

    const numCandidates = Math.min(14, vals.length - 1);
    const thresholds: number[] = [];
    for (let c = 1; c <= numCandidates; c++) {
      const pos = Math.floor((c / (numCandidates + 1)) * vals.length);
      const t = vals[pos];
      if (thresholds.length === 0 || t !== thresholds[thresholds.length - 1]) {
        thresholds.push(t);
      }
    }

    for (const thresh of thresholds) {
      let GL = 0;
      let HL = 0;
      let leftCount = 0;

      for (let k = 0; k < indices.length; k++) {
        const idx = indices[k];
        if (X[idx][fIdx] <= thresh) {
          GL += grad[idx];
          HL += hess[idx];
          leftCount++;
        }
      }

      const rightCount = indices.length - leftCount;
      if (leftCount < 3 || rightCount < 3) continue;

      const GR = G - GL;
      const HR = H - HL;
      const gain =
        0.5 *
        ((GL * GL) / (HL + regLambda) +
          (GR * GR) / (HR + regLambda) -
          parentScore);

      if (gain > bestGain) {
        bestGain = gain;
        bestFeature = fIdx;
        bestThreshold = thresh;
      }
    }
  }

  if (bestFeature === -1 || bestGain <= 1e-4) {
    return { isLeaf: true, leafWeight };
  }

  const leftIdx: number[] = [];
  const rightIdx: number[] = [];
  for (let k = 0; k < indices.length; k++) {
    const idx = indices[k];
    if (X[idx][bestFeature] <= bestThreshold) leftIdx.push(idx);
    else rightIdx.push(idx);
  }

  importances[bestFeature] += bestGain;

  return {
    isLeaf: false,
    featureIdx: bestFeature,
    threshold: bestThreshold,
    left: buildXgbTree(
      X,
      grad,
      hess,
      leftIdx,
      depth + 1,
      maxDepth,
      regLambda,
      totalFeatures,
      importances
    ),
    right: buildXgbTree(
      X,
      grad,
      hess,
      rightIdx,
      depth + 1,
      maxDepth,
      regLambda,
      totalFeatures,
      importances
    ),
  };
}

function predictXgbTree(node: XgbNode, x: number[]): number {
  let curr = node;
  while (!curr.isLeaf) {
    if (x[curr.featureIdx!] <= curr.threshold!) {
      curr = curr.left!;
    } else {
      curr = curr.right!;
    }
  }
  return curr.leafWeight ?? 0;
}

export function trainGradientBoosting(
  XTrain: number[][],
  yTrain: number[],
  XTest: number[][],
  featureNames: string[],
  options: {
    nEstimators: number;
    maxDepth: number;
    learningRate: number;
    balancedClassWeights: boolean;
  }
): TrainedModelArtifact {
  const n = XTrain.length;
  const p = featureNames.length;
  if (n === 0 || p === 0) {
    return {
      yProb: XTest.map(() => 0.5),
      yTrainProb: XTrain.map(() => 0.5),
      predictVector: () => 0.5,
      featureImportances: [],
    };
  }

  const posCount = yTrain.reduce((a, b) => a + (b === 1 ? 1 : 0), 0);
  const negCount = n - posCount;
  const scalePosWeight =
    options.balancedClassWeights && posCount > 0 ? negCount / posCount : 1;

  const basePosW = posCount * scalePosWeight;
  const baseProb = Math.min(0.95, Math.max(0.05, basePosW / Math.max(1e-6, basePosW + negCount)));
  const f0 = Math.log(baseProb / (1 - baseProb));

  const trainMargins = Array(n).fill(f0);
  const allIndices = Array.from({ length: n }, (_, i) => i);
  const importances = Array(p).fill(0);
  const trees: XgbNode[] = [];
  const regLambda = 1.2;

  for (let m = 0; m < options.nEstimators; m++) {
    const grad = Array(n);
    const hess = Array(n);
    for (let i = 0; i < n; i++) {
      const prob = sigmoid(trainMargins[i]);
      const sw = yTrain[i] === 1 ? scalePosWeight : 1;
      grad[i] = (prob - yTrain[i]) * sw;
      hess[i] = Math.max(1e-4, prob * (1 - prob) * sw);
    }

    const tree = buildXgbTree(
      XTrain,
      grad,
      hess,
      allIndices,
      0,
      options.maxDepth,
      regLambda,
      p,
      importances
    );
    trees.push(tree);

    for (let i = 0; i < n; i++) {
      trainMargins[i] += options.learningRate * predictXgbTree(tree, XTrain[i]);
    }
  }

  const predictVector = (vec: number[]): number => {
    let margin = f0;
    for (let m = 0; m < trees.length; m++) {
      margin += options.learningRate * predictXgbTree(trees[m], vec);
    }
    return sigmoid(margin);
  };

  return {
    yProb: XTest.map(predictVector),
    yTrainProb: XTrain.map(predictVector),
    predictVector,
    featureImportances: normalizeImportances(importances, featureNames),
  };
}
