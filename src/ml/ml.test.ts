import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import * as XLSX from 'xlsx';
import {
  computeCorrelationMatrix,
  computeDescriptiveStats,
  computeHistogramBins,
  detectBinaryTargetInfo,
  generateClinicalDemoDataset,
  parseSpreadsheetBuffer,
} from './dataset';
import {
  buildExecutiveMarkdown,
  buildTestPredictionsCsv,
  computeSubgroupAudit,
  evaluateAtThreshold,
  selectBestModel,
  suggestOptimalThresholds,
} from './metrics';
import {
  applySmoteOversampling,
  fitTransformPipeline,
  stratifiedTrainTestSplit,
} from './preprocessing';
import { runExperiment } from './runner';

test('generateClinicalDemoDataset creates 600 clinical rows with ~18% positive rate and skewness', () => {
  const { rows, columns } = generateClinicalDemoDataset(600, 202604);
  assert.equal(rows.length, 600);
  assert.equal(columns.includes('riesgo_abandono'), true);
  assert.equal(columns.includes('proteina_c_reactiva'), true);

  const targetInfo = detectBinaryTargetInfo(rows, 'riesgo_abandono');
  assert.equal(targetInfo.isValidBinary, true);
  assert.equal(targetInfo.positiveLabel, '1');
  assert.ok(
    targetInfo.positiveRate >= 0.14 && targetInfo.positiveRate <= 0.24,
    `Expected ~18% positive rate, got ${(targetInfo.positiveRate * 100).toFixed(1)}%`
  );

  const stats = computeDescriptiveStats(rows, columns);
  const crp = stats.find((s) => s.name === 'proteina_c_reactiva');
  assert.ok(crp && (crp.skewness ?? 0) > 1.0, 'CRP should be strongly right-skewed');
  assert.ok(crp && crp.nullCount > 0, 'CRP should include realistic missing values');

  const rawHist = computeHistogramBins(rows, 'proteina_c_reactiva', false);
  const logHist = computeHistogramBins(rows, 'proteina_c_reactiva', true);
  assert.ok(
    Math.abs(logHist.skewness) < Math.abs(rawHist.skewness),
    'log1p transform should reduce skewness'
  );
});

test('parseSpreadsheetBuffer parses CSV and XLSX buffers cleanly', () => {
  const ws = XLSX.utils.json_to_sheet([
    { edad: 50, imc: 25.4, riesgo: 0 },
    { edad: 72, imc: 33.1, riesgo: 1 },
  ]);
  const wb = XLSX.utils.book_new();
  XLSX.utils.book_append_sheet(wb, ws, 'Patients');
  const buf = XLSX.write(wb, { type: 'array', bookType: 'xlsx' }) as ArrayBuffer;

  const parsed = parseSpreadsheetBuffer(buf, 'test.xlsx');
  assert.equal(parsed.rows.length, 2);
  assert.deepEqual(parsed.columns, ['edad', 'imc', 'riesgo']);
});

test('stratifiedTrainTestSplit preserves class proportions and SMOTE balances Train only', () => {
  const { rows, columns } = generateClinicalDemoDataset(600, 202604);
  const stats = computeDescriptiveStats(rows, columns);
  const { trainRows, testRows, positiveLabel } = stratifiedTrainTestSplit(
    rows,
    'riesgo_abandono',
    0.2,
    42
  );
  assert.equal(trainRows.length + testRows.length, 600);
  assert.equal(testRows.length, 120);

  const trainPosRate =
    trainRows.filter((r) => String(r.riesgo_abandono) === positiveLabel).length / trainRows.length;
  const testPosRate =
    testRows.filter((r) => String(r.riesgo_abandono) === positiveLabel).length / testRows.length;

  assert.ok(
    Math.abs(trainPosRate - testPosRate) < 0.02,
    `Train (${trainPosRate.toFixed(3)}) and Test (${testPosRate.toFixed(3)}) positive rates should match`
  );

  const smoteTest = applySmoteOversampling(
    [
      [0, 0, 1],
      [0.2, 0.1, 1],
      [0.4, 0.3, 0],
      [2, 2, 0],
      [2.5, 2.2, 0],
      [3, 3, 1],
      [3.1, 2.9, 0],
    ],
    [1, 1, 1, 0, 0, 0, 0],
    2
  );
  assert.equal(smoteTest.y.filter((y) => y === 1).length, 4);
  assert.equal(smoteTest.y.filter((y) => y === 0).length, 4);

  const prepared = fitTransformPipeline(
    trainRows,
    testRows,
    columns.filter((c) => c !== 'riesgo_abandono'),
    'riesgo_abandono',
    positiveLabel,
    stats,
    {
      imputeMissing: true,
      scaling: 'standard',
      logTransformSkewed: true,
      balancedClassWeights: false,
      imbalanceStrategy: 'smote',
      plattCalibration: false,
      enableCrossValidation: false,
    }
  );
  assert.ok(prepared.smoteSyntheticCount > 0, 'SMOTE should generate synthetic minority rows');
  assert.equal(
    prepared.yTrain.filter((y) => y === 1).length,
    prepared.yTrain.filter((y) => y === 0).length,
    'Train should be balanced 1:1 after SMOTE'
  );
  assert.equal(prepared.yTest.length, 120, 'Test size must remain untouched');
});

test('runExperiment computes 5-Fold CV, Platt calibration, Brier, DCA, optimal thresholds, local explainability, subgroup audit, and exports', () => {
  const { rows, columns } = generateClinicalDemoDataset(600, 202604);
  const stats = computeDescriptiveStats(rows, columns);
  const features = columns.filter((c) => c !== 'riesgo_abandono');

  const run = runExperiment({
    runId: 1,
    label: 'Run #1 Tuned + Calibrated',
    rows,
    featureColumns: features,
    targetColumn: 'riesgo_abandono',
    columnStats: stats,
    preprocessing: {
      imputeMissing: true,
      scaling: 'standard',
      logTransformSkewed: true,
      balancedClassWeights: true,
      imbalanceStrategy: 'class_weights',
      plattCalibration: true,
      enableCrossValidation: true,
    },
    hyperparams: {
      logistic: { c: 1.5, iterations: 140 },
      randomForest: { nEstimators: 20, maxDepth: 5 },
      xgboost: { nEstimators: 25, maxDepth: 3, learningRate: 0.12 },
    },
  });

  assert.equal(run.models.length, 3);
  for (const m of run.models) {
    assert.equal(m.yProb.length, run.testCount);
    assert.ok(m.yProb.every((p) => p >= 0 && p <= 1), `${m.modelName} probabilities must be in [0,1]`);
    assert.ok(m.rocAuc > 0.7, `Expected ${m.modelName} ROC-AUC > 0.70, got ${m.rocAuc.toFixed(3)}`);
    assert.ok(m.brierScore >= 0 && m.brierScore < 0.25, `Expected calibrated Brier < 0.25, got ${m.brierScore.toFixed(3)}`);
    assert.ok(m.calibrationCurve.length > 0, 'Calibration curve should have non-empty bins');
    assert.ok(m.decisionCurve.length > 5, 'Decision curve should have points');
    assert.ok(m.cvSummary && m.cvSummary.folds === 5, '5-Fold CV summary must be present');
    assert.ok(m.cvSummary!.rocAucMean > 0.7, '5-Fold CV ROC-AUC mean should exceed 0.70');

    // Optimal threshold suggestions
    const suggestions = suggestOptimalThresholds(m.yTest, m.yProb);
    assert.equal(suggestions.length, 3);
    const cap25 = suggestions.find((s) => s.key === 'capacity25')!;
    const capEval = evaluateAtThreshold(m.yTest, m.yProb, cap25.threshold);
    assert.ok(capEval.referralRate <= 0.251, 'Capacity threshold must keep referral rate <= 25%');

    // Local explainability
    const highRiskPatient = {
      edad: 74,
      imc: 34.5,
      proteina_c_reactiva: 24.0,
      biomarcador_inflamatorio: 65.0,
      dias_sin_control: 140,
      adherencia_previa: 35,
      comorbilidades: 'Cardiopatía',
    };
    const explanation = m.explainRow(highRiskPatient);
    assert.ok(explanation.probability > explanation.baseProbability, 'High risk patient should exceed baseline probability');
    assert.equal(explanation.contributions.length, features.length);
  }

  const best = selectBestModel(run.models, 'recall');
  assert.ok(best !== null);

  // Subgroup fairness audit
  const subgroups = computeSubgroupAudit(
    best!.testRows,
    best!.yTest,
    best!.yProb,
    0.35,
    stats,
    'riesgo_abandono'
  );
  assert.ok(subgroups.length >= 2, 'Should produce age and comorbidity subgroup metrics');

  // Exports
  const csv = buildTestPredictionsCsv(best!, 0.35);
  assert.ok(csv.includes('probabilidad_riesgo') && csv.split('\n').length === run.testCount + 1);
  const md = buildExecutiveMarkdown({
    datasetName: 'Demo',
    targetColumn: 'riesgo_abandono',
    model: best!,
    threshold: 0.35,
    reportText: 'Resumen de prueba',
  });
  assert.ok(md.includes('Reporte Clínico PACE') && md.includes('Brier'));

  const corr = computeCorrelationMatrix(
    rows,
    stats.filter((s) => s.inferredType === 'numeric').map((s) => s.name)
  );
  assert.equal(corr.matrix.length, corr.columns.length);
  assert.equal(corr.matrix[0][0], 1);
});

test('data/pacientes_triaje_pace.csv parses 40 patients with 27.5% positive rate and runs full ML pipeline cleanly', () => {
  const csvPath = path.resolve(process.cwd(), 'data', 'pacientes_triaje_pace.csv');
  const fileBuffer = fs.readFileSync(csvPath);
  const arrayBuffer = fileBuffer.buffer.slice(
    fileBuffer.byteOffset,
    fileBuffer.byteOffset + fileBuffer.byteLength
  );

  const { rows, columns } = parseSpreadsheetBuffer(arrayBuffer, 'pacientes_triaje_pace.csv');
  assert.equal(rows.length, 40);
  assert.equal(columns.includes('riesgo_abandono'), true);

  const targetInfo = detectBinaryTargetInfo(rows, 'riesgo_abandono');
  assert.equal(targetInfo.isValidBinary, true);
  assert.equal(targetInfo.positiveCount, 11);
  assert.equal(targetInfo.negativeCount, 29);
  assert.ok(Math.abs(targetInfo.positiveRate - 0.275) < 1e-6);

  const stats = computeDescriptiveStats(rows, columns);
  const crpStat = stats.find((s) => s.name === 'proteina_c_reactiva');
  const bioStat = stats.find((s) => s.name === 'biomarcador_inflamatorio');
  assert.equal(crpStat?.nullCount, 1);
  assert.equal(bioStat?.nullCount, 1);

  const features = columns.filter((c) => c !== 'riesgo_abandono');
  const run = runExperiment({
    runId: 1,
    label: 'Benchmark 40 Pacientes',
    rows,
    featureColumns: features,
    targetColumn: 'riesgo_abandono',
    columnStats: stats,
    preprocessing: {
      imputeMissing: true,
      scaling: 'standard',
      logTransformSkewed: true,
      balancedClassWeights: true,
      imbalanceStrategy: 'class_weights',
      plattCalibration: true,
      enableCrossValidation: true,
    },
    hyperparams: {
      logistic: { c: 1.0, iterations: 120 },
      randomForest: { nEstimators: 15, maxDepth: 4 },
      xgboost: { nEstimators: 20, maxDepth: 3, learningRate: 0.1 },
    },
  });

  assert.equal(run.models.length, 3);
  assert.equal(run.testCount, 8);
  for (const m of run.models) {
    assert.equal(m.yProb.length, 8);
    assert.ok(m.yProb.every((p) => Number.isFinite(p) && p >= 0 && p <= 1));
    assert.ok(Number.isFinite(m.rocAuc));
    assert.ok(Number.isFinite(m.prAuc));
    assert.ok(Number.isFinite(m.brierScore));
    assert.ok(m.cvSummary && Number.isFinite(m.cvSummary.rocAucMean));
  }
});
