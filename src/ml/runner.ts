import type {
  ColumnStats,
  CrossValidationSummary,
  ExperimentRun,
  LocalContribution,
  LocalPredictionExplanation,
  ModelHyperparams,
  ModelType,
  PreprocessingConfig,
  RawRow,
  TrainedModelResult,
} from '../types/pace';
import { isCellNull } from './dataset';
import {
  applyPlattScaling,
  computeBrierScore,
  computeCalibrationCurve,
  computeDecisionCurve,
  computePrAuc,
  computePrCurve,
  computeRocAuc,
  computeRocCurve,
  evaluateAtThreshold,
  fitPlattScaling,
  type PlattParameters,
} from './metrics';
import {
  trainGradientBoosting,
  trainLogisticRegression,
  trainRandomForest,
  type TrainedModelArtifact,
} from './models';
import {
  fitTransformPipeline,
  stratifiedKFoldSplit,
  stratifiedTrainTestSplit,
  type PreparedDataset,
} from './preprocessing';

function meanAndStd(values: number[]): { mean: number; std: number } {
  if (values.length === 0) return { mean: 0, std: 0 };
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  const variance =
    values.length > 1
      ? values.reduce((a, b) => a + (b - mean) ** 2, 0) / (values.length - 1)
      : 0;
  return { mean, std: Math.sqrt(variance) };
}

function trainSingleModelByType(
  modelType: ModelType,
  prepared: PreparedDataset,
  hyperparams: ModelHyperparams,
  balancedClassWeights: boolean,
  seedOffset = 0
): TrainedModelArtifact {
  switch (modelType) {
    case 'logistic':
      return trainLogisticRegression(
        prepared.XTrain,
        prepared.yTrain,
        prepared.XTest,
        prepared.featureNames,
        {
          c: hyperparams.logistic.c,
          iterations: hyperparams.logistic.iterations,
          balancedClassWeights,
        }
      );
    case 'random_forest':
      return trainRandomForest(
        prepared.XTrain,
        prepared.yTrain,
        prepared.XTest,
        prepared.featureNames,
        {
          nEstimators: hyperparams.randomForest.nEstimators,
          maxDepth: hyperparams.randomForest.maxDepth,
          balancedClassWeights,
          seed: 100 + seedOffset,
        }
      );
    case 'xgboost':
      return trainGradientBoosting(
        prepared.XTrain,
        prepared.yTrain,
        prepared.XTest,
        prepared.featureNames,
        {
          nEstimators: hyperparams.xgboost.nEstimators,
          maxDepth: hyperparams.xgboost.maxDepth,
          learningRate: hyperparams.xgboost.learningRate,
          balancedClassWeights,
        }
      );
  }
}

function fitOutOfFoldPlatt(
  modelType: ModelType,
  trainRows: RawRow[],
  featureColumns: string[],
  targetColumn: string,
  columnStats: ColumnStats[],
  preprocessing: PreprocessingConfig,
  hyperparams: ModelHyperparams
): PlattParameters {
  const folds = stratifiedKFoldSplit(trainRows, targetColumn, 3, 77);
  const oofProbs: number[] = [];
  const oofTrue: number[] = [];
  const useClassWeights =
    preprocessing.imbalanceStrategy === 'class_weights' || preprocessing.balancedClassWeights;

  for (let f = 0; f < folds.length; f++) {
    const fold = folds[f];
    if (fold.trainRows.length === 0 || fold.testRows.length === 0) continue;
    const prep = fitTransformPipeline(
      fold.trainRows,
      fold.testRows,
      featureColumns,
      targetColumn,
      fold.positiveLabel,
      columnStats,
      preprocessing
    );
    const art = trainSingleModelByType(modelType, prep, hyperparams, useClassWeights, f);
    oofProbs.push(...art.yProb);
    oofTrue.push(...prep.yTest);
  }

  return fitPlattScaling(oofProbs, oofTrue);
}

export function runStratifiedKFoldCV(params: {
  modelType: ModelType;
  rows: RawRow[];
  featureColumns: string[];
  targetColumn: string;
  columnStats: ColumnStats[];
  preprocessing: PreprocessingConfig;
  hyperparams: ModelHyperparams;
  k?: number;
}): CrossValidationSummary {
  const k = params.k ?? 5;
  const folds = stratifiedKFoldSplit(params.rows, params.targetColumn, k, 42);
  const useClassWeights =
    params.preprocessing.imbalanceStrategy === 'class_weights' ||
    params.preprocessing.balancedClassWeights;

  const recalls: number[] = [];
  const f1s: number[] = [];
  const rocAucs: number[] = [];
  const prAucs: number[] = [];

  for (let f = 0; f < folds.length; f++) {
    const fold = folds[f];
    if (fold.trainRows.length === 0 || fold.testRows.length === 0) continue;
    const prep = fitTransformPipeline(
      fold.trainRows,
      fold.testRows,
      params.featureColumns,
      params.targetColumn,
      fold.positiveLabel,
      params.columnStats,
      params.preprocessing
    );
    const art = trainSingleModelByType(
      params.modelType,
      prep,
      params.hyperparams,
      useClassWeights,
      f
    );
    const ev = evaluateAtThreshold(prep.yTest, art.yProb, 0.5);
    const roc = computeRocCurve(prep.yTest, art.yProb);
    const pr = computePrCurve(prep.yTest, art.yProb);
    recalls.push(ev.recall);
    f1s.push(ev.f1);
    rocAucs.push(computeRocAuc(roc));
    prAucs.push(computePrAuc(pr));
  }

  const rStat = meanAndStd(recalls);
  const f1Stat = meanAndStd(f1s);
  const rocStat = meanAndStd(rocAucs);
  const prStat = meanAndStd(prAucs);

  return {
    folds: k,
    recallMean: rStat.mean,
    recallStd: rStat.std,
    f1Mean: f1Stat.mean,
    f1Std: f1Stat.std,
    rocAucMean: rocStat.mean,
    rocAucStd: rocStat.std,
    prAucMean: prStat.mean,
    prAucStd: prStat.std,
  };
}

function buildExplainRowFn(
  prepared: PreparedDataset,
  predictCalibrated: (vec: number[]) => number,
  featureColumns: string[],
  targetColumn: string
): (row: RawRow) => LocalPredictionExplanation {
  const activeCols = featureColumns.filter((c) => c !== targetColumn);

  // Map each original column to its encoded indices in prepared.featureNames
  const colToIndices = new Map<string, number[]>();
  for (const col of activeCols) {
    const indices: number[] = [];
    prepared.featureNames.forEach((fname, idx) => {
      if (fname === col || fname.startsWith(`${col}=`)) {
        indices.push(idx);
      }
    });
    colToIndices.set(col, indices);
  }

  const baseProbability = predictCalibrated(prepared.baselineVector);

  return (row: RawRow): LocalPredictionExplanation => {
    const vec = prepared.transformSingleRow(row);
    const probability = predictCalibrated(vec);

    // Local sensitivity / marginal attribution relative to cohort baseline
    const contributions: LocalContribution[] = activeCols.map((col) => {
      const idxs = colToIndices.get(col) ?? [];
      if (idxs.length === 0) {
        return {
          feature: col,
          rawValue: isCellNull(row[col]) ? 'NULL' : String(row[col]),
          contribution: 0,
        };
      }

      // Measure marginal change when turning this feature from baseline to patient's value,
      // averaged with turning this feature off from patient's full profile (2-point Shapley approximation)
      const vecFromBase = [...prepared.baselineVector];
      const vecDropFromPatient = [...vec];
      for (const j of idxs) {
        vecFromBase[j] = vec[j];
        vecDropFromPatient[j] = prepared.baselineVector[j];
      }
      const deltaAdd = predictCalibrated(vecFromBase) - baseProbability;
      const deltaDrop = probability - predictCalibrated(vecDropFromPatient);
      const avgContrib = 0.5 * (deltaAdd + deltaDrop);

      return {
        feature: col,
        rawValue: isCellNull(row[col]) ? 'NULL' : String(row[col]),
        contribution: avgContrib,
      };
    });

    contributions.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));

    return {
      probability,
      baseProbability,
      contributions,
    };
  };
}

export function runExperiment(params: {
  runId: number;
  label: string;
  rows: RawRow[];
  featureColumns: string[];
  targetColumn: string;
  columnStats: ColumnStats[];
  preprocessing: PreprocessingConfig;
  hyperparams: ModelHyperparams;
}): ExperimentRun {
  const {
    runId,
    label,
    rows,
    featureColumns,
    targetColumn,
    columnStats,
    preprocessing,
    hyperparams,
  } = params;

  const { trainRows, testRows, positiveLabel } = stratifiedTrainTestSplit(
    rows,
    targetColumn,
    0.2,
    42
  );

  const prepared = fitTransformPipeline(
    trainRows,
    testRows,
    featureColumns,
    targetColumn,
    positiveLabel,
    columnStats,
    preprocessing
  );

  const useClassWeights =
    preprocessing.imbalanceStrategy === 'class_weights' ||
    (preprocessing.imbalanceStrategy !== 'smote' && preprocessing.balancedClassWeights);

  const imbalanceLabel =
    preprocessing.imbalanceStrategy === 'smote'
      ? `SMOTE (+${prepared.smoteSyntheticCount})`
      : useClassWeights
        ? 'Pesos Balanceados'
        : 'Sin ponderar';

  const prepSummary = [
    preprocessing.imputeMissing ? 'Imputación Mediana/Moda' : 'Sin imputación',
    preprocessing.scaling === 'standard'
      ? 'StandardScaler'
      : preprocessing.scaling === 'minmax'
        ? 'MinMaxScaler'
        : 'Sin escalado',
    preprocessing.logTransformSkewed
      ? `log1p (${prepared.logTransformedFeatures.length} cols)`
      : 'Sin log1p',
    imbalanceLabel,
    preprocessing.plattCalibration ? 'Platt Calibrated' : 'Sin calibrar',
  ].join(' · ');

  const modelConfigs: Array<{
    type: ModelType;
    slug: string;
    name: string;
    hpSummary: string;
  }> = [
    {
      type: 'logistic',
      slug: 'logistic',
      name: 'Regresión Logística (L2)',
      hpSummary: `C=${hyperparams.logistic.c}, iter=${hyperparams.logistic.iterations}`,
    },
    {
      type: 'random_forest',
      slug: 'rf',
      name: 'Random Forest',
      hpSummary: `trees=${hyperparams.randomForest.nEstimators}, depth=${hyperparams.randomForest.maxDepth}`,
    },
    {
      type: 'xgboost',
      slug: 'xgb',
      name: 'XGBoost (Gradient Boosting)',
      hpSummary: `trees=${hyperparams.xgboost.nEstimators}, depth=${hyperparams.xgboost.maxDepth}, lr=${hyperparams.xgboost.learningRate}`,
    },
  ];

  const models: TrainedModelResult[] = modelConfigs.map((cfg) => {
    const t0 = performance.now();
    const artifact = trainSingleModelByType(
      cfg.type,
      prepared,
      hyperparams,
      useClassWeights,
      runId
    );

    let predictFn = artifact.predictVector;
    let yProb = artifact.yProb;

    if (preprocessing.plattCalibration) {
      const platt = fitOutOfFoldPlatt(
        cfg.type,
        trainRows,
        featureColumns,
        targetColumn,
        columnStats,
        preprocessing,
        hyperparams
      );
      predictFn = (vec: number[]) => applyPlattScaling(artifact.predictVector(vec), platt);
      yProb = artifact.yProb.map((p) => applyPlattScaling(p, platt));
    }

    const cvSummary = preprocessing.enableCrossValidation
      ? runStratifiedKFoldCV({
          modelType: cfg.type,
          rows,
          featureColumns,
          targetColumn,
          columnStats,
          preprocessing,
          hyperparams,
          k: 5,
        })
      : undefined;

    const dt = Math.max(1, Math.round(performance.now() - t0));
    const rocCurve = computeRocCurve(prepared.yTest, yProb);
    const prCurve = computePrCurve(prepared.yTest, yProb);

    return {
      id: `run-${runId}-${cfg.slug}`,
      runId,
      runLabel: label,
      modelType: cfg.type,
      modelName: cfg.name,
      trainTimeMs: dt,
      yTest: prepared.yTest,
      yProb,
      testRows,
      rocAuc: computeRocAuc(rocCurve),
      prAuc: computePrAuc(prCurve),
      brierScore: computeBrierScore(prepared.yTest, yProb),
      isCalibrated: preprocessing.plattCalibration,
      defaultMetrics: evaluateAtThreshold(prepared.yTest, yProb, 0.5),
      rocCurve,
      prCurve,
      calibrationCurve: computeCalibrationCurve(prepared.yTest, yProb, 8),
      decisionCurve: computeDecisionCurve(prepared.yTest, yProb),
      featureImportances: artifact.featureImportances,
      cvSummary,
      explainRow: buildExplainRowFn(prepared, predictFn, featureColumns, targetColumn),
      hyperparamsSummary: cfg.hpSummary,
      preprocessingSummary: prepSummary,
    };
  });

  return {
    runId,
    label,
    timestamp: new Date().toLocaleTimeString('es-ES', {
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    }),
    preprocessing: { ...preprocessing },
    hyperparams: {
      logistic: { ...hyperparams.logistic },
      randomForest: { ...hyperparams.randomForest },
      xgboost: { ...hyperparams.xgboost },
    },
    trainCount: prepared.XTrain.length,
    testCount: prepared.XTest.length,
    positiveTestCount: prepared.yTest.filter((y) => y === 1).length,
    models,
  };
}
