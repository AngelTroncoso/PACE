export type PacePhase = 'plan' | 'analyze' | 'construct' | 'execute';

export type OptimizationMetric = 'recall' | 'f1' | 'pr_auc' | 'roc_auc';

export type ScalingMethod = 'standard' | 'minmax' | 'none';

export type ImbalanceStrategy = 'none' | 'class_weights' | 'smote';

export type ModelType = 'logistic' | 'random_forest' | 'xgboost';

export type RawCell = string | number | boolean | null | undefined;
export type RawRow = Record<string, RawCell>;

export interface ColumnStats {
  name: string;
  inferredType: 'numeric' | 'categorical';
  count: number;
  nullCount: number;
  nullPct: number;
  uniqueCount: number;
  mean?: number;
  median?: number;
  stdDev?: number;
  min?: number;
  max?: number;
  skewness?: number;
}

export interface DatasetState {
  sourceName: string;
  isDemo: boolean;
  rows: RawRow[];
  columns: string[];
  targetColumn: string;
  featureColumns: string[];
  stats: ColumnStats[];
}

export interface ClinicalContract {
  objectiveTitle: string;
  clinicalContext: string;
  falseNegativeCost: string;
  falsePositiveCost: string;
  optimizationMetric: OptimizationMetric;
}

export interface PreprocessingConfig {
  imputeMissing: boolean;
  scaling: ScalingMethod;
  logTransformSkewed: boolean;
  balancedClassWeights: boolean;
  imbalanceStrategy: ImbalanceStrategy;
  plattCalibration: boolean;
  enableCrossValidation: boolean;
}

export interface ModelHyperparams {
  logistic: {
    c: number;
    iterations: number;
  };
  randomForest: {
    nEstimators: number;
    maxDepth: number;
  };
  xgboost: {
    nEstimators: number;
    maxDepth: number;
    learningRate: number;
  };
}

export interface ConfusionMatrix {
  tp: number;
  fp: number;
  fn: number;
  tn: number;
}

export interface ThresholdMetrics {
  threshold: number;
  confusion: ConfusionMatrix;
  recall: number;
  precision: number;
  f1: number;
  specificity: number;
  accuracy: number;
  referralRate: number;
  totalTest: number;
}

export interface CurvePoint {
  x: number;
  y: number;
  threshold: number;
}

export interface CalibrationBin {
  binLabel: string;
  meanPredicted: number;
  observedPositiveRate: number;
  count: number;
}

export interface DecisionCurvePoint {
  threshold: number;
  modelNetBenefit: number;
  treatAllNetBenefit: number;
  treatNoneNetBenefit: number;
}

export interface FeatureImportanceItem {
  feature: string;
  importance: number; // 0 to 1 normalized
}

export interface LocalContribution {
  feature: string;
  rawValue: string;
  contribution: number; // positive increases risk, negative decreases risk
}

export interface LocalPredictionExplanation {
  probability: number;
  baseProbability: number;
  contributions: LocalContribution[];
}

export interface SubgroupMetricRow {
  groupDimension: string;
  subgroupName: string;
  total: number;
  positives: number;
  recall: number;
  precision: number;
  fn: number;
  fp: number;
  isDisparityAlert: boolean;
}

export interface CrossValidationSummary {
  folds: number;
  recallMean: number;
  recallStd: number;
  f1Mean: number;
  f1Std: number;
  rocAucMean: number;
  rocAucStd: number;
  prAucMean: number;
  prAucStd: number;
}

export interface OptimalThresholdSuggestion {
  key: 'f2' | 'youden' | 'capacity25';
  label: string;
  threshold: number;
  description: string;
}

export interface TrainedModelResult {
  id: string;
  runId: number;
  runLabel: string;
  modelType: ModelType;
  modelName: string;
  trainTimeMs: number;
  yTest: number[];
  yProb: number[];
  testRows: RawRow[];
  rocAuc: number;
  prAuc: number;
  brierScore: number;
  isCalibrated: boolean;
  defaultMetrics: ThresholdMetrics; // at 0.50
  rocCurve: CurvePoint[];
  prCurve: CurvePoint[];
  calibrationCurve: CalibrationBin[];
  decisionCurve: DecisionCurvePoint[];
  featureImportances: FeatureImportanceItem[];
  cvSummary?: CrossValidationSummary;
  explainRow: (row: RawRow) => LocalPredictionExplanation;
  hyperparamsSummary: string;
  preprocessingSummary: string;
}

export interface ExperimentRun {
  runId: number;
  label: string;
  timestamp: string;
  preprocessing: PreprocessingConfig;
  hyperparams: ModelHyperparams;
  trainCount: number;
  testCount: number;
  positiveTestCount: number;
  models: TrainedModelResult[];
}
