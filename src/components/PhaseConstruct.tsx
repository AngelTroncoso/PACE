import { useState } from 'react';
import { ArrowRight, Play, RotateCcw, SlidersHorizontal } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ClinicalVisualFrame } from './ClinicalVisualFrame';
import { getMetricScoreForModel } from '../ml/metrics';
import type {
  ExperimentRun,
  ImbalanceStrategy,
  ModelHyperparams,
  OptimizationMetric,
  PreprocessingConfig,
  ScalingMethod,
} from '../types/pace';

interface PhaseConstructProps {
  preprocessing: PreprocessingConfig;
  hyperparams: ModelHyperparams;
  experiments: ExperimentRun[];
  optimizationMetric: OptimizationMetric;
  isTraining: boolean;
  onChangePreprocessing: (patch: Partial<PreprocessingConfig>) => void;
  onChangeHyperparams: (patch: Partial<ModelHyperparams>) => void;
  onApplyPreset: (preset: 'baseline' | 'tuned') => void;
  onTrainExperiment: (label: string) => void;
  onNextPhase: () => void;
}

const METRIC_LABELS: Record<OptimizationMetric, string> = {
  recall: 'Recall (Sensibilidad)',
  f1: 'F1-Score',
  pr_auc: 'PR-AUC',
  roc_auc: 'ROC-AUC',
};

export function PhaseConstruct({
  preprocessing,
  hyperparams,
  experiments,
  optimizationMetric,
  isTraining,
  onChangePreprocessing,
  onChangeHyperparams,
  onApplyPreset,
  onTrainExperiment,
  onNextPhase,
}: PhaseConstructProps) {
  const nextRunNumber = experiments.length + 1;
  const [customRunName, setCustomRunName] = useState<string>('');

  const effectiveLabel =
    customRunName.trim() !== ''
      ? customRunName.trim()
      : nextRunNumber === 1
        ? 'Run #1 Baseline'
        : `Run #${nextRunNumber} Tuned`;

  const handleTrain = () => {
    onTrainExperiment(effectiveLabel);
    setCustomRunName('');
  };

  const comparisonChartData = experiments.map((run) => {
    const logM = run.models.find((m) => m.modelType === 'logistic');
    const rfM = run.models.find((m) => m.modelType === 'random_forest');
    const xgbM = run.models.find((m) => m.modelType === 'xgboost');
    return {
      runLabel: run.label,
      'Regresión Logística': logM
        ? Number((getMetricScoreForModel(logM, optimizationMetric) * 100).toFixed(1))
        : 0,
      'Random Forest': rfM
        ? Number((getMetricScoreForModel(rfM, optimizationMetric) * 100).toFixed(1))
        : 0,
      XGBoost: xgbM
        ? Number((getMetricScoreForModel(xgbM, optimizationMetric) * 100).toFixed(1))
        : 0,
    };
  });

  return (
    <div className="space-y-6 sm:space-y-8">
      {/* Intro Visual Split */}
      <section className="grid grid-cols-1 items-stretch overflow-hidden rounded-xl border border-slate-200 bg-white md:grid-cols-12">
        <div className="min-w-0 flex flex-col justify-between gap-4 p-4 sm:p-6 md:col-span-7 lg:col-span-8">
          <div className="max-w-3xl space-y-1.5">
            <p className="text-xs font-semibold tracking-wide text-sky-700">
              Fase 03 · Construcción, Feature Engineering e Hiperparámetros
            </p>
            <h1 className="text-xl font-bold tracking-tight text-slate-900 sm:text-2xl lg:text-3xl">
              Pipeline reproducible sin fuga de datos y laboratorio de modelos
            </h1>
            <p className="text-sm leading-relaxed text-slate-600 sm:text-base">
              Configura imputación, escalado, SMOTE o pesos balanceados, calibración Platt y
              validación cruzada estratificada 5-Fold sobre tus modelos supervisados.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 border-t border-slate-100 pt-3.5">
            <button
              type="button"
              onClick={() => onApplyPreset('baseline')}
              className="inline-flex min-h-[38px] items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Preset Baseline</span>
            </button>
            <button
              type="button"
              onClick={() => onApplyPreset('tuned')}
              className="inline-flex min-h-[38px] items-center gap-1.5 rounded-lg border border-emerald-300 bg-emerald-50 px-3 py-1.5 text-xs font-semibold text-emerald-800 hover:bg-emerald-100"
            >
              <SlidersHorizontal className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Preset Tuned Clínico</span>
            </button>
          </div>
        </div>

        <ClinicalVisualFrame
          src="/src/assets/images/visual_ml_ensemble_1796933519814.jpg"
          alt="Nodos de árboles de decisión en vidrio esmerilado y superficie probabilística azul y esmeralda"
          kicker="Laboratorio · Ensamble ML"
          caption="SMOTE 1:1, Platt Scaling y Validación 5-Fold"
          className="aspect-[16/10] max-h-[200px] border-t border-slate-200 md:aspect-auto md:max-h-none md:col-span-5 md:min-h-[185px] md:border-t-0 md:border-l lg:col-span-4"
        />
      </section>

      {/* Feature Engineering Pipeline + Hyperparameters */}
      <section className="grid grid-cols-1 gap-5 sm:gap-6 lg:grid-cols-12">
        {/* Feature Engineering Pipeline */}
        <div className="min-w-0 lg:col-span-5 rounded-xl border border-slate-200 bg-white p-4 sm:p-6 space-y-5">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Pipeline de Feature Engineering y Validación
            </h2>
            <p className="text-xs text-slate-500">
              Todas las transformaciones, SMOTE y calibración se ajustan estrictamente en Train para evitar fuga de datos.
            </p>
          </div>

          <div className="divide-y divide-slate-100">
            <label className="flex cursor-pointer items-start gap-3 py-3 first:pt-0">
              <input
                type="checkbox"
                checked={preprocessing.imputeMissing}
                onChange={(e) => onChangePreprocessing({ imputeMissing: e.target.checked })}
                className="mt-0.5 h-4 w-4 rounded border-slate-300 text-sky-700"
              />
              <div>
                <span className="block text-sm font-semibold text-slate-900">
                  Imputación automática de nulos
                </span>
                <span className="block text-xs text-slate-500">
                  Mediana en numéricas y moda en categóricas (aprendidas solo en Train).
                </span>
              </div>
            </label>

            <label className="flex cursor-pointer items-start gap-3 py-3">
              <input
                type="checkbox"
                checked={preprocessing.logTransformSkewed}
                onChange={(e) => onChangePreprocessing({ logTransformSkewed: e.target.checked })}
                className="mt-0.5 h-4 w-4 rounded border-slate-300 text-sky-700"
              />
              <div>
                <span className="block text-sm font-semibold text-slate-900">
                  Transformación log1p en variables sesgadas
                </span>
                <span className="block text-xs text-slate-500">
                  Aplica <code className="font-mono">log(1+x)</code> a predictores no negativos con |asimetria| ≥ 0.75.
                </span>
              </div>
            </label>

            <div className="py-3.5 space-y-2">
              <span className="block text-sm font-semibold text-slate-900">
                Manejo de Desbalanceo Clínico (solo en Train)
              </span>
              <div className="grid grid-cols-1 gap-1.5 rounded-lg bg-slate-100 p-1 min-[400px]:grid-cols-3">
                {(
                  [
                    { id: 'none', label: 'Sin ponderar' },
                    { id: 'class_weights', label: 'Class Weights' },
                    { id: 'smote', label: 'SMOTE (1:1)' },
                  ] as Array<{ id: ImbalanceStrategy; label: string }>
                ).map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() =>
                      onChangePreprocessing({
                        imbalanceStrategy: opt.id,
                        balancedClassWeights: opt.id === 'class_weights',
                      })
                    }
                    className={`min-h-[36px] rounded-md px-2 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                      preprocessing.imbalanceStrategy === opt.id
                        ? 'bg-white text-sky-800 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
              <p className="text-[11px] text-slate-500">
                SMOTE genera pacientes sintéticos de la clase minoritaria mediante k=5 vecinos cercanos exclusivamente dentro de Train.
              </p>
            </div>

            <div className="py-3.5 space-y-2">
              <span className="block text-sm font-semibold text-slate-900">
                Normalización / Escalado Numérico
              </span>
              <div className="grid grid-cols-1 gap-1.5 rounded-lg bg-slate-100 p-1 min-[400px]:grid-cols-3">
                {(
                  [
                    { id: 'standard', label: 'StandardScaler' },
                    { id: 'minmax', label: 'MinMaxScaler' },
                    { id: 'none', label: 'Sin escalar' },
                  ] as Array<{ id: ScalingMethod; label: string }>
                ).map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => onChangePreprocessing({ scaling: opt.id })}
                    className={`min-h-[36px] rounded-md px-2 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                      preprocessing.scaling === opt.id
                        ? 'bg-white text-sky-800 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <label className="flex cursor-pointer items-start gap-3 py-3">
              <input
                type="checkbox"
                checked={preprocessing.plattCalibration}
                onChange={(e) => onChangePreprocessing({ plattCalibration: e.target.checked })}
                className="mt-0.5 h-4 w-4 rounded border-slate-300 text-sky-700"
              />
              <div>
                <span className="block text-sm font-semibold text-slate-900">
                  Calibración de Probabilidades (Platt Scaling)
                </span>
                <span className="block text-xs text-slate-500">
                  Recalibra logits fuera de muestra para alinear la probabilidad predicha con el riesgo real (mejora Brier Score).
                </span>
              </div>
            </label>

            <label className="flex cursor-pointer items-start gap-3 pt-3">
              <input
                type="checkbox"
                checked={preprocessing.enableCrossValidation}
                onChange={(e) =>
                  onChangePreprocessing({ enableCrossValidation: e.target.checked })
                }
                className="mt-0.5 h-4 w-4 rounded border-slate-300 text-sky-700"
              />
              <div>
                <span className="block text-sm font-semibold text-slate-900">
                  Validación Cruzada Estratificada (5-Fold CV)
                </span>
                <span className="block text-xs text-slate-500">
                  Calcula media ± desviación estándar de ROC-AUC, PR-AUC y Recall en 5 particiones independientes.
                </span>
              </div>
            </label>
          </div>
        </div>

        {/* Hyperparameter Tuning Lab */}
        <div className="min-w-0 lg:col-span-7 rounded-xl border border-slate-200 bg-white p-4 sm:p-6 space-y-5">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Laboratorio de Ajuste de Hiperparámetros
            </h2>
            <p className="text-xs text-slate-500">
              Regula complejidad, regularización y tasa de aprendizaje para entrenar simultáneamente los 3 algoritmos.
            </p>
          </div>

          <div className="divide-y divide-slate-100">
            {/* Logistic Regression */}
            <div className="pb-4 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-slate-900">
                  1. Regresión Logística (Gradiente Descendente + L2)
                </h3>
                <span className="font-mono text-xs text-slate-500">
                  λ = {(1 / hyperparams.logistic.c).toFixed(2)}
                </span>
              </div>
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                <div>
                  <div className="flex justify-between text-xs text-slate-700 mb-1">
                    <label htmlFor="lr-c">Parámetro C (inversa L2)</label>
                    <span className="font-mono font-semibold">{hyperparams.logistic.c.toFixed(2)}</span>
                  </div>
                  <input
                    id="lr-c"
                    type="range"
                    min="0.05"
                    max="5"
                    step="0.05"
                    value={hyperparams.logistic.c}
                    onChange={(e) =>
                      onChangeHyperparams({
                        logistic: {
                          ...hyperparams.logistic,
                          c: Number(e.target.value),
                        },
                      })
                    }
                    className="w-full"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-xs text-slate-700 mb-1">
                    <label htmlFor="lr-iter">Iteraciones de optimización</label>
                    <span className="font-mono font-semibold">{hyperparams.logistic.iterations}</span>
                  </div>
                  <input
                    id="lr-iter"
                    type="range"
                    min="40"
                    max="300"
                    step="20"
                    value={hyperparams.logistic.iterations}
                    onChange={(e) =>
                      onChangeHyperparams({
                        logistic: {
                          ...hyperparams.logistic,
                          iterations: Number(e.target.value),
                        },
                      })
                    }
                    className="w-full"
                  />
                </div>
              </div>
            </div>

            {/* Random Forest */}
            <div className="py-4 space-y-3">
              <h3 className="text-sm font-semibold text-slate-900">
                2. Random Forest (Ensamble Bagging Gini)
              </h3>
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                <div>
                  <div className="flex justify-between text-xs text-slate-700 mb-1">
                    <label htmlFor="rf-trees">n_estimators (árboles)</label>
                    <span className="font-mono font-semibold">
                      {hyperparams.randomForest.nEstimators}
                    </span>
                  </div>
                  <input
                    id="rf-trees"
                    type="range"
                    min="10"
                    max="60"
                    step="5"
                    value={hyperparams.randomForest.nEstimators}
                    onChange={(e) =>
                      onChangeHyperparams({
                        randomForest: {
                          ...hyperparams.randomForest,
                          nEstimators: Number(e.target.value),
                        },
                      })
                    }
                    className="w-full"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-xs text-slate-700 mb-1">
                    <label htmlFor="rf-depth">max_depth (profundidad)</label>
                    <span className="font-mono font-semibold">
                      {hyperparams.randomForest.maxDepth}
                    </span>
                  </div>
                  <input
                    id="rf-depth"
                    type="range"
                    min="2"
                    max="10"
                    step="1"
                    value={hyperparams.randomForest.maxDepth}
                    onChange={(e) =>
                      onChangeHyperparams({
                        randomForest: {
                          ...hyperparams.randomForest,
                          maxDepth: Number(e.target.value),
                        },
                      })
                    }
                    className="w-full"
                  />
                </div>
              </div>
            </div>

            {/* XGBoost */}
            <div className="pt-4 space-y-3">
              <h3 className="text-sm font-semibold text-slate-900">
                3. XGBoost / Gradient Boosted Trees
              </h3>
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                <div>
                  <div className="flex justify-between text-xs text-slate-700 mb-1">
                    <label htmlFor="xgb-lr">learning_rate</label>
                    <span className="font-mono font-semibold">
                      {hyperparams.xgboost.learningRate.toFixed(2)}
                    </span>
                  </div>
                  <input
                    id="xgb-lr"
                    type="range"
                    min="0.02"
                    max="0.35"
                    step="0.02"
                    value={hyperparams.xgboost.learningRate}
                    onChange={(e) =>
                      onChangeHyperparams({
                        xgboost: {
                          ...hyperparams.xgboost,
                          learningRate: Number(e.target.value),
                        },
                      })
                    }
                    className="w-full"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-xs text-slate-700 mb-1">
                    <label htmlFor="xgb-depth">max_depth</label>
                    <span className="font-mono font-semibold">{hyperparams.xgboost.maxDepth}</span>
                  </div>
                  <input
                    id="xgb-depth"
                    type="range"
                    min="2"
                    max="7"
                    step="1"
                    value={hyperparams.xgboost.maxDepth}
                    onChange={(e) =>
                      onChangeHyperparams({
                        xgboost: {
                          ...hyperparams.xgboost,
                          maxDepth: Number(e.target.value),
                        },
                      })
                    }
                    className="w-full"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-xs text-slate-700 mb-1">
                    <label htmlFor="xgb-trees">n_estimators</label>
                    <span className="font-mono font-semibold">
                      {hyperparams.xgboost.nEstimators}
                    </span>
                  </div>
                  <input
                    id="xgb-trees"
                    type="range"
                    min="10"
                    max="70"
                    step="5"
                    value={hyperparams.xgboost.nEstimators}
                    onChange={(e) =>
                      onChangeHyperparams({
                        xgboost: {
                          ...hyperparams.xgboost,
                          nEstimators: Number(e.target.value),
                        },
                      })
                    }
                    className="w-full"
                  />
                </div>
              </div>
            </div>
          </div>

          {/* Train Action Bar */}
          <div className="flex flex-col gap-3 border-t border-slate-100 pt-4 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex-1">
              <label htmlFor="run-label-input" className="sr-only">
                Nombre del experimento
              </label>
              <input
                id="run-label-input"
                type="text"
                placeholder={`Nombre del experimento (ej. ${effectiveLabel})`}
                value={customRunName}
                onChange={(e) => setCustomRunName(e.target.value)}
                className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 placeholder:text-slate-400 focus:border-sky-600 focus:outline-none sm:text-sm"
              />
            </div>
            <button
              type="button"
              disabled={isTraining}
              onClick={handleTrain}
              className="inline-flex items-center justify-center gap-2 rounded-lg bg-emerald-600 px-5 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-emerald-700 disabled:bg-slate-400 whitespace-nowrap shrink-0"
            >
              <Play className="h-4 w-4" aria-hidden="true" />
              <span>{isTraining ? 'Entrenando modelos...' : 'Entrenar y Comparar Modelos'}</span>
            </button>
          </div>
        </div>
      </section>

      {/* Experiment History & Comparison Chart */}
      <section className="min-w-0 rounded-xl border border-slate-200 bg-white p-4 sm:p-6 space-y-5">
        <div className="flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Historial de Experimentos y Validación Cruzada 5-Fold
            </h2>
            <p className="text-xs text-slate-500">
              Métrica evaluada en el gráfico: <strong className="text-slate-800">{METRIC_LABELS[optimizationMetric]}</strong> sobre el conjunto Test estratificado (20%).
            </p>
          </div>
          {experiments.length > 0 && (
            <span className="font-mono text-xs text-slate-500">
              {experiments.length} {experiments.length === 1 ? 'experimento registrado' : 'experimentos registrados'}
            </span>
          )}
        </div>

        {experiments.length === 0 ? (
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-6 text-center text-sm text-slate-600">
            Aún no has ejecutado ningún entrenamiento. Ajusta el pipeline o haz clic en{' '}
            <strong className="text-slate-900">Entrenar y Comparar Modelos</strong> para registrar
            tu primer experimento (Run #1 Baseline).
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="min-w-0 lg:col-span-6 h-56 sm:h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={comparisonChartData}
                  margin={{ top: 10, right: 12, left: -10, bottom: 8 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                  <XAxis dataKey="runLabel" tick={{ fontSize: 11, fill: '#475569' }} />
                  <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11, fill: '#475569' }} />
                  <Tooltip formatter={(val: unknown) => [`${val}%`, '']} />
                  <Legend wrapperStyle={{ fontSize: '12px' }} />
                  <Bar dataKey="Regresión Logística" fill="#0284c7" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Random Forest" fill="#059669" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="XGBoost" fill="#0f766e" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="min-w-0 lg:col-span-6 overflow-x-auto rounded-lg border border-slate-200">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                    <th className="px-3 py-2 font-semibold">Experimento</th>
                    <th className="px-3 py-2 font-semibold">Train / Test</th>
                    <th className="px-3 py-2 font-semibold">5-Fold CV ROC-AUC</th>
                    <th className="px-3 py-2 font-semibold text-right">
                      Mejor {METRIC_LABELS[optimizationMetric].split(' ')[0]}
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white">
                  {experiments.map((run) => {
                    const bestScore = Math.max(
                      ...run.models.map((m) => getMetricScoreForModel(m, optimizationMetric))
                    );
                    const bestCvModel = run.models.reduce((acc, m) =>
                      (m.cvSummary?.rocAucMean ?? 0) > (acc.cvSummary?.rocAucMean ?? 0) ? m : acc
                    );
                    return (
                      <tr key={run.runId} className="hover:bg-slate-50/80">
                        <td className="px-3 py-2.5 font-medium text-slate-900">
                          <span>{run.label}</span>
                          <span className="block font-mono text-[11px] font-normal text-slate-400">
                            {run.timestamp} · {run.models[0]?.preprocessingSummary}
                          </span>
                        </td>
                        <td className="px-3 py-2.5 font-mono text-slate-600 whitespace-nowrap">
                          {run.trainCount} / {run.testCount}
                        </td>
                        <td className="px-3 py-2.5 font-mono text-sky-800 whitespace-nowrap">
                          {bestCvModel.cvSummary
                            ? `${bestCvModel.cvSummary.rocAucMean.toFixed(3)} ± ${bestCvModel.cvSummary.rocAucStd.toFixed(3)}`
                            : 'Desactivada'}
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono font-semibold text-emerald-700 whitespace-nowrap">
                          {(bestScore * 100).toFixed(1)}%
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </section>

      <div className="flex items-center justify-end border-t border-slate-200 pt-5">
        <button
          type="button"
          disabled={experiments.length === 0}
          onClick={onNextPhase}
          className="inline-flex min-h-[44px] w-full items-center justify-center gap-2 rounded-lg bg-sky-700 px-5 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-sky-800 disabled:cursor-not-allowed disabled:bg-slate-300 sm:w-auto"
        >
          <span>Continuar a Fase 4: Execute (Umbral y Decisión)</span>
          <ArrowRight className="h-4 w-4" aria-hidden="true" />
        </button>
      </div>
    </div>
  );
}
