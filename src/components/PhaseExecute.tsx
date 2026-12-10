import { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  Award,
  Check,
  Copy,
  Download,
  FileText,
  Loader2,
  Printer,
  Sparkles,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ReferenceDot,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { detectBinaryTargetInfo } from '../ml/dataset';
import {
  buildExecutiveMarkdown,
  buildTestPredictionsCsv,
  computeSubgroupAudit,
  evaluateAtThreshold,
  selectBestModel,
  suggestOptimalThresholds,
} from '../ml/metrics';
import type {
  ClinicalContract,
  DatasetState,
  ExperimentRun,
  OptimizationMetric,
  TrainedModelResult,
} from '../types/pace';
import { useIsMobile } from '../hooks/useIsMobile';
import { ClinicalVisualFrame } from './ClinicalVisualFrame';
import { PatientSimulatorPanel } from './PatientSimulatorPanel';

interface PhaseExecuteProps {
  dataset: DatasetState;
  contract: ClinicalContract;
  experiments: ExperimentRun[];
}

const METRIC_NAMES: Record<OptimizationMetric, string> = {
  recall: 'Recall (Sensibilidad)',
  f1: 'F1-Score',
  pr_auc: 'PR-AUC',
  roc_auc: 'ROC-AUC',
};

function triggerBlobDownload(content: string, filename: string, mimeType: string) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  URL.revokeObjectURL(url);
}

export function PhaseExecute({ dataset, contract, experiments }: PhaseExecuteProps) {
  const isMobile = useIsMobile(640);
  const allModels = useMemo(
    () => experiments.flatMap((run) => run.models),
    [experiments]
  );

  const winnerModel = useMemo(
    () => selectBestModel(allModels, contract.optimizationMetric),
    [allModels, contract.optimizationMetric]
  );

  const [selectedModelId, setSelectedModelId] = useState<string>('');
  const [threshold, setThreshold] = useState<number>(0.5);
  const [reportText, setReportText] = useState<string | null>(null);
  const [reportError, setReportError] = useState<string | null>(null);
  const [isGeneratingReport, setIsGeneratingReport] = useState<boolean>(false);
  const [copiedReport, setCopiedReport] = useState<boolean>(false);

  useEffect(() => {
    if (winnerModel && !allModels.some((m) => m.id === selectedModelId)) {
      setSelectedModelId(winnerModel.id);
    } else if (winnerModel && selectedModelId === '') {
      setSelectedModelId(winnerModel.id);
    }
  }, [winnerModel, allModels, selectedModelId]);

  const activeModel: TrainedModelResult | null = useMemo(
    () => allModels.find((m) => m.id === selectedModelId) ?? winnerModel,
    [allModels, selectedModelId, winnerModel]
  );

  const liveEval = useMemo(() => {
    if (!activeModel) return null;
    return evaluateAtThreshold(activeModel.yTest, activeModel.yProb, threshold);
  }, [activeModel, threshold]);

  const optimalSuggestions = useMemo(() => {
    if (!activeModel) return [];
    return suggestOptimalThresholds(activeModel.yTest, activeModel.yProb);
  }, [activeModel]);

  const subgroupAudit = useMemo(() => {
    if (!activeModel) return [];
    return computeSubgroupAudit(
      activeModel.testRows,
      activeModel.yTest,
      activeModel.yProb,
      threshold,
      dataset.stats,
      dataset.targetColumn
    );
  }, [activeModel, threshold, dataset.stats, dataset.targetColumn]);

  const targetInfo = useMemo(
    () => detectBinaryTargetInfo(dataset.rows, dataset.targetColumn),
    [dataset.rows, dataset.targetColumn]
  );

  const handleGenerateReport = async () => {
    if (!winnerModel || !activeModel || !liveEval) return;
    setIsGeneratingReport(true);
    setReportError(null);

    try {
      const response = await fetch('/api/report', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          datasetName: dataset.sourceName,
          totalRows: dataset.rows.length,
          positiveRatePct: (targetInfo.positiveRate * 100).toFixed(1),
          targetColumn: dataset.targetColumn,
          optimizationMetric: METRIC_NAMES[contract.optimizationMetric],
          clinicalContract: contract,
          winnerModel: {
            modelName: winnerModel.modelName,
            runLabel: winnerModel.runLabel,
            rocAuc: winnerModel.rocAuc,
            prAuc: winnerModel.prAuc,
            brierScore: winnerModel.brierScore,
            isCalibrated: winnerModel.isCalibrated,
            cvSummary: winnerModel.cvSummary,
            hyperparamsSummary: winnerModel.hyperparamsSummary,
            preprocessingSummary: winnerModel.preprocessingSummary,
          },
          activeThresholdEvaluation: {
            modelName: activeModel.modelName,
            threshold: liveEval.threshold,
            recall: liveEval.recall,
            precision: liveEval.precision,
            f1: liveEval.f1,
            specificity: liveEval.specificity,
            accuracy: liveEval.accuracy,
            referralRate: liveEval.referralRate,
            tp: liveEval.confusion.tp,
            fp: liveEval.confusion.fp,
            fn: liveEval.confusion.fn,
            tn: liveEval.confusion.tn,
          },
          leaderboard: allModels.map((m) => ({
            modelName: m.modelName,
            runLabel: m.runLabel,
            recall: m.defaultMetrics.recall,
            precision: m.defaultMetrics.precision,
            f1: m.defaultMetrics.f1,
            rocAuc: m.rocAuc,
            prAuc: m.prAuc,
            accuracy: m.defaultMetrics.accuracy,
          })),
          topFeatures: activeModel.featureImportances.slice(0, 8),
        }),
      });

      const data = (await response.json()) as { report?: string; error?: string };
      if (!response.ok || !data.report) {
        setReportError(
          data.error ?? 'No se pudo generar el reporte ejecutivo en este momento.'
        );
      } else {
        setReportText(data.report);
      }
    } catch (err) {
      setReportError(
        err instanceof Error ? err.message : 'Error de red al conectar con el servidor.'
      );
    } finally {
      setIsGeneratingReport(false);
    }
  };

  const handleCopyReport = async () => {
    if (!reportText) return;
    try {
      await navigator.clipboard.writeText(reportText);
      setCopiedReport(true);
      setTimeout(() => setCopiedReport(false), 2000);
    } catch {
      // Ignore clipboard failures in restricted frames
    }
  };

  const handleDownloadCsv = () => {
    if (!activeModel) return;
    const csv = buildTestPredictionsCsv(activeModel, threshold);
    triggerBlobDownload(csv, `pace_predicciones_umbral_${threshold.toFixed(2)}.csv`, 'text/csv;charset=utf-8;');
  };

  const handleDownloadMarkdown = () => {
    if (!activeModel) return;
    const md = buildExecutiveMarkdown({
      datasetName: dataset.sourceName,
      targetColumn: dataset.targetColumn,
      model: activeModel,
      threshold,
      reportText,
    });
    triggerBlobDownload(md, `pace_reporte_clinico.md`, 'text/markdown;charset=utf-8;');
  };

  if (!activeModel || !liveEval || !winnerModel) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-600">
        Entrena al menos un experimento en la Fase 3 (Construct) para habilitar el tablero
        comparativo y el simulador de umbral clínico.
      </div>
    );
  }

  const rocMarkerX = Number((1 - liveEval.specificity).toFixed(3));
  const rocMarkerY = Number(liveEval.recall.toFixed(3));
  const prMarkerX = Number(liveEval.recall.toFixed(3));
  const prMarkerY = Number(
    (liveEval.confusion.tp + liveEval.confusion.fp > 0 ? liveEval.precision : 1).toFixed(3)
  );

  const featureChartData = activeModel.featureImportances.slice(0, 8).map((item) => ({
    feature: item.feature,
    importancePct: Number((item.importance * 100).toFixed(1)),
  }));

  return (
    <div className="space-y-6 sm:space-y-8">
      {/* Intro Visual Split + Export Bar */}
      <section className="grid grid-cols-1 items-stretch overflow-hidden rounded-xl border border-slate-200 bg-white md:grid-cols-12">
        <div className="min-w-0 flex flex-col justify-between gap-4 p-4 sm:p-6 md:col-span-7 lg:col-span-8">
          <div className="max-w-3xl space-y-1.5">
            <p className="text-xs font-semibold tracking-wide text-sky-700">
              Fase 04 · Ejecución, Calibración, Equidad y Decisión Clínica
            </p>
            <h1 className="text-xl font-bold tracking-tight text-slate-900 sm:text-2xl lg:text-3xl">
              Tablero comparativo y simulador interactivo de umbral de triaje
            </h1>
            <p className="text-sm leading-relaxed text-slate-600 sm:text-base">
              Evalúa los modelos sobre Test estratificado (n={liveEval.totalTest}) y 5-Fold CV,
              verifica calibración Brier, utilidad neta DCA, equidad por subgrupos y explicabilidad
              individual.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 border-t border-slate-100 pt-3.5 print:hidden">
            <button
              type="button"
              onClick={handleDownloadCsv}
              className="inline-flex min-h-[38px] flex-1 items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-50 whitespace-nowrap sm:flex-none"
            >
              <Download className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span>Exportar Predicciones (.csv)</span>
            </button>
            <button
              type="button"
              onClick={handleDownloadMarkdown}
              className="inline-flex min-h-[38px] flex-1 items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-50 whitespace-nowrap sm:flex-none"
            >
              <FileText className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span>Exportar Resumen (.md)</span>
            </button>
            <button
              type="button"
              onClick={() => window.print()}
              className="inline-flex min-h-[38px] w-full items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-50 whitespace-nowrap sm:w-auto"
            >
              <Printer className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span>Imprimir / PDF</span>
            </button>
          </div>
        </div>

        <ClinicalVisualFrame
          src="/src/assets/images/visual_patient_shield_1796933520175.jpg"
          alt="Escultura arquitectónica de vidrio y anillos de calibración clínica en azul cobalto y esmeralda"
          kicker="Ejecución · Decisión Clínica"
          caption="Umbral en vivo, utilidad neta DCA y auditoría ética"
          className="aspect-[16/10] max-h-[200px] border-t border-slate-200 md:aspect-auto md:max-h-none md:col-span-5 md:min-h-[185px] md:border-t-0 md:border-l lg:col-span-4"
        />
      </section>

      {/* Leaderboard Table */}
      <section className="min-w-0 rounded-xl border border-slate-200 bg-white p-4 sm:p-6 space-y-4">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Tabla Comparativa de Rendimiento (Leaderboard + Calibración + 5-Fold CV)
            </h2>
            <p className="text-xs text-slate-500">
              Criterio Plan: <strong className="text-slate-800">{METRIC_NAMES[contract.optimizationMetric]}</strong> · Ganador:{' '}
              <strong className="text-emerald-700">{winnerModel.modelName} ({winnerModel.runLabel})</strong>
            </p>
          </div>
          <span className="text-xs text-slate-500 font-mono">
            {allModels.length} modelos evaluados
          </span>
        </div>

        <div className="overflow-x-auto rounded-lg border border-slate-200">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                <th className="px-3 py-2.5 font-semibold">Modelo / Experimento</th>
                <th className="px-3 py-2.5 font-semibold text-right">Recall</th>
                <th className="px-3 py-2.5 font-semibold text-right">Precision</th>
                <th className="px-3 py-2.5 font-semibold text-right">F1-Score</th>
                <th className="px-3 py-2.5 font-semibold text-right">ROC-AUC</th>
                <th className="px-3 py-2.5 font-semibold text-right">PR-AUC</th>
                <th className="px-3 py-2.5 font-semibold text-right">Brier</th>
                <th className="px-3 py-2.5 font-semibold text-right">5-Fold CV AUC</th>
                <th className="px-3 py-2.5 font-semibold text-right">Accuracy</th>
                <th className="px-3 py-2.5 font-semibold text-right">Acción</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {allModels.map((m) => {
                const isWinner = m.id === winnerModel.id;
                const isActive = m.id === activeModel.id;
                return (
                  <tr
                    key={m.id}
                    className={`transition-colors ${
                      isActive ? 'bg-sky-50/70' : 'hover:bg-slate-50/80'
                    }`}
                  >
                    <td className="px-3 py-2.5">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-semibold text-slate-900">{m.modelName}</span>
                        {isWinner && (
                          <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-emerald-700">
                            <Award className="h-3.5 w-3.5" aria-hidden="true" />
                            Mejor Modelo
                          </span>
                        )}
                      </div>
                      <div className="mt-0.5 font-mono text-[11px] text-slate-500">
                        {m.runLabel} · {m.hyperparamsSummary}
                      </div>
                    </td>
                    <td className="px-3 py-2.5 text-right font-mono font-semibold text-slate-900">
                      {(m.defaultMetrics.recall * 100).toFixed(1)}%
                    </td>
                    <td className="px-3 py-2.5 text-right font-mono text-slate-800">
                      {(m.defaultMetrics.precision * 100).toFixed(1)}%
                    </td>
                    <td className="px-3 py-2.5 text-right font-mono text-slate-800">
                      {(m.defaultMetrics.f1 * 100).toFixed(1)}%
                    </td>
                    <td className="px-3 py-2.5 text-right font-mono font-semibold text-sky-800">
                      {m.rocAuc.toFixed(3)}
                    </td>
                    <td className="px-3 py-2.5 text-right font-mono font-semibold text-emerald-700">
                      {m.prAuc.toFixed(3)}
                    </td>
                    <td className="px-3 py-2.5 text-right font-mono text-slate-700">
                      {m.brierScore.toFixed(3)}
                    </td>
                    <td className="px-3 py-2.5 text-right font-mono text-slate-700 whitespace-nowrap">
                      {m.cvSummary
                        ? `${m.cvSummary.rocAucMean.toFixed(3)} ± ${m.cvSummary.rocAucStd.toFixed(2)}`
                        : '—'}
                    </td>
                    <td className="px-3 py-2.5 text-right font-mono text-slate-500">
                      {(m.defaultMetrics.accuracy * 100).toFixed(1)}%
                    </td>
                    <td className="px-3 py-2.5 text-right">
                      <button
                        type="button"
                        onClick={() => setSelectedModelId(m.id)}
                        className={`rounded-md px-2.5 py-1 text-xs font-medium whitespace-nowrap ${
                          isActive
                            ? 'bg-sky-700 text-white'
                            : 'border border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                        }`}
                      >
                        {isActive ? 'En simulador' : 'Simular'}
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* LIVE THRESHOLD SIMULATOR */}
      <section
        aria-label="Simulador de Umbral de Decisión en Vivo"
        className="min-w-0 rounded-xl border border-slate-200 bg-white p-4 sm:p-6 space-y-5 sm:space-y-6"
      >
        <div className="flex flex-col gap-4 border-b border-slate-100 pb-5 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <h2 className="text-lg font-bold text-slate-900">
              Simulador de Umbral de Decisión en Vivo
            </h2>
            <p className="text-xs text-slate-500">
              Ajusta el umbral manualmente o aplica un criterio clínico óptimo automático sobre{' '}
              <code className="font-mono">P(y=1|x)</code>.
            </p>
          </div>

          <div className="flex flex-col gap-1.5 sm:flex-row sm:flex-wrap sm:items-center sm:gap-3">
            <label htmlFor="active-model-select" className="text-xs font-semibold text-slate-700">
              Modelo activo:
            </label>
            <select
              id="active-model-select"
              value={activeModel.id}
              onChange={(e) => setSelectedModelId(e.target.value)}
              className="min-h-[38px] w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-900 focus:border-sky-600 focus:outline-none sm:w-auto"
            >
              {allModels.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.modelName} ({m.runLabel})
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* Slider Control Bar + Optimal Threshold Suggestions */}
        <div className="rounded-lg bg-slate-50 p-4 sm:p-5 space-y-4">
          <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
            <div>
              <label
                htmlFor="threshold-slider"
                className="text-sm font-semibold text-slate-900"
              >
                Umbral de Decisión Clínica (Threshold)
              </label>
              <p className="text-xs text-slate-500">
                Todo paciente con probabilidad predicha ≥{' '}
                <strong className="font-mono text-slate-900">{threshold.toFixed(2)}</strong> será
                clasificado como riesgo alto.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <div className="flex flex-wrap items-center gap-1.5">
                {optimalSuggestions.map((opt) => (
                  <button
                    key={opt.key}
                    type="button"
                    title={opt.description}
                    onClick={() => setThreshold(opt.threshold)}
                    className={`rounded-md px-2.5 py-1 font-mono text-xs font-medium transition-colors whitespace-nowrap ${
                      Math.abs(threshold - opt.threshold) < 0.005
                        ? 'bg-emerald-700 text-white'
                        : 'border border-emerald-200 bg-emerald-50 text-emerald-900 hover:bg-emerald-100'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
                <button
                  type="button"
                  onClick={() => setThreshold(0.5)}
                  className={`rounded-md px-2.5 py-1 font-mono text-xs font-medium transition-colors ${
                    Math.abs(threshold - 0.5) < 0.005
                      ? 'bg-sky-700 text-white'
                      : 'border border-slate-200 bg-white text-slate-700 hover:bg-slate-100'
                  }`}
                >
                  0.50 Estándar
                </button>
              </div>
              <span
                data-testid="threshold-readout"
                className="font-mono text-2xl font-bold text-sky-800"
              >
                {threshold.toFixed(2)}
              </span>
            </div>
          </div>

          <input
            id="threshold-slider"
            type="range"
            min="0.05"
            max="0.95"
            step="0.01"
            value={threshold}
            onChange={(e) => setThreshold(Number(e.target.value))}
            className="w-full cursor-pointer"
          />
          <div className="flex justify-between gap-2 font-mono text-[10px] text-slate-500 sm:text-[11px]">
            <span>
              <span className="sm:hidden">0.05 (+Sensib.)</span>
              <span className="hidden sm:inline">0.05 (Máxima Sensibilidad / Más Derivaciones)</span>
            </span>
            <span>
              <span className="sm:hidden">0.50</span>
              <span className="hidden sm:inline">0.50 (Estándar)</span>
            </span>
            <span className="text-right">
              <span className="sm:hidden">0.95 (+Precis.)</span>
              <span className="hidden sm:inline">0.95 (Máxima Precisión / Menos Falsas Alarmas)</span>
            </span>
          </div>
        </div>

        {/* Live KPI Strip */}
        <div className="grid grid-cols-2 divide-y divide-slate-100 border-y border-slate-200 sm:grid-cols-3 sm:divide-x lg:grid-cols-5 lg:divide-y-0">
          <div className="px-3 py-3 sm:px-4">
            <p className="text-[11px] font-medium text-slate-500">Recall (Sensibilidad)</p>
            <p className="mt-1 font-mono text-xl font-bold text-emerald-700 sm:text-2xl">
              {(liveEval.recall * 100).toFixed(1)}%
            </p>
          </div>
          <div className="px-3 py-3 sm:px-4">
            <p className="text-[11px] font-medium text-slate-500">Precision (VPP)</p>
            <p className="mt-1 font-mono text-xl font-bold text-sky-700 sm:text-2xl">
              {(liveEval.precision * 100).toFixed(1)}%
            </p>
          </div>
          <div className="px-3 py-3 sm:px-4">
            <p className="text-[11px] font-medium text-slate-500">F1-Score</p>
            <p className="mt-1 font-mono text-xl font-bold text-slate-900 sm:text-2xl">
              {(liveEval.f1 * 100).toFixed(1)}%
            </p>
          </div>
          <div className="px-3 py-3 sm:px-4">
            <p className="text-[11px] font-medium text-slate-500">Especificidad</p>
            <p className="mt-1 font-mono text-xl font-bold text-slate-900 sm:text-2xl">
              {(liveEval.specificity * 100).toFixed(1)}%
            </p>
          </div>
          <div className="col-span-2 px-3 py-3 sm:col-span-2 sm:px-4 lg:col-span-1">
            <p className="text-[11px] font-medium text-slate-500">Pacientes Derivados</p>
            <p className="mt-1 font-mono text-xl font-bold text-amber-700 sm:text-2xl">
              {(liveEval.referralRate * 100).toFixed(1)}%
            </p>
          </div>
        </div>

        {/* Dynamic Clinical Explanation */}
        <div
          data-testid="clinical-explanation"
          className="rounded-lg border border-sky-200 bg-sky-50/70 p-4 text-sm leading-relaxed text-slate-800"
        >
          <span className="font-semibold text-sky-900">Interpretación clínica en vivo: </span>
          Con umbral <strong className="font-mono">{threshold.toFixed(2)}</strong> detectas al{' '}
          <strong className="font-mono text-emerald-800">
            {(liveEval.recall * 100).toFixed(1)}%
          </strong>{' '}
          de los pacientes en riesgo real ({liveEval.confusion.tp} Verdaderos Positivos),
          reduciendo los Falsos Negativos a{' '}
          <strong className="font-mono text-rose-800">
            {liveEval.confusion.fn}{' '}
            {liveEval.confusion.fn === 1 ? 'caso' : 'casos'}
          </strong>
          , a costa de generar{' '}
          <strong className="font-mono text-amber-800">
            {liveEval.confusion.fp} falsos positivos
          </strong>{' '}
          y derivar al{' '}
          <strong className="font-mono">
            {(liveEval.referralRate * 100).toFixed(1)}%
          </strong>{' '}
          de la cohorte evaluada ({liveEval.confusion.tp + liveEval.confusion.fp} de{' '}
          {liveEval.totalTest} pacientes).
        </div>

        {/* Confusion Matrix 2x2 + ROC & PR Curves */}
        <div className="grid grid-cols-1 gap-5 sm:gap-6 md:grid-cols-2 xl:grid-cols-12">
          <div className="min-w-0 md:col-span-2 xl:col-span-4 space-y-3">
            <h3 className="text-sm font-semibold text-slate-900">
              Matriz de Confusión 2×2 (Conjunto Test)
            </h3>
            <div className="grid grid-cols-2 gap-2.5">
              <div className="rounded-lg border border-emerald-200 bg-emerald-50/80 p-3.5 sm:p-4">
                <p className="text-[11px] font-semibold text-emerald-900">
                  Verdaderos Positivos (VP)
                </p>
                <p className="mt-1 font-mono text-2xl font-bold text-emerald-800 sm:text-3xl">
                  {liveEval.confusion.tp}
                </p>
                <p className="mt-1 text-[11px] text-emerald-800">Riesgo detectado a tiempo</p>
              </div>

              <div className="rounded-lg border border-rose-300 bg-rose-50 p-3.5 sm:p-4">
                <p className="text-[11px] font-semibold text-rose-900">
                  Falsos Negativos (FN)
                </p>
                <p className="mt-1 font-mono text-2xl font-bold text-rose-700 sm:text-3xl">
                  {liveEval.confusion.fn}
                </p>
                <p className="mt-1 text-[11px] text-rose-800">Alerta: casos críticos omitidos</p>
              </div>

              <div className="rounded-lg border border-amber-200 bg-amber-50/80 p-3.5 sm:p-4">
                <p className="text-[11px] font-semibold text-amber-900">
                  Falsos Positivos (FP)
                </p>
                <p className="mt-1 font-mono text-2xl font-bold text-amber-800 sm:text-3xl">
                  {liveEval.confusion.fp}
                </p>
                <p className="mt-1 text-[11px] text-amber-900">Sobrederivación preventiva</p>
              </div>

              <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5 sm:p-4">
                <p className="text-[11px] font-semibold text-slate-700">
                  Verdaderos Negativos (VN)
                </p>
                <p className="mt-1 font-mono text-2xl font-bold text-slate-900 sm:text-3xl">
                  {liveEval.confusion.tn}
                </p>
                <p className="mt-1 text-[11px] text-slate-600">Descartados correctamente</p>
              </div>
            </div>
          </div>

          {/* ROC Curve */}
          <div className="min-w-0 md:col-span-1 xl:col-span-4 space-y-2">
            <div className="flex items-baseline justify-between">
              <h3 className="text-sm font-semibold text-slate-900">Curva ROC</h3>
              <span className="font-mono text-xs font-semibold text-sky-800">
                AUC = {activeModel.rocAuc.toFixed(3)}
              </span>
            </div>
            <div className="h-56 rounded-lg border border-slate-200 p-2 sm:h-64">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart
                  data={activeModel.rocCurve}
                  margin={{ top: 10, right: 12, left: -14, bottom: 14 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis
                    type="number"
                    dataKey="x"
                    domain={[0, 1]}
                    tick={{ fontSize: 10, fill: '#64748b' }}
                    label={{
                      value: '1 - Especificidad (FPR)',
                      position: 'insideBottom',
                      offset: -8,
                      fontSize: 10,
                      fill: '#64748b',
                    }}
                  />
                  <YAxis
                    type="number"
                    domain={[0, 1]}
                    tick={{ fontSize: 10, fill: '#64748b' }}
                    label={{
                      value: 'Sensibilidad',
                      angle: -90,
                      position: 'insideLeft',
                      offset: 20,
                      fontSize: 10,
                      fill: '#64748b',
                    }}
                  />
                  <Tooltip
                    formatter={(val: unknown) => [Number(val).toFixed(3), 'TPR']}
                    labelFormatter={(x) => `FPR: ${Number(x).toFixed(3)}`}
                  />
                  <ReferenceLine
                    segment={[
                      { x: 0, y: 0 },
                      { x: 1, y: 1 },
                    ]}
                    stroke="#94a3b8"
                    strokeDasharray="4 4"
                  />
                  <Line
                    type="monotone"
                    dataKey="y"
                    stroke="#0284c7"
                    strokeWidth={2.5}
                    dot={false}
                    isAnimationActive={false}
                  />
                  <ReferenceDot
                    x={rocMarkerX}
                    y={rocMarkerY}
                    r={6}
                    fill="#e11d48"
                    stroke="#ffffff"
                    strokeWidth={2}
                  />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Precision-Recall Curve */}
          <div className="min-w-0 md:col-span-1 xl:col-span-4 space-y-2">
            <div className="flex items-baseline justify-between">
              <h3 className="text-sm font-semibold text-slate-900">Curva Precision-Recall</h3>
              <span className="font-mono text-xs font-semibold text-emerald-700">
                PR-AUC = {activeModel.prAuc.toFixed(3)}
              </span>
            </div>
            <div className="h-56 rounded-lg border border-slate-200 p-2 sm:h-64">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart
                  data={activeModel.prCurve}
                  margin={{ top: 10, right: 12, left: -14, bottom: 14 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis
                    type="number"
                    dataKey="x"
                    domain={[0, 1]}
                    tick={{ fontSize: 10, fill: '#64748b' }}
                    label={{
                      value: 'Recall (Sensibilidad)',
                      position: 'insideBottom',
                      offset: -8,
                      fontSize: 10,
                      fill: '#64748b',
                    }}
                  />
                  <YAxis
                    type="number"
                    domain={[0, 1]}
                    tick={{ fontSize: 10, fill: '#64748b' }}
                    label={{
                      value: 'Precision',
                      angle: -90,
                      position: 'insideLeft',
                      offset: 20,
                      fontSize: 10,
                      fill: '#64748b',
                    }}
                  />
                  <Tooltip
                    formatter={(val: unknown) => [Number(val).toFixed(3), 'Precision']}
                    labelFormatter={(x) => `Recall: ${Number(x).toFixed(3)}`}
                  />
                  <Line
                    type="monotone"
                    dataKey="y"
                    stroke="#059669"
                    strokeWidth={2.5}
                    dot={false}
                    isAnimationActive={false}
                  />
                  <ReferenceDot
                    x={prMarkerX}
                    y={prMarkerY}
                    r={6}
                    fill="#e11d48"
                    stroke="#ffffff"
                    strokeWidth={2}
                  />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      </section>

      {/* Calibration Curve & Decision Curve Analysis (DCA) */}
      <section className="grid grid-cols-1 gap-5 sm:gap-6 md:grid-cols-2 lg:grid-cols-12">
        <div className="min-w-0 md:col-span-1 lg:col-span-6 rounded-xl border border-slate-200 bg-white p-4 sm:p-6 space-y-4">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Curva de Calibración (Reliability Diagram)
              </h2>
              <p className="text-xs text-slate-500">
                Compara la probabilidad predicha contra la frecuencia clínica real observada.
              </p>
            </div>
            <span className="font-mono text-xs font-semibold text-sky-800">
              Brier = {activeModel.brierScore.toFixed(3)} ({activeModel.isCalibrated ? 'Platt' : 'Sin calibrar'})
            </span>
          </div>

          <div className="h-56 w-full sm:h-64">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart
                data={activeModel.calibrationCurve}
                margin={{ top: 10, right: 14, left: -12, bottom: 14 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  type="number"
                  dataKey="meanPredicted"
                  domain={[0, 1]}
                  tick={{ fontSize: 10, fill: '#64748b' }}
                  label={{
                    value: 'Probabilidad Media Predicha',
                    position: 'insideBottom',
                    offset: -8,
                    fontSize: 10,
                    fill: '#64748b',
                  }}
                />
                <YAxis
                  type="number"
                  domain={[0, 1]}
                  tick={{ fontSize: 10, fill: '#64748b' }}
                  label={{
                    value: 'Proporción Observada',
                    angle: -90,
                    position: 'insideLeft',
                    offset: 20,
                    fontSize: 10,
                    fill: '#64748b',
                  }}
                />
                <Tooltip
                  formatter={(val: unknown) => [`${(Number(val) * 100).toFixed(1)}%`, 'Frecuencia real']}
                  labelFormatter={(x) => `Prob. predicha: ${(Number(x) * 100).toFixed(1)}%`}
                />
                <ReferenceLine
                  segment={[
                    { x: 0, y: 0 },
                    { x: 1, y: 1 },
                  ]}
                  stroke="#94a3b8"
                  strokeDasharray="4 4"
                />
                <Line
                  type="monotone"
                  dataKey="observedPositiveRate"
                  stroke="#0284c7"
                  strokeWidth={2.5}
                  dot={{ r: 4, fill: '#0284c7' }}
                  isAnimationActive={false}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="min-w-0 md:col-span-1 lg:col-span-6 rounded-xl border border-slate-200 bg-white p-4 sm:p-6 space-y-4">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Decision Curve Analysis (Beneficio Neto Clínico)
              </h2>
              <p className="text-xs text-slate-500">
                Cuantifica utilidad clínica neta del modelo frente a derivar a todos o a ninguno.
              </p>
            </div>
            <span className="font-mono text-xs text-slate-500">
              Umbral activo: {threshold.toFixed(2)}
            </span>
          </div>

          <div className="h-56 w-full sm:h-64">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart
                data={activeModel.decisionCurve}
                margin={{ top: 6, right: 14, left: -10, bottom: 20 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  type="number"
                  dataKey="threshold"
                  domain={[0.05, 0.75]}
                  tick={{ fontSize: 10, fill: '#64748b' }}
                  label={{
                    value: 'Umbral de Probabilidad Clínica',
                    position: 'insideBottom',
                    offset: -12,
                    fontSize: 10,
                    fill: '#64748b',
                  }}
                />
                <YAxis
                  type="number"
                  domain={[-0.08, 0.24]}
                  allowDataOverflow={true}
                  tickFormatter={(v) => Number(v).toFixed(2)}
                  tick={{ fontSize: 10, fill: '#64748b' }}
                  label={{
                    value: 'Beneficio Neto',
                    angle: -90,
                    position: 'insideLeft',
                    offset: 18,
                    fontSize: 10,
                    fill: '#64748b',
                  }}
                />
                <Tooltip
                  formatter={(val: unknown, name: unknown) => [Number(val).toFixed(3), String(name)]}
                  labelFormatter={(x) => `Umbral: ${Number(x).toFixed(2)}`}
                />
                <Legend verticalAlign="top" height={28} wrapperStyle={{ fontSize: '11px' }} />
                {threshold <= 0.75 && (
                  <ReferenceLine x={threshold} stroke="#e11d48" strokeDasharray="3 3" />
                )}
                <Line
                  name="Modelo Activo"
                  type="monotone"
                  dataKey="modelNetBenefit"
                  stroke="#059669"
                  strokeWidth={2.5}
                  dot={false}
                  isAnimationActive={false}
                />
                <Line
                  name="Derivar a Todos"
                  type="monotone"
                  dataKey="treatAllNetBenefit"
                  stroke="#d97706"
                  strokeWidth={1.8}
                  strokeDasharray="4 4"
                  dot={false}
                  isAnimationActive={false}
                />
                <Line
                  name="Derivar a Nadie"
                  type="monotone"
                  dataKey="treatNoneNetBenefit"
                  stroke="#64748b"
                  strokeWidth={1.5}
                  dot={false}
                  isAnimationActive={false}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* Subgroup Fairness Audit */}
      {subgroupAudit.length > 0 && (
        <section className="min-w-0 rounded-xl border border-slate-200 bg-white p-4 sm:p-6 space-y-4">
          <div className="flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Auditoría de Equidad Clínica por Subgrupos (Umbral {threshold.toFixed(2)})
              </h2>
              <p className="text-xs text-slate-500">
                Verifica que la sensibilidad no caiga más de 15 puntos porcentuales en subpoblaciones vulnerables.
              </p>
            </div>
            <span className="font-mono text-xs text-slate-500">
              Recall global: {(liveEval.recall * 100).toFixed(1)}%
            </span>
          </div>

          <div className="overflow-x-auto rounded-lg border border-slate-200">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                  <th className="px-3.5 py-2.5 font-semibold">Dimensión</th>
                  <th className="px-3.5 py-2.5 font-semibold">Subgrupo</th>
                  <th className="px-3.5 py-2.5 font-semibold text-right">n Test</th>
                  <th className="px-3.5 py-2.5 font-semibold text-right">Casos (+)</th>
                  <th className="px-3.5 py-2.5 font-semibold text-right">Recall</th>
                  <th className="px-3.5 py-2.5 font-semibold text-right">Precision</th>
                  <th className="px-3.5 py-2.5 font-semibold text-right">FN</th>
                  <th className="px-3.5 py-2.5 font-semibold text-right">FP</th>
                  <th className="px-3.5 py-2.5 font-semibold text-right">Estado de Equidad</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                {subgroupAudit.map((row) => (
                  <tr key={`${row.groupDimension}-${row.subgroupName}`} className="hover:bg-slate-50/80">
                    <td className="px-3.5 py-2 font-mono text-slate-600">{row.groupDimension}</td>
                    <td className="px-3.5 py-2 font-medium text-slate-900">{row.subgroupName}</td>
                    <td className="px-3.5 py-2 text-right font-mono text-slate-700">{row.total}</td>
                    <td className="px-3.5 py-2 text-right font-mono text-slate-700">{row.positives}</td>
                    <td className="px-3.5 py-2 text-right font-mono font-semibold text-slate-900">
                      {(row.recall * 100).toFixed(1)}%
                    </td>
                    <td className="px-3.5 py-2 text-right font-mono text-slate-700">
                      {(row.precision * 100).toFixed(1)}%
                    </td>
                    <td className="px-3.5 py-2 text-right font-mono font-semibold text-rose-700">
                      {row.fn}
                    </td>
                    <td className="px-3.5 py-2 text-right font-mono text-amber-700">{row.fp}</td>
                    <td className="px-3.5 py-2 text-right whitespace-nowrap">
                      {row.isDisparityAlert ? (
                        <span className="inline-flex items-center gap-1 font-semibold text-rose-700">
                          <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
                          Brecha de Sensibilidad
                        </span>
                      ) : (
                        <span className="font-medium text-emerald-700">Equilibrado</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Individual Patient Simulator & Local Explainability */}
      <PatientSimulatorPanel
        dataset={dataset}
        activeModel={activeModel}
        threshold={threshold}
      />

      {/* Feature Importance + Gemini Executive Report */}
      <section className="grid grid-cols-1 gap-5 sm:gap-6 lg:grid-cols-12">
        <div className="min-w-0 lg:col-span-5 rounded-xl border border-slate-200 bg-white p-4 sm:p-6 space-y-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Importancia Global de Variables ({activeModel.modelName})
            </h2>
            <p className="text-xs text-slate-500">
              Contribución relativa de los predictores y biomarcadores en el modelo completo.
            </p>
          </div>

          <div className="h-64 w-full sm:h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={featureChartData}
                layout="vertical"
                margin={{ top: 4, right: isMobile ? 12 : 20, left: isMobile ? 0 : 10, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                <XAxis
                  type="number"
                  unit="%"
                  tick={{ fontSize: 11, fill: '#475569' }}
                />
                <YAxis
                  type="category"
                  dataKey="feature"
                  width={isMobile ? 116 : 165}
                  tick={{ fontSize: isMobile ? 10 : 11, fill: '#1e293b' }}
                />
                <Tooltip formatter={(val: unknown) => [`${val}%`, 'Peso relativo']} />
                <Bar dataKey="importancePct" fill="#0284c7" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Gemini Executive Report */}
        <div className="min-w-0 lg:col-span-7 rounded-xl border border-slate-200 bg-white p-4 sm:p-6 space-y-4">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Reporte Ejecutivo Clínico con Gemini
              </h2>
              <p className="text-xs text-slate-500">
                Sintetiza métricas del tablero, validación cruzada 5-Fold, calibración Brier y recomendaciones asistenciales.
              </p>
            </div>
            <button
              type="button"
              disabled={isGeneratingReport}
              onClick={handleGenerateReport}
              className="inline-flex min-h-[42px] w-full items-center justify-center gap-2 rounded-lg bg-sky-700 px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-sky-800 disabled:bg-slate-400 sm:w-auto sm:whitespace-nowrap sm:shrink-0 sm:text-sm"
            >
              {isGeneratingReport ? (
                <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
              ) : (
                <Sparkles className="h-4 w-4" aria-hidden="true" />
              )}
              <span>
                {isGeneratingReport ? 'Generando reporte...' : 'Generar Reporte Ejecutivo con Gemini'}
              </span>
            </button>
          </div>

          {reportError && (
            <div
              role="alert"
              className="rounded-lg border border-rose-200 bg-rose-50 p-4 text-xs leading-relaxed text-rose-800"
            >
              {reportError}
            </div>
          )}

          {reportText ? (
            <div className="space-y-3">
              <div className="flex items-center justify-between border-b border-slate-100 pb-2">
                <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-emerald-700">
                  <FileText className="h-3.5 w-3.5" aria-hidden="true" />
                  Informe generado para umbral {liveEval.threshold.toFixed(2)}
                </span>
                <button
                  type="button"
                  onClick={handleCopyReport}
                  className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100"
                >
                  {copiedReport ? (
                    <>
                      <Check className="h-3.5 w-3.5 text-emerald-600" aria-hidden="true" />
                      <span>Copiado</span>
                    </>
                  ) : (
                    <>
                      <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Copiar texto</span>
                    </>
                  )}
                </button>
              </div>
              <div className="max-h-80 overflow-y-auto rounded-lg border border-slate-200 bg-slate-50/70 p-4 text-xs leading-relaxed whitespace-pre-wrap text-slate-800 sm:text-sm">
                {reportText}
              </div>
            </div>
          ) : (
            !reportError && (
              <div className="rounded-lg border border-slate-200 bg-slate-50/60 p-6 text-xs leading-relaxed text-slate-600">
                Ajusta el umbral clínico deseado arriba y presiona{' '}
                <strong className="text-slate-900">Generar Reporte Ejecutivo con Gemini</strong> para
                obtener un dictamen técnico-clínico con recomendaciones de despliegue y limitaciones del estudio.
              </div>
            )
          )}
        </div>
      </section>
    </div>
  );
}
