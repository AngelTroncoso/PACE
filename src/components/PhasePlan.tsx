import { useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  CheckSquare,
  Database,
  FileSpreadsheet,
  ShieldAlert,
  Square,
  Upload,
} from 'lucide-react';
import { ClinicalVisualFrame } from './ClinicalVisualFrame';
import { detectBinaryTargetInfo } from '../ml/dataset';
import type {
  ClinicalContract,
  DatasetState,
  OptimizationMetric,
} from '../types/pace';

interface PhasePlanProps {
  dataset: DatasetState | null;
  uploadError: string | null;
  contract: ClinicalContract;
  onUploadFile: (file: File) => void;
  onLoadDemo: () => void;
  onChangeTarget: (col: string) => void;
  onToggleFeature: (col: string) => void;
  onSelectAllFeatures: (selected: boolean) => void;
  onUpdateContract: (patch: Partial<ClinicalContract>) => void;
  onNextPhase: () => void;
}

const METRIC_OPTIONS: Array<{
  id: OptimizationMetric;
  title: string;
  formula: string;
  clinicalUse: string;
}> = [
  {
    id: 'recall',
    title: 'Recall / Sensibilidad',
    formula: 'VP / (VP + FN)',
    clinicalUse:
      'Prioriza detectar a la mayor proporción posible de pacientes en riesgo real, minimizando Falsos Negativos.',
  },
  {
    id: 'f1',
    title: 'F1-Score',
    formula: '2 · (Precisión · Recall) / (Precisión + Recall)',
    clinicalUse:
      'Equilibra la captura de casos críticos con la capacidad operativa para evitar saturar triaje con falsas alarmas.',
  },
  {
    id: 'pr_auc',
    title: 'PR-AUC (Precision-Recall)',
    formula: 'Área bajo curva Precisión vs. Sensibilidad',
    clinicalUse:
      'Estándar de oro en cohortes clínicas con fuerte desbalanceo porque evalúa directamente la clase minoritaria.',
  },
  {
    id: 'roc_auc',
    title: 'ROC-AUC',
    formula: 'Área bajo curva TPR vs. FPR',
    clinicalUse:
      'Mide la discriminación global del modelo a lo largo de todos los umbrales posibles de riesgo.',
  },
];

export function PhasePlan({
  dataset,
  uploadError,
  contract,
  onUploadFile,
  onLoadDemo,
  onChangeTarget,
  onToggleFeature,
  onSelectAllFeatures,
  onUpdateContract,
  onNextPhase,
}: PhasePlanProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      onUploadFile(file);
      e.target.value = '';
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      onUploadFile(file);
    }
  };

  const targetInfo = dataset
    ? detectBinaryTargetInfo(dataset.rows, dataset.targetColumn)
    : null;

  const isImbalanced =
    targetInfo !== null &&
    targetInfo.isValidBinary &&
    (targetInfo.positiveRate < 0.3 || targetInfo.positiveRate > 0.7);

  const previewRows = dataset ? dataset.rows.slice(0, 10) : [];

  return (
    <div className="space-y-6 sm:space-y-8">
      {/* Phase intro Hero Split */}
      <section className="grid grid-cols-1 items-stretch overflow-hidden rounded-xl border border-slate-200 bg-white md:grid-cols-12">
        <div className="min-w-0 flex flex-col justify-between gap-4 p-4 sm:gap-5 sm:p-6 lg:p-7 md:col-span-6">
          <div className="space-y-2">
            <p className="text-xs font-semibold tracking-wide text-sky-700">
              Fase 01 · Planificación y Definición Clínica
            </p>
            <h1 className="text-xl font-bold tracking-tight text-slate-900 sm:text-2xl lg:text-3xl">
              Ingesta de cohorte, desbalanceo y contrato de triaje
            </h1>
            <p className="text-sm leading-relaxed text-slate-600 sm:text-base">
              Carga datos reales desde Excel o CSV o utiliza la cohorte clínica sintética para
              mapear la variable objetivo binaria y alinear la métrica de optimización antes de
              explorar los datos.
            </p>
          </div>

          {dataset && (
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 border-t border-slate-100 pt-3.5 font-mono text-xs text-slate-600 sm:gap-x-4 sm:pt-4">
              <span className="font-semibold text-slate-900">{dataset.sourceName}</span>
              <span aria-hidden="true">·</span>
              <span>n={dataset.rows.length} registros</span>
              <span aria-hidden="true">·</span>
              <span>{dataset.columns.length} columnas</span>
            </div>
          )}
        </div>

        <ClinicalVisualFrame
          src="/src/assets/images/hero_clinical_triage_1796933519132.jpg"
          alt="Estación futurista de diagnóstico clínico con pantallas de telemetría predictiva y escáner biomédico"
          kicker="Estudio PACE · Arquitectura Predictiva"
          caption="Triaje clínico asistido para cohortes con desbalanceo de riesgo"
          className="aspect-[16/9] max-h-[210px] border-t border-slate-200 md:aspect-auto md:max-h-none md:col-span-6 md:min-h-[230px] lg:min-h-[260px] md:border-t-0 md:border-l"
        />
      </section>

      {/* Data Ingestion Zone */}
      <section className="grid grid-cols-1 gap-5 sm:gap-6 lg:grid-cols-12">
        <div className="min-w-0 lg:col-span-7 rounded-xl border border-slate-200 bg-white p-4 sm:p-6 space-y-5">
          <div className="flex flex-col gap-3 sm:flex-row sm:flex-wrap sm:items-center sm:justify-between">
            <div className="min-w-0">
              <h2 className="text-base font-semibold text-slate-900">
                Fuente de Datos Clínicos (.xlsx, .xls, .csv)
              </h2>
              <p className="text-sm text-slate-500">
                Procesamiento local en el navegador mediante SheetJS; los datos no salen de tu sesión.
              </p>
            </div>
            <button
              type="button"
              onClick={onLoadDemo}
              className="inline-flex min-h-[42px] w-full items-center justify-center gap-2 rounded-lg bg-emerald-600 px-3.5 py-2 text-center text-xs font-semibold text-white transition-colors hover:bg-emerald-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-emerald-600 sm:w-auto sm:justify-start sm:px-4 sm:text-left sm:text-sm"
            >
              <Database className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>Cargar Dataset Clínico Demo (n=600 pacientes, 18% tasa de abandono/riesgo)</span>
            </button>
          </div>

          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
            className={`flex flex-col items-center justify-center rounded-lg border-2 border-dashed px-6 py-8 text-center transition-colors ${
              isDragging
                ? 'border-sky-500 bg-sky-50/70'
                : 'border-slate-200 bg-slate-50/60 hover:border-slate-300'
            }`}
          >
            <FileSpreadsheet className="mb-3 h-8 w-8 text-sky-700" aria-hidden="true" />
            <p className="text-sm font-medium text-slate-800">
              Arrastra un archivo Excel o CSV aquí, o selecciónalo desde tu equipo
            </p>
            <p className="mt-1 text-xs text-slate-500">
              Formatos compatibles: .xlsx, .xls, .csv con fila de encabezados y variable objetivo binaria
            </p>
            <input
              ref={fileInputRef}
              type="file"
              accept=".xlsx,.xls,.csv"
              onChange={handleFileChange}
              className="sr-only"
              aria-label="Subir archivo Excel o CSV"
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="mt-4 inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-800 transition-colors hover:bg-slate-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600"
            >
              <Upload className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Seleccionar archivo</span>
            </button>
          </div>

          {uploadError && (
            <div
              role="alert"
              className="flex items-start gap-3 rounded-lg border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800"
            >
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" aria-hidden="true" />
              <span>{uploadError}</span>
            </div>
          )}
        </div>

        {/* Imbalance Detection & Target Mapping */}
        <div className="min-w-0 lg:col-span-5 rounded-xl border border-slate-200 bg-white p-4 sm:p-6 space-y-5">
          <h2 className="text-base font-semibold text-slate-900">
            Mapeo de Variable Objetivo y Desbalanceo
          </h2>

          {!dataset ? (
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-5 text-sm text-slate-600">
              Carga el dataset clínico demo o sube tu propio archivo para mapear la columna objetivo
              (Target) y verificar el equilibrio de clases.
            </div>
          ) : (
            <>
              <div>
                <label
                  htmlFor="target-column-select"
                  className="block text-xs font-semibold text-slate-700 mb-1.5"
                >
                  Columna Objetivo (Target binario 0 / 1)
                </label>
                <select
                  id="target-column-select"
                  value={dataset.targetColumn}
                  onChange={(e) => onChangeTarget(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-sky-600 focus:outline-none"
                >
                  {dataset.columns.map((col) => (
                    <option key={col} value={col}>
                      {col}
                    </option>
                  ))}
                </select>
              </div>

              {targetInfo && targetInfo.isValidBinary ? (
                <div className="space-y-3">
                  <div className="flex items-baseline justify-between text-xs text-slate-600">
                    <span>
                      Clase Positiva (<code className="font-mono">{targetInfo.positiveLabel}</code>):{' '}
                      <strong className="font-mono text-slate-900">
                        {targetInfo.positiveCount} ({(targetInfo.positiveRate * 100).toFixed(1)}%)
                      </strong>
                    </span>
                    <span>
                      Clase Negativa (<code className="font-mono">{targetInfo.negativeLabel}</code>):{' '}
                      <strong className="font-mono text-slate-900">
                        {targetInfo.negativeCount} ({((1 - targetInfo.positiveRate) * 100).toFixed(1)}%)
                      </strong>
                    </span>
                  </div>

                  <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100 flex">
                    <div
                      className="bg-rose-600 transition-all"
                      style={{ width: `${(targetInfo.positiveRate * 100).toFixed(1)}%` }}
                    />
                    <div
                      className="bg-sky-600 transition-all"
                      style={{ width: `${((1 - targetInfo.positiveRate) * 100).toFixed(1)}%` }}
                    />
                  </div>

                  {isImbalanced ? (
                    <div
                      role="status"
                      className="flex items-start gap-3 rounded-lg border border-amber-200 bg-amber-50/80 p-3.5 text-xs leading-relaxed text-amber-950"
                    >
                      <ShieldAlert
                        className="mt-0.5 h-4 w-4 shrink-0 text-amber-700"
                        aria-hidden="true"
                      />
                      <div>
                        <p className="font-semibold">
                          Alerta de desbalanceo clínico detectado ({(targetInfo.positiveRate * 100).toFixed(1)}% clase minoritaria &lt; 30%)
                        </p>
                        <p className="mt-1 text-amber-900">
                          Se aplicará división estratificada 80/20 y se recomienda activar pesos
                          balanceados en la fase Construct.
                        </p>
                      </div>
                    </div>
                  ) : (
                    <div className="rounded-lg border border-emerald-200 bg-emerald-50/70 p-3 text-xs text-emerald-900">
                      Distribución equilibrada detectada ({(targetInfo.positiveRate * 100).toFixed(1)}% positivos).
                    </div>
                  )}
                </div>
              ) : (
                <div
                  role="alert"
                  className="rounded-lg border border-rose-200 bg-rose-50 p-3.5 text-xs text-rose-800"
                >
                  La columna seleccionada debe contener exactamente 2 valores distintos (binaria)
                  para entrenar los modelos supervisados.
                </div>
              )}
            </>
          )}
        </div>
      </section>

      {/* Feature Selector & 10-Row Preview */}
      {dataset && (
        <section className="min-w-0 rounded-xl border border-slate-200 bg-white p-4 sm:p-6 space-y-5">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Selección de Características (Features) y Vista Previa (10 primeras filas)
              </h2>
              <p className="text-xs text-slate-500">
                Marca las variables predictoras activas ({dataset.featureColumns.length} seleccionadas).
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => onSelectAllFeatures(true)}
                className="rounded-md border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100"
              >
                Seleccionar todas
              </button>
              <button
                type="button"
                onClick={() => onSelectAllFeatures(false)}
                className="rounded-md border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100"
              >
                Limpiar selección
              </button>
            </div>
          </div>

          <div className="flex flex-wrap gap-2">
            {dataset.columns
              .filter((c) => c !== dataset.targetColumn)
              .map((col) => {
                const checked = dataset.featureColumns.includes(col);
                return (
                  <button
                    key={col}
                    type="button"
                    onClick={() => onToggleFeature(col)}
                    className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                      checked
                        ? 'border-sky-300 bg-sky-50 text-sky-900'
                        : 'border-slate-200 bg-white text-slate-500 hover:bg-slate-50'
                    }`}
                  >
                    {checked ? (
                      <CheckSquare className="h-3.5 w-3.5 text-sky-700" aria-hidden="true" />
                    ) : (
                      <Square className="h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
                    )}
                    <span className="font-mono">{col}</span>
                  </button>
                );
              })}
          </div>

          <div className="overflow-x-auto rounded-lg border border-slate-200">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                  <th className="px-3 py-2.5 font-mono font-semibold text-slate-500">#</th>
                  {dataset.columns.map((col) => (
                    <th key={col} className="px-3 py-2.5 font-mono font-semibold whitespace-nowrap">
                      <span>{col}</span>
                      {col === dataset.targetColumn && (
                        <span className="ml-1.5 text-[10px] font-sans font-semibold text-rose-700">
                          (Target)
                        </span>
                      )}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                {previewRows.map((row, idx) => (
                  <tr key={idx} className="hover:bg-slate-50/80">
                    <td className="px-3 py-2 font-mono text-slate-400">{idx + 1}</td>
                    {dataset.columns.map((col) => {
                      const val = row[col];
                      const isNull = val === null || val === undefined || val === '';
                      return (
                        <td
                          key={col}
                          className={`px-3 py-2 font-mono whitespace-nowrap ${
                            isNull ? 'text-amber-700 italic' : 'text-slate-800'
                          }`}
                        >
                          {isNull ? 'NULL' : String(val)}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Clinical Contract & Primary Optimization Metric */}
      <section className="grid grid-cols-1 gap-5 sm:gap-6 md:grid-cols-2 lg:grid-cols-12">
        <div className="min-w-0 md:col-span-1 lg:col-span-6 rounded-xl border border-slate-200 bg-white p-4 sm:p-6 space-y-4">
          <h2 className="text-base font-semibold text-slate-900">
            Contrato de Datos y Alcance Clínico (Editable)
          </h2>

          <div>
            <label htmlFor="contract-objective" className="block text-xs font-semibold text-slate-700 mb-1">
              Objetivo del Sistema de Triaje
            </label>
            <input
              id="contract-objective"
              type="text"
              value={contract.objectiveTitle}
              onChange={(e) => onUpdateContract({ objectiveTitle: e.target.value })}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-sky-600 focus:outline-none"
            />
          </div>

          <div>
            <label htmlFor="contract-context" className="block text-xs font-semibold text-slate-700 mb-1">
              Contexto Asistencial y Flujo de Derivación
            </label>
            <textarea
              id="contract-context"
              rows={2}
              value={contract.clinicalContext}
              onChange={(e) => onUpdateContract({ clinicalContext: e.target.value })}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-sky-600 focus:outline-none"
            />
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label htmlFor="contract-fn" className="block text-xs font-semibold text-rose-800 mb-1">
                Costo Clínico del Falso Negativo (FN)
              </label>
              <textarea
                id="contract-fn"
                rows={2}
                value={contract.falseNegativeCost}
                onChange={(e) => onUpdateContract({ falseNegativeCost: e.target.value })}
                className="w-full rounded-lg border border-rose-200 bg-rose-50/40 px-3 py-2 text-xs text-slate-800 focus:border-rose-500 focus:outline-none"
              />
            </div>
            <div>
              <label htmlFor="contract-fp" className="block text-xs font-semibold text-amber-800 mb-1">
                Costo Operativo del Falso Positivo (FP)
              </label>
              <textarea
                id="contract-fp"
                rows={2}
                value={contract.falsePositiveCost}
                onChange={(e) => onUpdateContract({ falsePositiveCost: e.target.value })}
                className="w-full rounded-lg border border-amber-200 bg-amber-50/40 px-3 py-2 text-xs text-slate-800 focus:border-amber-500 focus:outline-none"
              />
            </div>
          </div>
        </div>

        <div className="min-w-0 md:col-span-1 lg:col-span-6 rounded-xl border border-slate-200 bg-white p-4 sm:p-6 space-y-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Métrica Principal de Optimización
            </h2>
            <p className="text-xs text-slate-500">
              Esta métrica determina automáticamente qué modelo recibe la insignia de ganador en la fase Execute.
            </p>
          </div>

          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
            {METRIC_OPTIONS.map((opt) => {
              const selected = contract.optimizationMetric === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => onUpdateContract({ optimizationMetric: opt.id })}
                  className={`rounded-lg border p-3.5 text-left transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 ${
                    selected
                      ? 'border-sky-600 bg-sky-50/70'
                      : 'border-slate-200 bg-white hover:bg-slate-50'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-semibold text-slate-900">{opt.title}</span>
                    <span
                      className={`text-xs font-mono ${
                        selected ? 'text-sky-700 font-semibold' : 'text-slate-400'
                      }`}
                    >
                      {selected ? 'Activa' : 'Elegir'}
                    </span>
                  </div>
                  <p className="mt-1 font-mono text-[11px] text-slate-500">{opt.formula}</p>
                  <p className="mt-1.5 text-xs leading-relaxed text-slate-600">{opt.clinicalUse}</p>
                </button>
              );
            })}
          </div>

          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5 text-xs leading-relaxed text-slate-700">
            <p className="font-semibold text-slate-900">
              ¿Por qué el Accuracy es engañoso en salud con desbalanceo?
            </p>
            <p className="mt-1">
              Si solo el 18% de los pacientes presenta abandono clínico, un modelo trivial que prediga
              siempre &quot;sin riesgo&quot; obtendría un <strong className="font-mono">82.0%</strong> de Accuracy,
              pero tendría <strong className="font-mono text-rose-700">0% de Recall</strong>, dejando
              sin intervención al 100% de los pacientes críticos.
            </p>
          </div>
        </div>
      </section>

      {/* Next Phase Action */}
      <div className="flex items-center justify-end border-t border-slate-200 pt-5">
        <button
          type="button"
          disabled={!dataset || !targetInfo?.isValidBinary || dataset.featureColumns.length === 0}
          onClick={onNextPhase}
          className="inline-flex min-h-[44px] w-full items-center justify-center gap-2 rounded-lg bg-sky-700 px-5 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-sky-800 disabled:cursor-not-allowed disabled:bg-slate-300 sm:w-auto"
        >
          <span>Continuar a Fase 2: Analyze (EDA)</span>
          <ArrowRight className="h-4 w-4" aria-hidden="true" />
        </button>
      </div>
    </div>
  );
}
