import { useMemo, useState } from 'react';
import { ArrowRight } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ClinicalVisualFrame } from './ClinicalVisualFrame';
import {
  computeCorrelationMatrix,
  computeHistogramBins,
  detectBinaryTargetInfo,
} from '../ml/dataset';
import type { DatasetState } from '../types/pace';

interface PhaseAnalyzeProps {
  dataset: DatasetState;
  onNextPhase: () => void;
}

function getCorrelationCellStyle(r: number): { bg: string; text: string } {
  const abs = Math.abs(r);
  if (r >= 0.6) return { bg: 'bg-sky-700', text: 'text-white' };
  if (r >= 0.35) return { bg: 'bg-sky-500/80', text: 'text-white' };
  if (r >= 0.15) return { bg: 'bg-sky-100', text: 'text-sky-950' };
  if (r <= -0.6) return { bg: 'bg-rose-700', text: 'text-white' };
  if (r <= -0.35) return { bg: 'bg-rose-500/80', text: 'text-white' };
  if (r <= -0.15) return { bg: 'bg-rose-100', text: 'text-rose-950' };
  if (abs < 0.15) return { bg: 'bg-slate-50', text: 'text-slate-700' };
  return { bg: 'bg-slate-100', text: 'text-slate-800' };
}

export function PhaseAnalyze({ dataset, onNextPhase }: PhaseAnalyzeProps) {
  const numericColumns = useMemo(
    () =>
      dataset.stats
        .filter((s) => s.inferredType === 'numeric' && s.name !== dataset.targetColumn)
        .map((s) => s.name),
    [dataset.stats, dataset.targetColumn]
  );

  const defaultHistCol = useMemo(() => {
    // Prefer a skewed numeric feature if present (like proteina_c_reactiva)
    const skewed = dataset.stats.find(
      (s) =>
        s.inferredType === 'numeric' &&
        s.name !== dataset.targetColumn &&
        Math.abs(s.skewness ?? 0) > 0.8
    );
    return skewed?.name ?? numericColumns[0] ?? '';
  }, [dataset.stats, dataset.targetColumn, numericColumns]);

  const [selectedHistCol, setSelectedHistCol] = useState<string>(defaultHistCol);
  const [applyLog1p, setApplyLog1p] = useState<boolean>(false);

  const activeHistCol = numericColumns.includes(selectedHistCol)
    ? selectedHistCol
    : defaultHistCol;

  const targetInfo = useMemo(
    () => detectBinaryTargetInfo(dataset.rows, dataset.targetColumn),
    [dataset.rows, dataset.targetColumn]
  );

  const classDistData = useMemo(
    () => [
      {
        name: `Negativo (${targetInfo.negativeLabel})`,
        count: targetInfo.negativeCount,
        pct:
          targetInfo.validCount > 0
            ? Number(((targetInfo.negativeCount / targetInfo.validCount) * 100).toFixed(1))
            : 0,
        fill: '#0284c7',
      },
      {
        name: `Positivo (${targetInfo.positiveLabel})`,
        count: targetInfo.positiveCount,
        pct:
          targetInfo.validCount > 0
            ? Number(((targetInfo.positiveCount / targetInfo.validCount) * 100).toFixed(1))
            : 0,
        fill: '#e11d48',
      },
    ],
    [targetInfo]
  );

  const rawHist = useMemo(
    () =>
      activeHistCol
        ? computeHistogramBins(dataset.rows, activeHistCol, false, 12)
        : { bins: [], skewness: 0, canLogTransform: false },
    [dataset.rows, activeHistCol]
  );

  const activeHist = useMemo(
    () =>
      activeHistCol
        ? computeHistogramBins(dataset.rows, activeHistCol, applyLog1p, 12)
        : { bins: [], skewness: 0, canLogTransform: false },
    [dataset.rows, activeHistCol, applyLog1p]
  );

  const corrMatrix = useMemo(() => {
    const corrCols = [...numericColumns];
    const targetStat = dataset.stats.find((s) => s.name === dataset.targetColumn);
    if (targetStat?.inferredType === 'numeric' && !corrCols.includes(dataset.targetColumn)) {
      corrCols.push(dataset.targetColumn);
    }
    return computeCorrelationMatrix(dataset.rows, corrCols);
  }, [dataset.rows, dataset.stats, dataset.targetColumn, numericColumns]);

  return (
    <div className="space-y-6 sm:space-y-8">
      {/* Intro Visual Split */}
      <section className="grid grid-cols-1 items-stretch overflow-hidden rounded-xl border border-slate-200 bg-white md:grid-cols-12">
        <div className="min-w-0 flex flex-col justify-between gap-4 p-4 sm:p-6 md:col-span-7 lg:col-span-8">
          <div className="max-w-3xl space-y-1.5">
            <p className="text-xs font-semibold tracking-wide text-sky-700">
              Fase 02 · Análisis Exploratorio de Datos (EDA)
            </p>
            <h1 className="text-xl font-bold tracking-tight text-slate-900 sm:text-2xl lg:text-3xl">
              Perfil estadístico, asimetría y correlaciones clínicas
            </h1>
            <p className="text-sm leading-relaxed text-slate-600 sm:text-base">
              Inspecciona valores faltantes, sesgo en biomarcadores y relaciones lineales con el
              riesgo objetivo antes de diseñar las transformaciones de la fase Construct.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 border-t border-slate-100 pt-3.5 font-mono text-xs text-slate-600 sm:gap-x-4">
            <span className="font-semibold text-slate-900">{dataset.rows.length} pacientes</span>
            <span aria-hidden="true">·</span>
            <span>{numericColumns.length} numéricas</span>
            <span aria-hidden="true">·</span>
            <span>{dataset.columns.length - numericColumns.length - 1} categóricas</span>
          </div>
        </div>

        <ClinicalVisualFrame
          src="/src/assets/images/visual_biomarker_scan_1796933518814.jpg"
          alt="Chip microfluídico de diagnóstico con estructura proteica y biomarcadores iluminados"
          kicker="Exploración · Biomarcadores"
          caption="Detección de asimetría y corrección log1p"
          className="aspect-[16/10] max-h-[200px] border-t border-slate-200 md:aspect-auto md:max-h-none md:col-span-5 md:min-h-[185px] md:border-t-0 md:border-l lg:col-span-4"
        />
      </section>

      {/* Descriptive Statistics Table */}
      <section className="min-w-0 rounded-xl border border-slate-200 bg-white p-4 sm:p-6 space-y-4">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Estadísticas Descriptivas por Variable
          </h2>
          <p className="text-xs text-slate-500">
            Variables con |Asimetría| ≥ 0.75 son candidatas directas a transformación logarítmica (<code className="font-mono">log1p</code>).
          </p>
        </div>

        <div className="overflow-x-auto rounded-lg border border-slate-200">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                <th className="px-3.5 py-2.5 font-semibold">Variable</th>
                <th className="px-3.5 py-2.5 font-semibold">Tipo</th>
                <th className="px-3.5 py-2.5 font-semibold text-right">Media</th>
                <th className="px-3.5 py-2.5 font-semibold text-right">Mediana</th>
                <th className="px-3.5 py-2.5 font-semibold text-right">Desv. Estándar</th>
                <th className="px-3.5 py-2.5 font-semibold text-right">% Nulos</th>
                <th className="px-3.5 py-2.5 font-semibold text-right">Asimetría (Skewness)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {dataset.stats.map((st) => {
                const highSkew =
                  st.inferredType === 'numeric' && Math.abs(st.skewness ?? 0) >= 0.75;
                const hasNulls = st.nullPct > 0;
                return (
                  <tr key={st.name} className="hover:bg-slate-50/80">
                    <td className="px-3.5 py-2.5 font-mono font-medium text-slate-900 whitespace-nowrap">
                      {st.name}
                      {st.name === dataset.targetColumn && (
                        <span className="ml-2 text-[11px] font-sans font-semibold text-rose-700">
                          Target
                        </span>
                      )}
                    </td>
                    <td className="px-3.5 py-2.5 text-slate-600 whitespace-nowrap">
                      {st.inferredType === 'numeric' ? 'Numérica' : `Categórica (${st.uniqueCount})`}
                    </td>
                    <td className="px-3.5 py-2.5 text-right font-mono text-slate-800">
                      {st.mean !== undefined ? st.mean.toFixed(2) : '—'}
                    </td>
                    <td className="px-3.5 py-2.5 text-right font-mono text-slate-800">
                      {st.median !== undefined ? st.median.toFixed(2) : '—'}
                    </td>
                    <td className="px-3.5 py-2.5 text-right font-mono text-slate-800">
                      {st.stdDev !== undefined ? st.stdDev.toFixed(2) : '—'}
                    </td>
                    <td
                      className={`px-3.5 py-2.5 text-right font-mono ${
                        hasNulls ? 'font-semibold text-amber-700' : 'text-slate-600'
                      }`}
                    >
                      {st.nullPct.toFixed(1)}%
                    </td>
                    <td
                      className={`px-3.5 py-2.5 text-right font-mono ${
                        highSkew ? 'font-semibold text-sky-700' : 'text-slate-700'
                      }`}
                    >
                      {st.skewness !== undefined ? st.skewness.toFixed(2) : '—'}
                      {highSkew && (
                        <span className="ml-1.5 font-sans text-[11px] font-normal text-sky-700">
                          (Sesgada)
                        </span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Class Distribution + Interactive Histogram */}
      <section className="grid grid-cols-1 gap-5 sm:gap-6 lg:grid-cols-12">
        {/* Class Distribution Chart */}
        <div className="min-w-0 lg:col-span-4 rounded-xl border border-slate-200 bg-white p-4 sm:p-6 space-y-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Distribución de Clases ({dataset.targetColumn})
            </h2>
            <p className="text-xs text-slate-500">
              Proporción observada en la cohorte completa (n={targetInfo.validCount}).
            </p>
          </div>

          <div className="h-56 w-full sm:h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={classDistData} margin={{ top: 10, right: 12, left: -10, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis dataKey="name" tick={{ fontSize: 12, fill: '#475569' }} />
                <YAxis tick={{ fontSize: 12, fill: '#475569' }} />
                <Tooltip
                  formatter={(value: unknown, _name: unknown, item: { payload?: { pct?: number } }) => [
                    `${value} pacientes (${item?.payload?.pct ?? 0}%)`,
                    'Conteo',
                  ]}
                />
                <Bar dataKey="count" radius={[6, 6, 0, 0]} maxBarSize={68}>
                  {classDistData.map((entry, idx) => (
                    <Cell key={idx} fill={entry.fill} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-3 text-xs text-slate-600">
            <span>Tasa positiva: <strong className="font-mono text-rose-700">{(targetInfo.positiveRate * 100).toFixed(1)}%</strong></span>
            <span>Ratio Neg:Pos = <strong className="font-mono text-slate-900">{targetInfo.positiveCount > 0 ? (targetInfo.negativeCount / targetInfo.positiveCount).toFixed(1) : '—'}:1</strong></span>
          </div>
        </div>

        {/* Interactive Histogram with log1p toggle */}
        <div className="min-w-0 lg:col-span-8 rounded-xl border border-slate-200 bg-white p-4 sm:p-6 space-y-4">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Histograma Interactivo y Corrección de Sesgo
              </h2>
              <p className="text-xs text-slate-500">
                Activa <code className="font-mono">log1p(x)</code> para observar cómo se simetriza la distribución en variables sesgadas.
              </p>
            </div>

            <div className="flex flex-col gap-2 sm:flex-row sm:flex-wrap sm:items-center sm:gap-3">
              <label htmlFor="hist-var-select" className="sr-only">
                Variable numérica para histograma
              </label>
              <select
                id="hist-var-select"
                value={activeHistCol}
                onChange={(e) => setSelectedHistCol(e.target.value)}
                className="min-h-[38px] w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-mono text-slate-900 focus:border-sky-600 focus:outline-none sm:w-auto"
              >
                {numericColumns.map((col) => (
                  <option key={col} value={col}>
                    {col}
                  </option>
                ))}
              </select>

              <label className="inline-flex min-h-[38px] w-full cursor-pointer items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-100 sm:w-auto">
                <input
                  type="checkbox"
                  checked={applyLog1p}
                  disabled={!rawHist.canLogTransform}
                  onChange={(e) => setApplyLog1p(e.target.checked)}
                  className="h-3.5 w-3.5 shrink-0 rounded border-slate-300 text-sky-700"
                />
                <span>Aplicar Transformación Logarítmica (log1p)</span>
              </label>
            </div>
          </div>

          <div className="h-56 w-full sm:h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={activeHist.bins} margin={{ top: 10, right: 12, left: -10, bottom: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis
                  dataKey="label"
                  tick={{ fontSize: 10, fill: '#475569' }}
                  interval={1}
                />
                <YAxis tick={{ fontSize: 12, fill: '#475569' }} />
                <Tooltip
                  formatter={(value: unknown) => [`${value} pacientes`, 'Frecuencia']}
                  labelFormatter={(label) => `Intervalo: ${label}`}
                />
                <Bar
                  dataKey="count"
                  fill={applyLog1p ? '#059669' : '#0284c7'}
                  radius={[4, 4, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-3 text-xs text-slate-600">
            <span>
              Asimetría original: <strong className="font-mono text-slate-900">{rawHist.skewness.toFixed(2)}</strong>
            </span>
            <span>
              Asimetría actual ({applyLog1p ? 'con log1p' : 'sin transformar'}):{' '}
              <strong
                className={`font-mono ${
                  Math.abs(activeHist.skewness) < 0.75 ? 'text-emerald-700' : 'text-amber-700'
                }`}
              >
                {activeHist.skewness.toFixed(2)}
              </strong>
            </span>
          </div>
        </div>
      </section>

      {/* Correlation Heatmap (CSS Grid) */}
      <section className="min-w-0 rounded-xl border border-slate-200 bg-white p-4 sm:p-6 space-y-4">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Matriz de Correlación de Pearson (Variables Numéricas y Target)
            </h2>
            <p className="text-xs text-slate-500">
              Identifica colinealidad entre predictores y asociación lineal directa con <code className="font-mono">{dataset.targetColumn}</code>.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-3 text-[11px] font-mono text-slate-600">
            <span className="inline-flex items-center gap-1">
              <span className="inline-block h-3 w-3 rounded bg-rose-600" /> r ≤ -0.35
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="inline-block h-3 w-3 rounded bg-slate-100 border border-slate-200" /> r ≈ 0
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="inline-block h-3 w-3 rounded bg-sky-700" /> r ≥ +0.35
            </span>
          </div>
        </div>

        <div className="overflow-x-auto">
          <div
            className="grid gap-1 min-w-[600px]"
            style={{
              gridTemplateColumns: `160px repeat(${corrMatrix.columns.length}, minmax(72px, 1fr))`,
            }}
          >
            <div />
            {corrMatrix.columns.map((col) => (
              <div
                key={`hdr-${col}`}
                title={col}
                className="truncate px-1.5 py-2 text-center font-mono text-[11px] font-semibold text-slate-600"
              >
                {col}
              </div>
            ))}

            {corrMatrix.columns.map((rowCol, i) => (
              <div key={`row-${rowCol}`} className="contents">
                <div
                  title={rowCol}
                  className="flex items-center truncate pr-2 font-mono text-[11px] font-semibold text-slate-700"
                >
                  {rowCol}
                </div>
                {corrMatrix.columns.map((colCol, j) => {
                  const val = corrMatrix.matrix[i][j];
                  const style = getCorrelationCellStyle(val);
                  return (
                    <div
                      key={`cell-${rowCol}-${colCol}`}
                      title={`${rowCol} × ${colCol}: r = ${val.toFixed(3)}`}
                      className={`flex h-10 items-center justify-center rounded font-mono text-xs font-medium ${style.bg} ${style.text}`}
                    >
                      {val.toFixed(2)}
                    </div>
                  );
                })}
              </div>
            ))}
          </div>
        </div>
      </section>

      <div className="flex items-center justify-end border-t border-slate-200 pt-5">
        <button
          type="button"
          onClick={onNextPhase}
          className="inline-flex min-h-[44px] w-full items-center justify-center gap-2 rounded-lg bg-sky-700 px-5 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-sky-800 sm:w-auto"
        >
          <span>Continuar a Fase 3: Construct (Modelado)</span>
          <ArrowRight className="h-4 w-4" aria-hidden="true" />
        </button>
      </div>
    </div>
  );
}
