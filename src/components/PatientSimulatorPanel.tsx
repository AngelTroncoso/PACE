import { useEffect, useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { useIsMobile } from '../hooks/useIsMobile';
import { toNumericOrNull } from '../ml/dataset';
import type { DatasetState, RawRow, TrainedModelResult } from '../types/pace';

interface PatientSimulatorPanelProps {
  dataset: DatasetState;
  activeModel: TrainedModelResult;
  threshold: number;
}

export function PatientSimulatorPanel({
  dataset,
  activeModel,
  threshold,
}: PatientSimulatorPanelProps) {
  const isMobile = useIsMobile(640);
  const [mode, setMode] = useState<'test_case' | 'custom'>('test_case');
  const [selectedTestIdx, setSelectedTestIdx] = useState<number>(0);

  const featureCols = useMemo(
    () => dataset.featureColumns.filter((c) => c !== dataset.targetColumn),
    [dataset.featureColumns, dataset.targetColumn]
  );

  // Build categorical options map from full dataset
  const categoricalOptions = useMemo(() => {
    const map = new Map<string, string[]>();
    for (const st of dataset.stats) {
      if (st.inferredType === 'categorical' && st.name !== dataset.targetColumn) {
        const vals = new Set<string>();
        for (const r of dataset.rows) {
          const v = r[st.name];
          if (v !== null && v !== undefined && String(v).trim() !== '') {
            vals.add(String(v).trim());
          }
        }
        map.set(st.name, Array.from(vals));
      }
    }
    return map;
  }, [dataset.rows, dataset.stats, dataset.targetColumn]);

  const defaultCustomRow = useMemo(() => {
    const row: RawRow = {};
    for (const col of featureCols) {
      const st = dataset.stats.find((s) => s.name === col);
      if (st?.inferredType === 'numeric') {
        row[col] = Number((st.median ?? st.mean ?? 0).toFixed(2));
      } else {
        const opts = categoricalOptions.get(col) ?? [];
        row[col] = opts[0] ?? '';
      }
    }
    return row;
  }, [featureCols, dataset.stats, categoricalOptions]);

  const [customRow, setCustomRow] = useState<RawRow>(defaultCustomRow);

  useEffect(() => {
    setCustomRow(defaultCustomRow);
  }, [defaultCustomRow]);

  const safeIdx = Math.min(selectedTestIdx, Math.max(0, activeModel.testRows.length - 1));
  const inspectedRow =
    mode === 'test_case'
      ? activeModel.testRows[safeIdx] ?? defaultCustomRow
      : customRow;

  const explanation = useMemo(
    () => activeModel.explainRow(inspectedRow),
    [activeModel, inspectedRow]
  );

  const isHighRisk = explanation.probability >= threshold;
  const actualOutcome =
    mode === 'test_case' ? activeModel.yTest[safeIdx] : undefined;

  const chartData = explanation.contributions.slice(0, 8).map((c) => ({
    label: c.feature,
    rawValue: c.rawValue,
    deltaPct: Number((c.contribution * 100).toFixed(2)),
  }));

  return (
    <section
      aria-label="Simulador Individual de Paciente y Explicabilidad Local"
      className="rounded-xl border border-slate-200 bg-white p-4 sm:p-6 space-y-5 overflow-hidden"
    >
      <div className="flex flex-col gap-3 border-b border-slate-100 pb-4 lg:flex-row lg:items-center lg:justify-between">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Simulador Individual de Paciente y Explicabilidad Local (Tipo SHAP)
          </h2>
          <p className="text-xs text-slate-500">
            Inspecciona un paciente del conjunto Test o modifica valores clínicos para ver qué variables empujan su riesgo individual.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1 rounded-lg bg-slate-100 p-1 self-start lg:self-auto">
          <button
            type="button"
            onClick={() => setMode('test_case')}
            className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
              mode === 'test_case'
                ? 'bg-white text-sky-800 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Paciente Test
          </button>
          <button
            type="button"
            onClick={() => setMode('custom')}
            className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
              mode === 'custom'
                ? 'bg-white text-sky-800 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Caso Clínico Personalizado
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left: Patient selector or interactive feature inputs */}
        <div className="min-w-0 lg:col-span-5 space-y-4">
          {mode === 'test_case' ? (
            <div className="space-y-3">
              <div>
                <label
                  htmlFor="test-patient-select"
                  className="block text-xs font-semibold text-slate-700 mb-1"
                >
                  Seleccionar Paciente Test (n={activeModel.testRows.length})
                </label>
                <select
                  id="test-patient-select"
                  value={safeIdx}
                  onChange={(e) => setSelectedTestIdx(Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-mono text-slate-900 focus:border-sky-600 focus:outline-none"
                >
                  {activeModel.testRows.map((_, idx) => {
                    const p = activeModel.yProb[idx] ?? 0;
                    const y = activeModel.yTest[idx] ?? 0;
                    return (
                      <option key={idx} value={idx}>
                        Paciente #{idx + 1} · P(riesgo)={(p * 100).toFixed(1)}% · Real={y}
                      </option>
                    );
                  })}
                </select>
              </div>

              <div className="overflow-hidden rounded-lg border border-slate-200">
                <table className="w-full text-left text-xs">
                  <tbody className="divide-y divide-slate-100">
                    {featureCols.map((col) => {
                      const val = inspectedRow[col];
                      return (
                        <tr key={col} className="bg-white">
                          <td className="px-3 py-1.5 font-mono text-slate-600">{col}</td>
                          <td className="px-3 py-1.5 text-right font-mono font-medium text-slate-900">
                            {val === null || val === undefined ? 'NULL' : String(val)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              {featureCols.map((col) => {
                const st = dataset.stats.find((s) => s.name === col);
                if (st?.inferredType === 'categorical') {
                  const opts = categoricalOptions.get(col) ?? [];
                  return (
                    <div key={col}>
                      <label
                        htmlFor={`custom-${col}`}
                        className="block text-[11px] font-mono font-semibold text-slate-700 mb-1 truncate"
                      >
                        {col}
                      </label>
                      <select
                        id={`custom-${col}`}
                        value={String(customRow[col] ?? '')}
                        onChange={(e) =>
                          setCustomRow((prev) => ({ ...prev, [col]: e.target.value }))
                        }
                        className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900 focus:border-sky-600 focus:outline-none"
                      >
                        {opts.map((o) => (
                          <option key={o} value={o}>
                            {o}
                          </option>
                        ))}
                      </select>
                    </div>
                  );
                }

                const numVal = toNumericOrNull(customRow[col]) ?? 0;
                return (
                  <div key={col}>
                    <label
                      htmlFor={`custom-${col}`}
                      className="block text-[11px] font-mono font-semibold text-slate-700 mb-1 truncate"
                    >
                      {col}
                    </label>
                    <input
                      id={`custom-${col}`}
                      type="number"
                      step="any"
                      value={numVal}
                      onChange={(e) =>
                        setCustomRow((prev) => ({
                          ...prev,
                          [col]: e.target.value === '' ? 0 : Number(e.target.value),
                        }))
                      }
                      className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 focus:border-sky-600 focus:outline-none"
                    />
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Right: Individual Prediction Readout + Local Feature Contributions */}
        <div className="min-w-0 lg:col-span-7 space-y-4">
          <div className="grid grid-cols-1 gap-3 border-b border-slate-100 pb-4 sm:grid-cols-3">
            <div>
              <p className="text-[11px] font-medium text-slate-500">Riesgo Individual Predicho</p>
              <p
                data-testid="patient-risk-readout"
                className={`mt-1 font-mono text-2xl font-bold sm:text-3xl ${
                  isHighRisk ? 'text-rose-700' : 'text-emerald-700'
                }`}
              >
                {(explanation.probability * 100).toFixed(1)}%
              </p>
            </div>
            <div>
              <p className="text-[11px] font-medium text-slate-500">
                Decisión con Umbral {threshold.toFixed(2)}
              </p>
              <p
                className={`mt-1 text-sm font-bold ${
                  isHighRisk ? 'text-rose-700' : 'text-emerald-700'
                }`}
              >
                {isHighRisk ? 'Alto Riesgo · Derivar' : 'Bajo Riesgo · Seguimiento habitual'}
              </p>
              <p className="mt-0.5 font-mono text-[11px] text-slate-500">
                Base cohorte: {(explanation.baseProbability * 100).toFixed(1)}%
              </p>
            </div>
            <div>
              <p className="text-[11px] font-medium text-slate-500">Desenlace Real</p>
              <p className="mt-1 font-mono text-sm font-semibold text-slate-900">
                {actualOutcome !== undefined
                  ? actualOutcome === 1
                    ? 'Positivo (1 · Evento clínico)'
                    : 'Negativo (0 · Sin evento)'
                  : 'Simulación Prospectiva'}
              </p>
            </div>
          </div>

          <div>
            <p className="mb-2 text-xs font-medium text-slate-600">
              Contribución marginal por variable respecto al perfil promedio de la cohorte (puntos porcentuales):
            </p>
            <div className="h-60 w-full sm:h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={chartData}
                  layout="vertical"
                  margin={{ top: 4, right: isMobile ? 12 : 20, left: isMobile ? 0 : 10, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                  <XAxis
                    type="number"
                    unit=" pp"
                    tick={{ fontSize: 10, fill: '#475569' }}
                  />
                  <YAxis
                    type="category"
                    dataKey="label"
                    width={isMobile ? 112 : 155}
                    tick={{ fontSize: isMobile ? 10 : 11, fill: '#1e293b' }}
                  />
                  <ReferenceLine x={0} stroke="#64748b" />
                  <Tooltip
                    formatter={(
                      val: unknown,
                      _name: unknown,
                      item: { payload?: { rawValue?: string } }
                    ) => [
                      `${Number(val) > 0 ? '+' : ''}${val} pp (valor: ${item?.payload?.rawValue ?? ''})`,
                      'Impacto en riesgo',
                    ]}
                  />
                  <Bar dataKey="deltaPct" radius={[0, 4, 4, 0]}>
                    {chartData.map((entry, idx) => (
                      <Cell
                        key={idx}
                        fill={entry.deltaPct >= 0 ? '#e11d48' : '#059669'}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
