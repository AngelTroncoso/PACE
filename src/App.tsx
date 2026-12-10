import { useCallback, useEffect, useState } from 'react';
import { HeaderStepper } from './components/HeaderStepper';
import { PhaseAnalyze } from './components/PhaseAnalyze';
import { PhaseConstruct } from './components/PhaseConstruct';
import { PhaseExecute } from './components/PhaseExecute';
import { PhasePlan } from './components/PhasePlan';
import {
  computeDescriptiveStats,
  detectBinaryTargetInfo,
  generateClinicalDemoDataset,
  parseSpreadsheetBuffer,
} from './ml/dataset';
import { runExperiment } from './ml/runner';
import type {
  ClinicalContract,
  DatasetState,
  ExperimentRun,
  ModelHyperparams,
  PacePhase,
  PreprocessingConfig,
} from './types/pace';

const BASELINE_PREPROCESSING: PreprocessingConfig = {
  imputeMissing: true,
  scaling: 'standard',
  logTransformSkewed: false,
  balancedClassWeights: false,
  imbalanceStrategy: 'none',
  plattCalibration: false,
  enableCrossValidation: true,
};

const TUNED_PREPROCESSING: PreprocessingConfig = {
  imputeMissing: true,
  scaling: 'standard',
  logTransformSkewed: true,
  balancedClassWeights: true,
  imbalanceStrategy: 'class_weights',
  plattCalibration: true,
  enableCrossValidation: true,
};

const BASELINE_HYPERPARAMS: ModelHyperparams = {
  logistic: { c: 1.0, iterations: 100 },
  randomForest: { nEstimators: 15, maxDepth: 4 },
  xgboost: { nEstimators: 20, maxDepth: 3, learningRate: 0.1 },
};

const TUNED_HYPERPARAMS: ModelHyperparams = {
  logistic: { c: 1.5, iterations: 180 },
  randomForest: { nEstimators: 35, maxDepth: 6 },
  xgboost: { nEstimators: 45, maxDepth: 4, learningRate: 0.12 },
};

export default function App() {
  const [activePhase, setActivePhase] = useState<PacePhase>('plan');

  useEffect(() => {
    window.scrollTo({ top: 0, behavior: 'instant' });
  }, [activePhase]);
  const [dataset, setDataset] = useState<DatasetState | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [isLoadingUrl, setIsLoadingUrl] = useState<boolean>(false);
  const [experiments, setExperiments] = useState<ExperimentRun[]>([]);
  const [isTraining, setIsTraining] = useState<boolean>(false);

  const [contract, setContract] = useState<ClinicalContract>({
    objectiveTitle:
      'Minimizar Falsos Negativos en el triaje de abandono y descompensación clínica ambulatoria',
    clinicalContext:
      'Cohorte de seguimiento crónico. Los pacientes clasificados en alto riesgo son derivados a contacto prioritario de enfermería y revisión de biomarcadores en 48 h.',
    falseNegativeCost:
      'Alto: paciente crítico no detectado abandona tratamiento con riesgo de reingreso de urgencia.',
    falsePositiveCost:
      'Moderado: llamada preventiva de enfermería y verificación de adherencia sin riesgo clínico.',
    optimizationMetric: 'recall',
  });

  const [preprocessing, setPreprocessing] = useState<PreprocessingConfig>(TUNED_PREPROCESSING);
  const [hyperparams, setHyperparams] = useState<ModelHyperparams>(BASELINE_HYPERPARAMS);

  const handleLoadDemo = useCallback(() => {
    const { rows, columns } = generateClinicalDemoDataset(600, 202604);
    const stats = computeDescriptiveStats(rows, columns);
    const targetColumn = 'riesgo_abandono';
    const featureColumns = columns.filter((c) => c !== targetColumn);

    setDataset({
      sourceName: 'Cohorte Clínica Demo (n=600)',
      isDemo: true,
      rows,
      columns,
      targetColumn,
      featureColumns,
      stats,
    });
    setUploadError(null);
    setExperiments([]);
  }, []);

  const applyParsedDataset = useCallback(
    (rows: DatasetState['rows'], columns: string[], sourceName: string) => {
      const stats = computeDescriptiveStats(rows, columns);

      let targetColumn = columns[columns.length - 1];
      for (let i = columns.length - 1; i >= 0; i--) {
        const info = detectBinaryTargetInfo(rows, columns[i]);
        if (info.isValidBinary) {
          targetColumn = columns[i];
          break;
        }
      }

      const featureColumns = columns.filter((c) => c !== targetColumn);
      setDataset({
        sourceName,
        isDemo: false,
        rows,
        columns,
        targetColumn,
        featureColumns,
        stats,
      });
      setExperiments([]);
    },
    []
  );

  const handleUploadFile = useCallback(
    async (file: File) => {
      setUploadError(null);
      try {
        const buffer = await file.arrayBuffer();
        const { rows, columns } = parseSpreadsheetBuffer(buffer, file.name);
        applyParsedDataset(rows, columns, file.name);
      } catch (err) {
        setUploadError(
          err instanceof Error
            ? err.message
            : 'No se pudo procesar el archivo. Verifica que sea .xlsx, .xls o .csv válido.'
        );
      }
    },
    [applyParsedDataset]
  );

  const handleLoadFromUrl = useCallback(
    async (rawUrl: string) => {
      const trimmed = rawUrl.trim();
      if (!trimmed) {
        setUploadError('Ingresa una URL válida de archivo CSV o Excel.');
        return;
      }

      let resolvedUrl: URL;
      try {
        if (trimmed.startsWith('//')) {
          throw new Error('URL inválida');
        }
        resolvedUrl = new URL(trimmed, window.location.origin);
        if (resolvedUrl.protocol !== 'http:' && resolvedUrl.protocol !== 'https:') {
          throw new Error('Solo se admiten enlaces HTTP, HTTPS o rutas locales /data/.');
        }
      } catch (err) {
        setUploadError(
          err instanceof Error
            ? err.message
            : 'La URL ingresada no tiene un formato válido.'
        );
        return;
      }

      setIsLoadingUrl(true);
      setUploadError(null);

      try {
        const response = await fetch(resolvedUrl.toString(), { cache: 'no-store' });
        if (!response.ok) {
          throw new Error(
            `No se pudo descargar el archivo (HTTP ${response.status}). Verifica que el enlace directo esté disponible.`
          );
        }

        const buffer = await response.arrayBuffer();
        const rawSegment = resolvedUrl.pathname.split('/').filter(Boolean).pop() ?? '';
        const cleanName = decodeURIComponent(rawSegment) || 'cohorte_remota.csv';
        const { rows, columns } = parseSpreadsheetBuffer(buffer, cleanName);
        applyParsedDataset(rows, columns, cleanName);
      } catch (err) {
        setUploadError(
          err instanceof Error
            ? err.message
            : 'Error al cargar el dataset desde la URL. Verifica CORS y el formato del archivo.'
        );
      } finally {
        setIsLoadingUrl(false);
      }
    },
    [applyParsedDataset]
  );

  const handleChangeTarget = (newTarget: string) => {
    if (!dataset) return;
    setDataset({
      ...dataset,
      targetColumn: newTarget,
      featureColumns: dataset.columns.filter((c) => c !== newTarget),
    });
    setExperiments([]);
  };

  const handleToggleFeature = (col: string) => {
    if (!dataset || col === dataset.targetColumn) return;
    const exists = dataset.featureColumns.includes(col);
    const updated = exists
      ? dataset.featureColumns.filter((c) => c !== col)
      : [...dataset.featureColumns, col];
    setDataset({ ...dataset, featureColumns: updated });
  };

  const handleSelectAllFeatures = (selected: boolean) => {
    if (!dataset) return;
    setDataset({
      ...dataset,
      featureColumns: selected
        ? dataset.columns.filter((c) => c !== dataset.targetColumn)
        : [],
    });
  };

  const handleApplyPreset = (preset: 'baseline' | 'tuned') => {
    if (preset === 'baseline') {
      setPreprocessing(BASELINE_PREPROCESSING);
      setHyperparams(BASELINE_HYPERPARAMS);
    } else {
      setPreprocessing(TUNED_PREPROCESSING);
      setHyperparams(TUNED_HYPERPARAMS);
    }
  };

  const handleTrainExperiment = (label: string) => {
    if (!dataset || dataset.featureColumns.length === 0) return;
    setIsTraining(true);

    // Yield one frame so the button updates cleanly before synchronous CPU training (~150-250ms)
    setTimeout(() => {
      try {
        const runId = experiments.length + 1;
        const result = runExperiment({
          runId,
          label,
          rows: dataset.rows,
          featureColumns: dataset.featureColumns,
          targetColumn: dataset.targetColumn,
          columnStats: dataset.stats,
          preprocessing,
          hyperparams,
        });
        setExperiments((prev) => [...prev, result]);
      } finally {
        setIsTraining(false);
      }
    }, 20);
  };

  return (
    <div className="min-h-screen w-full overflow-x-clip bg-slate-50 text-slate-900 flex flex-col">
      <HeaderStepper
        activePhase={activePhase}
        onSelectPhase={setActivePhase}
        hasDataset={dataset !== null}
        hasTrainedModels={experiments.length > 0}
        onLoadDemo={handleLoadDemo}
      />

      <main className="mx-auto w-full max-w-[1536px] flex-1 px-3.5 py-5 sm:px-6 sm:py-8 lg:px-8 2xl:px-10">
        {activePhase === 'plan' && (
          <PhasePlan
            dataset={dataset}
            uploadError={uploadError}
            isLoadingUrl={isLoadingUrl}
            contract={contract}
            onUploadFile={handleUploadFile}
            onLoadDemo={handleLoadDemo}
            onLoadFromUrl={handleLoadFromUrl}
            onChangeTarget={handleChangeTarget}
            onToggleFeature={handleToggleFeature}
            onSelectAllFeatures={handleSelectAllFeatures}
            onUpdateContract={(patch) => setContract((c) => ({ ...c, ...patch }))}
            onNextPhase={() => setActivePhase('analyze')}
          />
        )}

        {activePhase === 'analyze' && dataset && (
          <PhaseAnalyze dataset={dataset} onNextPhase={() => setActivePhase('construct')} />
        )}

        {activePhase === 'construct' && dataset && (
          <PhaseConstruct
            preprocessing={preprocessing}
            hyperparams={hyperparams}
            experiments={experiments}
            optimizationMetric={contract.optimizationMetric}
            isTraining={isTraining}
            onChangePreprocessing={(patch) =>
              setPreprocessing((prev) => ({ ...prev, ...patch }))
            }
            onChangeHyperparams={(patch) =>
              setHyperparams((prev) => ({ ...prev, ...patch }))
            }
            onApplyPreset={handleApplyPreset}
            onTrainExperiment={handleTrainExperiment}
            onNextPhase={() => setActivePhase('execute')}
          />
        )}

        {activePhase === 'execute' && dataset && (
          <PhaseExecute
            dataset={dataset}
            contract={contract}
            experiments={experiments}
          />
        )}
      </main>
    </div>
  );
}
