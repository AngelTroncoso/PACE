import 'dotenv/config';
import express from 'express';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = Number(process.env.PORT) || 3000;

app.use(express.json({ limit: '2mb' }));

app.get('/data/pacientes_triaje_pace.csv', (req, res) => {
  const csvPath = path.resolve(__dirname, 'data', 'pacientes_triaje_pace.csv');
  if (!fs.existsSync(csvPath)) {
    res.status(404).json({ error: 'Archivo pacientes_triaje_pace.csv no encontrado.' });
    return;
  }
  res.setHeader('Content-Type', 'text/csv; charset=utf-8');
  res.setHeader('Access-Control-Allow-Origin', '*');
  if (req.query.download === '1') {
    res.setHeader(
      'Content-Disposition',
      'attachment; filename="pacientes_triaje_pace.csv"'
    );
  }
  res.sendFile(csvPath);
});

interface ReportPayload {
  datasetName: string;
  totalRows: number;
  positiveRatePct: string;
  targetColumn: string;
  optimizationMetric: string;
  clinicalContract: {
    objectiveTitle: string;
    clinicalContext: string;
    falseNegativeCost: string;
    falsePositiveCost: string;
  };
  winnerModel: {
    modelName: string;
    runLabel: string;
    rocAuc: number;
    prAuc: number;
    brierScore?: number;
    isCalibrated?: boolean;
    cvSummary?: {
      folds: number;
      rocAucMean: number;
      rocAucStd: number;
      recallMean: number;
      recallStd: number;
    };
    hyperparamsSummary: string;
    preprocessingSummary: string;
  };
  activeThresholdEvaluation: {
    modelName: string;
    threshold: number;
    recall: number;
    precision: number;
    f1: number;
    specificity: number;
    accuracy: number;
    referralRate: number;
    tp: number;
    fp: number;
    fn: number;
    tn: number;
  };
  leaderboard: Array<{
    modelName: string;
    runLabel: string;
    recall: number;
    precision: number;
    f1: number;
    rocAuc: number;
    prAuc: number;
    accuracy: number;
  }>;
  topFeatures: Array<{
    feature: string;
    importance: number;
  }>;
}

app.post('/api/report', async (req, res) => {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    res.status(503).json({
      error:
        'La clave GEMINI_API_KEY no está configurada en el entorno del servidor. Configúrala en Settings > Secrets.',
    });
    return;
  }

  const body = req.body as ReportPayload | undefined;
  if (!body || !body.winnerModel || !body.activeThresholdEvaluation) {
    res.status(400).json({
      error: 'Faltan métricas del tablero para generar el reporte ejecutivo.',
    });
    return;
  }

  try {
    const ai = new GoogleGenAI({
      apiKey,
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build',
        },
      },
    });

    const cvLine = body.winnerModel.cvSummary
      ? `- Validación Cruzada (${body.winnerModel.cvSummary.folds}-Fold Estratificado): ROC-AUC ${(body.winnerModel.cvSummary.rocAucMean).toFixed(3)} ± ${body.winnerModel.cvSummary.rocAucStd.toFixed(3)} | Recall ${(body.winnerModel.cvSummary.recallMean * 100).toFixed(1)}% ± ${(body.winnerModel.cvSummary.recallStd * 100).toFixed(1)}%`
      : '';
    const brierLine =
      body.winnerModel.brierScore !== undefined
        ? `- Calibración de Probabilidades: Brier Score ${body.winnerModel.brierScore.toFixed(3)} (${body.winnerModel.isCalibrated ? 'Platt Scaling aplicado' : 'Sin recalibrar'})`
        : '';

    const prompt = `Actúa como Director Médico de Ciencia de Datos y Bioestadística Clínica. Redacta un Reporte Ejecutivo Clínico riguroso, estructurado y accionable en español para la dirección médica de un hospital, evaluando los resultados reales obtenidos bajo el marco PACE (Plan, Analyze, Construct, Execute).

DATOS DEL ESTUDIO:
- Dataset: ${body.datasetName} (n=${body.totalRows} pacientes)
- Variable Objetivo: ${body.targetColumn} (Prevalencia de clase positiva: ${body.positiveRatePct}%)
- Objetivo clínico: ${body.clinicalContract.objectiveTitle}
- Contexto asistencial: ${body.clinicalContract.clinicalContext}
- Impacto de Falso Negativo: ${body.clinicalContract.falseNegativeCost}
- Impacto de Falso Positivo: ${body.clinicalContract.falsePositiveCost}
- Métrica principal de optimización (Fase Plan): ${body.optimizationMetric}

MODELO GANADOR SEGÚN LA MÉTRICA PLAN:
- Modelo: ${body.winnerModel.modelName} (${body.winnerModel.runLabel})
- ROC-AUC: ${body.winnerModel.rocAuc.toFixed(3)} | PR-AUC: ${body.winnerModel.prAuc.toFixed(3)}
${brierLine}
${cvLine}
- Preprocesamiento: ${body.winnerModel.preprocessingSummary}
- Hiperparámetros: ${body.winnerModel.hyperparamsSummary}

SIMULACIÓN EN VIVO DEL UMBRAL OPERATIVO (${body.activeThresholdEvaluation.modelName}):
- Umbral de decisión elegido: ${body.activeThresholdEvaluation.threshold.toFixed(2)}
- Matriz de confusión (conjunto Test): VP=${body.activeThresholdEvaluation.tp}, FN=${body.activeThresholdEvaluation.fn}, FP=${body.activeThresholdEvaluation.fp}, VN=${body.activeThresholdEvaluation.tn}
- Sensibilidad (Recall): ${(body.activeThresholdEvaluation.recall * 100).toFixed(1)}%
- Precisión (VPP): ${(body.activeThresholdEvaluation.precision * 100).toFixed(1)}%
- Especificidad: ${(body.activeThresholdEvaluation.specificity * 100).toFixed(1)}%
- F1-Score: ${(body.activeThresholdEvaluation.f1 * 100).toFixed(1)}%
- Tasa de pacientes derivados a intervención: ${(body.activeThresholdEvaluation.referralRate * 100).toFixed(1)}%

TABLA COMPARATIVA DE MODELOS ENTRENADOS:
${body.leaderboard
  .map(
    (m) =>
      `- ${m.modelName} [${m.runLabel}]: Recall=${(m.recall * 100).toFixed(1)}%, Precision=${(m.precision * 100).toFixed(1)}%, F1=${(m.f1 * 100).toFixed(1)}%, ROC-AUC=${m.rocAuc.toFixed(3)}, PR-AUC=${m.prAuc.toFixed(3)}`
  )
  .join('\n')}

VARIABLES CLÍNICAS MÁS INFLUYENTES (Feature Importance):
${body.topFeatures
  .slice(0, 6)
  .map((f, i) => `${i + 1}. ${f.feature}: ${(f.importance * 100).toFixed(1)}%`)
  .join('\n')}

INSTRUCCIONES DE FORMATO:
Estructura el informe exactamente con estas 4 secciones claras en texto limpio (sin bloques de código):
1. Resumen Ejecutivo Clínico y Decisión del Modelo
2. Balance Riesgo-Beneficio del Umbral Operativo (${body.activeThresholdEvaluation.threshold.toFixed(2)})
3. Interpretabilidad Clínica de los Biomarcadores Principales
4. Recomendaciones de Despliegue, Monitoreo y Limitaciones del Estudio`;

    const response = await ai.models.generateContent({
      model: 'gemini-4-hydrogen',
      contents: prompt,
      config: {
        systemInstruction:
          'Eres un científico de datos clínico senior. Escribe de forma clara, precisa, basada estrictamente en las métricas proporcionadas y orientada a decisiones hospitalarias.',
      },
    });

    const reportText = response.text;
    if (!reportText) {
      res.status(502).json({
        error: 'El modelo no devolvió contenido para el reporte ejecutivo.',
      });
      return;
    }

    res.json({ report: reportText });
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Error desconocido al consultar Gemini API';
    res.status(500).json({
      error: `Error al generar el reporte ejecutivo: ${message}`,
    });
  }
});

async function startServer() {
  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`PACE Clinical Triage Studio server running on http://0.0.0.0:${PORT}`);
  });
}

startServer();
