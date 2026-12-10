<div align="center">

# PACE Clinical Triage Studio

**Estudio interactivo de Aprendizaje Supervisado Clínico bajo el marco PACE de Google (*Plan · Analyze · Construct · Execute*)**

[![React](https://img.shields.io/badge/React-19-0284c7?style=flat-square&logo=react&logoColor=white)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-Strict-0369a1?style=flat-square&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-v4-059669?style=flat-square&logo=tailwindcss&logoColor=white)](https://tailwindcss.com/)
[![Vite](https://img.shields.io/badge/Vite-8-0f172a?style=flat-square&logo=vite&logoColor=white)](https://vite.dev/)
[![Gemini API](https://img.shields.io/badge/Gemini_API-Executive_Report-0284c7?style=flat-square&logo=googlegemini&logoColor=white)](https://ai.google.dev/)

<br />

<img src="src/assets/images/hero_clinical_triage_1796933519132.jpg" alt="PACE Clinical Triage Studio — Estación de Diagnóstico Predictivo" width="100%" />

</div>

---

## Descripción General

**PACE Clinical Triage Studio** es una aplicación web full-stack diseñada para demostrar de extremo a extremo un flujo riguroso de **clasificación binaria en salud con desbalanceo de clases**. Todo el procesamiento de cohortes, validación estadística y entrenamiento de modelos se ejecuta **localmente en el navegador en TypeScript**, sin fugas de datos (*data leakage*), complementado con un endpoint seguro en Node/Express para generar reportes ejecutivos clínicos mediante Gemini.

### Capacidades Clave

- **Ingesta Real y Cohorte Demo**: Carga local de archivos `.xlsx`, `.xls` y `.csv` mediante SheetJS (`xlsx`), o cohorte sintética clínica incorporada (`n = 600` pacientes, prevalencia positiva `~18.8%` en `riesgo_abandono`).
- **Preprocesamiento sin Fuga de Datos**: Imputación mediana/moda, transformación `log1p` automática para variables sesgadas (`|skewness| ≥ 0.75`), *One-Hot Encoding*, escalado (`StandardScaler` / `MinMaxScaler`) y manejo de desbalanceo (*Class Weights* o **SMOTE 1:1** con *k=5* vecinos cercanos ajustados exclusivamente sobre Train).
- **Motor ML Real en el Navegador**: Entrenamiento y comparación simultánea de **Regresión Logística (L2)**, **Random Forest** y **XGBoost / Gradient Boosted Trees**, con calibración **Platt Scaling** fuera de muestra y **Validación Cruzada Estratificada 5-Fold** (media ± desviación estándar).
- **Simulador de Decisión Clínica en Vivo**: Control de umbral continuo (`0.05 – 0.95`), sugerencias automáticas (*F2-Score*, *Youden J*, *≤25% capacidad de derivación*), matriz de confusión 2×2, curvas ROC y Precision-Recall con marcador móvil, **Curva de Calibración (Brier Score)**, **Decision Curve Analysis (DCA)**, auditoría de equidad por subgrupos y explicabilidad individual por paciente.
- **Exportación y Reporte Ejecutivo**: Descarga directa de predicciones en `.csv`, resumen técnico en `.md`, vista lista para impresión/PDF y síntesis ejecutiva hospitalaria generada con `@google/genai` desde `/api/report`.

---

## Flujo Metodológico PACE

| Fase | Enfoque Principal | Módulos y Evidencia Interactiva | Visual |
| :--- | :--- | :--- | :---: |
| **01 · Plan** | Ingesta, mapa Target/Features y contrato clínico | Vista previa (10 filas), detección automática de desbalanceo (`< 30%`), contrato editable de costos FN/FP y selector de métrica guía (`Recall`, `F1`, `PR-AUC`, `ROC-AUC`). | <img src="src/assets/images/hero_clinical_triage_1796933519132.jpg" alt="Plan" width="140" /> |
| **02 · Analyze** | Perfil estadístico y análisis exploratorio (EDA) | Tabla descriptiva (media, mediana, DE, `% nulos`, asimetría), distribución de clases, histograma interactivo con toggle `log1p(x)` en vivo y matriz de correlación de Pearson. | <img src="src/assets/images/visual_biomarker_scan_1796933518814.jpg" alt="Analyze" width="140" /> |
| **03 · Construct** | Ingeniería de características e hiperparámetros | Checkboxes de imputación, `log1p`, SMOTE/pesos, escalado, Platt Scaling, 5-Fold CV, sliders por modelo, presets (*Baseline* / *Tuned Clínico*) e historial comparativo de corridas. | <img src="src/assets/images/visual_ml_ensemble_1796933519814.jpg" alt="Construct" width="140" /> |
| **04 · Execute** | Tablero clínico, calibración y equidad | Leaderboard comparativo, simulador de umbral en vivo, curvas ROC/PR/Calibración/DCA, auditoría de subgrupos, simulador de paciente individual con atribución local y reporte Gemini. | <img src="src/assets/images/visual_patient_shield_1796933520175.jpg" alt="Execute" width="140" /> |

---

## Arquitectura del Proyecto

```text
.
├── server.ts                         # Servidor Express + Vite middleware + POST /api/report (Gemini)
├── index.html                        # Punto de entrada HTML y tipografía (Plus Jakarta Sans, DM Sans, JetBrains Mono)
├── metadata.json                     # Metadatos y capacidades declaradas del estudio
├── package.json                      # Scripts y dependencias del proyecto
├── src/
│   ├── App.tsx                       # Estado global del flujo PACE y navegación entre fases
│   ├── index.css                     # Estilos base Tailwind CSS v4 y tabular-nums
│   ├── types/
│   │   └── pace.ts                   # Tipos del dataset, pipeline, experimentos y métricas clínicas
│   ├── ml/
│   │   ├── dataset.ts                # Parser Excel/CSV (xlsx), generador sintético, EDA y correlaciones
│   │   ├── preprocessing.ts          # Split estratificado 80/20, imputación, log1p, escalado, OHE y SMOTE
│   │   ├── models.ts                 # Regresión Logística L2, Random Forest, XGBoost y Platt Scaling
│   │   ├── metrics.ts                # ROC/PR-AUC, Brier, DCA, F2/Youden, auditoría por subgrupos y explicabilidad
│   │   ├── runner.ts                 # Orquestador de experimentos y Validación Cruzada 5-Fold
│   │   └── ml.test.ts                # Suite de pruebas unitarias (node:test)
│   ├── components/
│   │   ├── HeaderStepper.tsx         # Navegación superior PACE de 4 pasos y acceso rápido a cohorte demo
│   │   ├── ClinicalVisualFrame.tsx   # Marco visual clínico con respaldo arquitectónico SVG ante error de carga
│   │   ├── PhasePlan.tsx             # Fase 1: carga de archivos, desbalanceo y contrato clínico
│   │   ├── PhaseAnalyze.tsx          # Fase 2: estadísticas descriptivas, histograma log1p y matriz de Pearson
│   │   ├── PhaseConstruct.tsx        # Fase 3: pipeline reproducible, sliders e historial de experimentos
│   │   ├── PhaseExecute.tsx          # Fase 4: leaderboard, umbral en vivo, DCA, equidad y reporte Gemini
│   │   └── PatientSimulatorPanel.tsx # Simulador individual de paciente y atribución marginal local
│   └── assets/images/                # Recursos visuales clínicos integrados en las 4 fases
```

---

## Stack Tecnológico

- **Frontend**: React 19, TypeScript, Tailwind CSS v4, Lucide Icons, Motion, Recharts.
- **Ciencia de Datos en Cliente**: SheetJS (`xlsx`) + motor estadístico y de Machine Learning implementado en TypeScript puro.
- **Backend & IA**: Express (`server.ts`) con `@google/genai` (`gemini-4-hydrogen`) para síntesis ejecutiva clínica desde el servidor.

---

## Inicio Rápido

### 1. Instalar dependencias

```bash
npm install
```

### 2. Configurar variables de entorno

Copia `.env.example` y define tu clave de Gemini en el entorno del servidor (necesaria únicamente para el botón **Generar Reporte Ejecutivo con Gemini** en la Fase 4):

```env
GEMINI_API_KEY="TU_GEMINI_API_KEY"
APP_URL="http://localhost:3000"
```

### 3. Ejecutar en desarrollo

```bash
npm run dev
```

La aplicación y la API estarán disponibles en `http://localhost:3000`.

### Scripts Disponibles

| Comando | Descripción |
| :--- | :--- |
| `npm run dev` | Inicia Express + Vite dev middleware en el puerto `3000`. |
| `npm run build` | Compila la aplicación frontend para producción en `dist/`. |
| `npm run start` | Sirve el build de producción mediante `node server.ts`. |
| `npm run lint` | Ejecuta verificación estricta de tipos con `tsc --noEmit`. |
| `npx tsx --test src/ml/ml.test.ts` | Ejecuta las pruebas unitarias del motor ML, SMOTE, calibración, DCA y exportaciones. |

---

## Variables de la Cohorte Clínica Demo

El dataset sintético incluido (`n = 600` pacientes) modela abandono y riesgo clínico con sesgo realista en biomarcadores:

| Columna | Tipo | Descripción |
| :--- | :--- | :--- |
| `edad` | Numérica | Edad del paciente (años). |
| `imc` | Numérica | Índice de masa corporal (`kg/m²`). |
| `proteina_c_reactiva` | Numérica (sesgada) | Marcador inflamatorio PCR (`mg/L`), candidata a `log1p`. |
| `biomarcador_inflamatorio` | Numérica (sesgada) | Concentración sérica de biomarcador con asimetría positiva. |
| `dias_sin_control` | Numérica (sesgada) | Días transcurridos desde la última evaluación médica. |
| `adherencia_previa` | Numérica | Porcentaje histórico de cumplimiento terapéutico (`10–100%`). |
| `comorbilidades` | Categórica | Perfil clínico (`Ninguna`, `Hipertensión`, `Diabetes`, `Cardiopatía`, `EPOC`). |
| `riesgo_abandono` | Binaria (`0` / `1`) | Variable objetivo (*~18.8%* de prevalencia positiva). |

---

<div align="center">
  <sub>Construido con enfoque de bioestadística clínica reproducible y validación interactiva sin fuga de datos.</sub>
</div>
