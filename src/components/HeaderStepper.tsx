import type { PacePhase } from '../types/pace';

interface HeaderStepperProps {
  activePhase: PacePhase;
  onSelectPhase: (phase: PacePhase) => void;
  hasDataset: boolean;
  hasTrainedModels: boolean;
  onLoadDemo: () => void;
}

const PHASES: Array<{ id: PacePhase; stepNum: string; label: string }> = [
  { id: 'plan', stepNum: '01', label: 'Plan' },
  { id: 'analyze', stepNum: '02', label: 'Analyze' },
  { id: 'construct', stepNum: '03', label: 'Construct' },
  { id: 'execute', stepNum: '04', label: 'Execute' },
];

export function HeaderStepper({
  activePhase,
  onSelectPhase,
  hasDataset,
  hasTrainedModels,
  onLoadDemo,
}: HeaderStepperProps) {
  return (
    <header className="border-b border-slate-200 bg-white">
      <div className="mx-auto flex max-w-[1440px] items-center justify-between gap-4 px-4 py-3 sm:px-6 lg:gap-8 lg:px-8">
        {/* Zone 1: Single-line brand wordmark */}
        <button
          type="button"
          onClick={() => onSelectPhase('plan')}
          className="text-left text-base font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 sm:text-lg"
        >
          PACE Clinical Triage Studio
        </button>

        {/* Zone 2: 4-step PACE navigation */}
        <nav
          aria-label="Fases del marco PACE"
          className="hidden md:flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-50 p-1"
        >
          {PHASES.map((phase) => {
            const isActive = activePhase === phase.id;
            const isDisabled =
              (phase.id !== 'plan' && !hasDataset) ||
              (phase.id === 'execute' && !hasTrainedModels);

            return (
              <button
                key={phase.id}
                type="button"
                disabled={isDisabled}
                aria-current={isActive ? 'step' : undefined}
                onClick={() => onSelectPhase(phase.id)}
                className={`flex items-center gap-2 rounded-md px-3.5 py-1.5 text-sm font-medium transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 ${
                  isActive
                    ? 'bg-white text-sky-700 shadow-xs border border-slate-200/80'
                    : isDisabled
                      ? 'cursor-not-allowed text-slate-400'
                      : 'text-slate-600 hover:bg-white/70 hover:text-slate-900'
                }`}
              >
                <span
                  className={`font-mono text-xs ${
                    isActive ? 'text-emerald-600 font-semibold' : 'text-slate-400'
                  }`}
                >
                  {phase.stepNum}
                </span>
                <span>{phase.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Zone 3: Single primary action */}
        <div className="flex items-center shrink-0">
          <button
            type="button"
            onClick={onLoadDemo}
            className="rounded-lg bg-sky-700 px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-sky-800 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 whitespace-nowrap shrink-0 sm:text-sm"
          >
            Dataset Demo
          </button>
        </div>
      </div>

      {/* Mobile compact stepper */}
      <nav
        aria-label="Fases PACE móvil"
        className="flex md:hidden items-center justify-between gap-1 border-t border-slate-100 bg-slate-50 px-3 py-1.5 overflow-x-auto"
      >
        {PHASES.map((phase) => {
          const isActive = activePhase === phase.id;
          const isDisabled =
            (phase.id !== 'plan' && !hasDataset) ||
            (phase.id === 'execute' && !hasTrainedModels);
          return (
            <button
              key={phase.id}
              type="button"
              disabled={isDisabled}
              aria-current={isActive ? 'step' : undefined}
              onClick={() => onSelectPhase(phase.id)}
              className={`flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs font-medium whitespace-nowrap shrink-0 ${
                isActive
                  ? 'bg-white text-sky-700 border border-slate-200'
                  : isDisabled
                    ? 'text-slate-400'
                    : 'text-slate-600'
              }`}
            >
              <span className="font-mono text-[11px] text-emerald-600">{phase.stepNum}</span>
              <span>{phase.label}</span>
            </button>
          );
        })}
      </nav>
    </header>
  );
}
