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
    <header className="w-full border-b border-slate-200 bg-white print:hidden">
      <div className="mx-auto flex max-w-[1536px] items-center justify-between gap-2 px-3 py-3 sm:gap-3 sm:px-5 lg:gap-8 lg:px-8 2xl:px-10">
        {/* Zone 1: Single-line brand wordmark */}
        <button
          type="button"
          onClick={() => onSelectPhase('plan')}
          className="min-w-0 truncate text-left text-sm font-bold tracking-tight text-slate-900 whitespace-nowrap focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 min-[390px]:text-[15px] md:text-base lg:text-lg"
        >
          PACE Clinical Triage Studio
        </button>

        {/* Zone 2: 4-step PACE navigation (tablet/desktop) */}
        <nav
          aria-label="Fases del marco PACE"
          className="hidden md:flex items-center gap-0.5 rounded-lg border border-slate-200 bg-slate-50 p-1 shrink-0 lg:gap-1"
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
                className={`flex items-center gap-1 rounded-md px-2 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 lg:gap-2 lg:px-3.5 lg:text-sm ${
                  isActive
                    ? 'bg-white text-sky-700 shadow-xs border border-slate-200/80'
                    : isDisabled
                      ? 'cursor-not-allowed text-slate-400'
                      : 'text-slate-600 hover:bg-white/70 hover:text-slate-900'
                }`}
              >
                <span
                  className={`font-mono text-[11px] lg:text-xs ${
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
            className="min-h-[38px] rounded-lg bg-sky-700 px-2.5 py-2 text-xs font-semibold text-white transition-colors hover:bg-sky-800 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 whitespace-nowrap shrink-0 sm:px-3.5 lg:px-4 lg:text-sm"
          >
            Dataset Demo
          </button>
        </div>
      </div>

      {/* Mobile equal-width 4-phase stepper */}
      <nav
        aria-label="Fases PACE móvil"
        className="grid grid-cols-4 gap-0.5 border-t border-slate-100 bg-slate-50 px-1.5 py-1.5 min-[375px]:gap-1 min-[375px]:px-2 md:hidden"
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
              className={`flex min-h-[38px] items-center justify-center gap-0.5 rounded-md px-0.5 py-1.5 text-[10px] font-medium whitespace-nowrap transition-colors min-[375px]:gap-1 min-[375px]:px-1.5 min-[375px]:text-[11px] sm:text-xs ${
                isActive
                  ? 'bg-white text-sky-700 border border-slate-200 font-semibold'
                  : isDisabled
                    ? 'text-slate-400'
                    : 'text-slate-600'
              }`}
            >
              <span className="font-mono text-[9px] text-emerald-600 min-[375px]:text-[10px]">
                {phase.stepNum}
              </span>
              <span>{phase.label}</span>
            </button>
          );
        })}
      </nav>
    </header>
  );
}
