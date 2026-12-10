import { useState } from 'react';
import { Activity } from 'lucide-react';

interface ClinicalVisualFrameProps {
  src: string;
  alt: string;
  kicker?: string;
  caption: string;
  className?: string;
}

export function ClinicalVisualFrame({
  src,
  alt,
  kicker,
  caption,
  className = '',
}: ClinicalVisualFrameProps) {
  const [hasError, setHasError] = useState(false);

  return (
    <div
      className={`relative overflow-hidden bg-slate-100 print:hidden ${className}`}
    >
      {!hasError ? (
        <img
          src={src}
          alt={alt}
          referrerPolicy="no-referrer"
          onError={() => setHasError(true)}
          className="h-full w-full object-cover object-center"
        />
      ) : (
        <div
          aria-label={alt}
          className="flex h-full w-full flex-col items-center justify-center bg-gradient-to-br from-sky-50 via-slate-50 to-emerald-50 p-6 text-center"
        >
          <div className="flex h-11 w-11 items-center justify-center rounded-xl border border-sky-200 bg-white text-sky-700">
            <Activity className="h-5 w-5" aria-hidden="true" />
          </div>
          <p className="mt-3 text-xs font-semibold text-slate-700">{caption}</p>
        </div>
      )}

      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-x-0 bottom-0 h-24 bg-gradient-to-t from-slate-950/80 via-slate-950/35 to-transparent"
      />

      <div className="absolute inset-x-0 bottom-0 px-4 py-3 text-white">
        {kicker && (
          <p className="font-mono text-[10px] font-medium tracking-wider text-sky-200 uppercase">
            {kicker}
          </p>
        )}
        <p className="text-xs font-medium leading-snug text-white/95">{caption}</p>
      </div>
    </div>
  );
}
