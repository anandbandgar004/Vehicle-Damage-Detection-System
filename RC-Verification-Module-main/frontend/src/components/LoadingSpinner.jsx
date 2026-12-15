import React, { useState, useEffect } from 'react';

const STEPS = [
  { label: 'Uploading image',        duration: 800  },
  { label: 'Preprocessing variants', duration: 1200 },
  { label: 'Running OCR ensemble',   duration: 4000 },
  { label: 'Parsing RC fields',      duration: 800  },
  { label: 'Verifying against DB',   duration: 600  },
];

export default function LoadingSpinner() {
  const [activeStep, setActiveStep] = useState(0);

  useEffect(() => {
    let step = 0;
    const advance = () => {
      step += 1;
      if (step < STEPS.length) {
        setActiveStep(step);
        timer = setTimeout(advance, STEPS[step].duration);
      }
    };
    let timer = setTimeout(advance, STEPS[0].duration);
    return () => clearTimeout(timer);
  }, []);

  return (
    <div className="flex flex-col items-center justify-center py-10 gap-6">
      {/* Spinner */}
      <div className="relative w-16 h-16">
        <div className="absolute inset-0 rounded-full border-4 border-white/10" />
        <div className="absolute inset-0 rounded-full border-4 border-t-blue-400 border-r-transparent border-b-transparent border-l-transparent animate-spin" />
        <div className="absolute inset-3 rounded-full bg-blue-500/20 animate-pulse" />
      </div>

      {/* Step list */}
      <div className="w-full max-w-xs space-y-2">
        {STEPS.map((step, i) => {
          const done    = i < activeStep;
          const active  = i === activeStep;
          const pending = i > activeStep;
          return (
            <div key={i} className="flex items-center gap-3">
              {/* Status dot */}
              <div className={`
                w-5 h-5 rounded-full flex items-center justify-center flex-shrink-0 transition-all duration-300
                ${done    ? 'bg-emerald-500/20 border border-emerald-500/40' : ''}
                ${active  ? 'bg-blue-500/20 border border-blue-400/60 animate-pulse' : ''}
                ${pending ? 'bg-white/5 border border-white/10' : ''}
              `}>
                {done && (
                  <svg className="w-3 h-3 text-emerald-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5} d="M5 13l4 4L19 7" />
                  </svg>
                )}
                {active && <div className="w-2 h-2 rounded-full bg-blue-400" />}
                {pending && <div className="w-2 h-2 rounded-full bg-white/20" />}
              </div>

              <span className={`
                text-sm transition-all duration-300
                ${done    ? 'text-emerald-400/70 line-through' : ''}
                ${active  ? 'text-white font-medium' : ''}
                ${pending ? 'text-white/30' : ''}
              `}>
                {step.label}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
