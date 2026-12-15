import React from 'react';

export default function IdentifierFields({ values, onChange, disabled = false }) {
  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 mt-5">
      <label className="block">
        <span className="text-xs font-medium uppercase tracking-wider text-white/50">
          Vehicle Registration Number
        </span>
        <input
          value={values.vehicle_number}
          onChange={(event) => onChange('vehicle_number', event.target.value.toUpperCase())}
          disabled={disabled}
          placeholder="e.g. PB02PC9686"
          className="mt-2 w-full rounded-xl border border-white/10 bg-black/20 px-3 py-2.5 text-sm font-mono text-white outline-none focus:border-blue-400/60 disabled:opacity-50"
        />
      </label>
      <label className="block">
        <span className="text-xs font-medium uppercase tracking-wider text-white/50">
          Chassis Number or Last 6
        </span>
        <input
          value={values.chassis_number}
          onChange={(event) => onChange('chassis_number', event.target.value.toUpperCase())}
          disabled={disabled}
          placeholder="17 characters or last 6"
          className="mt-2 w-full rounded-xl border border-white/10 bg-black/20 px-3 py-2.5 text-sm font-mono text-white outline-none focus:border-blue-400/60 disabled:opacity-50"
        />
      </label>
    </div>
  );
}
