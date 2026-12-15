import React from 'react';

const STATUS_CONFIG = {
  VERIFIED: {
    bg:        'bg-emerald-500/10',
    border:    'border-emerald-500/30',
    text:      'text-emerald-400',
    badge:     'bg-emerald-500/20 text-emerald-300 border-emerald-500/30',
    dot:       'bg-emerald-400',
    label:     'VERIFIED',
    headline:  'Vehicle record matches database',
    icon: (
      <svg className="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
          d="M9 12.75L11.25 15 15 9.75M21 12c0 1.268-.63 2.39-1.593 3.068a3.745 3.745 0 01-1.043 3.296 3.745 3.745 0 01-3.296 1.043A3.745 3.745 0 0112 21c-1.268 0-2.39-.63-3.068-1.593a3.745 3.745 0 01-3.296-1.043 3.745 3.745 0 01-1.043-3.296A3.745 3.745 0 013 12c0-1.268.63-2.39 1.593-3.068a3.745 3.745 0 011.043-3.296 3.745 3.745 0 013.296-1.043A3.745 3.745 0 0112 3c1.268 0 2.39.63 3.068 1.593a3.745 3.745 0 013.296 1.043 3.745 3.745 0 011.043 3.296A3.745 3.745 0 0121 12z" />
      </svg>
    ),
  },
  USER_VERIFIED_MATCHED: {
    bg:        'bg-emerald-500/10',
    border:    'border-emerald-500/30',
    text:      'text-emerald-400',
    badge:     'bg-emerald-500/20 text-emerald-300 border-emerald-500/30',
    dot:       'bg-emerald-400',
    label:     'USER VERIFIED & MATCHED',
    headline:  'User-confirmed identifiers match an existing database record',
    icon: (
      <svg className="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
          d="M9 12.75L11.25 15 15 9.75M21 12c0 1.268-.63 2.39-1.593 3.068a3.745 3.745 0 01-1.043 3.296 3.745 3.745 0 01-3.296 1.043A3.745 3.745 0 0112 21c-1.268 0-2.39-.63-3.068-1.593a3.745 3.745 0 01-3.296-1.043 3.745 3.745 0 01-1.043-3.296A3.745 3.745 0 013 12c0-1.268.63-2.39 1.593-3.068 1.043-3.296 1.043-3.296 3.296-1.043A3.745 3.745 0 0112 3c1.268 0 2.39.63 3.068 1.593 1.043 3.296 1.043 3.296 1.043 3.296A3.745 3.745 0 0121 12z" />
      </svg>
    ),
  },
  MISMATCH: {
    bg:        'bg-red-500/10',
    border:    'border-red-500/30',
    text:      'text-red-400',
    badge:     'bg-red-500/20 text-red-300 border-red-500/30',
    dot:       'bg-red-400',
    label:     'MISMATCH',
    headline:  'The following fields do not match:',
    icon: (
      <svg className="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
          d="M12 9v3.75m-9.303 3.376c-.866 1.5.217 3.374 1.948 3.374h14.71c1.73 0 2.813-1.874 1.948-3.374L13.949 3.378c-.866-1.5-3.032-1.5-3.898 0L2.697 16.126zM12 15.75h.007v.008H12v-.008z" />
      </svg>
    ),
  },
  NOT_FOUND: {
    bg:        'bg-amber-500/10',
    border:    'border-amber-500/30',
    text:      'text-amber-400',
    badge:     'bg-amber-500/20 text-amber-300 border-amber-500/30',
    dot:       'bg-amber-400',
    label:     'NOT FOUND',
    headline:  'Vehicle number not in database',
    icon: (
      <svg className="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
          d="M21 21l-5.197-5.197m0 0A7.5 7.5 0 105.196 15.803 7.5 7.5 0 0016.803 15.803z" />
      </svg>
    ),
  },
  INSUFFICIENT_DATA: {
    bg:        'bg-amber-500/10',
    border:    'border-amber-500/30',
    text:      'text-amber-400',
    badge:     'bg-amber-500/20 text-amber-300 border-amber-500/30',
    dot:       'bg-amber-400',
    label:     'INSUFFICIENT DATA',
    headline:  'More RC fields are needed to verify this record',
    icon: (
      <svg className="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
          d="M12 9v3.75m0 3.75h.008M10.5 3.75h3L21 18.75H3L10.5 3.75z" />
      </svg>
    ),
  },
};

const FIELD_LABELS = {
  vehicle_number: 'Vehicle Number',
  owner_name:     'Owner Name',
  brand:          'Brand',
  model:          'Model',
  color:          'Color',
  chassis_number: 'Chassis Number',
};

export default function VerificationBadge({ verification, reconciliation }) {
  if (!verification) return null;

  const { status, mismatched_fields = [], matched_record } = verification;
  const config = STATUS_CONFIG[status] || STATUS_CONFIG.NOT_FOUND;

  return (
    <div className={`w-full rounded-2xl border p-5 ${config.bg} ${config.border} transition-all duration-300`}>
      {/* Header row */}
      <div className="flex items-center gap-3 mb-3">
        <div className={`${config.text}`}>{config.icon}</div>
        <div className="flex-1">
          <div className="flex items-center gap-2">
            <span className={`
              text-xs font-bold tracking-widest uppercase px-2.5 py-1 rounded-full border
              ${config.badge}
            `}>
              {config.label}
            </span>
            <span className={`w-2 h-2 rounded-full animate-pulse ${config.dot}`} />
          </div>

          {reconciliation?.review_required && (
            <div className="mt-3 rounded-xl border border-amber-400/40 bg-amber-500/15 px-4 py-3 text-sm font-medium text-amber-200">
              Entered details differ from the scanned document. Verification requires review.
              {reconciliation.security_risk && (
                <span className="block mt-1 text-xs text-red-300">
                  The entered identifiers do not match an existing database record.
                </span>
              )}
            </div>
          )}
          <p className={`text-sm mt-1 font-medium ${config.text}`}>
            {config.headline}
          </p>
        </div>
      </div>

      {/* Mismatch field list */}
      {status === 'MISMATCH' && mismatched_fields.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-2">
          {mismatched_fields.map((field) => (
            <span
              key={field}
              className="text-xs px-3 py-1 rounded-full bg-red-500/20 text-red-300 border border-red-500/30 font-medium"
            >
              {FIELD_LABELS[field] || field}
            </span>
          ))}
        </div>
      )}

      {/* Verified — show matched record summary */}
      {(status === 'VERIFIED' || status === 'USER_VERIFIED_MATCHED') && matched_record && (
        <div className="mt-3 pt-3 border-t border-emerald-500/20">
          <p className="text-xs text-emerald-400/60 uppercase tracking-wider mb-2 font-medium">
            Matched Record
          </p>
          <div className="grid grid-cols-2 gap-x-6 gap-y-1">
            {Object.entries(FIELD_LABELS).map(([key, label]) => (
              matched_record[key] ? (
                <div key={key} className="flex items-baseline gap-1.5">
                  <span className="text-xs text-emerald-400/50 min-w-fit">{label}:</span>
                  <span className="text-xs text-emerald-300 font-mono truncate">{matched_record[key]}</span>
                </div>
              ) : null
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
