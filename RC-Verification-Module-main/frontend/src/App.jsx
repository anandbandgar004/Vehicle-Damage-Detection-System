import React, { useRef, useState } from 'react';
import { uploadRC, verifyRC } from './api';
import UploadForm from './components/UploadForm';
import LoadingSpinner from './components/LoadingSpinner';
import ResultsCard from './components/ResultsCard';
import VerificationBadge from './components/VerificationBadge';
import IdentifierFields from './components/IdentifierFields';

// ── OCR footer sub-component ─────────────────────────────────────────────────
function OcrFooter({ result }) {
  const [showRaw, setShowRaw] = useState(false);
  return (
    <div className="mt-5 pt-4 border-t border-white/8">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <span className="text-xs text-white/30 uppercase tracking-wider">OCR Status</span>
          <span className={`
            text-xs px-2.5 py-1 rounded-full border font-medium
            ${result.ocr_status === 'SUCCESS'
              ? 'bg-emerald-500/10 text-emerald-400 border-emerald-500/25'
              : 'bg-amber-500/10 text-amber-400 border-amber-500/25'
            }
          `}>
            {result.ocr_status === 'SUCCESS' ? 'Text Extracted' : 'No Text Detected'}
          </span>
        </div>
        {result.raw_text?.length > 0 && (
          <button
            onClick={() => setShowRaw(v => !v)}
            className="text-xs text-white/30 hover:text-white/60 transition-colors underline underline-offset-2"
          >
            {showRaw ? 'Hide' : 'Show'} raw OCR ({result.raw_text.length} regions)
          </button>
        )}
      </div>

      {showRaw && result.raw_text?.length > 0 && (
        <div className="mt-3 bg-black/30 border border-white/8 rounded-xl p-3 max-h-40 overflow-y-auto">
          <p className="text-xs text-white/30 uppercase tracking-wider mb-2">Raw OCR Output</p>
          {result.raw_text.map((line, i) => (
            <p key={i} className="text-xs font-mono text-white/60 leading-relaxed">{line}</p>
          ))}
        </div>
      )}
    </div>
  );
}

// ─── App states ──────────────────────────────────────────────────────────────
// idle     → initial screen, only upload form visible
// loading  → spinner shown, form hidden
// result   → OCR + verification results displayed
// error    → API / network error message shown

export default function App() {
  const [appState,   setAppState]   = useState('idle');   // idle | loading | review | verifying | result | error
  const [result,   setResult]     = useState(null);     // full API response
  const [apiError, setApiError]   = useState('');       // human-readable error string
  const [file, setFile] = useState(null);
  const [identifiers, setIdentifiers] = useState({
    vehicle_number: '',
    chassis_number: '',
  });
  const requestIdRef = useRef(0);

  // ── Submit handler ──────────────────────────────────────────────────────────
  async function handleUpload(file) {
    const requestId = requestIdRef.current + 1;
    requestIdRef.current = requestId;
    setAppState('loading');
    setResult(null);
    setApiError('');
    setFile(file);

    try {
      const data = await uploadRC(file);
      if (requestId !== requestIdRef.current) return;
      setResult(data);
      setIdentifiers((current) => ({
        vehicle_number: data.extracted_fields?.vehicle_number || current.vehicle_number,
        chassis_number: data.extracted_fields?.chassis_number || current.chassis_number,
      }));
      setAppState('review');
    } catch (err) {
      if (requestId !== requestIdRef.current) return;
      const msg =
        err?.response?.data?.error ||
        (err?.response?.status
          ? `Server returned an error (${err.response.status}). Please try again.`
          : err?.request
            ? 'Unable to reach server. Please try again.'
            : err.message);
      setApiError(msg);
      setAppState('error');
    }

  }

  function updateIdentifier(field, value) {
    setIdentifiers((current) => ({ ...current, [field]: value }));
  }

  async function handleVerify() {
    if (!file) return;
    if (!identifiers.vehicle_number.trim() || !identifiers.chassis_number.trim()) {
      setApiError('Vehicle registration number and chassis number are required.');
      setAppState('error');
      return;
    }
    const chassisLength = identifiers.chassis_number.replace(/[^A-Za-z0-9]/g, '').length;
    if (![6, 17].includes(chassisLength)) {
      setApiError('Chassis number must be 17 characters or its last 6 characters.');
      setAppState('review');
      return;
    }
    const requestId = requestIdRef.current + 1;
    requestIdRef.current = requestId;
    setAppState('verifying');
    setApiError('');
    try {
      const data = await verifyRC(file, identifiers);
      if (requestId !== requestIdRef.current) return;
      setResult(data);
      setAppState('result');
    } catch (err) {
      if (requestId !== requestIdRef.current) return;
      setApiError(
        err?.response?.data?.error ||
        (err?.response?.status
          ? `Server returned an error (${err.response.status}). Please try again.`
          : err?.request
            ? 'Unable to reach server. Please try again.'
            : err.message),
      );
      setAppState('error');
    }
  }

  // ── Reset to idle ───────────────────────────────────────────────────────────
  function handleReset() {
    requestIdRef.current += 1;
    setAppState('idle');
    setResult(null);
    setApiError('');
    setFile(null);
    setIdentifiers({ vehicle_number: '', chassis_number: '' });
  }

  // ── Derived values ──────────────────────────────────────────────────────────
  const mismatchedFields =
    result?.verification?.status === 'MISMATCH'
      ? result.verification.mismatched_fields ?? []
      : [];
  const visibleAppState =
    (appState === 'review' || appState === 'verifying') && !result
      ? 'idle'
      : appState;

  // ── Render ──────────────────────────────────────────────────────────────────
  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-950 via-slate-900 to-indigo-950 text-white">

      {/* ── Ambient glow blobs ─────────────────────────────────────────────── */}
      <div className="fixed inset-0 overflow-hidden pointer-events-none" aria-hidden="true">
        <div className="absolute -top-40 -left-40 w-96 h-96 bg-blue-600/10 rounded-full blur-3xl" />
        <div className="absolute top-1/3 -right-32 w-80 h-80 bg-indigo-600/10 rounded-full blur-3xl" />
        <div className="absolute bottom-0 left-1/3 w-72 h-72 bg-violet-600/8 rounded-full blur-3xl" />
      </div>

      {/* ── Page content ───────────────────────────────────────────────────── */}
      <div className="relative z-10 max-w-4xl mx-auto px-4 py-10 sm:py-16">

        {/* ── Header ─────────────────────────────────────────────────────── */}
        <header className="ui-entrance text-center mb-10">
          {/* Icon badge */}
          <div className="rc-breathing-badge inline-flex items-center justify-center w-14 h-14 rounded-2xl bg-gradient-to-br from-blue-500 to-indigo-600 shadow-lg shadow-blue-500/30 mb-5">
            <svg className="w-7 h-7 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5}
                d="M9 12.75L11.25 15 15 9.75m-3-7.036A11.959 11.959 0 013.598 6 11.99 11.99 0 003 9.749c0 5.592 3.824 10.29 9 11.623 5.176-1.332 9-6.03 9-11.622 0-1.31-.21-2.571-.598-3.751h-.152c-3.196 0-6.1-1.248-8.25-3.285z" />
            </svg>
          </div>

          <h1 className="text-2xl sm:text-3xl font-bold tracking-tight bg-gradient-to-r from-white via-blue-100 to-indigo-200 bg-clip-text text-transparent leading-tight">
            Vehicle RC Verification Service
          </h1>
          <p className="text-white/40 text-sm mt-2 font-medium tracking-wide">
            RC Verification System &nbsp;·&nbsp; AI-Powered OCR
          </p>

          {/* Divider */}
          <div className="mt-6 flex items-center gap-3 justify-center">
            <div className="h-px flex-1 max-w-24 bg-gradient-to-r from-transparent to-white/10" />
            <span className="text-white/20 text-xs tracking-widest uppercase">Secure · Instant · Accurate</span>
            <div className="h-px flex-1 max-w-24 bg-gradient-to-l from-transparent to-white/10" />
          </div>
        </header>

        {/* ── Main card ──────────────────────────────────────────────────── */}
        <main>

          {/* ── IDLE / ERROR — Upload panel ─────────────────────────────── */}
          {(visibleAppState === 'idle' || visibleAppState === 'error') && (
            <div className="ui-panel backdrop-blur-sm bg-white/[0.04] border border-white/10 rounded-3xl p-6 sm:p-8 shadow-2xl shadow-black/40">

              {/* Panel header */}
              <div className="flex items-center gap-3 mb-6">
                <div className="w-8 h-8 rounded-xl bg-blue-500/15 border border-blue-400/20 flex items-center justify-center">
                  <svg className="w-4 h-4 text-blue-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5}
                      d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5" />
                  </svg>
                </div>
                <div>
                  <h2 className="text-white font-semibold text-sm">Upload RC Document</h2>
                  <p className="text-white/40 text-xs">Registration Certificate image</p>
                </div>
              </div>

              <UploadForm
                onSubmit={handleUpload}
                isLoading={false}
              />

              {/* API error banner */}
              {appState === 'error' && apiError && (
                <div className="mt-4 flex items-start gap-3 bg-red-500/10 border border-red-500/25 rounded-xl px-4 py-3">
                  <svg className="w-4 h-4 text-red-400 flex-shrink-0 mt-0.5" fill="currentColor" viewBox="0 0 20 20">
                    <path fillRule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7 4a1 1 0 11-2 0 1 1 0 012 0zm-1-9a1 1 0 00-1 1v4a1 1 0 102 0V6a1 1 0 00-1-1z" clipRule="evenodd" />
                  </svg>
                  <p className="text-red-400 text-sm">{apiError}</p>
                </div>
              )}

            </div>
          )}

          {/* ── REVIEW — Confirm OCR identifiers before database lookup ── */}
          {(visibleAppState === 'review' || visibleAppState === 'verifying') && result && (
            <div className="ui-panel backdrop-blur-sm bg-white/[0.04] border border-white/10 rounded-3xl p-6 sm:p-8 shadow-2xl shadow-black/40">
              <h2 className="text-white font-semibold text-sm">Confirm identifiers before verification</h2>
              <p className="text-white/40 text-xs mt-1">
                OCR filled these values. Correct them if needed; your confirmed values will be used for the database lookup.
              </p>
              <IdentifierFields
                values={identifiers}
                onChange={updateIdentifier}
                disabled={visibleAppState === 'verifying'}
              />
              <button
                type="button"
                onClick={handleVerify}
                disabled={visibleAppState === 'verifying'}
                className="mt-5 w-full py-3 rounded-xl font-semibold text-sm bg-gradient-to-r from-blue-500 to-indigo-600 disabled:opacity-50"
              >
                {visibleAppState === 'verifying' ? 'Verifying confirmed values…' : 'Verify Confirmed Values'}
              </button>
              {apiError && <p className="mt-3 text-sm text-red-400">{apiError}</p>}
            </div>
          )}

          {/* ── LOADING — Spinner panel ─────────────────────────────────── */}
          {visibleAppState === 'loading' && (
            <div className="ui-panel backdrop-blur-sm bg-white/[0.04] border border-white/10 rounded-3xl p-6 sm:p-8 shadow-2xl shadow-black/40">
              <LoadingSpinner />
            </div>
          )}

          {/* ── RESULT — Results panel ──────────────────────────────────── */}
          {visibleAppState === 'result' && result && (
            <div className="ui-entrance space-y-4">

              {/* Verification status badge */}
              <VerificationBadge
                verification={result.verification}
                reconciliation={result.reconciliation}
              />

              {/* Extracted fields card */}
              <div className="ui-panel backdrop-blur-sm bg-white/[0.04] border border-white/10 rounded-3xl p-6 sm:p-8 shadow-2xl shadow-black/40">
                <ResultsCard
                  extractedFields={result.extracted_fields}
                  mismatchedFields={mismatchedFields}
                />

                {/* OCR status + raw preview ──────────────────────────── */}
                <OcrFooter key={`${result.ocr_status}-${result.raw_text?.join('|') || ''}`} result={result} />
              </div>

              {/* Scan another button */}
              <button
                onClick={handleReset}
                className="
                  w-full py-3.5 rounded-2xl text-sm font-semibold tracking-wide
                  border border-white/10 text-white/60 hover:text-white
                  hover:border-white/25 hover:bg-white/5
                  transition-all duration-200
                "
              >
                ← Scan Another RC Document
              </button>
            </div>
          )}

        </main>

        {/* ── Footer ─────────────────────────────────────────────────────── */}
        <footer className="mt-12 text-center text-white/20 text-xs tracking-wide">
          Vehicle Damage Assessment System &nbsp;·&nbsp; Phase 1: RC Verification
        </footer>

      </div>
    </div>
  );
}
