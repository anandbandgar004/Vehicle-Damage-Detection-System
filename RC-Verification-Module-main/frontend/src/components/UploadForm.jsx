import React, { useEffect, useState, useRef } from 'react';

const ALLOWED_TYPES = ['image/jpeg', 'image/png', 'image/webp'];
const MAX_SIZE_BYTES = 5 * 1024 * 1024; // 5 MB

export default function UploadForm({ onSubmit, isLoading }) {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [error, setError] = useState('');
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef(null);

  useEffect(() => () => {
    if (preview) URL.revokeObjectURL(preview);
  }, [preview]);

  function validateAndSet(selected) {
    setError('');
    if (!selected) return;

    if (!ALLOWED_TYPES.includes(selected.type)) {
      setError('Only JPEG, PNG, and WEBP images are supported');
      setFile(null);
      setPreview(null);
      return;
    }
    if (selected.size > MAX_SIZE_BYTES) {
      setError('File size must not exceed 5 MB');
      setFile(null);
      setPreview(null);
      return;
    }

    setFile(selected);
    setPreview(URL.createObjectURL(selected));
  }

  function handleFileChange(e) {
    validateAndSet(e.target.files[0]);
  }

  function handleDrop(e) {
    e.preventDefault();
    setDragging(false);
    validateAndSet(e.dataTransfer.files[0]);
  }

  function handleDragOver(e) {
    e.preventDefault();
    setDragging(true);
  }

  function handleDragLeave() {
    setDragging(false);
  }

  function handleSubmit(e) {
    e.preventDefault();
    if (!file) {
      setError('Please select an RC image first');
      return;
    }
    onSubmit(file);
  }

  function handleClear() {
    setFile(null);
    setPreview(null);
    setError('');
    if (inputRef.current) inputRef.current.value = '';
  }

  return (
    <form onSubmit={handleSubmit} className="w-full">
      {/* Drop zone */}
      <div
        onClick={() => !isLoading && inputRef.current?.click()}
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        className={`
          ui-hover-lift relative cursor-pointer rounded-2xl border-2 border-dashed transition-all duration-200
          ${dragging
            ? 'border-blue-400 bg-blue-500/10 scale-[1.01]'
            : 'border-white/20 hover:border-blue-400/60 hover:bg-white/5'
          }
          ${isLoading ? 'pointer-events-none opacity-60' : ''}
          p-8 flex flex-col items-center justify-center gap-4 min-h-[200px]
        `}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/jpeg,image/png,image/webp"
          onChange={handleFileChange}
          className="hidden"
          disabled={isLoading}
        />

        {preview ? (
          <div className="flex flex-col items-center gap-3 w-full">
            <img
              src={preview}
              alt="RC preview"
              className="max-h-48 rounded-xl object-contain shadow-lg border border-white/10"
            />
            <p className="text-white/70 text-sm truncate max-w-xs">{file.name}</p>
            <p className="text-white/40 text-xs">
              {(file.size / 1024).toFixed(1)} KB
            </p>
          </div>
        ) : (
          <>
            {/* Upload icon */}
            <div className="w-16 h-16 rounded-full bg-blue-500/10 border border-blue-400/30 flex items-center justify-center">
              <svg className="w-7 h-7 text-blue-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5}
                  d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5" />
              </svg>
            </div>
            <div className="text-center">
              <p className="text-white font-medium text-sm">
                Drop your RC image here
              </p>
              <p className="text-white/40 text-xs mt-1">
                or click to browse &nbsp;·&nbsp; JPEG, PNG, WEBP &nbsp;·&nbsp; max 5 MB
              </p>
            </div>
          </>
        )}
      </div>

      {/* Error message */}
      {error && (
        <div className="mt-3 flex items-center gap-2 text-red-400 text-sm bg-red-500/10 border border-red-500/20 rounded-xl px-4 py-2.5">
          <svg className="w-4 h-4 flex-shrink-0" fill="currentColor" viewBox="0 0 20 20">
            <path fillRule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7 4a1 1 0 11-2 0 1 1 0 012 0zm-1-9a1 1 0 00-1 1v4a1 1 0 102 0V6a1 1 0 00-1-1z" clipRule="evenodd" />
          </svg>
          {error}
        </div>
      )}

      {/* Action buttons */}
      <div className="mt-4 flex gap-3">
        <button
          type="submit"
          disabled={!file || isLoading}
          className="
            flex-1 py-3 px-6 rounded-xl font-semibold text-sm tracking-wide
            bg-gradient-to-r from-blue-500 to-indigo-600
            hover:from-blue-400 hover:to-indigo-500
            disabled:opacity-40 disabled:cursor-not-allowed
            text-white shadow-lg shadow-blue-500/25
            transition-all duration-200 hover:shadow-blue-500/40 hover:scale-[1.01]
            active:scale-[0.99]
          "
        >
          {isLoading ? 'Reading OCR…' : 'Read RC'}
        </button>

        {file && !isLoading && (
          <button
            type="button"
            onClick={handleClear}
            className="
              py-3 px-4 rounded-xl text-sm text-white/50 hover:text-white
              border border-white/10 hover:border-white/30
              transition-all duration-200 hover:bg-white/5
            "
          >
            Clear
          </button>
        )}
      </div>
    </form>
  );
}
