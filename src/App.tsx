/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

export default function App() {
  return (
    <main className="min-h-screen bg-slate-50 text-slate-900 flex items-center justify-center p-6">
      <div className="max-w-xl rounded-xl border border-slate-200 bg-white p-8 shadow-sm">
        <h1 className="text-2xl font-bold tracking-tight">RoadCare AI</h1>
        <p className="mt-2 text-sm text-slate-600">
          Python / PyTorch / Ultralytics YOLO road damage detection &amp; maintenance prioritization dashboard.
        </p>
        <p className="mt-4 text-xs text-slate-500">
          Served via Streamlit on port 8501 (proxied on port 3000 in runtime preview).
        </p>
      </div>
    </main>
  );
}
