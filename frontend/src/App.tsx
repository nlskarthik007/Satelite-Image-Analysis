import { Layers, MapPin, Search, SlidersHorizontal } from 'lucide-react'

export function App() {
  return (
    <div className="flex h-screen w-screen flex-col bg-slate-950 text-slate-100">
      {/* Top Header */}
      <header className="flex h-12 shrink-0 items-center justify-between border-b border-slate-800 px-4">
        <div className="flex items-center gap-2 font-semibold tracking-tight">
          <Layers className="h-5 w-5 text-emerald-400" />
          <span>Satellite Image Search &amp; Change Analysis</span>
        </div>
        <span className="text-xs text-slate-400">v0.1.0 Skeleton</span>
      </header>

      {/* Main 3-Pane Workspace */}
      <div className="flex min-h-0 flex-1">
        {/* Left Search Sidebar */}
        <aside className="flex w-80 shrink-0 flex-col border-r border-slate-800 bg-slate-900/60 p-4">
          <div className="mb-3 flex items-center gap-2 text-sm font-medium text-slate-200">
            <Search className="h-4 w-4 text-emerald-400" />
            <h2>Semantic Search</h2>
          </div>
          <input
            type="text"
            placeholder="Search satellite scenes..."
            className="w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 placeholder-slate-500 focus:border-emerald-500 focus:outline-none"
            disabled
          />
          <div className="mt-4 flex-1 rounded-md border border-dashed border-slate-800 p-3 text-xs text-slate-500">
            Search results and tile filters will appear here.
          </div>
        </aside>

        {/* Center Map Container */}
        <main className="relative flex flex-1 flex-col bg-slate-950">
          <div className="flex flex-1 items-center justify-center border-slate-800">
            <div className="flex flex-col items-center gap-2 text-slate-500">
              <MapPin className="h-8 w-8 text-emerald-400/70" />
              <p className="text-sm font-medium">Center Map Container (Leaflet)</p>
              <p className="text-xs">Interactive map &amp; change mask overlay placeholder</p>
            </div>
          </div>
        </main>

        {/* Right Inspector Panel */}
        <aside className="flex w-80 shrink-0 flex-col border-l border-slate-800 bg-slate-900/60 p-4">
          <div className="mb-3 flex items-center gap-2 text-sm font-medium text-slate-200">
            <SlidersHorizontal className="h-4 w-4 text-emerald-400" />
            <h2>Change Inspector</h2>
          </div>
          <div className="flex-1 rounded-md border border-dashed border-slate-800 p-3 text-xs text-slate-500">
            Bi-temporal comparison controls, CRS checks, and GeoJSON metrics will appear here.
          </div>
        </aside>
      </div>
    </div>
  )
}

export default App
