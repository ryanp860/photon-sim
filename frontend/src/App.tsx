import { useState, useCallback } from 'react'
import Dashboard from './pages/Dashboard'

function App() {
  return (
    <div className="min-h-screen">
      <header className="fixed top-0 left-0 right-0 z-50 glass px-6 py-4">
        <div className="max-w-7xl mx-auto flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-lg bg-gradient-to-br from-photonic-500 to-quantum-500 flex items-center justify-center animate-glow">
              <svg className="w-6 h-6 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 10V3L4 14h7v7l9-11h-7z" />
              </svg>
            </div>
            <div>
              <h1 className="text-xl font-bold bg-gradient-to-r from-photonic-400 to-quantum-400 bg-clip-text text-transparent">
                Photonic Accelerator
              </h1>
              <p className="text-xs text-gray-400">AI Hardware Simulator</p>
            </div>
          </div>
          <div className="flex items-center gap-4">
            <span className="text-xs px-3 py-1 rounded-full bg-green-500/20 text-green-400 border border-green-500/30">
              ● Connected
            </span>
          </div>
        </div>
      </header>
      
      <main className="pt-24 pb-8 px-4">
        <Dashboard />
      </main>
    </div>
  )
}

export default App
