import { Routes, Route, Navigate } from 'react-router-dom'
import Shell from './components/layout/Shell'
import Overview from './pages/Overview'
import Simulator from './pages/Simulator'
import SweepLab from './pages/SweepLab'
import ParetoExplorer from './pages/ParetoExplorer'
import MnistInference from './pages/MnistInference'
import MeshVisualizer from './pages/MeshVisualizer'
import Presets from './pages/Presets'
import Calibration from './pages/Calibration'
import Training from './pages/Training'

export default function App() {
  return (
    <Shell>
      <Routes>
        <Route path="/" element={<Overview />} />
        <Route path="/simulator" element={<Simulator />} />
        <Route path="/sweeps" element={<SweepLab />} />
        <Route path="/pareto" element={<ParetoExplorer />} />
        <Route path="/mnist" element={<MnistInference />} />
        <Route path="/mesh" element={<MeshVisualizer />} />
        <Route path="/presets" element={<Presets />} />
        <Route path="/calibration" element={<Calibration />} />
        <Route path="/training" element={<Training />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Shell>
  )
}
