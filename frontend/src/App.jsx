import { Route, Routes } from 'react-router-dom';
import Navbar from './components/Navbar';
import DashboardPage from './pages/DashboardPage';
import SearchPage from './pages/SearchPage';
import './styles.css';

export default function App() {
  return <><Navbar /><Routes><Route path="/" element={<SearchPage />} /><Route path="/dashboard" element={<DashboardPage />} /></Routes><footer className="site-footer"><span>MedFind <i>·</i> Mini-MIAS research benchmark</span><span>Academic research only · Not for clinical decision-making</span></footer></>;
}
