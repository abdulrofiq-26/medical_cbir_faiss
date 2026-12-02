import { Activity, LayoutDashboard, ScanSearch } from 'lucide-react';
import { NavLink } from 'react-router-dom';

export default function Navbar() {
  return (
    <header className="topbar">
      <NavLink to="/" className="brand"><span className="brand-mark"><Activity size={19} /></span><span>Med<span className="brand-accent">Find</span><small>RESEARCH LAB</small></span></NavLink>
      <nav>
        <NavLink to="/" end><ScanSearch size={16} /> Similarity search</NavLink>
        <NavLink to="/dashboard"><LayoutDashboard size={16} /> Benchmark dashboard</NavLink>
      </nav>
      <div className="dataset-pill"><span /> Mini-MIAS benchmark</div>
    </header>
  );
}
