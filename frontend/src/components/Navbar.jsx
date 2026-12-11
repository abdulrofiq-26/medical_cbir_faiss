import { Activity, LayoutDashboard, ScanSearch } from 'lucide-react';
import { NavLink } from 'react-router-dom';

export default function Navbar() {
  return (
    <header className="topbar">
      <NavLink to="/" className="brand" aria-label="MedFind Search"><span className="brand-mark"><Activity size={19} /></span><span>Med<span className="brand-accent">Find</span></span></NavLink>
      <nav aria-label="Main navigation">
        <NavLink to="/" end><ScanSearch size={16} /> Search</NavLink>
        <NavLink to="/dashboard"><LayoutDashboard size={16} /> Benchmark</NavLink>
      </nav>
    </header>
  );
}
