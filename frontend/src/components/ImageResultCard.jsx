import { ArrowUpRight } from 'lucide-react';
import { imageUrl } from '../api/cbirApi';

export default function ImageResultCard({ item, rank }) {
  return (
    <article className="result-card">
      <div className="result-image-wrap"><img src={imageUrl(item.image_url)} alt={`Mammogram ${item.image_name}`} loading="lazy" /><span className="rank">#{String(rank).padStart(2, '0')}</span></div>
      <div className="result-meta"><div><strong>{item.image_name}</strong><span>{item.class_label}</span></div><div className="distance">{item.distance.toFixed(3)}<small>L2 DISTANCE</small></div></div>
      <div className="result-footer">REFERENCE IMAGE <ArrowUpRight size={14} /></div>
    </article>
  );
}
