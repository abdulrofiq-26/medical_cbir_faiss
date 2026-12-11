import { imageUrl } from '../api/cbirApi';

export default function ImageResultCard({ item, rank }) {
  const label = item.category_label ?? item.class_label ?? 'Unknown';
  const category = String(label).toLowerCase();
  const distance = Number(item.distance);
  return (
    <article className="result-card">
      <div className="result-image-wrap"><img src={imageUrl(item.image_url)} alt={`Mammogram ${item.image_name}`} loading="lazy" /><span className="rank">#{String(rank).padStart(2, '0')}</span><span className={`category-badge ${category}`}>{label}</span></div>
      <div className="result-meta"><strong>{item.image_name}</strong><div className="distance">{Number.isFinite(distance) ? distance.toFixed(3) : '—'}<small>L2 DISTANCE</small></div></div>
    </article>
  );
}
