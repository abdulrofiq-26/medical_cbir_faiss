from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, func
from sqlalchemy.orm import relationship

from .database import Base


class MedicalImage(Base):
    __tablename__ = "medical_images"

    id = Column(Integer, primary_key=True, index=True)
    image_name = Column(String(128), nullable=False, index=True)
    image_path = Column(String(512), nullable=False, unique=True)
    class_label = Column(String(64), nullable=False, index=True)
    split = Column(String(16), nullable=False, index=True)  # reference or query
    dataset = Column(String(32), nullable=False, default="Mini-MIAS")
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    evaluations = relationship("EvaluationLog", back_populates="query_image")


class EvaluationLog(Base):
    __tablename__ = "evaluation_logs"

    id = Column(Integer, primary_key=True, index=True)
    model_name = Column(String(32), nullable=False, index=True)
    query_image_id = Column(Integer, ForeignKey("medical_images.id"), nullable=True)
    latency_ms = Column(Float, nullable=False)
    top_k = Column(Integer, nullable=False)
    correct = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    query_image = relationship("MedicalImage", back_populates="evaluations")
