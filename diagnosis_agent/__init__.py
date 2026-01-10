"""
Cervical Cancer Diagnosis Agent

A medical AI agent for analyzing cervical cancer images and providing
risk assessment with visual identification of suspicious regions.
"""

from .agent import DiagnosisAgent, DiagnosisResult

__version__ = "1.0.0"
__all__ = ["DiagnosisAgent", "DiagnosisResult"]
