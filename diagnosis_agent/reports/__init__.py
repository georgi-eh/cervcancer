"""
Reports module for diagnosis agent.
"""
from .generator import (
    DiagnosisReport,
    generate_report,
    batch_report
)

__all__ = [
    'DiagnosisReport',
    'generate_report',
    'batch_report',
]
