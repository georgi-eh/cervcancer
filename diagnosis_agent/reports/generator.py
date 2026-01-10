"""
Diagnosis report generation module.
"""
from datetime import datetime
from pathlib import Path
import numpy as np
from fpdf import FPDF
from ..config import BETHESDA_CLASSES, MEDICAL_DISCLAIMER


class DiagnosisReport:
    """
    Structured diagnosis report.
    
    Args:
        diagnosis_result: DiagnosisResult object from inference
        patient_info: Optional patient information dictionary
        physician_info: Optional physician information dictionary
    """
    
    def __init__(self, diagnosis_result, patient_info=None, physician_info=None):
        self.result = diagnosis_result
        self.patient_info = patient_info or {}
        self.physician_info = physician_info or {}
        self.timestamp = datetime.now()
    
    def generate_text_report(self) -> str:
        """
        Generate a text-based diagnosis report.
        
        Returns:
            str: Formatted text report
        """
        report = []
        report.append("=" * 80)
        report.append("CERVICAL CANCER DIAGNOSIS OPINION REPORT")
        report.append("=" * 80)
        report.append("")
        
        # Timestamp
        report.append(f"Report Generated: {self.timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # Patient information
        if self.patient_info:
            report.append("PATIENT INFORMATION")
            report.append("-" * 80)
            for key, value in self.patient_info.items():
                report.append(f"{key}: {value}")
            report.append("")
        
        # Physician information
        if self.physician_info:
            report.append("REVIEWING PHYSICIAN")
            report.append("-" * 80)
            for key, value in self.physician_info.items():
                report.append(f"{key}: {value}")
            report.append("")
        
        # Analysis results
        report.append("ANALYSIS RESULTS")
        report.append("-" * 80)
        report.append(f"Image Analyzed: {self.result.image_path}")
        report.append("")
        
        # Primary diagnosis
        report.append("PRIMARY CLASSIFICATION (Bethesda System):")
        report.append(f"  {self.result.classification}")
        report.append(f"  Confidence: {self.result.confidence*100:.2f}%")
        report.append("")
        
        # All classifications
        report.append("COMPLETE CLASSIFICATION PROBABILITIES:")
        sorted_indices = np.argsort(self.result.all_probabilities)[::-1]
        for idx in sorted_indices:
            prob = self.result.all_probabilities[idx]
            class_name = BETHESDA_CLASSES[idx]
            bar = "█" * int(prob * 50)
            report.append(f"  {class_name:12s} {prob*100:6.2f}% {bar}")
        report.append("")
        
        # Risk assessment
        report.append("RISK ASSESSMENT:")
        report.append(f"  High Risk Classification: {'YES' if self.result.high_risk else 'NO'}")
        report.append("")
        
        # Recommendations
        report.append("CLINICAL RECOMMENDATIONS:")
        if self.result.biopsy_recommended:
            report.append("  ⚠ BIOPSY RECOMMENDED")
            report.append("  The AI analysis suggests further investigation through biopsy.")
        else:
            report.append("  Standard follow-up recommended.")
        report.append("")
        
        # Segmentation info
        if self.result.segmentation_mask is not None:
            abnormal_pixels = np.sum(self.result.segmentation_mask > 0.5)
            total_pixels = self.result.segmentation_mask.size
            abnormal_percentage = (abnormal_pixels / total_pixels) * 100
            report.append("SEGMENTATION ANALYSIS:")
            report.append(f"  Abnormal tissue detected: {abnormal_percentage:.2f}% of image")
            report.append("")
        
        # Medical disclaimer
        report.append("MEDICAL DISCLAIMER")
        report.append("-" * 80)
        report.append(MEDICAL_DISCLAIMER.strip())
        report.append("")
        
        report.append("=" * 80)
        report.append("END OF REPORT")
        report.append("=" * 80)
        
        return "\n".join(report)
    
    def save_text(self, filepath: str):
        """Save report as text file."""
        report_text = self.generate_text_report()
        with open(filepath, 'w') as f:
            f.write(report_text)
        print(f"Text report saved to {filepath}")
    
    def save_pdf(self, filepath: str):
        """
        Save report as PDF file.
        
        Args:
            filepath: Path to save PDF file
        """
        pdf = FPDF()
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=15)
        
        # Title
        pdf.set_font("Arial", "B", 16)
        pdf.cell(0, 10, "CERVICAL CANCER DIAGNOSIS OPINION REPORT", 0, 1, "C")
        pdf.ln(5)
        
        # Timestamp
        pdf.set_font("Arial", "", 10)
        pdf.cell(0, 5, f"Report Generated: {self.timestamp.strftime('%Y-%m-%d %H:%M:%S')}", 0, 1)
        pdf.ln(5)
        
        # Patient information
        if self.patient_info:
            pdf.set_font("Arial", "B", 12)
            pdf.cell(0, 8, "PATIENT INFORMATION", 0, 1)
            pdf.set_font("Arial", "", 10)
            for key, value in self.patient_info.items():
                pdf.cell(0, 5, f"{key}: {value}", 0, 1)
            pdf.ln(3)
        
        # Analysis results
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, "ANALYSIS RESULTS", 0, 1)
        pdf.set_font("Arial", "", 10)
        pdf.cell(0, 5, f"Image: {Path(self.result.image_path).name}", 0, 1)
        pdf.ln(3)
        
        # Primary diagnosis
        pdf.set_font("Arial", "B", 11)
        pdf.cell(0, 7, "Primary Classification (Bethesda System):", 0, 1)
        pdf.set_font("Arial", "", 10)
        pdf.cell(0, 6, f"  {self.result.classification}", 0, 1)
        pdf.cell(0, 6, f"  Confidence: {self.result.confidence*100:.2f}%", 0, 1)
        pdf.ln(3)
        
        # Classification probabilities
        pdf.set_font("Arial", "B", 11)
        pdf.cell(0, 7, "Classification Probabilities:", 0, 1)
        pdf.set_font("Arial", "", 9)
        sorted_indices = np.argsort(self.result.all_probabilities)[::-1]
        for idx in sorted_indices[:5]:  # Top 5
            prob = self.result.all_probabilities[idx]
            class_name = BETHESDA_CLASSES[idx]
            pdf.cell(0, 5, f"  {class_name}: {prob*100:.2f}%", 0, 1)
        pdf.ln(3)
        
        # Risk assessment
        pdf.set_font("Arial", "B", 11)
        pdf.cell(0, 7, "Risk Assessment:", 0, 1)
        pdf.set_font("Arial", "", 10)
        risk_status = "HIGH RISK" if self.result.high_risk else "Standard Risk"
        pdf.cell(0, 6, f"  {risk_status}", 0, 1)
        pdf.ln(3)
        
        # Recommendations
        pdf.set_font("Arial", "B", 11)
        pdf.cell(0, 7, "Clinical Recommendations:", 0, 1)
        pdf.set_font("Arial", "", 10)
        if self.result.biopsy_recommended:
            pdf.set_text_color(255, 0, 0)  # Red
            pdf.cell(0, 6, "  BIOPSY RECOMMENDED", 0, 1)
            pdf.set_text_color(0, 0, 0)  # Reset to black
            pdf.cell(0, 6, "  Further investigation through biopsy is suggested.", 0, 1)
        else:
            pdf.cell(0, 6, "  Standard follow-up recommended.", 0, 1)
        pdf.ln(5)
        
        # Medical disclaimer
        pdf.set_font("Arial", "B", 10)
        pdf.cell(0, 6, "MEDICAL DISCLAIMER", 0, 1)
        pdf.set_font("Arial", "", 8)
        disclaimer_lines = MEDICAL_DISCLAIMER.strip().split('\n')
        for line in disclaimer_lines:
            if line.strip():
                pdf.multi_cell(0, 4, line.strip())
        
        # Save PDF
        pdf.output(filepath)
        print(f"PDF report saved to {filepath}")


def generate_report(diagnosis_result, patient_info=None, physician_info=None):
    """
    Factory function to generate a diagnosis report.
    
    Args:
        diagnosis_result: DiagnosisResult object
        patient_info: Optional patient information dict
        physician_info: Optional physician information dict
    
    Returns:
        DiagnosisReport: Report object
    """
    return DiagnosisReport(diagnosis_result, patient_info, physician_info)


def batch_report(diagnosis_results, output_dir, format='pdf'):
    """
    Generate reports for multiple diagnoses.
    
    Args:
        diagnosis_results: List of DiagnosisResult objects
        output_dir: Directory to save reports
        format: Report format ('pdf' or 'text')
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    for i, result in enumerate(diagnosis_results):
        report = DiagnosisReport(result)
        
        # Generate filename
        image_name = Path(result.image_path).stem
        if format == 'pdf':
            filepath = output_path / f"report_{image_name}.pdf"
            report.save_pdf(str(filepath))
        else:
            filepath = output_path / f"report_{image_name}.txt"
            report.save_text(str(filepath))
    
    print(f"Generated {len(diagnosis_results)} reports in {output_dir}")
