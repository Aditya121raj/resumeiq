from fpdf import FPDF
import os

class PDF(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 15)
        self.cell(0, 10, 'ResumeIQ - AI Analysis Report', 0, 1, 'C')
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

def generate_report(filename: str, category: str, insights: str, ats_data: dict, questions: list, structure: str):
    pdf = PDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    
    # Category
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, f'Predicted Job Category: {category}', 0, 1)
    pdf.ln(5)
    
    # ATS Score
    if ats_data and "score" in ats_data:
        pdf.set_font('Arial', 'B', 12)
        pdf.cell(0, 10, f'ATS Match Score: {ats_data["score"]}/100', 0, 1)
        pdf.set_font('Arial', '', 11)
        pdf.multi_cell(0, 8, str(ats_data.get("reasoning", "")).encode('latin-1', 'replace').decode('latin-1'))
        pdf.ln(5)
    
    # Insights
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, 'Career Insights & Feedback:', 0, 1)
    pdf.set_font('Arial', '', 11)
    pdf.multi_cell(0, 8, insights.encode('latin-1', 'replace').decode('latin-1'))
    pdf.ln(5)
    
    # Structure
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, 'Resume Structure Analysis:', 0, 1)
    pdf.set_font('Arial', '', 11)
    pdf.multi_cell(0, 8, structure.encode('latin-1', 'replace').decode('latin-1'))
    pdf.ln(5)
    
    # Questions
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, 'Recommended Interview Questions:', 0, 1)
    pdf.set_font('Arial', '', 11)
    for i, q in enumerate(questions, 1):
        pdf.multi_cell(0, 8, f"{i}. {q}".encode('latin-1', 'replace').decode('latin-1'))
        
    pdf.output(filename)
    return filename
