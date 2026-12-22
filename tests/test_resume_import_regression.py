import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from utils import extract_projects, extract_education_experience
from resume_import import merge_projects, parse_uploaded_resume


# Artificial examples: no personal resumes or personal information.
CASES = [
    ("capitalized PDF wrap", "Projects\nTransit Dashboard – Mobility\n• Built a demand forecast with\nXGBoost for 23 locations.\n• Created charts.\nSales Analytics\n• Built SQL reports.",
     [("Transit Dashboard – Mobility", "Built a demand forecast with XGBoost for 23 locations.\nCreated charts."), ("Sales Analytics", "Built SQL reports.")]),
    ("metric and acronym wraps", "Projects\nFleet App\n• Improved forecasts (test\nMAE: 52 pickups/hour).\n• Integrated a service with\nLLM, spaCy and regex).\nRetail Dashboard\n• Created visualizations.",
     [("Fleet App", "Improved forecasts (test MAE: 52 pickups/hour).\nIntegrated a service with LLM, spaCy and regex)."), ("Retail Dashboard", "Created visualizations.")]),
    ("no punctuation", "Projects\nInventory System\n• Built a REST API\nPrice Tracker\n• Developed a dashboard",
     [("Inventory System", "Built a REST API"), ("Price Tracker", "Developed a dashboard")]),
    ("section-like title", "Selected Projects\nSkills Dashboard\n• Built reports.\nTechnical Skills & Certifications\nPython, Excel",
     [("Skills Dashboard", "Built reports.")]),
    ("inline project", "Projects\nRetail sales analysis: joined orders and customers.\nEducation\nB.Tech",
     [("Retail sales analysis", "joined orders and customers.")]),
    ("two dated projects", "Projects\nBudget Tracker Jan 2023 - Mar 2023\n• Built charts.\nOrder Monitor Apr 2023 - Jun 2023\n• Developed reports.",
     [("Budget Tracker", "Project period: Jan 2023 – Mar 2023\nBuilt charts."), ("Order Monitor", "Project period: Apr 2023 – Jun 2023\nDeveloped reports.")]),
    ("separate date", "Projects\nCourse Planner\n01/2024 – 03/2024\n• Built a timetable.",
     [("Course Planner", "Project period: 01/2024 – 03/2024\nBuilt a timetable.")]),
    ("wrapped title", "Academic Projects\nAnalysis of Urban Temperature and Satellite Images\nFor the Past Three Decades. Jan 2023 – Apr 2023\n• Analyzed trends.",
     [("Analysis of Urban Temperature and Satellite Images For the Past Three Decades", "Project period: Jan 2023 – Apr 2023\nAnalyzed trends.")]),
    ("unbulleted achievements", "Projects\nBooking Portal\nEngineered a reservation system using Python\nand PostgreSQL.\nOptimized queries.",
     [("Booking Portal", "Engineered a reservation system using Python and PostgreSQL.\nOptimized queries.")]),
    ("multiple project sections", "Personal Projects\nNotes App\n• Built a note editor.\nEducation\nB.Tech\nAcademic Projects\nCourse Tool\n• Built a scheduling tool.",
     [("Notes App", "Built a note editor."), ("Course Tool", "Built a scheduling tool.")]),
    ("no projects", "Experience\n• Built a project dashboard.\nSkills\nPython", []),
    ("wrapped tech stack", "Projects\nForecasting App\n• Built a forecast.\nStack: Python,\nDocker, Redis\nEducation",
     [("Forecasting App", "Built a forecast.")]),
]


class ProjectRegressionTests(unittest.TestCase):
    def test_labelled_layouts(self):
        for name, text, gold in CASES:
            with self.subTest(layout=name):
                actual = [(p["name"], p["description"]) for p in extract_projects(text)]
                self.assertEqual(actual, gold)

    def test_wrapped_technology_stack(self):
        self.assertEqual(extract_projects(CASES[-1][1])[0]["technologies"], ["Python", "Docker", "Redis"])

    def test_existing_description_is_not_lost(self):
        result = merge_projects(
            [{"name": "Fleet – Tracker", "description": "Curated", "technologies": ["Python"]}],
            [{"name": "Fleet - Tracker", "description": "", "technologies": []}],
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["description"], "Curated")

    def test_replace_option_repairs_existing_false_projects(self):
        current = [{"name": "Incorrect wrapped text"}, {"name": "Fleet"}]
        new = [{"name": "Fleet", "description": "Built forecasts."}]
        self.assertEqual(merge_projects(current, new, replace=True), new)
        self.assertEqual(len(merge_projects(current, [], replace=True)), 2)

    def test_resume_upload_cleans_temporary_files_on_failure(self):
        paths = []
        def failing(path):
            paths.append(Path(path))
            self.assertEqual(Path(path).read_bytes(), b"resume")
            raise ValueError("broken")
        with self.assertRaises(ValueError):
            parse_uploaded_resume("resume.pdf", b"resume", failing)
        self.assertFalse(paths[0].exists())

    def test_long_experience_description_is_not_truncated(self):
        bullets = "\n".join("• Built a system with " + "many important details " * 4 + str(i) + "." for i in range(12))
        text = "Experience\nAI Intern – Example May 2025 – Present\n" + bullets + "\nProjects\nExample"
        self.assertIn("11.", extract_education_experience(text)["experience"][0]["description"])


class DocumentRegressionTests(unittest.TestCase):
    def test_docx_table_and_formatted_bullets(self):
        from docx import Document
        from text_extractor import extract_text
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.docx"
            doc = Document()
            doc.add_heading("Projects", level=1)
            cell = doc.add_table(rows=1, cols=1).cell(0, 0)
            cell.paragraphs[0].text = "Inventory Dashboard"
            cell.add_paragraph("Built SQL reports.", style="List Bullet")
            cell.add_paragraph("Power BI charts for managers.", style="List Bullet")
            doc.add_heading("Skills", level=1)
            doc.save(path)
            actual = extract_projects(extract_text(path))
        self.assertEqual([(p["name"], p["description"]) for p in actual],
                         [("Inventory Dashboard", "Built SQL reports.\nPower BI charts for managers.")])

    def test_pdf_mixed_text_and_scan_ocr_only_missing_page(self):
        import fitz
        from text_extractor import extract_text
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.pdf"
            with fitz.open() as doc:
                page = doc.new_page()
                page.insert_text((50, 50), "Projects\nInventory Dashboard\nBuilt a long report for inventory managers.")
                doc.new_page()
                doc.save(path)
            with patch("text_extractor._ocr_image", return_value="Sales Tracker\nBuilt a detailed sales report using SQL.") as ocr:
                text = extract_text(path)
            self.assertEqual(ocr.call_count, 1)
            self.assertIn("Inventory Dashboard", text)
            self.assertIn("Sales Tracker", text)

    def test_round_trip_generated_docx_preserves_achievement(self):
        from resume_generator import generate_resume
        from text_extractor import extract_text
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.docx"
            generate_resume({"name": "Candidate", "projects": [{"name": "Inventory Dashboard",
                "description": "Built SQL reports; reduced query latency."}]}, path)
            projects = extract_projects(extract_text(path))
        self.assertEqual(projects[0]["description"], "Built SQL reports; reduced query latency.")


if __name__ == "__main__":
    unittest.main()
