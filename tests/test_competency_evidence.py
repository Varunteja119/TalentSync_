import unittest
from competency_evidence import extract_applied_competencies, profile_matching_inputs
from role_matcher import ROLE_PROFILES, compute_skill_overlap, compute_role_match_bonus
from skill_extractor import _extract_section_tokens, _extract_entities_fallback


class CompetencyEvidenceTests(unittest.TestCase):
    def test_implementation_evidence_recovers_automation_competencies(self):
        text = """Projects
        • Created an appointment automation system with scheduled jobs.
        • Implemented internal REST APIs for booking management.
        • Designed workflow orchestration for reminders.
        """
        expected = {"api development", "workflow automation", "task automation"}
        self.assertTrue(expected <= extract_applied_competencies(text))
        self.assertTrue(expected <= set(_extract_entities_fallback(text)["skills"]))

    def test_no_automatic_credit_for_tools_or_api_consumption(self):
        text = "Tools: FastAPI, Celery, n8n, Redis\n\nBuilt a frontend consuming REST APIs."
        self.assertFalse(extract_applied_competencies(text))
        self.assertFalse(extract_applied_competencies("No experience in API development or workflow automation."))

    def test_soft_wrap_preserves_api_evidence(self):
        text = "• Created a scheduling service exposing calendar tools\n through FastAPI."
        self.assertIn("api development", extract_applied_competencies(text))

    def test_saved_profile_recovers_work_evidence_and_actual_role(self):
        profile = {
            "skills": ["RAG", "LLM integration", "Prompt Engineering"],
            "tools": ["Python"],
            "roles": [],
            "experience": [{"role": "Generative AI Intern", "description": "Built an automation pipeline with task queues."}],
            "projects": [{"name": "Calendar assistant", "description": "Implemented API endpoints.", "technologies": ["FastAPI"]}],
        }
        skills, roles, tools = profile_matching_inputs(profile)
        self.assertIn("Generative AI Intern", roles)
        self.assertIn("FastAPI", tools)
        self.assertEqual(compute_skill_overlap(skills + tools, ROLE_PROFILES["AI Automation Engineer"]), 1)
        self.assertEqual(compute_role_match_bonus(skills, roles, "Generative AI Engineer"), 1)
        self.assertEqual(compute_role_match_bonus(skills, ["Intern"], "Generative AI Engineer"), 0)
        self.assertEqual(profile["roles"], [])  # no implicit mutation of user data

    def test_combined_section_and_wrapped_terms(self):
        text = """Technical Skills & Certifications
        Languages: Python, SQL
        Methods: RAG, Prompt
        Engineering, Workflow Orchestration
        Certification: unrelated training
        Additional Information
        """
        self.assertTrue({"python", "sql", "rag", "prompt engineering", "workflow orchestration"} <= _extract_section_tokens(text))
        self.assertNotIn("unrelated training", _extract_section_tokens(text))

    def test_plain_one_item_per_line(self):
        self.assertEqual(_extract_section_tokens("Skills\nPython\nSQL\nExcel\nEducation"), {"python", "sql", "excel"})


if __name__ == "__main__":
    unittest.main()
