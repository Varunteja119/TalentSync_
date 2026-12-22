import unittest
from unittest.mock import patch
from role_matcher import match_roles

class ToolOverlapTests(unittest.TestCase):
    def test_tools_count_as_core_skills_without_double_counting(self):
        import role_matcher
        class Model:
            def encode(self, _): return [1., 0.]
        profiles = {"DevOps Engineer": {"core_skills": ["docker", "linux"], "optional_skills": ["git"]}}
        with patch.object(role_matcher, "ROLE_PROFILES", profiles), patch.object(role_matcher, "_get_model", return_value=Model()), patch.object(role_matcher, "_get_role_embeddings", return_value={"DevOps Engineer": [1., 0.]}):
            result = match_roles(["Docker"], [], ["docker", "Linux", "Git"])[0]
            self.assertEqual(result["skill_overlap"], 1.0)
            self.assertEqual(result["core_matched"], 2)
            self.assertEqual(result["optional_matched"], 1)
            self.assertEqual(match_roles([], [], ["Docker", "Linux"])[0]["skill_overlap"], 1.0)
