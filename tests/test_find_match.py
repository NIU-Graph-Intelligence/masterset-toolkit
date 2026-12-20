"""Tests for find_match in preprocessing/dataframe_builder/2-add-references.py.

Run from the repository root: python3 -m unittest discover -s tests
(needs pandas and rapidfuzz).
"""
import importlib.util
import unittest
from pathlib import Path

import pandas as pd

SCRIPT = Path(__file__).resolve().parent.parent / "preprocessing" / "dataframe_builder" / "2-add-references.py"
spec = importlib.util.spec_from_file_location("add_references", SCRIPT)
s2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s2)

PAPERS = [
    ("sam", "Segment Anything", 2023),
    ("gan", "Generative Adversarial Nets", 2014),
    ("cm", "Consistency Models", 2023),
    ("vdm", "Video Diffusion Models", 2022),
    ("kto", "Model Alignment as Prospect Theoretic Optimization", 2024),
    ("kosmos", "Grounding Multimodal Large Language Models to the World", 2024),
    ("ls", "When does label smoothing help?", 2019),
    ("blend", "Composing Value Functions in Reinforcement Learning", 2019),
    ("huatuo", "Towards Injecting Medical Visual Knowledge into Multimodal LLMs at Scale", 2024),
    ("conv", "Convergence of Stochastic Iterative Dynamic Programming Algorithms", 1994),
    ("emb", "Euclidean Embedding of Co-Occurrence Data", 2004),
    ("rrhf", "RRHF: Rank Responses to Align Language Models with Human Feedback", 2023),
    # puts these words in the index's vocabulary, far from every reference's year
    ("vocab", "Fast Conditional Multistep Survey", 1980),
]


def index():
    df = pd.DataFrame(
        [{"paper_id": pid, "title": t, "year": y, "venue": "icml"} for pid, t, y in PAPERS]
    )
    return s2.build_lookup_structures(df)


class ContainedTitleTest(unittest.TestCase):
    """The reference contains the candidate's title plus other words."""

    @classmethod
    def setUpClass(cls):
        cls.idx = index()

    def match(self, title, year):
        return s2.find_match(title, year, *self.idx)[0]

    def test_extra_words_set_off_as_name_author_or_venue_are_kept(self):
        for title, year, pid in [
            ("Kto: Model alignment as prospect theoretic optimization", 2024, "kto"),
            ("Kosmos-2: Grounding multimodal large language models to the world", 2023, "kosmos"),
            ("Fleet. Video diffusion models", 2022, "vdm"),
            ("Segment anything. ICCV", 2023, "sam"),
            ("Segment anything, ICCV 2023", 2023, "sam"),
            ("Generative adversarial net", 2014, "gan"),
            ("When does label smoothing help? Advances in neural information processing systems", 2019, "ls"),
            ("When does label smoothing help? In Hanna Wallach, editors", 2019, "ls"),
            ("Will it blend? Composing value functions in reinforcement learning", 2019, "blend"),
            ("HuatuoGPT-Vision, towards injecting medical visual knowledge into multimodal LLMs at scale", 2024, "huatuo"),
            ("On the convergence of stochastic iterative dynamic programming algorithms", 1994, "conv"),
            ("Naftali Tishby Euclidean embedding of co-occurrence data", 2004, "emb"),
            ("Rrhf: Rank responses to align language models with human feedback without tears", 2023, "rrhf"),
            ("Supplementary material for \"Composing value functions in reinforcement learning", 2019, "blend"),
        ]:
            with self.subTest(title=title):
                self.assertEqual(self.match(title, year), pid)

    def test_topical_modifiers_are_rejected(self):
        for title, year in [
            ("Segment anything in medical images", 2024),
            ("Fast segment anything", 2023),
            ("Segment anything, from space?", 2024),
            ("Conditional generative adversarial nets", 2014),
            ("Multistep consistency models", 2024),
            ("A survey on video diffusion models", 2023),
            ("Video diffusion models: A survey", 2023),
            ("Video diffusion models for medical imaging", 2023),
        ]:
            with self.subTest(title=title):
                self.assertEqual(self.match(title, year), "")

    def test_long_title_allows_two_other_words(self):
        cand = s2.normalize("RRHF: Rank Responses to Align Language Models with Human Feedback")
        ref = "Rrhf: Rank responses to align language models with human feedback"
        self.assertTrue(s2.contained_title_ok(ref + " without tears", cand))
        self.assertFalse(s2.contained_title_ok(ref + " for medical imaging tasks", cand))
        # a short cited title gets no such allowance
        self.assertFalse(s2.contained_title_ok("Graph neural ordinary differential equations",
                                               "neural ordinary differential equations"))

    def test_tokens_keep_the_punctuation_around_them(self):
        tokens, gaps = s2.title_tokens("Kto: Model alignment (v2) - a. b")
        self.assertEqual(tokens, ["kto", "model", "alignment", "v2", "a", "b"])
        self.assertEqual(gaps, ["", ":", "", "(", ")-", ".", ""])

    def test_not_contained_is_left_to_the_other_guards(self):
        self.assertIsNone(s2.contained_title_ok("Segment anything", "segment anything"))
        self.assertIsNone(s2.contained_title_ok("Segment everything", "segment anything"))


if __name__ == "__main__":
    unittest.main()
