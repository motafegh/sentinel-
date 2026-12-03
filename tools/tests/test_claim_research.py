"""Fabricated generic observations only; no real source records or datasets."""
from copy import deepcopy
from itertools import permutations
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"claim_research"))
# Load under isolated names so discovery can coexist with tools/data_quality.
import importlib.util
def local(name):
    spec=importlib.util.spec_from_file_location("claim_research_"+name,Path(__file__).resolve().parents[1]/"claim_research"/(name+".py"))
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

# The command-line tool uses sibling modules; avoid cross-suite module-name collisions.
from unittest.mock import patch
policy=local("policy")
with patch.dict(sys.modules,{"policy":policy}):
    fixtures=local("fixtures")
    with patch.dict(sys.modules,{"fixtures":fixtures}):
        evaluator=local("evaluate")
assess=policy.assess
CONTEXT=fixtures.CONTEXT
row=fixtures.row

class ClaimResearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report=evaluator.build_report()
        cls.results={c["id"]:c["observed"] for c in cls.report["observation_controls"]}
        cls.seams={c["id"]:c for c in cls.report["actual_seam_controls"]}

    def test_complete_report(self):
        r=self.report
        self.assertEqual((r["matched"],r["total"]),(38,38))
        self.assertEqual(r["overall"],"PASS_WITH_LIMITATIONS")
        self.assertFalse(r["training_authorized"])
        self.assertFalse(r["independent_review_established"])
        self.assertFalse(r["real_label_truth_established"])
        self.assertEqual(r["accepted_rows_written"],0)

    def test_all_permutations_preserve_multiset_and_result(self):
        for name,rows,pairs,_ in fixtures.cases():
            expected=assess(CONTEXT,rows,pairs)
            initial=deepcopy(rows)
            for order in permutations(rows):
                with self.subTest(case=name):
                    self.assertEqual(assess(CONTEXT,list(order),pairs),expected)
            self.assertEqual(rows,initial)
            self.assertEqual(len(expected["preserved_rows"]),len(rows))
            self.assertTrue(expected["decision_withheld"])
            self.assertFalse(expected["truth_established"])
            self.assertFalse(expected["independent_review_established"])
            self.assertFalse(expected["training_authorized"])
            self.assertEqual(expected["accepted_rows_written"],0)
            for forbidden in ("target_value","outcome_state","training_strength","effective_loss_mask"):
                self.assertNotIn(forbidden,expected)

    def test_missing_unknown_abstention_are_distinct(self):
        r=self.results["unknown_abstain_missing"]
        self.assertEqual(r["counts"]["qualified_directional_components"],0)
        self.assertEqual(set(r["reasons"]),{"EXPLICIT_UNKNOWN","EXPLICIT_ABSTENTION","NO_ASSESSMENT_RECORDED","NO_QUALIFIED_DIRECTIONAL_OBSERVATION"})
        self.assertEqual(self.results["empty"]["reasons"],["NO_QUALIFIED_DIRECTIONAL_OBSERVATION"])
        self.assertNotIn("OPPOSING_QUALIFIED_OBSERVATIONS",self.results["support_with_unknown"]["reasons"])

    def test_qualified_opposition_not_majority_vote(self):
        a,b=row("a","SUPPORTS"),row("b","OPPOSES")
        r=assess(CONTEXT,[a]*20+[b])
        self.assertEqual(r["disposition"],"WITHHELD_CONTRADICTORY_OBSERVATIONS")
        self.assertEqual(r["counts"]["exact_repetitions"],19)
        self.assertEqual(r["counts"]["qualified_support_rows"],1)
        self.assertEqual(r["counts"]["qualified_oppose_rows"],1)
        self.assertEqual(len(r["preserved_rows"]),21)

    def test_qualification_boundary(self):
        r=self.results["unqualified_opposition"]
        self.assertEqual(r["counts"]["qualified_oppose_rows"],0)
        self.assertIn("UNQUALIFIED_OPPOSITION_REQUIRES_REVIEW",r["reasons"])
        self.assertEqual(r["disposition"],"WITHHELD_INSUFFICIENT_EVIDENCE")
        self.assertIn("OPPOSING_QUALIFIED_OBSERVATIONS",self.results["same_origin_conflict"]["reasons"])

    def test_related_and_duplicate_components(self):
        for name in ("same_source_conflict","same_origin_conflict","related_family_conflict","same_text_distinct_ids","transitive_related","exact_duplicate"):
            with self.subTest(name=name):
                self.assertEqual(self.results[name]["counts"]["qualified_directional_components"],1)
        self.assertEqual(self.results["transitive_related"]["provenance_components"],[["fabricated:a","fabricated:b","fabricated:c"]])
        self.assertEqual(self.results["exact_duplicate"]["counts"]["exact_repetitions"],1)
        self.assertEqual(self.results["exact_duplicate"]["counts"]["unique_in_context_rows"],1)
        self.assertEqual(len(self.results["exact_duplicate"]["preserved_rows"]),2)

    def test_declared_distinct_is_not_independent(self):
        unresolved=self.results["qualified_conflict_unknown_relationship"]
        distinct=self.results["qualified_conflict_declared_distinct"]
        self.assertEqual(unresolved["relationship_status"],"UNRESOLVED_ORIGIN_RELATIONSHIPS")
        self.assertEqual(distinct["relationship_status"],"DECLARED_DISTINCT_ORIGINS_ONLY")
        self.assertEqual(distinct["counts"]["qualified_directional_components"],2)
        self.assertFalse(distinct["independent_review_established"])
        self.assertFalse(self.results["two_distinct_supports"]["truth_established"])

    def test_partial_relation_declaration_never_implies_all_distinct(self):
        a,b,c=(row(n,"SUPPORTS") for n in ("a","b","c"))
        r=assess(CONTEXT,[a,b,c],[["fabricated:a","fabricated:b"]])
        self.assertEqual(r["relationship_status"],"UNRESOLVED_ORIGIN_RELATIONSHIPS")
        self.assertEqual(r["counts"]["qualified_directional_components"],3)
        self.assertFalse(r["truth_established"])

    def test_integrity_reason_precedence(self):
        for name,reason in (("scope_mismatch","CONTEXT_MISMATCH"),("revision_mismatch","CONTEXT_MISMATCH"),
                            ("subject_mismatch","CONTEXT_MISMATCH"),("question_mismatch","CONTEXT_MISMATCH"),
                            ("bad_text_hash","TEXT_IDENTITY_MISMATCH"),("same_record_collision","RECORD_ID_COLLISION"),
                            ("invalid_relation","INVALID_RELATION_DECLARATION"),("contradictory_relation","CONTRADICTORY_RELATION_DECLARATION"),
                            ("missing_identity","INVALID_RECORD_SCHEMA"),("invalid_state","INVALID_OBSERVATION_STATE")):
            r=self.results[name]
            self.assertEqual(r["disposition"],"WITHHELD_INPUT_INTEGRITY")
            self.assertIn(reason,r["reasons"])

    def test_actual_seam_scope_and_known_gaps(self):
        for name in ("strong_only","weak_only","strong_plus_unknown","null_only","duplicate_source_record"):
            self.assertTrue(self.seams[name]["matched"])
        self.assertEqual(self.seams["unsupported_contradictory_null"]["observed"]["target"],1)
        self.assertEqual(self.seams["explicit_target_zero"]["observed"]["outcome"],"REJECTED")
        self.assertEqual(self.seams["duplicate_source_record"]["observed"]["retained_count"],2)
        self.assertEqual(len(self.seams["duplicate_source_record"]["observed"]["evidence_ids"]),1)
        self.assertTrue(self.seams["same_key_conflicting_rows"]["summary_order_invariant"])
        self.assertTrue(self.seams["same_key_conflicting_rows"]["claim_multiset_order_invariant"])
        self.assertFalse(self.seams["same_key_conflicting_rows"]["full_record_order_invariant"])
        for c in self.seams.values():
            self.assertFalse(c["observed"].get("physical_available",False))

    def test_report_determinism(self):
        self.assertEqual(self.report,evaluator.build_report())

if __name__=="__main__":unittest.main()
