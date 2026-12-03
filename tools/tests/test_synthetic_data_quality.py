"""Research QA regressions; generated metadata only, no DATA roots or trainers."""
from __future__ import annotations
import copy
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"data_quality"))
from evaluate import evaluate
from qa import claim_errors, partition_errors, lineage_errors


class SyntheticDataQuality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as t:
            cls.report=evaluate(Path(t))
        cls.checks={c["id"]:c for c in cls.report["checks"]}

    def test_complete_research_qualification(self):
        r=self.report
        self.assertEqual(r["overall"],"PASS_WITH_LIMITATIONS")
        self.assertEqual(r["checks_passed"],r["checks_total"])
        self.assertEqual(len(self.checks),r["checks_total"])
        self.assertEqual(r["real_labels_admitted"],0)
        self.assertIs(r["training_authorized"],False)
        self.assertEqual(r["population"]["contract_class_cells"],10*r["population"]["artifacts"])

    def test_deterministic_fresh_scratch(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(self.report,evaluate(Path(t)))

    def test_physical_gap_is_explicit(self):
        self.assertTrue(self.checks["actual_role_freeze_missing_physical_evidence"]["passed"])
        self.assertIs(self.report["role_scenario"]["physical_representation_validated"],False)
        self.assertIn("physical representations",self.report["not_run"])

    def test_conflict_not_promoted_by_qualification(self):
        observed=self.checks["out_of_domain_conflict_withheld_by_qa"]["observed"]
        self.assertEqual(observed["builder_outcome"],"CONFIRMED_POSITIVE")
        self.assertEqual(observed["disposition"],"WITHHELD_UNSUPPORTED_CLAIM_DOMAIN")
        self.assertIn("conflicting_outcome_withheld",observed["qa_errors"])

    def test_actual_reservation_and_assessment_guards(self):
        for name in ("same_group_role_conflict_rejected","reserved_member_training_merge_rejected",
                     "contradictory_positive_review","incomplete_scope","self_review_rejected",
                     "unconfirmed_assessment_no_target"):
            self.assertTrue(self.checks[name]["passed"],name)
        self.assertEqual(self.checks["synthetic_explicit_assessment_schema"]["observed"]["real_admitted_negatives"],0)

    def test_qa_claim_multiplicity_and_provenance(self):
        original={"artifact_id":"a","source_record_id":"fabricated:r","mapped_class_name":"Example",
                  "outcome_state":"CONFIRMED_POSITIVE","target_value":1,
                  "evidence_ref":{"raw_sha256":"a"*64}}
        self.assertEqual(claim_errors([original],[original]),[])
        self.assertIn("duplicate_claim",claim_errors([original,original],[original]))
        changed=copy.deepcopy(original);changed["evidence_ref"]={}
        self.assertIn("missing_claim_lineage",claim_errors([changed],[original]))
        changed=copy.deepcopy(original);changed["outcome_state"]="CONFIRMED_NEGATIVE";changed["target_value"]=None
        self.assertIn("conflicting_outcome_withheld",claim_errors([original,changed],[original]))

    def test_qa_declared_group_members_and_renamed_leakage(self):
        mapping={"a":"g","b":"g"}
        groups=[{"group_id":"g","contract_ids":["a","b"],"contract_count":2,"role":"TRAIN_STRONG"}]
        rows=[{"contract_id":c,"group_id":"g","role":"TRAIN_STRONG"} for c in mapping]
        self.assertEqual(partition_errors(rows,mapping,groups),[])
        for mutation,error in ((rows[:1],"partition_population_mismatch"),(rows+[rows[0]],"partition_population_mismatch"),
                               ([rows[0],{**rows[1],"group_id":"renamed","role":"MODEL_SELECTION"}],"cross_role_group_leakage")):
            self.assertIn(error,partition_errors(mutation,mapping,groups))
        self.assertIn("declared_group_membership_mismatch",partition_errors(rows,mapping,[{**groups[0],"contract_ids":["a"]}]))

    def test_qa_evidence_ids_and_loss_cannot_be_substituted(self):
        trace=next(t for t in self.report["representative_lineage"] if t["fixture"]=="weak-only")
        cell=trace["projected"]
        # The full actual projection is exercised by evaluate; here mutate one
        # representative and explicitly expect incomplete population as well.
        args=(cell["source_claims"],{cell["contract_id"]:trace["role"]},
              __import__("sentinel_data.vnext.policy",fromlist=["CLASS_NAMES"]).CLASS_NAMES,
              {"TransactionOrderDependence"})
        self.assertNotIn("eligibility_lineage_mismatch",lineage_errors([cell],*args))
        bad=copy.deepcopy(cell);bad["effective_loss_mask"]=False
        self.assertIn("eligibility_lineage_mismatch",lineage_errors([bad],*args))
        bad=copy.deepcopy(cell);bad["evidence_ids"]=[]
        self.assertIn("cell_evidence_id_mismatch",lineage_errors([bad],*args))
        bad=copy.deepcopy(cell);bad["source_claims"]=[]
        self.assertIn("cell_claim_lineage_mismatch",lineage_errors([bad],*args))


if __name__=="__main__":
    unittest.main()
