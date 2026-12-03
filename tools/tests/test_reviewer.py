"""Standard-library-only offline reviewer regression tests."""
import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]

def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/"tools"/(name+".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

show = load("showcase_sentinel")
walk = load("reviewer_walkthrough")

class ShowcaseTests(unittest.TestCase):
    def altered(self, path, transform, observation):
        original = show._read
        source = original(path)
        edited = transform(source)
        self.assertNotEqual(source, edited)
        with patch.object(show, "_read", side_effect=lambda p: edited if p == path else original(p)):
            self.assertEqual(observation()["status"], "FAIL")

    def test_baseline(self):
        report = show.build_report()
        self.assertEqual(report["overall"], "PASS")
        self.assertTrue(all(r["status"]=="NOT_RUN" for r in report["not_run"]))

    def test_graph_comment_cannot_supply_node(self):
        self.altered("agents/src/orchestration/graph.py",
                     lambda s:s.replace('    graph.add_node("ml_assessment"', '    # graph.add_node("ml_assessment"'),
                     show._graph_observation)

    def test_mcp_advertised_write_name_rejected(self):
        self.altered("agents/src/mcp/servers/audit/_readonly_handlers.py",
                     lambda s:s.replace('name="get_latest_audit"', 'name="unexpected_operation"'),
                     show._audit_mcp_observation)

    def test_mcp_guard_comment_cannot_supply_gate(self):
        self.altered("agents/src/mcp/servers/audit/_readonly_handlers.py",
                     lambda s:s.replace("if name not in READ_ONLY_TOOLS:", "if False:  # if name not in READ_ONLY_TOOLS"),
                     show._audit_mcp_observation)

    def test_mcp_failed_gate_not_affirmative(self):
        path="agents/src/mcp/servers/audit/_readonly_handlers.py"
        original=show._read
        source=original(path).replace("return _rejected_tool(name)", "return []")
        with patch.object(show,"_read",side_effect=lambda p:source if p==path else original(p)):
            r=show._audit_mcp_observation()
            self.assertEqual(r["status"],"FAIL")
            self.assertIn("not_established",r["detail"])
            self.assertNotIn("read_only=true",r["detail"])

    def test_proxy_wrong_batch_shape_rejected(self):
        def change(s):
            j=json.loads(s);j["model_instance_shapes"]=[[2,128],[1,10]];return json.dumps(j)
        self.altered("zkml/ezkl/settings.json",change,show._proxy_observation)

    def test_proxy_conflicting_check_mode_rejected(self):
        def change(s):
            j=json.loads(s);j["check_mode"]="SAFE";return json.dumps(j)
        self.altered("zkml/ezkl/settings.json",change,show._proxy_observation)

    def test_r4_wrong_digest_rejected(self):
        self.altered("docs/plan/ml-R4/PLAN_STATUS_MATRIX.md",
                     lambda s:s.replace("d9f925588913e66476cfbc097bace7daa7e673295fe2a243760313d0bef5ebdd","a"*64),
                     show._r4_observation)

    def test_r4_conflicting_training_authority_rejected(self):
        def change(s):
            j=json.loads(s);j["training_authorized"]=True;return json.dumps(j)
        self.altered("docs/plan/ml-R4/evidence/2026-09-02_v10_v26_physical_acceptance/acceptance.json",change,show._r4_observation)

    def test_r4_conflicting_negative_record_rejected(self):
        def change(s):
            j=json.loads(s);j["checks"]["confirmed_negative_rows_zero"]=False;return json.dumps(j)
        self.altered("docs/plan/ml-R4/evidence/2026-08-15_phase8_logical_v3/logical_v3_acceptance.json",change,show._r4_observation)

class WalkthroughTests(unittest.TestCase):
    def test_actual_retained_outcomes(self):
        r=walk.build_report()
        self.assertEqual(r["overall"],"PASS")
        self.assertEqual(len(r["label_controls"]),7)
        self.assertEqual([x["disposition"] for x in r["retained_evidence"]["cases"]],
                         ["ACCEPTED_RETAINED_EVIDENCE","INCONCLUSIVE","REJECTED_INTEGRITY"])
        self.assertFalse(r["retained_evidence"]["execution_authenticated"])
        self.assertFalse(r["retained_evidence"]["general_parser_accepted"])

    def test_label_roles_and_unknown(self):
        by={r["id"]:r["observed"] for r in walk.label_checks(ROOT)}
        for id in ("historical_zero","missing_assertion","unsupported_class","ambiguous_mapping"):
            self.assertIsNone(by[id]["target_value"])
            self.assertFalse(by[id]["effective_loss_mask"])
            self.assertFalse(by[id]["outcome_metric_eligible"])
        self.assertEqual(by["weak_positive"]["training_strength"],"WEAK")
        self.assertFalse(by["weak_positive"]["outcome_metric_eligible"])
        self.assertFalse(by["strong_positive_selection"]["effective_loss_mask"])

    def fixture_mutation(self, mutate):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            for name in (walk.POLICY,walk.POLICY_CODE,walk.FIXTURE):
                p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((ROOT/name).read_bytes())
            p=root/walk.FIXTURE;j=json.loads(p.read_text());mutate(j);p.write_text(json.dumps(j))
            return walk.label_checks(root)

    def test_empty_fixture_fails_closed(self):
        with self.assertRaises(ValueError):
            self.fixture_mutation(lambda j:j.update(cases=[]))

    def test_expected_fields_missing_rejected(self):
        with self.assertRaises(ValueError):
            self.fixture_mutation(lambda j:j["cases"][0].update(expected={}))

    def test_wrong_class_identity_rejected(self):
        with self.assertRaises(ValueError):
            self.fixture_mutation(lambda j:j["cases"][0]["row"].update(class_index=-4))

    def test_wrong_expected_target_is_failure(self):
        r=self.fixture_mutation(lambda j:j["cases"][0]["expected"].update(target_value=0))
        self.assertEqual(r[0]["check"],"FAIL")

    def test_deterministic_report(self):
        self.assertEqual(walk.build_report(),walk.build_report())

if __name__=="__main__":
    unittest.main()
