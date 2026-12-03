"""Research verifier controls only: invented text and fixed fabricated evidence."""
from __future__ import annotations
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"data_quality"))
import provenance as p


class BenignInventoryControls(unittest.TestCase):
    def test_authored_controls(self):
        from calibrate_provenance import calibrate
        result=calibrate()
        self.assertEqual(result["passed"],result["total"])
        self.assertEqual(result["total"],9)
        self.assertEqual(sum(r["observed"]=="ACCEPT" for r in result["checks"]),1)
    def test_duplicate_json_key_withheld(self):
        with self.assertRaises(p.Withheld) as ex:p.strict_json(b'{"version":"toy-v1","version":"toy-v2"}')
        self.assertEqual(ex.exception.reason,"MALFORMED_JSON")


class HistoricalContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files=p.git_inputs(p.ROOT)
        cls.manifest,cls.inventory,cls.capture=p.load_reference()
        cls.m=p.strict_json(cls.manifest)
    def verify(self,files=None,manifest=None,inventory=None,capture=None,replay=False):
        return p.verify(self.files if files is None else files,self.manifest if manifest is None else manifest,
                        self.inventory if inventory is None else inventory,self.capture if capture is None else capture,
                        run_replay=replay)
    def reject(self,reason,**kwargs):
        with self.assertRaises(p.Withheld) as ex:self.verify(**kwargs)
        self.assertEqual(ex.exception.reason,reason)
    def mutate(self,name,fn):
        f=dict(self.files);j=p.strict_json(f[name]);fn(j);f[name]=p.encode(j);return f
    def contract_reject(self,reason,files):
        # Exercise semantic checks directly; normal verifier refuses digest
        # mismatch first, so modified files never reach execution.
        with self.assertRaises(p.Withheld) as ex:p.validate_contract(files,self.m)
        self.assertEqual(ex.exception.reason,reason)
    def test_exact_replay_and_retained_only_distinct(self):
        a=self.verify(replay=True);b=self.verify()
        self.assertEqual(a["disposition"],"VERIFIED_REPLAY")
        self.assertEqual(b["disposition"],"VERIFIED_RETAINED_ONLY")
        self.assertFalse(b["replay_performed"])
        for x in (a,b):
            self.assertFalse(x["execution_authenticated"])
            self.assertFalse(x["independent_review_established"])
            self.assertFalse(x["real_label_truth_established"])
            self.assertFalse(x["training_authorized"])
            self.assertEqual(len(x["withheld"]),4)
    def test_missing_and_modified_historical_artifacts(self):
        for name in p.FILES:
            with self.subTest(name=name):
                f=dict(self.files);f.pop(name);self.reject("ARTIFACT_POPULATION_MISMATCH",files=f)
                f=dict(self.files);f[name]+=b" ";self.reject("ARTIFACT_DIGEST_MISMATCH",files=f)
    def test_resealed_manifest_and_inventory_withheld(self):
        f=dict(self.files);f[p.REPORT]+=b" "
        m=copy.deepcopy(self.m);m["files"][p.REPORT]=p.fingerprint(f[p.REPORT])
        self.reject("REFERENCE_MANIFEST_MISMATCH",files=f,manifest=p.encode(m))
        self.reject("REPLAY_INVENTORY_MISMATCH",inventory=self.inventory+b" ")
        self.reject("CAPTURE_CODE_MISMATCH",capture=self.capture+b" ")
    def test_stale_report_policy_and_receipt(self):
        self.contract_reject("STALE_REPORT_VERSION",self.mutate(p.REPORT,lambda j:j.update(schema="sentinel-synthetic-data-quality-v0")))
        self.contract_reject("STALE_POLICY_VERSION",self.mutate(p.POLICY,lambda j:j.update(policy_version="data-vnext-policy-v0")))
        self.contract_reject("STALE_CHECKOUT_RECEIPT",self.mutate(p.RECEIPT,lambda j:j.update(candidate_commit=p.BASE)))
    def test_semantic_schema_and_policy_mismatch(self):
        self.contract_reject("REPORT_SCHEMA_MISMATCH",self.mutate(p.REPORT,lambda j:j.pop("checks")))
        self.contract_reject("POLICY_BINDING_MISMATCH",self.mutate(p.REPORT,lambda j:j["digests"].update(policy="0"*64)))
        self.contract_reject("CODE_BINDING_MISMATCH",self.mutate(p.REPORT,lambda j:j["source_code_sha256"].pop(p.CODE[0])))
        self.contract_reject("CHECK_POPULATION_MISMATCH",self.mutate(p.REPORT,lambda j:j["checks"].__setitem__(1,j["checks"][0])))
    def test_withheld_outcomes_cannot_be_promoted(self):
        self.contract_reject("UNSUPPORTED_CLAIM_PROMOTION",self.mutate(p.REPORT,lambda j:j.update(training_authorized=True)))
        self.contract_reject("UNSUPPORTED_CLAIM_PROMOTION",self.mutate(p.REPORT,lambda j:j["role_scenario"].update(physical_representation_validated=True)))
        self.contract_reject("UNSUPPORTED_CLAIM_PROMOTION",self.mutate(p.REPORT,lambda j:next(c for c in j["checks"] if c["id"]=="out_of_domain_conflict_withheld_by_qa")["observed"].update(disposition="ACCEPTED")))
    def test_receipt_report_and_inventory_binding(self):
        self.contract_reject("CHECKOUT_BINDING_MISMATCH",self.mutate(p.RECEIPT,lambda j:j.update(byte_identical_report_sha256="0"*64)))
        self.contract_reject("CHECKOUT_INVENTORY_MISMATCH",self.mutate(p.RECEIPT,lambda j:next(c for c in j["commands"] if "materialized_files" in c)["materialized_files"].pop()))
        self.contract_reject("CHECKOUT_COMMAND_FAILURE",self.mutate(p.RECEIPT,lambda j:j["commands"][0].update(exit_code=1)))
    def test_replay_mismatch_withheld(self):
        # Mock only the replay-return boundary to test withholding, not as
        # evidence of actual execution (actual replay tested separately).
        with patch.object(p,"replay",return_value=(b"stale",self.inventory)):
            self.reject("REPLAY_REPORT_MISMATCH",replay=True)
        with patch.object(p,"replay",return_value=(self.files[p.REPORT],b"stale")):
            self.reject("REPLAY_INVENTORY_MISMATCH",replay=True)
    def test_unverified_bytes_never_replayed(self):
        f=dict(self.files);f[p.CODE[0]]+=b" "
        with patch.object(p,"replay",side_effect=AssertionError("unexpected execution")):
            self.reject("ARTIFACT_DIGEST_MISMATCH",files=f,replay=True)
    def test_portable_bundle_replays_without_git(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/"portable"
            proc=subprocess.run([sys.executable,"-B","-S",str(p.ROOT/"tools/data_quality/export_provenance_bundle.py"),"--output-dir",str(root)],capture_output=True,text=True,timeout=30)
            self.assertEqual(proc.returncode,0,proc.stderr)
            self.assertFalse((root/".git").exists())
            cmd=[sys.executable,"-I","-B","-S",str(root/"reviewer/tools/data_quality/provenance.py"),"--bundle",str(root/"historical")]
            result=subprocess.run(cmd,cwd=root,capture_output=True,text=True,timeout=30)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            self.assertEqual(p.strict_json(result.stdout)["disposition"],"VERIFIED_REPLAY")
            path=root/"historical"/p.REPORT;path.unlink()
            result=subprocess.run(cmd,cwd=root,capture_output=True,text=True,timeout=30)
            self.assertEqual(result.returncode,2)
            self.assertEqual(p.strict_json(result.stdout)["reason"],"ARTIFACT_POPULATION_MISMATCH")
            # A symlink is rejected even when it points within the bundle.
            path.symlink_to(root/"historical"/p.POLICY)
            with self.assertRaises(p.Withheld) as ex:p.directory_inputs(root/"historical")
            self.assertEqual(ex.exception.reason,"UNSAFE_ARTIFACT_PATH")

if __name__=="__main__":unittest.main()
